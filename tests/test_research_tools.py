"""Reusable research tools: the real-Slurm grader, the simulator, the trajectory verifier, the crawler, the batch and
index builders and the Hugging Face release script. No cluster, no network: programs are replaced by small fakes."""
import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
posix = pytest.mark.skipif(os.name == "nt", reason="the scripts run on Linux")


def module(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem + "_under_test", ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pieces(path, *names, **env):
    """Only the named functions and constants of a script that does its work at import time."""
    keep = [n for n in ast.parse((ROOT / path).read_text()).body
            if getattr(n, "name", None) in names
            or isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in names]
    space = {"re": re, "json": json, **env}
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), space)
    return space


# ---- grader of the real-Slurm tasks ----
FAKE = r"""#!/bin/sh
echo "$(basename "$0") $*" >> "$CALLS"
case "$(basename "$0") $*" in
  "sbatch --parsable"*) echo 777001 ;;
  "sbatch --test-only"*) [ -f "$(eval echo \${$#})" ] || { echo "sbatch: error: Batch script is empty!"; exit 1; }
      echo "sbatch: Job 1 to start at 2026-01-01T00:00:00" ;;
  "scontrol update "*=*) ;;
  "scontrol update"*) echo "too few arguments for update keyword"; exit 1 ;;
  "squeue"*) echo "  1 part job someoneelse PD 0:00 1 (None)" ;;
esac
"""


def grade(tmp_path, tasks, answers):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name in ("sbatch", "srun", "scontrol", "sacct", "squeue", "sinfo", "scancel", "seff"):
        (bin_ / name).write_text(FAKE)
        (bin_ / name).chmod(0o755)
    (tmp_path / "answers").mkdir()
    (tmp_path / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    (tmp_path / "answers/m.jsonl").write_text("".join(json.dumps(a) + "\n" for a in answers))
    calls = tmp_path / "calls"
    calls.touch()
    r = subprocess.run([sys.executable, ROOT / "research/slurm_exec_eval/grade.py", tmp_path / "tasks.jsonl",
                        tmp_path / "answers", tmp_path / "out"], capture_output=True, text=True,
                       env={**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "CALLS": str(calls)})
    rows = json.loads((tmp_path / "out/results.json").read_text())["m"]["rows"] if r.returncode == 0 else []
    return r, {x["id"]: x for x in rows}, calls.read_text()


def one(i, required, kind="command"):
    return {"id": i, "prompt": "p", "kind": kind, "required": [required], "forbidden": []}


@posix
def test_grader_runs_the_fenced_code_and_not_the_names_in_the_prose(tmp_path):
    tasks = [one(3, "afterok:42"), one(23, "TimeLimit=3:00:00"), one(21, "squeue --me"), one(26, "srun"), one(5, "srun")]
    r, rows, calls = grade(tmp_path, tasks, [
        {"id": 3, "answer": "Use `sbatch` like this:\n```bash\nsbatch --dependency=afterok:42 \\\n  B.sh\n```"},
        {"id": 23, "answer": "`scontrol update` changes it:\n```\nscontrol update JobId=88 TimeLimit=3:00:00\n```"},
        {"id": 21, "answer": "```\nsqueue --me -t PD\n```"},
        {"id": 26, "answer": "```\nsrun --pty 'bash\n```"},
        {"id": 5, "answer": "Run `srun -n 4 hostname`."}])
    assert r.returncode == 0, r.stderr
    assert rows[3]["rating"] == rows[23]["rating"] == rows[21]["rating"] == rows[5]["rating"] == "correct"
    assert "someoneelse" not in json.dumps(rows)  # other users' jobs are not stored
    assert rows[26]["slurm"] == "rejected" and "not a complete command" in rows[26]["slurm_output"]  # no crash
    assert calls.rstrip().endswith("scancel 777001")


@posix
def test_grader_never_runs_more_than_the_assignment(tmp_path):
    mark = tmp_path / "ran"
    r, rows, _ = grade(tmp_path, [one(29, "OMP_NUM_THREADS")], [
        {"id": 29, "answer": f"```\nexport OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK && touch {mark}\n```"}])
    assert r.returncode == 0, r.stderr
    assert rows[29]["rating"] == "correct" and not mark.exists()


@posix
def test_grader_refuses_a_partial_answer_file_before_it_submits(tmp_path):
    r, _, calls = grade(tmp_path, [one(1, "x"), one(2, "x")], [{"id": 1, "answer": "x"}])
    assert r.returncode and "no answer for tasks [2]" in r.stderr and calls == ""


# ---- simulator ----
cs = module("research/train_multistep_tools/collect_sim.py")


def sim(fixture):
    world = cs.make_world({"id": "t0", "cluster": "leonardo", "family": "f", "user_request": "Look at job {JOB_ID}",
                           "expected_tools": [], "needs_tool": True, "multi_step": False, "fixture": fixture})
    return world, cs.SimSlurm(world)


@pytest.mark.parametrize("fixture", ["running", "failed_error"])
def test_simulated_requeue_knows_running_and_finished_jobs(fixture):
    world, s = sim(fixture)
    assert s.execute("requeue_job", {"job_id": world["job_id"]}).get("requeue") is True
    assert s.execute("job_status", {"job_id": world["job_id"]})["state"] == "PENDING"


def test_simulated_state_filters_take_short_names():
    world, s = sim("pending")
    jid = world["job_id"]
    out = lambda c: s.execute("run_readonly_command", {"command": c})["stdout"]  # noqa: E731
    assert jid in out("squeue --me -t PD") and jid not in out("squeue --me -t R")
    assert jid in out("squeue --me --state=PENDING,RUNNING")
    world, s = sim("failed_error")
    assert world["job_id"] not in s.execute("run_readonly_command", {"command": "squeue --me"})["stdout"]


def test_failed_trajectories_are_collected_again(tmp_path):
    out = tmp_path / "o.jsonl"
    rows = [{"id": "a", "sample": 0, "error": None}, {"id": "b", "sample": 0, "error": "timeout"},
            {"id": "c", "sample": 0, "error": "more than 6", "capped": True}]
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert {i for i, _ in cs.done_ids(out)} == {"a", "c"}


# ---- trajectory verifier ----
vt = module("research/train_multistep_tools/verify_traj.py")


def claims(tool, result, answer, family="cancel", ask="Cancel job 1234567"):
    row = {"id": "t", "family": family, "question": ask, "world": {"partitions": []},
           "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": ask},
                        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
                            "name": tool, "arguments": json.dumps({"job_id": "1234567"})}}]},
                        {"role": "tool", "content": json.dumps(result)}, {"role": "assistant", "content": answer}],
           "task": {"user_request": ask, "expected_tools": [tool], "needs_tool": True, "multi_step": False}}
    return [x for x in vt.verify(row)["fail_reasons"] if x.startswith(("claim", "action", "grounding"))]


def test_a_refused_action_does_not_support_the_claim():
    assert claims("cancel_job", {"cancelled": True}, "Job 1234567 is cancelled.") == []
    assert claims("cancel_job", {"cancelled": False, "message": "not yours"}, "Job 1234567 is cancelled.")


def test_what_slurm_did_is_not_a_claim_and_hold_is_an_allowed_action():
    assert claims("job_status", {"state": "TIMEOUT"}, "Job 1234567 was cancelled due to the time limit.",
                  "status", "What happened to job 1234567?") == []
    assert claims("hold_job", {"hold": True}, "Job 1234567 is held.", "status_then_hold",
                  "Keep job 1234567 from starting") == []


def test_an_invented_job_id_at_the_end_of_a_sentence_is_found():
    assert any("7654321" in x for x in claims("job_status", {"state": "FAILED"}, "The one that failed is 7654321.",
                                              "status", "Which job failed?"))


# ---- task bank ----
def test_no_request_keeps_a_placeholder():
    tb = module("research/train_multistep_tools/task_bank.py")
    for seed in range(5):
        tasks, _ = tb.build_tasks(seed, 12, [])  # validate_row refuses {m}, {h}, ...
        assert not [t for t in tasks if re.search(r"\{(?!JOB_ID\})\w+\}", t["user_request"])]


# ---- held-out sites ----
def test_batches_leave_out_the_held_out_sites_like_the_index():
    batch = pieces("research/ai_factory_pilot/prepare_general_v11.py", "HELD_OUT", "loose")
    index = pieces("research/rag65/build_general_index.py", "HELD_OUT")
    assert batch["HELD_OUT"] == index["HELD_OUT"]
    out = lambda u: any(h in batch["loose"](u) for h in batch["HELD_OUT"])  # noqa: E731
    assert out("https://scicomp.aalto.fi/triton/tut/array/") and out("http://www.open-mpi.org/doc/v5.0/index.html")
    assert not out("https://docs.nersc.gov/jobs/examples/")


# ---- crawler ----
def test_crawler_retries_temporary_failures_and_reads_utf8():
    crawl = pieces("research/general_hpc_docs/crawl.py", "temporary", "decode")
    assert [s for s in ("error", "http_429", "http_503", "http_404", "downloaded") if crawl["temporary"](s)] == \
        ["error", "http_429", "http_503"]
    text = "Größe – 4 µs"
    assert crawl["decode"](text.encode(), "text/html") == text
    assert crawl["decode"]("Größe".encode("latin-1"), "text/html; charset=ISO-8859-1") == "Größe"
    assert crawl["decode"]("Größe".encode("latin-1"), "text/html") == "Größe"


# ---- Hugging Face release ----
HUB = '''
import json, os, types
LOG = os.environ["LOG"]
def log(*a): open(LOG, "a").write(json.dumps(a) + "\\n")
def hf_hub_download(repo, name, token=None): return os.environ["CARD"]
class HfApi:
    def __init__(self, token=None): pass
    def list_repo_refs(self, repo):
        refs = json.loads(os.environ["REFS"])
        return types.SimpleNamespace(branches=[types.SimpleNamespace(name=k, target_commit=v) for k, v in refs.items()])
    def create_branch(self, repo, branch, revision): log("branch", branch, revision)
    def upload_folder(self, **kw): log("upload", kw["commit_message"])
'''


@pytest.mark.parametrize("folder", ["curiosity_b300", "curiosity_pipeline/bin"])
@pytest.mark.parametrize("refs, expected", [
    ({"main": "c3", "v1.0": "c0", "v1.1": "c1"}, [["branch", "v1.2", "c3"], ["upload", "ClusterPilot-4B 1.3"]]),
    # the push before this one kept main as v1.2 and then failed
    ({"main": "c3", "v1.0": "c0", "v1.1": "c1", "v1.2": "c3"}, [["upload", "ClusterPilot-4B 1.3"]])])
def test_a_repeated_push_keeps_the_version_and_uploads_no_internal_names(tmp_path, folder, refs, expected):
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib/huggingface_hub.py").write_text(HUB)
    (tmp_path / "card.md").write_text("# Model\n\n## Model family\n")
    rel = tmp_path / "rel"
    rel.mkdir()
    score = {"a": 0.9, "b": 0.8, "diff": 0.1, "paired_95": [0.0, 0.2]}
    (rel / "eval_curiosity_result.json").write_text(json.dumps({"name": "kdall", "model": "/home/someone/kdall", "result": {
        "model": "kdall", "majority": {k: score for k in ("v2", "v3", "d1")}, "by_judge": {}, "mean_cand": 0.9, "mean_r27e": 0.8}}))
    (rel / "eval_train_recipe.json").write_text(json.dumps({"student": "/home/someone/kd2/model", "lr": 5e-6}))
    r = subprocess.run([sys.executable, ROOT / "research" / folder / "hf_push.py", rel], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(tmp_path / "lib"), "HF_TOKEN": "x", "REFS": json.dumps(refs),
                            "LOG": str(tmp_path / "log"), "CARD": str(tmp_path / "card.md")})
    assert r.returncode == 0, r.stderr
    log = [json.loads(x) for x in (tmp_path / "log").read_text().splitlines()]
    assert [[x[:len(y)] if isinstance(x, str) else x for x, y in zip(a, b)] for a, b in zip(log, expected)] == expected
    assert len(log) == len(expected)
    published = "".join(p.read_text() for p in rel.iterdir())
    assert "someone" not in published and "kd2" not in published and "kdall" not in published
    assert "146 questions" in published and "same run" not in published
