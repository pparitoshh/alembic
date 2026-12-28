"""Live Slurm backend: command construction and output parsing against recorded Slurm output (no cluster needed)."""
import json
import shlex
from io import StringIO

import pytest

from distillkit import assistant, slurm_live
from distillkit.slurm_live import SlurmLive
from distillkit.tools import SCHEMAS, ToolError


class FakeSlurm:
    """Maps a command (argv[0] plus a distinguishing word) to recorded output; records every call."""

    def __init__(self, responses):
        self.responses, self.calls = responses, []

    def __call__(self, argv, stdin=None):
        self.calls.append((argv, stdin))
        joined = " ".join(argv)
        for key, resp in self.responses.items():
            if all(k in joined for k in key.split("&")):
                return resp
        return 1, "", f"unexpected command: {joined}"


def live(responses, confirm=lambda n, a: True):
    fake = FakeSlurm(responses)
    return SlurmLive(runner=fake, confirm=confirm, workdir="/w/jobs"), fake


QUEUE_ARGV = ["squeue", "--me", "-h", "-o", "%i|%j|%T|%P|%M|%l|%r", "-t", "RUNNING"]

RESERVATIONS = """
ReservationName=s_tra_ncc2 StartTime=2026-10-28T08:00:00 EndTime=2026-10-28T22:00:00 Duration=14:00:00
   Nodes=lrdn[0066,0083] NodeCnt=32 CoreCnt=1024 Features=(null) PartitionName=boost_usr_prod Flags=
   Users=(null) Groups=(null) Accounts=EUHPC_D30_031 Licenses=(null) State=ACTIVE BurstBuffer=(null)

ReservationName=s_tra_ncc3 StartTime=2026-10-29T08:00:00 EndTime=2026-10-29T15:00:00 Duration=07:00:00
   Nodes=lrdn[0066,0083] NodeCnt=32 CoreCnt=1024 Features=(null) PartitionName=boost_usr_prod Flags=
   Users=(null) Groups=(null) Accounts=EUHPC_D30_031 Licenses=(null) State=INACTIVE BurstBuffer=(null)
"""


def test_live_schemas_are_the_trained_ones_plus_live_tools():
    extras = ["recent_jobs", "job_script", "job_usage", "job_priority", "update_job", "hold_job", "release_job",
              "requeue_job", "run_readonly_command", "reservation_info", "account_info"]
    assert [t["name"] for t in slurm_live.LIVE_SCHEMAS] == [t["name"] for t in SCHEMAS] + extras
    gpu = next(t for t in slurm_live.LIVE_SCHEMAS if t["name"] == "gpu_availability")
    trained = next(t for t in SCHEMAS if t["name"] == "gpu_availability")
    assert gpu["description"] == trained["description"] + " It also shows your team's QOS limits."
    assert gpu["parameters"] == trained["parameters"]
    others = [t for t in slurm_live.LIVE_SCHEMAS if t["name"] != "gpu_availability"]
    assert others == [t for t in SCHEMAS if t["name"] != "gpu_availability"] + slurm_live.LIVE_SCHEMAS[len(SCHEMAS):]
    assert [t["function"]["name"] for t in slurm_live.openai_tools()][len(SCHEMAS):] == extras


def test_job_status_running_pending_and_finished():
    s, _ = live({"squeue&-j&42": (0, "42|train|RUNNING|None|boost_usr_prod|2|1:02:03|4:00:00|lrdn[0001-0002]|N/A\n", ""),
                 "squeue&-j&43": (0, "43|eval|PENDING|Priority|boost_usr_prod|1|0:00|1:00:00||2026-10-26T10:00:00\n", "")})
    assert s.execute("job_status", {"job_id": "42"}) == {
        "job_id": "42", "name": "train", "state": "RUNNING", "partition": "boost_usr_prod", "nodes": 2,
        "elapsed": "1:02:03", "time_limit": "4:00:00", "node_list": "lrdn[0001-0002]"}
    p = s.execute("job_status", {"job_id": "43"})
    assert p["reason"] == "Priority" and p["est_start"] == "2026-10-26T10:00:00" and "node_list" not in p
    s, _ = live({"squeue": (0, "", ""), "sacct": (0, "44|run|TIMEOUT|0:15|boost_usr_prod|04:00:12|04:00:00|lrdn0007||"
                                                     "14:00:00|8|billing=8,cpu=8,gres/gpu=1,mem=60G,node=1\n", "")})
    f = s.execute("job_status", {"job_id": "44"})
    assert f["state"] == "TIMEOUT" and f["exit_code"] == "0:15" and f["time_limit"] == "04:00:00"


def test_job_accounting_efficiency_memory_and_gpus():
    s, _ = live({"sacct": (0, "7|job|COMPLETED|0:0|p|01:00:00|02:00:00|n1||02:00:00|4|cpu=4,gres/gpu:a100=2,mem=12G,node=1\n"
                              "7.batch|batch|COMPLETED|0:0||01:00:00||n1|3145728K|02:00:00|4|\n", "")})
    a = s.execute("job_accounting", {"job_id": "7"})
    assert a["cpu_efficiency"] == "50%" and a["max_rss"] == "3.0 GB" and a["gpus"] == 2
    assert a["memory_requested"] == "12.0 GB" and a["memory_efficiency"] == "25%" and a["time_limit_used"] == "50%"


def test_submit_writes_the_script_then_sbatch_and_test_only():
    s, fake = live({"mkdir": (0, "", ""), "sbatch&--test-only": (0, "", "sbatch: Job 9 to start at 2026-10-26T10:00:00"),
                    "sbatch": (0, "123;cluster\n", "")})
    r = s.execute("submit_job", {"script": "#!/bin/bash\n#SBATCH -t 5\necho hi\n"})
    assert r["submitted"] and r["job_id"] == "123"
    assert fake.calls[0][1] == "#!/bin/bash\n#SBATCH -t 5\necho hi\n"  # the script goes over stdin, never into argv
    t = s.execute("submit_job", {"script": "#!/bin/bash\necho hi\n", "test_only": True})
    assert t["valid"] and "start at" in t["message"]
    assert "error" in s.execute("submit_job", {"script": "echo no shebang"})


def test_submit_job_rejects_a_path_or_url_as_the_script():
    for script in ["/home/me/job.sh", "~/job.sbatch", "./run.py", "job.slurm",
                   "http://example.com/job.sh", "https://example.com/job.sh"]:
        s, fake = live({})
        r = s.execute("submit_job", {"script": script})
        assert r["error"] == ("script must be the full text of the batch script, starting with #! and #SBATCH lines. "
                              "A path or URL does not work: the server cannot read your files. "
                              "Ask the user for the script text."), script
        assert fake.calls == []  # nothing written or run
    # a one-line script that is none of those shapes keeps the old sbatch error
    s, fake = live({})
    r = s.execute("submit_job", {"script": "echo no shebang"})
    assert "This does not look like a batch script" in r["error"]
    assert fake.calls == []


def test_actions_need_confirmation_and_cancel_only_own_jobs():
    s, fake = live({"sbatch": (0, "1\n", "")}, confirm=lambda n, a: False)
    assert s.execute("submit_job", {"script": "#!/bin/bash\n"})["error"] == "the user declined this action"
    assert not any("sbatch" in " ".join(c[0]) for c in fake.calls)
    asked = []
    s, fake = live({"squeue&--me": (0, "", ""), "squeue&-j&5": (0, "", ""), "sacct": (0, "5|x|COMPLETED|0:0|p|00:01:00|"
                    "01:00:00|n1|||1|\n", "")}, confirm=lambda n, a: asked.append(n) or True)
    r = s.execute("cancel_job", {"job_id": "5"})  # finished: refused before the user is asked
    assert r["error"] == "job 5 is not one of your queued or running jobs (state: COMPLETED)" and not asked
    assert not any(c[0][0] == "scancel" for c in fake.calls)
    s, _ = live({"squeue&--me&-j&5": (0, "PENDING\n", "")}, confirm=lambda n, a: "no terminal to ask")
    assert s.execute("cancel_job", {"job_id": "5"}) == {"error": "no terminal to ask", "action": "cancel_job"}
    s, _ = live({"squeue&--me&%i": (0, "5\n", ""), "squeue&-j&5": (0, "5|x|PENDING|Priority|p|1|0:00|1:00||N/A\n", ""),
                 "scancel": (0, "", "")})
    assert s.execute("cancel_job", {"job_id": "5"}) == {"cancelled": True, "message": "Job 5 cancelled (was PENDING)"}


def test_submit_job_resolves_the_auto_reservation_to_the_one_active_match():
    responses = {"mkdir": (0, "", ""), "sbatch": (0, "123;cluster\n", ""),
                 "scontrol&show&reservation": (0, RESERVATIONS, "")}
    fake = FakeSlurm(responses)
    s = SlurmLive(runner=fake, job_defaults={"account": "acc1", "partition": "part1", "reservation": "auto:s_tra_ncc"},
                  confirm=lambda n, a: True)
    r = s.execute("submit_job", {"script": "#!/bin/bash\n#SBATCH -t 5\n"})
    assert r["submitted"] and "note" not in r
    assert r["defaults_applied"] == ["--account=acc1", "--partition=part1", "--reservation=s_tra_ncc2"]
    assert "--reservation=s_tra_ncc2" in " ".join(fake.calls[2][0])  # scontrol, mkdir, then sbatch


def test_submit_job_auto_reservation_with_no_active_match_is_an_error():
    fake = FakeSlurm({"scontrol&show&reservation": (0, RESERVATIONS.replace("State=ACTIVE", "State=INACTIVE"), "")})
    s = SlurmLive(runner=fake, job_defaults={"reservation": "auto:s_tra_ncc"}, confirm=lambda n, a: True)
    r = s.execute("submit_job", {"script": "#!/bin/bash\necho hi\n"})
    assert r == {"error": "no ACTIVE reservation that starts with s_tra_ncc; the job was not submitted"}
    assert fake.calls == [(["scontrol", "show", "reservation"], None)]  # no sbatch and no script write


def test_submit_job_auto_reservation_with_two_actives_lists_them():
    fake = FakeSlurm({"scontrol&show&reservation": (0, RESERVATIONS.replace("State=INACTIVE", "State=ACTIVE"), "")})
    s = SlurmLive(runner=fake, job_defaults={"reservation": "auto:s_tra_ncc"}, confirm=lambda n, a: True)
    r = s.execute("submit_job", {"script": "#!/bin/bash\necho hi\n"})
    assert "s_tra_ncc2, s_tra_ncc3" in r["error"]
    assert fake.calls == [(["scontrol", "show", "reservation"], None)]


def test_submit_job_auto_reservation_with_no_reservations_at_all_is_an_error():
    fake = FakeSlurm({"scontrol&show&reservation": (0, "No reservations in the system\n", "")})
    s = SlurmLive(runner=fake, job_defaults={"reservation": "auto:s_tra_ncc"}, confirm=lambda n, a: True)
    r = s.execute("submit_job", {"script": "#!/bin/bash\necho hi\n"})
    assert r == {"error": "no ACTIVE reservation that starts with s_tra_ncc; the job was not submitted"}
    assert fake.calls == [(["scontrol", "show", "reservation"], None)]


def test_submit_job_failing_scontrol_is_an_error():
    fake = FakeSlurm({"scontrol&show&reservation": (1, "", "scontrol: error: something broke")})
    s = SlurmLive(runner=fake, job_defaults={"reservation": "auto:s_tra_ncc"}, confirm=lambda n, a: True)
    r = s.execute("submit_job", {"script": "#!/bin/bash\necho hi\n"})
    assert "scontrol show reservation failed" in r["error"] and "something broke" in r["error"]
    assert fake.calls == [(["scontrol", "show", "reservation"], None)]


def test_reservation_info_lists_all_reservations_with_their_jobs():
    s, fake = live({"scontrol&show&reservation": (0, RESERVATIONS, ""),
                    "squeue&-R&s_tra_ncc2": (0, "101|train|alice|RUNNING|01:23:45\n102|eval|bob|PENDING|0:00\n", ""),
                    "squeue&-R&s_tra_ncc3": (0, "", "")})
    r = s.execute("reservation_info", {})
    assert r == {"reservations": [
        {"name": "s_tra_ncc2", "state": "ACTIVE", "start": "2026-10-28T08:00:00", "end": "2026-10-28T22:00:00",
         "partition": "boost_usr_prod", "node_count": 32, "accounts": "EUHPC_D30_031",
         "jobs": [{"job_id": "101", "name": "train", "user": "alice", "state": "RUNNING", "time": "01:23:45"},
                  {"job_id": "102", "name": "eval", "user": "bob", "state": "PENDING", "time": "0:00"}]},
        {"name": "s_tra_ncc3", "state": "INACTIVE", "start": "2026-10-29T08:00:00", "end": "2026-10-29T15:00:00",
         "partition": "boost_usr_prod", "node_count": 32, "accounts": "EUHPC_D30_031", "jobs": []}]}
    assert fake.calls[0][0] == ["scontrol", "show", "reservation"]


def test_reservation_info_by_name_queries_squeue_with_R_and_lists_its_jobs():
    s, fake = live({"scontrol&show&reservation": (0, RESERVATIONS, ""),
                    "squeue&-R&s_tra_ncc2": (0, "101|train|alice|RUNNING|01:23:45\n102|eval|bob|PENDING|0:00\n", "")})
    r = s.execute("reservation_info", {"name": "s_tra_ncc2"})
    assert len(r["reservations"]) == 1 and r["reservations"][0]["state"] == "ACTIVE"
    assert r["reservations"][0]["jobs"] == [
        {"job_id": "101", "name": "train", "user": "alice", "state": "RUNNING", "time": "01:23:45"},
        {"job_id": "102", "name": "eval", "user": "bob", "state": "PENDING", "time": "0:00"}]
    assert [c[0] for c in fake.calls if c[0][0] == "squeue"] == \
        [["squeue", "-R", "s_tra_ncc2", "-h", "-o", "%i|%j|%u|%T|%M"]]


def test_reservation_info_with_no_reservations_returns_an_empty_list():
    s, _ = live({"scontrol&show&reservation": (0, "No reservations in the system\n", "")})
    assert s.execute("reservation_info", {}) == {"reservations": []}


def test_reservation_info_unknown_name_is_an_error_without_a_squeue_call():
    s, fake = live({"scontrol&show&reservation": (0, RESERVATIONS, "")})
    assert s.execute("reservation_info", {"name": "s_tra_ncc9"}) == {"error": "Reservation s_tra_ncc9 not found"}
    assert [c[0][0] for c in fake.calls] == ["scontrol"]


def test_submit_job_test_only_resolves_the_auto_reservation_the_same_way():
    responses = {"mkdir": (0, "", ""), "sbatch&--test-only": (0, "", "sbatch: Job 9 to start at 2026-10-28T09:00:00"),
                 "scontrol&show&reservation": (0, RESERVATIONS, "")}
    fake = FakeSlurm(responses)
    s = SlurmLive(runner=fake, job_defaults={"reservation": "auto:s_tra_ncc"}, confirm=lambda n, a: True)
    r = s.execute("submit_job", {"script": "#!/bin/bash\necho hi\n", "test_only": True})
    assert r["valid"] and r["defaults_applied"] == ["--reservation=s_tra_ncc2"]
    assert "--reservation=s_tra_ncc2" in " ".join(fake.calls[2][0])


def test_submit_job_the_scripts_own_reservation_skips_the_lookup():
    fake = FakeSlurm({"mkdir": (0, "", ""), "sbatch": (0, "123;cluster\n", "")})
    s = SlurmLive(runner=fake, job_defaults={"reservation": "auto:s_tra_ncc"}, confirm=lambda n, a: True)
    r = s.execute("submit_job", {"script": "#!/bin/bash\n#SBATCH --reservation=x\necho hi\n"})
    assert r["submitted"] and "defaults_applied" not in r
    assert not any("scontrol" in " ".join(c[0]) for c in fake.calls)
    assert "--reservation" not in " ".join(fake.calls[1][0])


def test_submit_job_the_scripts_own_sbatch_lines_block_the_defaults():
    fake = FakeSlurm({"mkdir": (0, "", ""), "sbatch": (0, "123;cluster\n", "")})
    s = SlurmLive(runner=fake, job_defaults={"account": "other", "partition": "part1"}, confirm=lambda n, a: True)
    script = "#!/bin/bash\n#SBATCH --account=mine\n#SBATCH -p dbg\necho hi\n"
    r = s.execute("submit_job", {"script": script})
    sbatch = " ".join(fake.calls[1][0])
    assert r["submitted"] and "defaults_applied" not in r
    assert "--account" not in sbatch and "--partition" not in sbatch


def test_submit_job_the_scripts_gpu_requests_block_the_default_gres():
    # --gpus, -G, --gpus-per-node and --gpus-per-task each give the GPUs, so the profile default --gres must stay out
    for line in ("#SBATCH --gres=gpu:2", "#SBATCH --gpus=2", "#SBATCH --gpus 2", "#SBATCH -G 2", "#SBATCH -G2",
                 "#SBATCH --gpus-per-node=2", "#SBATCH --gpus-per-task=1"):
        fake = FakeSlurm({"mkdir": (0, "", ""), "sbatch": (0, "123;cluster\n", "")})
        s = SlurmLive(runner=fake, job_defaults={"gres": "gpu:4"}, confirm=lambda n, a: True)
        r = s.execute("submit_job", {"script": f"#!/bin/bash\n{line}\necho hi\n"})
        sbatch = " ".join(fake.calls[1][0])
        assert r["submitted"] and "defaults_applied" not in r, line
        assert "--gres" not in sbatch, line
    # a script without any GPU request of its own still gets the profile's default --gres
    fake = FakeSlurm({"mkdir": (0, "", ""), "sbatch": (0, "123;cluster\n", "")})
    s = SlurmLive(runner=fake, job_defaults={"gres": "gpu:4"}, confirm=lambda n, a: True)
    r = s.execute("submit_job", {"script": "#!/bin/bash\necho hi\n"})
    assert r["defaults_applied"] == ["--gres=gpu:4"]


def test_submit_job_adds_the_defaults_the_script_does_not_set():
    fake = FakeSlurm({"mkdir": (0, "", ""), "sbatch": (0, "123;cluster\n", "")})
    s = SlurmLive(runner=fake, job_defaults={"account": "acc1", "partition": "part1", "time": "30"},
                  confirm=lambda n, a: True)
    r = s.execute("submit_job", {"script": "#!/bin/bash\n#SBATCH --time=10\necho hi\n"})
    sbatch = " ".join(fake.calls[1][0])
    assert r["submitted"] and r["defaults_applied"] == ["--account=acc1", "--partition=part1"]
    assert "--account=acc1" in sbatch and "--partition=part1" in sbatch and "--time" not in sbatch


def test_submit_job_ignores_sbatch_lines_after_the_first_command():
    fake = FakeSlurm({"mkdir": (0, "", ""), "sbatch": (0, "123;cluster\n", "")})
    s = SlurmLive(runner=fake, job_defaults={"partition": "part1"}, confirm=lambda n, a: True)
    r = s.execute("submit_job", {"script": "#!/bin/bash\necho hi\n#SBATCH -p dbg\n"})
    assert r["defaults_applied"] == ["--partition=part1"]
    assert "--partition=part1" in " ".join(fake.calls[1][0])


def test_submit_job_with_defaults_still_needs_confirmation():
    fake = FakeSlurm({"mkdir": (0, "", "")})
    s = SlurmLive(runner=fake, job_defaults={"account": "acc1"})  # the default confirm declines
    r = s.execute("submit_job", {"script": "#!/bin/bash\n"})
    assert r["error"] == "the user declined this action"
    assert not any("sbatch" in " ".join(c[0]) for c in fake.calls)


def test_read_job_log_uses_the_jobs_own_paths():
    s, fake = live({"scontrol&show&job": (0, "JobId=8 StdErr=/w/slurm-8.out StdIn=/dev/null StdOut=/w/slurm-8.out\n", ""),
                    "tail": (0, "line1\nline2\n", "")})
    r = s.execute("read_job_log", {"job_id": "8", "stream": "stderr", "tail_lines": 2})
    assert r["file"] == "/w/slurm-8.out" and r["lines"] == ["line1", "line2"] and "same file" in r["note"]
    assert ["tail", "-n", "2", "/w/slurm-8.out"] in [c[0] for c in fake.calls]
    with pytest.raises(ToolError):
        s.execute("read_job_log", {"job_id": "8", "tail_lines": 500})


def test_read_job_log_of_a_finished_job_expands_the_sacct_pattern():
    # As on Leonardo (Slurm 25.05): --output=slurm/logs/%x-%j.out and no --error, so sacct's StdErr is empty.
    sacct = "/w/repo/slurm/logs/%x-%j.out||/w/repo|dk-export|a08trc06|60340010\n"
    s, fake = live({"scontrol&show&job": (1, "", "slurm_load_jobs error: Invalid job id specified"),
                    "sacct&StdOut": (0, sacct, ""), "tail": (0, "done\n", "")})
    r = s.execute("read_job_log", {"job_id": "60340010", "stream": "stderr", "tail_lines": 1})
    assert r["file"] == "/w/repo/slurm/logs/dk-export-60340010.out" and r["lines"] == ["done"]
    assert "same file" in r["note"]


def test_read_job_log_patterns_for_array_tasks_relative_paths_and_defaults():
    row = {"JobName": "sweep", "User": "u1", "JobIDRaw": "4249"}
    assert slurm_live._expand("logs/%x_%A_%a_%j_%u_%%.out", "4242_7", row) == "logs/sweep_4242_7_4249_u1_%.out"
    assert slurm_live._expand("out-%5j.log", "42", {}) == "out-42.log"
    s, _ = live({"scontrol&show&job": (1, "", ""), "sacct&StdOut": (0, "logs/%j.out|logs/%j.err|/w|j|u|42\n", "")})
    assert s._log_path("42", "stderr") == "/w/logs/42.err"
    s, _ = live({"scontrol&show&job": (1, "", ""), "sacct&StdOut": (0, "||/w|j|u|42\n", "")})
    assert s._log_path("42", "stdout") == "/w/slurm-42.out"


def test_gpu_availability_counts_free_gpus_marks_allowed_partitions_and_shows_qos_limits():
    out = ("lrdn0001 hackathon gpu:h100:8(S:0-1) gpu:h100:0(IDX:N/A) idle\n"
           "lrdn0002 hackathon gpu:h100:8(S:0-1) gpu:h100:0(IDX:N/A) drained\n"
           "lrdn0003 maint gpu:a100:4(S:0-1) gpu:a100:1(IDX:0) mixed\n")
    s, fake = live({"sinfo": (0, out, ""), "id": (0, "u04\n", ""),
                    "assoc&user=": (0, "eai-hackathon|hackathon|eai-team04\n", ""),
                    "show&qos": (0, "eai-team04|cpu=256,gres/gpu=8||30-12:00:00\n", ""),
                    "squeue&-q": (0, "cpu=8,gres/gpu=4|N/A|1|\n", "")})
    assert s.execute("gpu_availability", {}) == {
        "partitions": [
            {"partition": "hackathon", "gpu_type": "h100", "gpus_total": 16, "gpus_free": 8, "idle_nodes": 1,
             "allowed_for_you": True},
            {"partition": "maint", "gpu_type": "a100", "gpus_total": 4, "gpus_free": 3, "idle_nodes": 0,
             "allowed_for_you": False}],
        "free_gpus_by_type": {"h100": 8, "a100": 3},
        "your_limits": {"qos": "eai-team04", "gpu_limit": 8, "cpu_limit": 256, "max_wall": "30-12:00:00",
                        "team_gpus_in_use": 4, "your_gpus_in_use": 4, "gpus_free_in_team_limit": 4,
                        "note": "4 of the 8 GPUs of QOS eai-team04 are free now. The limit is shared by all users of the QOS."}}
    r2 = s.execute("gpu_availability", {})
    assert r2["your_limits"]["gpus_free_in_team_limit"] == 4
    assoc = [c for c in fake.calls if c[0][0] == "sacctmgr" and "assoc" in " ".join(c[0])]
    assert len(assoc) == 1 and len([c for c in fake.calls if c[0][0] == "id"]) == 1  # cached per instance


def test_gpu_availability_empty_assoc_partition_allows_all_and_lists_several_qos():
    s, _ = live({"sinfo": (0, "lrdn0001 hackathon gpu:h100:8(S:0-1) gpu:h100:0(IDX:N/A) idle\n", ""),
                 "id": (0, "u\n", ""),
                 "assoc&user=": (0, "acc||boost_qos_bprod,boost_qos_dbg,boost_qos_lprod,normal\n", ""),
                 "show&qos&boost_qos_bprod": (0, "boost_qos_bprod|cpu=512,gres/gpu=16||30-12:00:00\n", ""),
                 "show&qos&boost_qos_dbg": (0, "boost_qos_dbg|cpu=64,gres/gpu=2||4:00:00\n", ""),
                 "show&qos&boost_qos_lprod": (0, "boost_qos_lprod|cpu=256,gres/gpu=8||30-12:00:00\n", ""),
                 "show&qos&normal": (0, "normal|cpu=32||7-00:00:00\n", ""),
                 "squeue&-q": (0, "", "")})
    r = s.execute("gpu_availability", {})
    assert r["partitions"][0]["allowed_for_you"] is True  # empty assoc partition field = all partitions
    limits = r["your_limits"]
    assert [l["qos"] for l in limits] == ["boost_qos_bprod", "boost_qos_dbg", "boost_qos_lprod", "normal"]
    assert limits[0] == {"qos": "boost_qos_bprod", "gpu_limit": 16, "cpu_limit": 512, "max_wall": "30-12:00:00",
                         "team_gpus_in_use": 0, "your_gpus_in_use": 0, "gpus_free_in_team_limit": 16,
                         "note": "16 of the 16 GPUs of QOS boost_qos_bprod are free now. The limit is shared by all users of the QOS."}
    assert limits[3] == {"qos": "normal", "gpu_limit": None, "cpu_limit": 32, "max_wall": "7-00:00:00",
                         "team_gpus_in_use": 0, "your_gpus_in_use": 0, "gpus_free_in_team_limit": None,
                         "note": "no group GPU limit in this QOS"}


def test_gpu_availability_keeps_the_result_when_sacctmgr_fails():
    s, _ = live({"sinfo": (0, "lrdn0001 hackathon gpu:h100:8(S:0-1) gpu:h100:0(IDX:N/A) idle\n", ""),
                 "id": (0, "u\n", ""), "assoc&user=": (1, "", "sacctmgr: error: slurmdbd not responding")})
    r = s.execute("gpu_availability", {})
    assert r == {"partitions": [{"partition": "hackathon", "gpu_type": "h100", "gpus_total": 8, "gpus_free": 8,
                                 "idle_nodes": 1}],
                 "free_gpus_by_type": {"h100": 8},
                 "your_limits": {"error": "sacctmgr: error: slurmdbd not responding"}}


def test_gpu_availability_team_gpus_in_use_sums_tres_times_nodes_and_is_null_when_unparseable():
    base = {"sinfo": (0, "lrdn0001 hackathon gpu:h100:8(S:0-1) gpu:h100:0(IDX:N/A) idle\n", ""),
            "id": (0, "u\n", ""), "assoc&user=": (0, "acc|hackathon|q1\n", ""),
            "show&qos": (0, "q1|cpu=16,gres/gpu=8||1:00:00\n", "")}
    s, fake = live({**base, "squeue&-t&RUNNING": (0, "cpu=4|N/A|1|\ncpu=8|gres/gpu=2|2|\n", ""),
                    "squeue&-q": (0, "cpu=8,gres/gpu=8|N/A|1|\n", "")})  # a pending job: only served without -t RUNNING
    limits = s.execute("gpu_availability", {})["your_limits"]
    assert limits["team_gpus_in_use"] == 4 and limits["gpus_free_in_team_limit"] == 4  # 2 GPUs per node times 2 nodes
    sq = next(argv for argv, _ in fake.calls if argv[0] == "squeue" and "-q" in argv and "-u" not in argv)
    assert sq[sq.index("-t") + 1] == "RUNNING"  # pending jobs do not hold GPUs yet, so they are not counted
    s, _ = live({**base, "squeue&-q": (0, "cpu=4|N/A|not-a-node-count|\n", "")})
    limits = s.execute("gpu_availability", {})["your_limits"]
    assert limits["team_gpus_in_use"] is None and limits["gpus_free_in_team_limit"] is None


def test_gpu_availability_counts_gpus_from_the_allocated_tres_and_falls_back_to_the_gres():
    s, fake = live({"sinfo": (0, "lrdn0001 hackathon gpu:h100:8(S:0-1) gpu:h100:0(IDX:N/A) idle\n", ""),
                    "id": (0, "u\n", ""), "assoc&user=": (0, "acc|hackathon|q1\n", ""),
                    "show&qos": (0, "q1|cpu=16,gres/gpu=8||1:00:00\n", ""),
                    # row 1 was submitted with --gpus=N: its %b gres shows N/A, only the allocated TRES knows its
                    # GPUs; row 2 has no gpu in the TRES, so the per-node gres (%b) times the nodes still counts
                    "squeue&-q": (0, "cpu=8,gres/gpu=2|N/A|1|\ncpu=8,mem=60G|gres/gpu=2|2|\n", "")})
    limits = s.execute("gpu_availability", {})["your_limits"]
    assert limits["team_gpus_in_use"] == 6  # 2 from the allocated TRES + 2 GPUs on each of 2 nodes
    assert limits["gpus_free_in_team_limit"] == 2
    sq = next(argv for argv, _ in fake.calls if argv[0] == "squeue" and "-O" in argv)
    assert sq[sq.index("-O") + 1] == "tres-alloc:|,gres:|,numnodes:|"
    assert sq[sq.index("-t") + 1] == "RUNNING"  # pending jobs do not hold GPUs yet, so they are not counted


def test_gpu_availability_counts_the_untyped_gpu_tres_only_when_the_cluster_reports_typed_gpus_too():
    # a typed cluster lists the same GPUs twice: gres/gpu=4 plus gres/gpu:a100=4 are 4 GPUs, not 8
    s, _ = live({"sinfo": (0, "lrdn0001 hackathon gpu:a100:8(S:0-1) gpu:a100:0(IDX:N/A) idle\n", ""),
                 "id": (0, "u\n", ""), "assoc&user=": (0, "acc|hackathon|q1\n", ""),
                 "show&qos": (0, "q1|cpu=16,gres/gpu=8||1:00:00\n", ""),
                 "squeue&-q": (0, "cpu=8,gres/gpu=4,gres/gpu:a100=4|gres/gpu:4|1|\n", "")})
    limits = s.execute("gpu_availability", {})["your_limits"]
    assert limits["team_gpus_in_use"] == 4 and limits["gpus_free_in_team_limit"] == 4
    assert slurm_live._tres_gpu("cpu=8,gres/gpu:a100=4,gres/gpu:h100=2") == 6  # no untyped entry: the typed sum
    assert slurm_live._tres_gpu("cpu=8,mem=60G") is None  # no gpu entry: the job falls back to its per-node gres


def test_gpu_availability_reports_max_gpu_per_user_when_the_qos_sets_it():
    s, _ = live({"sinfo": (0, "lrdn0001 hackathon gpu:h100:8(S:0-1) gpu:h100:0(IDX:N/A) idle\n", ""),
                 "id": (0, "u\n", ""), "assoc&user=": (0, "acc|hackathon|q1\n", ""),
                 "show&qos": (0, "q1|cpu=16,gres/gpu=4|gres/gpu=2|1:00:00\n", ""),
                 "squeue&-q": (0, "cpu=8,gres/gpu=1|N/A|1|\n", "")})
    limits = s.execute("gpu_availability", {})["your_limits"]
    assert limits == {"qos": "q1", "gpu_limit": 4, "cpu_limit": 16, "max_wall": "1:00:00", "team_gpus_in_use": 1,
                      "your_gpus_in_use": 1, "gpus_free_in_team_limit": 1, "max_gpu_per_user": 2,
                      "note": "3 of the 4 GPUs of QOS q1 are free now (the limit is shared by all users of the QOS). "
                              "You may use at most 2 GPUs at a time and use 1 now, so you can start 1 more."}


def test_gpu_availability_gpus_free_in_team_limit_keeps_the_user_cap_clear_of_the_team_use():
    # team cap 8 with 5 in use, user cap 4 with 1 in use: free for the user is min(8-5, 4-1) = 3,
    # not min(8, 4) - 5 = 0 (the old code subtracted the team's GPUs from the per-user cap)
    s, _ = live({"sinfo": (0, "lrdn0001 hackathon gpu:h100:8(S:0-1) gpu:h100:0(IDX:N/A) idle\n", ""),
                 "id": (0, "u04\n", ""), "assoc&user=": (0, "acc|hackathon|q1\n", ""),
                 "show&qos": (0, "q1|cpu=16,gres/gpu=8|gres/gpu=4|1:00:00\n", ""),
                 "squeue&-q&-u": (0, "cpu=8,gres/gpu=1|N/A|1|\n", ""),  # must win over the shorter team key below
                 "squeue&-q": (0, "cpu=8,gres/gpu=5|N/A|1|\n", "")})
    limits = s.execute("gpu_availability", {})["your_limits"]
    assert limits["team_gpus_in_use"] == 5 and limits["your_gpus_in_use"] == 1
    assert limits["gpu_limit"] == 8 and limits["max_gpu_per_user"] == 4
    assert limits["gpus_free_in_team_limit"] == 3
    assert limits["note"] == "3 of the 8 GPUs of QOS q1 are free now. The limit is shared by all users of the QOS."


def test_gpu_availability_gpus_free_uses_the_per_user_cap_when_the_group_has_no_gpu_limit():
    s, _ = live({"sinfo": (0, "lrdn0001 hackathon gpu:h100:8(S:0-1) gpu:h100:0(IDX:N/A) idle\n", ""),
                 "id": (0, "u04\n", ""), "assoc&user=": (0, "acc|hackathon|q1\n", ""),
                 "show&qos": (0, "q1|cpu=16|gres/gpu=4|1:00:00\n", ""),
                 "squeue&-q&-u": (0, "cpu=8,gres/gpu=1|N/A|1|\n", ""), "squeue&-q": (0, "cpu=8,gres/gpu=2|N/A|1|\n", "")})
    limits = s.execute("gpu_availability", {})["your_limits"]
    assert limits["gpu_limit"] is None and limits["max_gpu_per_user"] == 4
    assert limits["team_gpus_in_use"] == 2 and limits["your_gpus_in_use"] == 1
    assert limits["gpus_free_in_team_limit"] == 3  # 4 - 1: the team's other GPU does not touch the user's cap
    assert limits["note"] == "no group GPU limit in this QOS"


def test_gpu_availability_your_gpus_in_use_counts_only_the_current_users_jobs():
    s, fake = live({"sinfo": (0, "lrdn0001 hackathon gpu:h100:8(S:0-1) gpu:h100:0(IDX:N/A) idle\n", ""),
                    "id": (0, "u04\n", ""), "assoc&user=": (0, "acc|hackathon|q1\n", ""),
                    "show&qos": (0, "q1|cpu=16,gres/gpu=8||1:00:00\n", ""),
                    "squeue&-q&-u": (0, "cpu=8,gres/gpu=2|N/A|1|\n", ""),  # must win over the shorter team key below
                    "squeue&-q": (0, "cpu=8,gres/gpu=4|N/A|1|\ncpu=8,gres/gpu=4|N/A|1|\n", "")})  # a teammate holds 6
    limits = s.execute("gpu_availability", {})["your_limits"]
    assert limits["team_gpus_in_use"] == 8 and limits["your_gpus_in_use"] == 2 and limits["gpus_free_in_team_limit"] == 0
    user_sq = next(argv for argv, _ in fake.calls if argv[0] == "squeue" and "-u" in argv)
    assert user_sq[user_sq.index("-u") + 1] == "u04"  # the own sum filters squeue by the user
    assert limits["note"] == ("The users of QOS q1 use all 8 of its GPUs now (2 of them are yours). Slurm still "
                              "accepts a new GPU job, but it waits PENDING (reason QOSGrpGRES or QOSGrpGpuLimit) "
                              "until GPUs of the QOS are free. sbatch --test-only does not check this limit.")


def test_gpu_availability_gpus_free_in_team_limit_is_clamped_to_zero_and_own_use_may_be_unknown():
    s, _ = live({"sinfo": (0, "lrdn0001 hackathon gpu:h100:8(S:0-1) gpu:h100:0(IDX:N/A) idle\n", ""),
                 "id": (0, "u04\n", ""), "assoc&user=": (0, "acc|hackathon|q1\n", ""),
                 "show&qos": (0, "q1|cpu=16,gres/gpu=4||1:00:00\n", ""),
                 "squeue&-q&-u": (1, "", "squeue: error"), "squeue&-q": (0, "cpu=8,gres/gpu=8|N/A|1|\n", "")})
    limits = s.execute("gpu_availability", {})["your_limits"]
    assert limits["team_gpus_in_use"] == 8 and limits["your_gpus_in_use"] is None
    assert limits["gpus_free_in_team_limit"] == 0  # 4 - 8, clamped with max(0, ...)
    assert limits["note"] == ("The users of QOS q1 use all 4 of its GPUs now (unknown of them are yours). Slurm "
                              "still accepts a new GPU job, but it waits PENDING (reason QOSGrpGRES or QOSGrpGpuLimit) "
                              "until GPUs of the QOS are free. sbatch --test-only does not check this limit.")


def test_gpu_availability_your_gpus_in_use_is_unknown_when_the_user_name_is_unreadable():
    s, fake = live({"sinfo": (0, "lrdn0001 hackathon gpu:h100:8(S:0-1) gpu:h100:0(IDX:N/A) idle\n", ""),
                    "id": (1, "", "id: cannot find user name"), "assoc&user=": (0, "acc|hackathon|q1\n", ""),
                    "show&qos": (0, "q1|cpu=16,gres/gpu=8||1:00:00\n", ""),
                    "squeue&-q": (0, "cpu=8,gres/gpu=8|N/A|1|\n", "")})
    limits = s.execute("gpu_availability", {})["your_limits"]
    assert limits["team_gpus_in_use"] == 8 and limits["your_gpus_in_use"] is None  # not the team total
    assert limits["gpus_free_in_team_limit"] == 0
    assert all("-u" not in argv for argv, _ in fake.calls if argv[0] == "squeue")  # no squeue call filtered by user
    assert limits["note"] == ("The users of QOS q1 use all 8 of its GPUs now (unknown of them are yours). Slurm "
                              "still accepts a new GPU job, but it waits PENDING (reason QOSGrpGRES or QOSGrpGpuLimit) "
                              "until GPUs of the QOS are free. sbatch --test-only does not check this limit.")


def test_gpu_availability_note_reports_the_free_share_of_the_team_limit_and_skips_it_when_unreadable():
    base = {"sinfo": (0, "lrdn0001 hackathon gpu:h100:8(S:0-1) gpu:h100:0(IDX:N/A) idle\n", ""),
            "id": (0, "u04\n", ""), "assoc&user=": (0, "acc|hackathon|q1\n", ""),
            "show&qos": (0, "q1|cpu=16,gres/gpu=8||1:00:00\n", "")}
    s, _ = live({**base, "squeue&-q&-u": (0, "cpu=8,gres/gpu=1|N/A|1|\n", ""), "squeue&-q": (0, "cpu=8,gres/gpu=3|N/A|1|\n", "")})
    limits = s.execute("gpu_availability", {})["your_limits"]
    assert limits["gpus_free_in_team_limit"] == 5
    assert limits["note"] == "5 of the 8 GPUs of QOS q1 are free now. The limit is shared by all users of the QOS."
    s, _ = live({**base, "squeue&-q": (0, "cpu=4|N/A|not-a-node-count|\n", "")})  # team use unreadable: no free share
    limits = s.execute("gpu_availability", {})["your_limits"]
    assert limits["gpus_free_in_team_limit"] is None and "note" not in limits


def test_list_queue_empty_queue_reports_it_with_a_message():
    s, _ = live({"squeue": (0, "", "")})
    assert s.execute("list_queue", {}) == {"jobs": [], "message": "You have no running or pending jobs."}
    s, _ = live({"squeue": (0, "", "")})
    assert s.execute("list_queue", {"state": "RUNNING"}) == {"jobs": [], "message": "You have no RUNNING jobs."}
    s, _ = live({"squeue": (0, "42|train|RUNNING|p|0:10|1:00:00|None\n", "")})
    assert s.execute("list_queue", {}) == {"jobs": [{"job_id": "42", "name": "train", "state": "RUNNING",
                                                     "partition": "p", "elapsed": "0:10", "time_limit": "1:00:00"}]}
def test_gpu_availability_counts_free_gpus_on_usable_nodes():
    out = ("lrdn0001 boost_usr_prod gpu:a100:4(S:0-1) gpu:a100:4(IDX:0-3) mixed\n"
           "lrdn0002 boost_usr_prod gpu:a100:4(S:0-1) gpu:a100:1(IDX:0) mixed\n"
           "lrdn0003 boost_usr_prod gpu:a100:4(S:0-1) gpu:a100:0(IDX:N/A) idle\n"
           "lrdn0004 boost_usr_prod gpu:a100:4(S:0-1) gpu:a100:0(IDX:N/A) drained\n")
    s, _ = live({"sinfo": (0, out, "")})
    r = s.execute("gpu_availability", {})
    assert r["partitions"] == [
        {"partition": "boost_usr_prod", "gpu_type": "a100", "gpus_total": 16, "gpus_free": 7, "idle_nodes": 1}]
    assert r["free_gpus_by_type"] == {"a100": 7}
    viz = out + "lrdn5001 lrd_all_viz gpu:quadro:2(S:0) gpu:quadro:0(IDX:N/A) idle\n"
    s, _ = live({"sinfo": (0, viz, "")})
    assert s.execute("gpu_availability", {})["free_gpus_by_type"] == {"a100": 7, "quadro": 2}


def test_invalid_calls():
    s, _ = live({})
    with pytest.raises(ToolError):
        s.execute("rm_rf", {})
    with pytest.raises(ToolError):
        s.execute("job_status", {})
    assert "invalid job id" in s.execute("job_status", {"job_id": "1; rm -rf ~"})["error"]


def test_remote_setup_is_prepended_to_ssh_commands():
    fake = FakeSlurm({"squeue": (0, "42|train|RUNNING|boost_usr_prod|1:02:03|4:00:00|None\n", "")})
    s = SlurmLive(ssh="c1", remote_setup="module load slurm", runner=fake)
    assert s.execute("list_queue", {"state": "RUNNING"})["jobs"][0]["job_id"] == "42"
    assert fake.calls[0][0] == ["ssh", "-o", "BatchMode=yes", *s.mux_options(), "c1",
                                "module load slurm && " + shlex.join(QUEUE_ARGV)]


def test_without_remote_setup_the_ssh_command_stays_as_before():
    fake = FakeSlurm({"squeue": (0, "42|train|RUNNING|boost_usr_prod|1:02:03|4:00:00|None\n", "")})
    s = SlurmLive(ssh="c1", runner=fake)
    s.execute("list_queue", {"state": "RUNNING"})
    assert fake.calls[0][0] == ["ssh", "-o", "BatchMode=yes", *s.mux_options(), "c1", shlex.join(QUEUE_ARGV)]


def test_remote_setup_is_ignored_for_local_runs():
    fake = FakeSlurm({"squeue": (0, "42|train|RUNNING|boost_usr_prod|1:02:03|4:00:00|None\n", "")})
    s = SlurmLive(remote_setup="module load slurm", runner=fake)
    s.execute("list_queue", {"state": "RUNNING"})
    assert fake.calls[0][0] == QUEUE_ARGV


def test_job_usage_argv_rows_and_error_for_non_running_jobs():
    s, fake = live({"sstat&MaxVMSize": (0, "9|01:30:00|3145728K|1048576K|4194304K\n9.ext|01:00:00|||2097152K\n", "")})
    r = s.execute("job_usage", {"job_id": "9"})
    assert fake.calls[0][0] == ["sstat", "--allsteps", "-j", "9", "--format=JobID,AveCPU,MaxRSS,AveRSS,MaxVMSize", "-P", "-n"]
    assert r["steps"][0] == {"JobID": "9", "AveCPU": "01:30:00", "MaxRSS": "3.0 GB", "AveRSS": "1.0 GB",
                             "MaxVMSize": "4.0 GB"} and r["steps"][1]["JobID"] == "9.ext"
    s, _ = live({"sstat": (1, "", "error: Pending job")})
    r = s.execute("job_usage", {"job_id": "9"})
    assert "not running" in r["error"] and "job_accounting" in r["error"]
    s, _ = live({"sstat": (0, "9.extern|9-00:00:00||\n9.batch|06:02:55|133615688K|1|2\n", "")})  # Curiosity's output
    assert [x["JobID"] for x in s.execute("job_usage", {"job_id": "9"})["steps"]] == ["9.batch"]


def test_job_script_of_a_finished_job_explains_why_it_is_missing():
    gone = (1, "", "job script retrieval failed: Invalid job id specified")
    s, _ = live({"scontrol&write": gone, "sacct&--batch-script": (0, "NONE\n", "")})
    assert "does not keep the batch scripts" in s.execute("job_script", {"job_id": "5"})["error"]
    s, _ = live({"scontrol&write": gone, "sacct&--batch-script": (0, "", "")})
    assert s.execute("job_script", {"job_id": "5"})["error"] == "no job 5 found"


def test_job_priority_sprio_and_sshare_outputs_with_exit_codes():
    s, fake = live({"sprio&-j&9": (0, "JOBID PARTITION PRIORITY AGE FAIRSHARE\n9 p 100 90 10\n", ""),
                    "sshare&-U&-l": (0, "ACCOUNT USER SHARE LEVELS\nuser 100\n", "")})
    r = s.execute("job_priority", {"job_id": "9"})
    assert [c[0] for c in fake.calls] == [["sprio", "-j", "9", "-l"], ["sshare", "-U", "-l"]]
    assert "9 p 100" in r["priority"] and r["sprio_exit_code"] == 0 and "user 100" in r["shares"]
    assert "note" not in r
    s, _ = live({"sprio&-j&9": (0, "JOBID PARTITION PRIORITY AGE FAIRSHARE\n", "")})
    r = s.execute("job_priority", {"job_id": "9"})
    assert "not pending" in r["note"]


def test_update_job_validates_the_value_and_uses_scontrol_update():
    s, fake = live({"squeue&--me&-j": (0, "9\n", ""), "scontrol&update": (0, "", "")})
    assert s.execute("update_job", {"job_id": "9", "field": "TimeLimit", "value": "2:00:00"}) == {
        "updated": True, "job_id": "9", "field": "TimeLimit", "value": "2:00:00"}
    assert fake.calls[-1][0] == ["scontrol", "update", "JobId=9", "TimeLimit=2:00:00"]
    assert "invalid value" in s.execute("update_job", {"job_id": "9", "field": "TimeLimit", "value": "value 2"})["error"]


def test_hold_release_and_requeue_use_scontrol_on_own_jobs():
    s, fake = live({"squeue&--me&-j": (0, "9\n", ""), "scontrol&hold": (0, "", ""),
                    "scontrol&release": (0, "", ""), "scontrol&requeue": (0, "", "")})
    assert s.execute("hold_job", {"job_id": "9"}) == {"hold": True, "job_id": "9", "message": "Job 9 held"}
    assert s.execute("release_job", {"job_id": "9"}) == {"release": True, "job_id": "9", "message": "Job 9 released"}
    assert s.execute("requeue_job", {"job_id": "9"}) == {"requeue": True, "job_id": "9", "message": "Job 9 requeued"}
    arc = [[c[0][0], c[0][1]] for c in fake.calls if c[0][0] == "scontrol"]
    assert ["scontrol", "hold"] in arc and ["scontrol", "release"] in arc and ["scontrol", "requeue"] in arc
    s, _ = live({"squeue&--me": (0, "", "")})  # not one of the user's own jobs: refused before any scontrol
    s2fake = s._runner
    r = s.execute("hold_job", {"job_id": "9"})
    assert r == {"error": "job 9 is not one of your queued or running jobs (not found)", "action": "hold_job"}
    assert not any(c[0][0] == "scontrol" for c in s2fake.calls)


@pytest.mark.parametrize(("command", "ok"), [("squeue --me", True), ("scontrol show job 123", True),
                                             ("rm -rf /", False), ("scontrol update JobId=1 TimeLimit=1", False),
                                             ("sinfo; ls", False), ("rm x | grep y", False)])
def test_run_readonly_command_allowlist(command, ok):
    s, fake = live({"squeue&--me": (0, "1 job\n", ""), "scontrol&show": (0, "JobId=123\n", "")})
    r = s.execute("run_readonly_command", {"command": command})
    if ok:
        assert "error" not in r and r["exit_code"] == 0 and r["command"] == command
        assert fake.calls[-1][0] == shlex.split(command)
    else:
        assert "refused" in r["error"]


def test_run_readonly_command_truncates_long_output():
    s, _ = live({"squeue": (0, "x" * 9000 + "\n", "")})
    r = s.execute("run_readonly_command", {"command": "squeue --me"})
    assert len(r["stdout"]) == 8011 and r["stdout"].endswith("[truncated]")


def test_new_actions_call_confirm_and_return_the_decline_error():
    for name, args in [("update_job", {"job_id": "9", "field": "TimeLimit", "value": "2:00:00"}),
                       ("hold_job", {"job_id": "9"}), ("release_job", {"job_id": "9"}),
                       ("requeue_job", {"job_id": "9"})]:
        s, fake = live({"squeue&--me&-j&9": (0, "PENDING\n", "")}, confirm=lambda n, a: False)
        r = s.execute(name, args)
        assert r["error"] == "the user declined this action" and r["action"] == name
        assert all(c[0][0] == "squeue" for c in fake.calls)  # only the check that the job is still queued


def test_round_limit_appends_a_stop_notice_with_the_last_call(monkeypatch, tmp_path):
    s, _ = live({})
    bot = assistant.Assistant(tmp_path, docs=False, slurm=s)
    def stream(messages):  # always wants another tool round, never a final answer
        yield {'tool_calls': [{'name': 'hold_job', 'arguments': '{"job_id": "9"}'}]}
    monkeypatch.setattr(bot, "_stream", stream)
    out = StringIO()
    answer, _ = bot.ask("hold job 9", out=out, max_tool_rounds=1)
    assert "stopped after 1 tool rounds" in out.getvalue() and "hold_job" in out.getvalue()
    notice = bot.history[-1]
    assert notice["role"] == "assistant" and "hold_job" in notice["content"] and '"job_id": "9"' in notice["content"]


def test_agent_loop_runs_slurm_tools_and_returns_results(monkeypatch, tmp_path):
    s, _ = live({"squeue&--me": (0, "77|train|RUNNING|p|0:10|1:00:00|None\n", "")})
    bot = assistant.Assistant(tmp_path, docs=False, slurm=s)
    turns = iter([[{"tool_calls": [{"name": "list_queue", "arguments": "{}"}]}], ["You have one running job, 77."]])
    seen = []
    monkeypatch.setattr(bot, "_stream", lambda messages: (seen.append(list(messages)), next(turns))[1])
    answer, _ = bot.ask("what is running?", out=StringIO())
    assert answer == "You have one running job, 77."
    tool_msg = seen[1][-1]
    assert tool_msg["role"] == "tool" and json.loads(tool_msg["content"])["jobs"][0]["job_id"] == "77"


def test_openai_history_links_tool_calls_and_results(monkeypatch, tmp_path):
    """vLLM rejects (HTTP 400) a follow-up request whose tool calls lack ids or whose results lack tool_call_id."""
    s, _ = live({"squeue&--me": (0, "", ""), "sinfo": (0, "", "")})
    bot = assistant.Assistant(tmp_path, docs=False, slurm=s, openai="http://127.0.0.1:1/v1")
    turns = iter([[{"tool_calls": [{"id": "chatcmpl-tool-1", "name": "list_queue", "arguments": "{}"},
                                   {"name": "gpu_availability", "arguments": "{}"}]}], ["done"]])
    seen = []
    monkeypatch.setattr(bot, "_stream", lambda messages: (seen.append(json.loads(json.dumps(messages))), next(turns))[1])
    bot.ask("queue and gpus?", out=StringIO())
    call_msg, r1, r2 = seen[1][-3:]
    ids = [c["id"] for c in call_msg["tool_calls"]]
    assert ids[0] == "chatcmpl-tool-1" and ids[1] and len(set(ids)) == 2
    assert all(isinstance(c["function"]["arguments"], str) for c in call_msg["tool_calls"])
    assert [r1["tool_call_id"], r2["tool_call_id"]] == ids and r1["role"] == r2["role"] == "tool"


def test_ssh_reuses_one_connection_unless_the_host_has_its_own(monkeypatch):
    class P:
        def __init__(self, out):
            self.stdout, self.stderr, self.returncode = out, "", 0
    seen = []

    def fake_run(cmd, **kw):
        seen.append(cmd)
        if cmd[:2] == ["ssh", "-G"]:
            return P("user me\ncontrolpath /home/me/.ssh/cm-x\n" if cmd[2] == "own" else "user me\ncontrolmaster false\n")
        return P("me\n")
    monkeypatch.setattr(slurm_live.subprocess, "run", fake_run)
    monkeypatch.setattr(slurm_live.os, "name", "posix")  # connection sharing is off on Windows (tested below)
    SlurmLive(ssh="plain").run(["id", "-un"])
    assert "ControlPath=~/.ssh/clusterpilot-%C" in seen[-1] and seen[-1][-2:] == ["plain", "id -un"]
    SlurmLive(ssh="own").run(["id", "-un"])
    assert not any("Control" in c for c in seen[-1])


def test_guessed_partition_names_are_resolved_or_listed():
    sinfo = (0, "lrdn0001  boost_usr_prod  gpu:a100:4(S:0-1)  gpu:a100:2(IDX:0-1)  mix\n", "")
    s, fake = live({"sinfo&%R": (0, "boost_usr_prod\ndcgp_usr_prod\nlrd_all_serial\nboost_usr_prod\n", ""),
                    "sinfo&-N": sinfo, "squeue&--me": (0, "", "")})
    r = s.execute("gpu_availability", {"partition": "boost"})
    assert r["partitions"][0]["partition"] == "boost_usr_prod" and "used 'boost_usr_prod'" in r["note"]
    sinfo_argv = next(c[0] for c in reversed(fake.calls) if c[0][0] == "sinfo")  # your_limits queried sacctmgr after it
    assert "-p" in sinfo_argv and "boost_usr_prod" in sinfo_argv
    r = s.execute("gpu_availability", {"partition": "leonardo"})
    assert "partitions" in r and "-p" not in fake.calls[-1][0] and "lrd_all_serial" in r["note"]
    r = s.execute("list_queue", {"partition": "booster"})
    assert r == {"error": "there is no partition 'booster'; partitions on this cluster: "
                          "boost_usr_prod, dcgp_usr_prod, lrd_all_serial"}
    assert s.execute("list_queue", {"partition": "lrd_all_serial"}) == {"jobs": [],
                                                                        "message": "You have no running or pending jobs."}


def test_web_page_approves_agent_actions_with_buttons(monkeypatch):
    import re
    import threading
    import time
    from io import BytesIO
    from distillkit import assistant_web
    from distillkit.assistant_web import make_handler

    monkeypatch.setattr(assistant_web, "APPROVAL_WAIT", 5)

    class Bot:  # stands in for Assistant: one cancel_job call per question
        model, builtin, history = "m", False, [{}]

        def __init__(self, slurm):
            self.slurm = slurm

        def ask(self, question, out):
            out.write(json.dumps(self.slurm.execute("cancel_job", {"job_id": "5"})))

        safe_ask = ask

    s, fake = live({"squeue&--me": (0, "5\n", ""), "squeue&-j&5": (0, "5|x|PENDING|Priority|p|1|0:00|1:00||N/A\n", ""),
                    "scancel": (0, "", "")})
    handler = make_handler(Bot(s), approve_in_page=True)

    class Fake(handler):
        def __init__(self, path, body):
            self.path, self.rfile, self.wfile = path, BytesIO(body), BytesIO()
            self.headers = {"Content-Length": str(len(body))}
            self.request_version, self.requestline, self.command = "HTTP/1.1", f"POST {path} HTTP/1.1", "POST"

    for approve, expect in ((True, b'"cancelled": true'), (False, b"did not approve")):
        ask = Fake("/api/ask", b'{"question": "cancel 5"}')
        t = threading.Thread(target=ask.do_POST)
        t.start()
        for _ in range(200):
            if m := re.search(rb"\[\[approve (\w+) (.*)\]\]", ask.wfile.getvalue()):
                break
            time.sleep(0.01)
        assert b"cancel job 5" in m.group(2).lower()
        Fake("/api/approve", json.dumps({"id": m.group(1).decode(), "approve": approve}).encode()).do_POST()
        t.join(5)
        assert expect in ask.wfile.getvalue()
    assert sum(c[0][0] == "scancel" for c in fake.calls) == 1


def test_run_readonly_command_fills_in_the_user_name():
    s, fake = live({"id&-un": (0, "alice\n", ""), "sacctmgr&show": (0, "acct|alice\n", "")})
    r = s.execute("run_readonly_command", {"command": "sacctmgr show assoc user=$USER"})
    assert r["exit_code"] == 0 and fake.calls[-1][0] == ["sacctmgr", "show", "assoc", "user=alice"]
    assert "refused" in s.execute("run_readonly_command", {"command": "squeue -u $HOME"})["error"]


@pytest.mark.parametrize(("command", "ok"), [("sacctmgr -P show assoc user=alice", True), ("scontrol -o show job 1", True),
                                             ("sacctmgr -i delete user alice", False), ("sacctmgr -M show", False),
                                             # an option that takes "show" as its value hides the real command
                                             ("scontrol -M show update JobId=1 TimeLimit=1", False),
                                             ("scontrol -u show cancel 1", False), ("scontrol --clus show update JobId=1", False),
                                             ("scontrol -Mc1 --details show job 1", True),
                                             ("scontrol update show=1", False), ("man scontrol", False)])
def test_run_readonly_command_allows_options_before_show(command, ok):
    s, fake = live({"sacctmgr": (0, "x\n", ""), "scontrol": (0, "x\n", "")})
    r = s.execute("run_readonly_command", {"command": command})
    assert ("error" not in r) == ok
    if not ok:
        assert "search_docs" in r["error"]


def test_no_ssh_connection_sharing_on_windows(monkeypatch):
    monkeypatch.setattr(slurm_live.os, "name", "nt")  # Windows OpenSSH has no ControlMaster
    assert SlurmLive(ssh="host").mux_options() == []


def test_pending_array_ranges_from_squeue_work_in_read_only_tools():
    s, fake = live({"squeue&-j&12345": (0, "12345_[3-10%2]|sweep|PENDING|JobArrayTaskLimit|p|1|0:00|1:00:00||N/A\n", "")})
    assert s.execute("job_status", {"job_id": "12345_[3-10%2]"})["state"] == "PENDING"
    assert ["squeue", "-h", "-j", "12345"] == fake.calls[-1][0][:4]
    r = s.execute("cancel_job", {"job_id": "12345_[3-10%2]"})
    assert "use 12345 for the whole array or 12345_<index>" in r["error"] and not any(c[0][0] == "scancel" for c in fake.calls)


def test_pipes_are_applied_in_python_not_in_a_shell():
    out = "1|a|FAILED\n2|b|COMPLETED\n3|c|TIMEOUT\n4|d|COMPLETED\n"
    s, fake = live({"sacct": (0, out, "")})
    r = s.execute("run_readonly_command", {"command": "sacct -X -n -P -S now-7days | grep -E 'FAILED|TIMEOUT' | tail -1"})
    assert r["stdout"] == "3|c|TIMEOUT\n" and fake.calls[-1][0] == ["sacct", "-X", "-n", "-P", "-S", "now-7days"]
    r = s.execute("run_readonly_command", {"command": "sacct -X | sh -c 'rm -rf /'"})
    assert "skipped: sh -c 'rm -rf /'" in r["note"] and all(c[0][0] == "sacct" for c in fake.calls)


def test_recent_jobs_newest_first():
    out = ("10|old|COMPLETED|0:0|00:10:00|2026-10-26T10:00:00|p\n12|run|RUNNING|0:0|00:05:00|Unknown|p\n"
           "11|bad|FAILED|1:0|00:01:00|2026-10-27T09:00:00|p\n")
    s, fake = live({"sacct&now-7days": (0, out, "")})
    r = s.execute("recent_jobs", {})
    assert [j["job_id"] for j in r["jobs"]] == ["12", "11", "10"] and r["jobs"][1]["state"] == "FAILED"


OUT12 = "".join(f"{i}|job{i}|{'FAILED' if i % 3 == 0 else 'COMPLETED'}\n" for i in range(1, 13))


@pytest.mark.parametrize(("filters", "expected"), [
    (["head -n 2"], ["1|job1|COMPLETED", "2|job2|COMPLETED"]),
    (["head -2"], ["1|job1|COMPLETED", "2|job2|COMPLETED"]),
    (["tail -n 1"], ["12|job12|FAILED"]),
    (["tail"], [f"{i}|job{i}|{'FAILED' if i % 3 == 0 else 'COMPLETED'}" for i in range(3, 13)]),  # 10 lines
    (["grep FAILED", "wc -l"], ["4"]),
    (["grep -v COMPLETED", "head -1"], ["3|job3|FAILED"]),
    (["grep -i failed", "tail -1"], ["12|job12|FAILED"]),
    (["egrep '^(1|2)[|]'"], ["1|job1|COMPLETED", "2|job2|COMPLETED"]),
    (["grep 'job10\\|job11'"], ["10|job10|COMPLETED", "11|job11|COMPLETED"]),
    (["grep '(['"], []),  # an invalid regex is matched as plain text
])
def test_pipe_filter_variants(filters, expected):
    out, note = slurm_live._apply_filters(OUT12, filters)
    assert out.splitlines() == expected and note is None


@pytest.mark.parametrize(("command", "stages"), [
    ("sacct -X", ["sacct -X"]),
    ("sacct -X | tail -3", ["sacct -X", "tail -3"]),
    ("sacct -X | grep -E 'FAILED|TIMEOUT' | wc -l", ["sacct -X", "grep -E 'FAILED|TIMEOUT'", "wc -l"]),
    ('squeue -o "%i|%j" | head -1', ['squeue -o "%i|%j"', "head -1"]),
    ("sacct -X | grep 'unclosed", None),
])
def test_pipeline_split_respects_quotes(command, stages):
    assert slurm_live._pipeline(command) == stages


def test_unsupported_pipe_stages_are_named_and_not_run():
    out, note = slurm_live._apply_filters(OUT12, ["sort -r", "head -1", "xargs rm"])
    assert out == "1|job1|COMPLETED\n" and note.endswith("skipped: sort -r | xargs rm")


@pytest.mark.parametrize("stderr", [
    "a08trc09@login02-ext.leonardo.cineca.it: Permission denied (publickey).",
    "Received disconnect from 1.2.3.4 port 22:2: Too many authentication failures",
    "Certificate invalid: expired",
    "Host key verification failed.",
])
def test_expired_ssh_login_stops_with_one_message(monkeypatch, stderr):
    class P:
        returncode, stdout = 255, ""

    P.stderr = stderr
    monkeypatch.setattr(slurm_live.subprocess, "run", lambda cmd, **kw: P())
    s = SlurmLive(ssh="leonardo")
    s._mux = []
    with pytest.raises(slurm_live.LoginRequired) as e:
        s.execute("list_queue", {})
    assert "log in again" in str(e.value).lower() and "never asks for passwords" in str(e.value)


def test_network_errors_and_timeouts_after_login_are_not_login_errors(monkeypatch):
    class P:
        returncode, stdout, stderr = 255, "", "ssh: connect to host x port 22: Connection refused"
    monkeypatch.setattr(slurm_live.subprocess, "run", lambda cmd, **kw: P())
    s = SlurmLive(ssh="x")
    s._mux = []
    assert s.run(["squeue"])[0] == 255  # a network problem: reported as an error, the model may explain it

    def slow(cmd, **kw):
        raise slurm_live.subprocess.TimeoutExpired(cmd, 60)
    monkeypatch.setattr(slurm_live.subprocess, "run", slow)
    with pytest.raises(slurm_live.LoginRequired):  # first call never answered: a login that waits (browser, code)
        s.run(["squeue"])
    s._logged_in = True
    assert s.run(["squeue"])[0] == 124  # after a working call, a slow command is just slow


def test_agent_stops_at_the_first_login_error(tmp_path, monkeypatch):
    calls = []

    def runner(argv, stdin=None):
        calls.append(argv)
        raise slurm_live.LoginRequired("The ssh login to leonardo is not valid any more (expired). Log in again.")
    bot = assistant.Assistant(tmp_path, docs=False, slurm=SlurmLive(runner=runner))
    rounds = []

    def stream(messages):
        rounds.append(1)
        yield {"tool_calls": [{"name": "list_queue", "arguments": {}}]}  # the model would retry every round
    monkeypatch.setattr(bot, "_stream", stream)
    out = StringIO()
    answer, _ = bot.ask("Show my jobs", out=out)
    assert len(rounds) == 1 and len(calls) == 1 and "Log in again" in answer
    assert bot.history[-1] == {"role": "assistant", "content": answer}


@pytest.mark.parametrize("raw, text", [
    ("3145728K", "3.0 GB"), ("512M", "0.5 GB"), ("1023.9G", "1023.9 GB"), ("1024G", "1.00 TB"),
    ("5918748772K", "5.51 TB"),  # the live value the model misread as 5.9 GB
    ("2T", "2.00 TB"), ("", "0.0 GB"),
])
def test_memory_names_its_unit(raw, text):
    from distillkit.slurm_live import _mem_gb, _mem_text
    assert _mem_text(_mem_gb(raw)) == text


def test_account_info_gives_accounts_qos_limits_and_fairshare():
    """Asked "what is my fairshare and which QOS can I use?" the model ran only sshare and invented QOS limits."""
    s, fake = live({"id": (0, "u04\n", ""),
                    "assoc&user=": (0, "eai-hackathon|hackathon|eai-team04\n", ""),
                    "show&qos": (0, "eai-team04|cpu=256,gres/gpu=8||30-12:00:00\n", ""),
                    "squeue&-q": (0, "cpu=8,gres/gpu=4|N/A|1|\n", ""),
                    "sshare&-U": (0, "Account User RawShares FairShare\neai-hackathon u04 1 0.122973\n", "")})
    r = s.execute("account_info", {})
    assert r["accounts"] == ["eai-hackathon"] and r["partitions"] == ["hackathon"]
    assert r["qos"][0]["qos"] == "eai-team04" and r["qos"][0]["gpu_limit"] == 8 and r["qos"][0]["max_wall"] == "30-12:00:00"
    assert "0.122973" in r["fairshare"]


@pytest.mark.parametrize("failing, key", [("assoc&user=", "error"), ("sshare&-U", "fairshare")])
def test_account_info_reports_failures(failing, key):
    responses = {"id": (0, "u04\n", ""), "assoc&user=": (0, "acct||normal\n", ""),
                 "show&qos": (0, "normal|||1-00:00:00\n", ""), "squeue&-q": (0, "", ""), "sshare&-U": (0, "x\n", "")}
    responses[failing] = (1, "", "slurmdbd not responding")
    r = live(responses)[0].execute("account_info", {})
    assert "slurmdbd not responding" in json.dumps(r[key])


def test_gpu_availability_note_separates_the_qos_limit_from_the_per_user_cap():
    """Leonardo, Oct 29: boost_qos_dbg (512 GPUs for all its users, 32 per user) with 305 in use was reported as
    "32 of 512 team GPUs are free now"."""
    s, _ = live({"sinfo": (0, "lrdn0001 boost_usr_prod gpu:a100:4(S:0-1) gpu:a100:0(IDX:N/A) idle\n", ""),
                 "id": (0, "u\n", ""), "assoc&user=": (0, "acc|boost_usr_prod|boost_qos_dbg\n", ""),
                 "show&qos": (0, "boost_qos_dbg|cpu=4096,gres/gpu=512|gres/gpu=32|00:30:00\n", ""),
                 "squeue&-q&-u": (0, "", ""), "squeue&-q": (0, "cpu=8,gres/gpu=305|N/A|1|\n", "")})
    limits = s.execute("gpu_availability", {})["your_limits"]
    assert limits["team_gpus_in_use"] == 305 and limits["gpus_free_in_team_limit"] == 32
    assert limits["note"] == ("207 of the 512 GPUs of QOS boost_qos_dbg are free now (the limit is shared by all users "
                              "of the QOS). You may use at most 32 GPUs at a time and use 0 now, so you can start 32 more.")


@pytest.mark.parametrize("test_only", [True, False])
def test_submit_job_budget_error_gets_a_hint(test_only):
    """Leonardo, Oct 29: with the budget used up, sbatch (also --test-only) says "invalid account or expired budget";
    the model then told the user to check the account name. The result now carries a hint."""
    from distillkit.slurm_live import BUDGET_HINT
    err = (1, "", "sbatch: error: invalid account or expired budget\nsbatch: error: Batch job submission failed: "
                  "Unspecified error\n")
    s, _ = live({"mkdir": (0, "", ""), "sbatch": err})
    r = s.execute("submit_job", {"script": "#!/bin/bash\n#SBATCH -A EUHPC_D30_031\nhostname", "test_only": test_only})
    assert r["error"].startswith("sbatch: error: invalid account or expired budget") and r["hint"] == BUDGET_HINT


def test_submit_job_other_errors_get_no_budget_hint():
    s, _ = live({"mkdir": (0, "", ""), "sbatch": (1, "", "sbatch: error: Invalid generic resource (gres) specification\n")})
    r = s.execute("submit_job", {"script": "#!/bin/bash\n#SBATCH --gres=gpu:9\nhostname", "test_only": True})
    assert r == {"error": "sbatch: error: Invalid generic resource (gres) specification"}


# --- code review, December 2026 --------------------------------------------------------------------------------------
def test_job_names_with_a_pipe_do_not_break_the_tools():
    """Slurm prints a '|' in a job name as it is, so the row has more fields than asked for."""
    s, _ = live({"squeue&-R": (0, "12|a|b|alice|RUNNING|0:10\n", ""), "squeue&--me": (0, "12|a|b|RUNNING|p|0:10|1:00|None\n", ""),
                 "scontrol&reservation": (0, RESERVATIONS, ""),
                 "squeue": (0, "12|a|b|RUNNING|None|p|1|0:10|1:00|n1|N/A\n", ""),
                 "sacct": (0, "12|a|b|FAILED|1:0|00:01:00|2026-12-01T09:00:00|p\n", "")})
    status = s.execute("job_status", {"job_id": "12"})
    assert status["name"] == "a|b" and status["state"] == "RUNNING" and status["node_list"] == "n1"
    job = s.execute("list_queue", {})["jobs"][0]
    assert job["name"] == "a|b" and job["partition"] == "p"
    assert s.execute("reservation_info", {})["reservations"][0]["jobs"][0] == {
        "job_id": "12", "name": "a|b", "user": "alice", "state": "RUNNING", "time": "0:10"}
    assert s.execute("recent_jobs", {})["jobs"][0]["state"] == "FAILED"


def test_accounting_survives_words_instead_of_times_and_an_empty_state():
    s, _ = live({"sacct": (0, "7|t|TIMEOUT|0:0|p|01:00:00|Partition_Limit|n1||00:10:00|4|cpu=4,mem=120G|\n", "")})
    a = s.execute("job_accounting", {"job_id": "7"})
    assert a["time_limit"] == "Partition_Limit" and "time_limit_used" not in a
    s, _ = live({"sacct": (0, "7|t|||p||||||||\n", "")})
    assert s.execute("job_accounting", {"job_id": "7"})["state"] == "UNKNOWN"


@pytest.mark.parametrize("text, seconds", [("1-02:03:04", 93784), ("02:03:04", 7384), ("03:04.5", 184.5), ("45", 45),
                                           ("UNLIMITED", 0), ("Partition_Limit", 0), ("INVALID", 0), ("", 0), (None, 0)])
def test_slurm_durations(text, seconds):
    assert slurm_live._secs(text) == seconds


def test_memory_efficiency_counts_every_task():
    """MaxRSS is one task. 8 tasks of 10 GB in 100 GB looked like 10% used, and led to advice to ask for less."""
    rows = ("7|mpi|COMPLETED|0:0|p|01:00:00|02:00:00|n1||08:00:00|8|cpu=8,mem=100G|\n"
            "7.batch|batch|COMPLETED|0:0||01:00:00||n1|1G|00:00:01|8||1\n"
            "7.0|mpi|COMPLETED|0:0||01:00:00||n1|10G|08:00:00|8||8\n")
    s, fake = live({"sacct": (0, rows, "")})
    a = s.execute("job_accounting", {"job_id": "7"})
    assert a["max_rss"] == "10.0 GB" and a["memory_efficiency"] == "80%" and "8 tasks" in a["memory_note"]
    assert "NTasks" in fake.calls[0][0][-1]


@pytest.mark.parametrize("state, free", [("idle", 4), ("mix", 4), ("idle~", 4), ("drng", 0), ("drain", 0), ("idle*", 0),
                                         ("mix$", 0), ("down*", 0), ("unk", 0), ("resv", 0), ("mix-", 4)])
def test_gpus_on_unusable_nodes_are_not_free(state, free):
    s, _ = live({"sinfo": (0, f"n1 gpu gpu:a100:4 gpu:a100:0 {state}\n", "")})
    r = s.execute("gpu_availability", {})
    assert r["partitions"][0]["gpus_free"] == free and r["free_gpus_by_type"] == {"a100": free}


def test_free_gpus_by_type_counts_a_shared_node_once_and_keeps_types_apart():
    out = ("n1 gpu gpu:a100:4 gpu:a100:1 mix\nn1 debug gpu:a100:4 gpu:a100:1 mix\n"
           "n2 gpu gpu:h100:2,gpu:mig:4 gpu:h100:2,gpu:mig:1 mix\n")
    s, _ = live({"sinfo": (0, out, "")})
    r = s.execute("gpu_availability", {})
    assert r["free_gpus_by_type"] == {"a100": 3, "h100": 0, "mig": 3}
    assert {p["partition"]: p["gpus_free"] for p in r["partitions"]} == {"gpu": 6, "debug": 3}


def test_gpus_without_a_type_that_are_in_use_are_not_free():
    s, _ = live({"sinfo": (0, "n1 gpu gpu:4 gpu:(null):3(IDX:0-2) mix\n", "")})  # read as 0 in use
    r = s.execute("gpu_availability", {})
    assert r["partitions"][0]["gpus_free"] == 1 and r["free_gpus_by_type"] == {"gpu": 1}


def test_a_job_that_just_finished_can_be_requeued_and_an_old_one_is_refused_before_asking():
    asked = []
    s, fake = live({"squeue&-t all": (0, "9\n", ""), "squeue": (0, "", ""), "scontrol&requeue": (0, "", "")},
                   confirm=lambda n, a: asked.append(n) or True)
    assert s.execute("requeue_job", {"job_id": "9"})["requeue"] is True and asked == ["requeue_job"]
    s, fake = live({"squeue": (0, "", "")}, confirm=lambda n, a: asked.append(n) or True)
    assert "submit its script again" in s.execute("requeue_job", {"job_id": "9"})["error"] and len(asked) == 1


def test_a_bad_new_value_is_refused_before_asking():
    asked = []
    s, _ = live({"squeue": (0, "9\n", "")}, confirm=lambda n, a: asked.append(n) or True)
    r = s.execute("update_job", {"job_id": "9", "field": "TimeLimit", "value": "1; rm x"})
    assert "invalid value" in r["error"] and not asked


@pytest.mark.parametrize("tool, args", [("submit_job", {"script": "#!/bin/bash\n"}), ("cancel_job", {"job_id": "9"}),
                                        ("hold_job", {"job_id": "9"}),
                                        ("update_job", {"job_id": "9", "field": "QOS", "value": "x"})])
def test_an_action_without_an_answer_is_neither_done_nor_not_done(tool, args):
    late = (124, "", "timed out after 60s")
    s, _ = live({"mkdir": (0, "", ""), "sbatch": late, "scancel": late, "scontrol": late, "squeue": (0, "9\n", "")})
    r = s.execute(tool, args)
    line = assistant.action_status(tool, r)
    assert r["unclear"] and "may or may not have happened" in line and "done" not in line


def test_logs_with_progress_bars_and_very_long_lines_stay_small():
    show = (0, "   StdErr=/w/my logs/a.err\n   StdIn=/dev/null\n   StdOut=/w/a.out\n", "")
    s, fake = live({"scontrol&show": show, "tail": (0, "start\n 10%\r 50%\r100%\nerror: x\r\n", "")})
    r = s.execute("read_job_log", {"job_id": "5"})
    assert r["file"] == "/w/my logs/a.err" and r["lines"] == ["start", "100%", "error: x"] and "truncated" not in r
    s, _ = live({"scontrol&show": show, "tail": (0, "x" * 1_000_000 + "\nKilled\n", "")})
    r = s.execute("read_job_log", {"job_id": "5"})
    assert len(json.dumps(r)) < 9000 and r["lines"][-1] == "Killed" and "last 8,000" in r["truncated"]


def test_a_long_queue_is_cut_and_says_so():
    s, _ = live({"squeue": (0, "".join(f"{i}|j|PENDING|p|0:00|1:00|Priority\n" for i in range(200)), "")})
    r = s.execute("list_queue", {})
    assert len(r["jobs"]) == 50 and r["total_jobs"] == 200 and "first 50 of 200" in r["note"]


def test_recent_jobs_reports_the_days_it_searched():
    s, fake = live({"sacct": (0, "", "")})
    assert s.execute("recent_jobs", {"days": 5000})["note"] == "no jobs in the last 60 days"


@pytest.mark.parametrize("filters, expected", [
    (["grep -iE 'failed|x'", "wc -l"], ["4"]), (["grep -vi completed", "head -1"], ["3|job3|FAILED"]),
    (["tail -n 0"], []), (["grep -F '|job3|'"], ["3|job3|FAILED"]),
])
def test_pipe_filter_joined_options(filters, expected):
    text, note = slurm_live._apply_filters(OUT12, filters)
    assert text.splitlines() == expected and note is None


def test_pipe_filter_options_that_are_not_applied_are_named():
    text, note = slurm_live._apply_filters(OUT12, ["grep -c FAILED"])  # gave the lines as if they were the count
    assert "grep -c FAILED" in note and len(text.splitlines()) == 12


def test_commands_never_read_the_users_terminal(monkeypatch):
    seen = {}

    class P:
        returncode, stdout, stderr = 0, "", ""
    monkeypatch.setattr(slurm_live.subprocess, "run", lambda cmd, **kw: (seen.update(kw), P())[1])
    SlurmLive().run(["squeue"])
    assert seen["input"] == ""  # None would hand ssh the terminal, and with it the user's next question


def test_an_unreachable_login_node_stops_before_the_first_question(monkeypatch):
    class P:
        returncode, stdout, stderr = 255, "", "ssh: Could not resolve hostname leonrado: nodename nor servname provided"
    monkeypatch.setattr(slurm_live.subprocess, "run", lambda cmd, **kw: P())
    with pytest.raises(SystemExit, match="Could not resolve hostname leonrado"):
        assistant.ensure_login(SlurmLive(ssh="leonrado"))


def test_a_jobs_dir_with_spaces_is_quoted_and_the_home_directory_still_expands():
    s, fake = live({"mkdir": (0, "", ""), "sbatch": (0, "1\n", "")})
    s.workdir = "~/my jobs"
    assert s.execute("submit_job", {"script": "#!/bin/bash\n"})["submitted"]
    assert "cd ~/'my jobs' && sbatch" in fake.calls[-1][0][-1]


def test_unreadable_cluster_output_does_not_end_the_chat(tmp_path, monkeypatch):
    s, _ = live({"scontrol": (0, "PartitionName=p TotalNodes=many\n", ""), "sinfo": (0, "", "")})
    bot = assistant.Assistant(tmp_path, docs=False, slurm=s)
    turns = iter([[{"tool_calls": [{"name": "partition_info", "arguments": {}}]}], ["Sorry."]])
    monkeypatch.setattr(bot, "_stream", lambda messages: next(turns))
    assert bot.ask("partitions?", out=StringIO())[0] == "Sorry."
    assert "could not read the cluster's answer" in next(m["content"] for m in bot.history if m["role"] == "tool")


def test_old_tool_results_make_room_in_a_long_turn(tmp_path, monkeypatch):
    s, _ = live({"squeue": (0, "", "")})
    monkeypatch.setattr(s, "execute", lambda name, args: {"text": "y" * 15000})
    bot = assistant.Assistant(tmp_path, docs=False, slurm=s)
    turns = iter([[{"tool_calls": [{"name": "list_queue", "arguments": {}}]}]] * 4 + [["done"]])
    sizes = []
    monkeypatch.setattr(bot, "_stream", lambda messages: (sizes.append(sum(len(m["content"]) for m in messages)), next(turns))[1])
    bot.ask("look around", out=StringIO())
    assert max(sizes) <= bot.TURN_CHARS + 200
    results = [m["content"] for m in bot.history if m["role"] == "tool"]
    assert results[0] == assistant.OLD_RESULT and len(results[-1]) > 15000  # the newest one is kept
