# DistillKit — Progress Log

*Tracks what is done against [GOAL.md](GOAL.md) (order of work §6, timeline §11). Newest entries first.*

## Status at a glance

| Stage | Code | Ran locally | Notes |
|---|---|---|---|
| Seeds + doc-level split | ✅ | ✅ | 6 Slurm docs; `slurm_job_arrays` and `slurm_requeue_signals` held out for eval. Opt-in hash-bound source-family registry and held-out family ancestry checks ([PR #14](https://github.com/pparitoshh/alembic/pull/14), [#20](https://github.com/pparitoshh/alembic/pull/20)) |
| Eval set (prose) | ✅ | — | [`dataset_v1`](data/eval/dataset_v1/README.md): 106 development + 22 frozen final (12 CUDA Samples, 10 Open MPI; families held out). Model-reviewed only; GOAL.md's human review still pending |
| Eval set (tool slice) | ✅ | — | `dataset_v1/development_tools.jsonl`: 23 first-response items (decision + arguments, not full multi-turn); no final tool split |
| Tools: 8 schemas + mock cluster | ✅ | ✅ | `tools.py`: deterministic, Leonardo-like partitions |
| Tool-call checker | ✅ | ✅ | `toolcheck.py`: schema, execution, job-id grounding, decision, BFCL-style AST |
| Gold examples | ✅ | ✅ | `data/gold/prose.json`, `tool_trace.json` |
| `generate` (prose + tool traces) | ✅ | ✅ | Qwen3-32B-AWQ on Leonardo: [11,167 certified Q&A](data/teacher/verified_qwen_11167/README.md) toward the new at-least-50,000 target. The release remains overwhelmingly prose; the planned 30% tool-trace mix has not been achieved. |
| `verify` | ✅ | ✅ | dedup, flag linter, `bash -n`, tool checks, decontamination. Question decontamination checks `cfg.eval.file` (`eval_all_v2.jsonl`), not the `dataset_v1` items |
| `train` (LoRA / QDoRA) | ✅ | ✅ | Eight-record Qwen3-4B sanity run ([PR #10](https://github.com/pparitoshh/alembic/pull/10)); interim 1,100-row QDoRA run completed with 207 optimizer steps and a saved adapter. A separate 11,167-row QDoRA milestone job started on Leonardo; its outcome, the held 50,000-row full run, and student-improvement evaluation remain pending. FSDP config untested. |
| `evaluate` | ✅ | — | prose judge + tool-slice scoring; not yet run on a tool-trained student |
| Teacher top-20 logprob capture | ✅ | ✅ | vLLM + Qwen3-32B-AWQ smoke passed on Leonardo (job 59544756, [PR #2](https://github.com/pparitoshh/alembic/pull/2)): top-20 logprobs, token IDs, tool call. Not captured for multi-turn traces; training is SFT only |
| `export` (GGUF/Ollama) | ✅ | ✅ | merge → bf16 GGUF → imatrix → Q4_K_M/Q8_0 → Modelfile → `ollama create` + tool-call smoke test |

## Log

### 2026-12-28: code review, bug fixes, README in step with Hugging Face

A review of the code without GPUs or a cluster. Each fix has a test in the suite that fails on the old code, except
where noted.

- **Agent mode:** a refused `scancel` or `scontrol` was reported as done; an action whose ssh connection broke was
  reported as failed (now: may or may not have happened); `scontrol -M show update ...` passed the read-only check;
  GPUs on draining and non-responding nodes, and GPUs in use without a type, counted as free; nodes in two
  partitions counted twice; a `|` in a job
  name crashed the queue tools; memory efficiency ignored the number of tasks.
- **App:** a download that broke off was accepted as complete (now resumed); any website could send questions to the
  local web page (now refused); a damaged PDF left the page waiting and the index locked; sites without pages in the
  published index now get the "not covered" note.
- **Pipeline:** files cut off by a killed job no longer lose finished rows or stop a resume (`io`, `review`, `export`,
  checkpoints in `train`); `bench` works on macOS.
- **Slurm scripts (no tests):** the expired hackathon reservation is no longer the default in `slurm/env.sh`, a second
  run of `setup_login.sh` continues after a failed llama.cpp download, and `submit.sh` refuses an unknown stage.
- **Live try on a Mac:** the published 4B 1.3 (Q4_K_M) on llama-server with stand-in Slurm commands: a documentation
  question, the queue, free GPUs, a refused cancel and an action without approval were handled correctly. Asked about
  JUPITER, the app showed the "not covered" note, but the model still guessed a partition name.
- **Data and training tools:** answers cut off at the token limit are rejected; Slurm times and accounts in cluster files
  stay text (`12:00:00` became 43200); a question file with U+2028 no longer stops the held-out split.
- **Research tools** (`tests/test_research_tools.py`): the real-Slurm grader ran command names from the prose and marked right
  answers down; the trajectory verifier accepted "cancelled" when Slurm had refused; the simulator, crawler, task bank and
  several resumable scripts lost or damaged rows; batch v11's builder now leaves out the held-out sites as a whole.
- **Release scripts** (`curiosity_b300`, `curiosity_pipeline`; tried with stand-in programs): a cut-off GGUF counted as
  finished; a repeated push skipped a version; an incomplete judge run still gave a result; internal run names and paths went
  into the published JSON files; the card said 200 Slurm questions where the evaluation uses 146.
- **Real-Slurm tasks with the fixed grader:** ClusterPilot-4B 1.3 scores 26/30 (21/30 before), reported by Vaibhav from a
  run on a cluster. Same model, fairer grading; result files to follow, other models not graded again.
- **Known problems with published numbers:** the real-Slurm scores of the other models are too low
  (`research/slurm_exec_eval/README.md`); training batches v5 and v7 hold Aalto and Open MPI pages, so round 15 is not clean on
  those held-out questions; the 10 agent smoke tasks are close to the agent's training tasks;
  `data/eval/dev_v3/validate_release.py` fails since `evaluate.py` changed on Oct 28.
- **Not checked:** training on a GPU, a real cluster, and the installation through Ollama.

### 2026-11-10: Hugging Face: 8B model released, cards updated

[Qwen3-8B student](https://huggingface.co/VaibhavKKM/hpc-assistant-qwen3-8b): 0.912 with thinking, 0.866 without,
against 0.861 for ClusterPilot-4B 1.3 on the same three test sets. Tool calling and agent mode are not tested. The
best 4B is still 1.3 (`main` since Oct 27).

### 2026-10-11: active target raised to 50,000; historical review evidence shared

The team is now working toward at least 50,000 corrected, automated-gate verified Q&A. The held full-run training job was renamed `dk-train50k` and its trigger changed from 30,000 to 50,000; the independent 11,167-row milestone training continues. The historical 1,100-row release, its review reports and 1,031-scenario plan are available to the team in `/leonardo_work/EUHPC_D30_031/alembic/campaign_evidence/pr23_1100_1031/`, with hashes and a reproducible final-evaluation-family boundary audit. Existing queued source proposals do not guarantee 50,000 accepted answers.

### 2026-10-10: 10,000 milestone crossed and parallel student training started

The [11,167-row corrected Qwen teacher release](data/teacher/verified_qwen_11167/README.md) adds 2,717 verified Q&A from three cohorts after the 8,450-row release. It was validated against each corrected certificate and preserves the 8,450-row prefix byte-for-byte. A separate one-GPU Qwen3-4B QDoRA job started on this milestone while the next answer-quality gates continue toward 30,000. The 30,000-row training job remains held. Neither a training result nor student improvement is claimed yet.

### 2026-10-10: second corrected teacher release

The [8,450-row Qwen teacher release](data/teacher/verified_qwen_8450/README.md) is hash-validated and extends the earlier 4,775-row release byte-for-byte. The second 5,307-answer batch contributed 3,675 accepted Q&A after independent Gemma source review, GPT-OSS high-risk audit, deduplication, provenance and real TRL loader checks; 1,632 were withheld. A third 2,097-answer batch has finished raw generation and entered its independent gate. The 30,000-row QDoRA job remains held pending a corrected certificate at the target; no final student-improvement claim is made.

### 2026-10-10: earlier quality review and interim training status

The earlier corrected, hash-validated [4,775-row automated-gate release](data/teacher/verified_qwen_4775/README.md) contained 1,100 prior accepted rows plus 3,675 accepted from 6,000 new-document questions, with 2,325 withheld. At that checkpoint, a follow-on cohort had selected 5,307 source-bound questions from 6,915 proposals; its answers had not yet been certified. An interim 1,100-row QDoRA run completed 207 optimizer steps and saved an adapter. Raw attempts and model artifacts remain outside Git.

### 2026-10-06: teacher serving decided, judges and sizes in GOAL.md

- **Teacher: vLLM + `Qwen/Qwen3-32B-AWQ`** (~19 GB, one A100 64 GB). Closes GOAL.md's open decision on logprob capture: vLLM returns top-20 logprobs and token IDs (`return_tokens_as_token_ids`) in one call; AWQ runs via the Marlin kernel on Ampere (A100 has no FP8). `slurm/env.sh` already downloads this model. Fallback if vLLM can't be installed on Leonardo: llama.cpp + GGUF Q4_K_M (~20 GB), same OpenAI-compatible API, so `teacher.py` doesn't change.
- **GOAL.md:** judge models (gpt-oss-20b + Gemma 4 26B-A4B cross-check) added to the model choices; per-model disk / GPU memory / GPU count table; plan ~150 GB on `$WORK`; judge calibration added to week 1.
- **Watch:** Gemma 4 26B-A4B in bf16 is ~52 GB of weights, leaving ~10 GB of KV cache on a 64 GB A100: keep its context short and concurrency low.

### 2026-10-04: laptop benchmarks, GGUF eval mode (branch `feature/bench`)

- `bench` stage: llama-bench speed (pp512, tg128 at 0 and 2,048 tokens of context) and peak RAM at
  context 8,192 per quant, 3 interleaved passes under normal laptop load; saves after each model;
  time to first token of a streaming chat on llama-server (implemented, not run live yet).
- Base Qwen3-4B-Instruct-2507 on the i7-9750H ([report](research/bench/2026-10-04_qwen3-4b-instruct-2507_base/README.md)):
  generation 7.2 tok/s at 2,048 tokens of context for Q4_K_M (7.6 Q3_K_M); Q4_K_M peak RAM 5.15 GiB by
  default, **3.52 GiB with `--load-mode none`** (repacked weights + mmapped file were both resident).
- GOAL speed target changed (user decision): streaming >= 8 tok/s at 2,048 tokens of context, TTFT <= 3 s
  on follow-ups; replaces >= 20 tok/s.
- GGUF eval mode (`eval.gguf`): eval answers from the exported quants on llama-server, judged against
  the full-precision source and base. Hermetic tests only; live run pending.

### 2026-10-04: Leonardo workflow and judges (branch `feature/leonardo`)

- **Judges:** gpt-oss-20b (main) and Gemma 4 26B-A4B (cross-check), both Apache 2.0 and served by vLLM on the cluster; no API at evaluation time. The teacher is also served locally from downloaded weights.
- **`calibrate` stage** + 24 constructed known-label pairs. Validated via OpenCode: glm-5.3-flash 100%, minimax-m3 97.9%, kimi-k3 95.8%, deepseek-v4.1-flash 93.8% accuracy. Every judge caught every single-defect error; only ties separated them. The set is a sanity floor; ranking strong judges needs human-labelled real pairs. Our two judges aren't on OpenCode: calibrate them on day 1.
- **`answer` stage**: base/student answers cached per run (invalidated by a retrained adapter), so the judge runs after the GPU is freed and the cross-check judge scores the same answers (`eval.tag`).
- **CLI `--set key=value`** overrides (validated like the YAML), so one config drives every job: per-seed `run_dir`, per-job server port, the judge.
- **`slurm/`:** `env.sh` (account, paths, models, seeds), `common.sh` (vLLM start/health/stop, per-job ports), `setup_login.sh`, `smoke_teacher.sbatch` (+ `smoke_teacher.py`: logprob token ids decode with the student tokenizer, tool calls, tokens/s at concurrency 1/16/64), `generate`, `train` (seed array), `train_fsdp`, `evaluate` (seed array), `calibrate`, `export`, `submit.sh` (dependencies: afterok, aftercorr per seed).
- `python -m distillkit.aggregate <run_dir>`: mean ± std over seeds.
- Tests: 80, hermetic; Slurm scripts checked with `bash -n`, their `--set` keys against the config schema, models in `env.sh` against the Leonardo config, array sizes against `SEEDS`.
- **Not run yet:** nothing in `slurm/` has run on Leonardo (no access before Oct 6).

### 2026-10-04: hermetic tests, portable package

- `tests/conftest.py` (autouse, every test): network blocked, `*_API_KEY`/`*_TOKEN` removed, Hugging Face offline, HOME and the working directory moved to a temp dir, module state reset. `tests/test_hermetic.py` checks these guarantees.
- `.env` is read from the working directory only. Before, `load_dotenv()` searched upward from `config.py` and loaded the repo's API key even in tests run elsewhere.
- The Slurm flag list ships inside the package (`src/distillkit/data/slurm_flags.txt`); `verify.flag_list` is optional and, when set, also drives the mock `sbatch`. Before, the mock found the list via a repo-relative path and silently skipped the check in an installed copy.
- `bash -n` fails with a clear error if bash is missing.
- **Checked:** 51 tests pass in the repo, and against a wheel installed non-editable in a fresh venv, run from `/tmp` with an empty environment (no torch, no HOME, no credentials), as after `pip install` on Leonardo.

### 2026-10-04: export stage (branch `feature/export`)

- `export.py`: merge the (Q)DoRA adapter into the bf16 base → `convert_hf_to_gguf.py` → `llama-imatrix` on the run's own verified transcripts (tools included) → `llama-quantize` per `export.quants` → Ollama `Modelfile` → optional `ollama create`. Each step is skipped if its output exists.
- Modelfile template: Ollama's own `qwen3` template (`ollama show qwen3:4b --modelfile`) minus thinking, so Ollama's tool-call parser works unchanged. The text after `<|im_start|>assistant` comes from the student's tokenizer (empty for 2507, an empty think block for hybrid Qwen3), matching training.
- llama.cpp b11392 from the release tarball (no compiler on this laptop) + the matching source tag for the converter. Converter deps (`sentencepiece`, `protobuf`, …) are in a new `export` extra; llama.cpp's own pins (older torch/transformers) aren't needed.
- **Pilot:** `tools_pilot` adapter (Qwen3-0.6B) → Q4_K_M 0.40 GB, Q8_0 0.64 GB in ~2 min. Through Ollama's chat API the model emitted a Hermes tool call that Ollama parsed into `job_status(job_id="4718207")`, then answered correctly from the mock result. Prose quality is still toy-level (`--gres=2`), expected at 0.6B × 15 examples.

### 2026-10-04: tool calling, outdated material removed

**Tools and checks**
- `tools.py`: 8 tools (`job_status`, `list_queue`, `submit_job`, `cancel_job`, `read_job_log`, `job_accounting`, `gpu_availability`, `partition_info`) as JSON schemas, with a deterministic mock cluster: the same job id always gives the same state, logs and usage. `submit_job` lints the script (flags, `bash -n`, partition) like `sbatch`.
- `toolcheck.py`: a trace passes when every call is valid and runs on the mock, **every `job_id` comes from the question or an earlier tool result** (never invented; checked in all modes), and the decision fits the mode (`call` must call, `none` must not; `ask` may ask back or look the job up). Eval scoring adds BFCL-style AST match (`""` = optional, `*` = any value, lists of alternatives) and a grounded-id rate.
- Tool-call format is Hermes (Qwen3's own template); tools are passed wrapped as `{"type": "function", ...}`, as vLLM, llama-server and Ollama do.

**Generation**
- Questions get a mode: `prose`, or for `generate.tool_fraction` of them `call` / `ask` / `none`. Tool modes run the teacher as an agent against the mock cluster (up to `max_tool_rounds`); prose ids don't change when `tool_fraction` does.
- Gold anchors go in the system prompt as a labelled example. As earlier chat turns they leaked: the teacher took the example's job id for the user's.
- Questions that mention a job get its real mock state, so the premise matches what the tools return.

**Live pilot** (`configs/tools_pilot.yaml`, toy teacher API): 15 questions (6 tool-mode), ~1.5 min; 15/15 kept after the fixes; LoRA training on the result works with the `tools` column. Earlier pilot rounds found and fixed: gold leakage, `submit_job` accepting unknown partitions, `--` read as an empty flag, and a too-strict "ask" rule (replaced by the job-id grounding rule).

**Removed:** the toy iteration configs (`toy.yaml`, `iter*.yaml`), their write-ups and report (`docs/`), the old training guide, and the references to them. They described the Qwen3-0.6B + plain LoRA toy setup.

**Student:** Qwen3-4B-Instruct-2507 (non-thinking, better tool use; GOAL.md §3).

### 2026-10-04: refactor for the final design

- **Typed config** (`config.py`, pydantic): unknown keys fail fast.
- **One record format** (`records.py`): rows are chat `messages` (+ optional `tools`), so prose answers and tool-call traces share one pipeline.
- **Teacher client** returns text, tool calls and optional top-k logprobs (`teacher.top_logprobs`); `extra_body` passes server options (vLLM `return_tokens_as_token_ids`, `enable_thinking`).
- **Resumable generation**: results are appended as they finish (`questions.jsonl`, `generated.jsonl`, `teacher_logprobs.jsonl.gz`) with stable ids; a rerun does only what's missing, and a line cut off by a kill is repaired.
- **Training**: conversational data with `assistant_only_loss` (checked by hand: loss covers assistant turns + `<|im_end|>`, not tool results; the prefix matches the inference prompt). `train.method: lora|dora`, `load_in_4bit` (NF4, `quant_storage` = model dtype for FSDP). TRL casts QLoRA adapters to bf16, which breaks fp16 AMP, so they're cast back to fp32 on the fp16 path.
- Configs: `qwen3_4b_qdora.yaml` (Leonardo), `toy_qdora.yaml` (local), `tools_pilot.yaml` (tool pilot), `accelerate/fsdp.yaml` (PEFT's FSDP + QLoRA recipe).

### 2026-10-04: goals finalized

- **GOAL.md** replaced with the Oct 4 version; **RESEARCH.md** revised for it (vLLM + `Qwen3-32B-AWQ` recommended for the teacher; top-k logprob caching is biased; QDoRA issues under ZeRO-2; Arcee AI already ships a "DistillKit"; ≥ 20 tok/s on a laptop CPU is a risk). `PLAN.md` and `GOAL_v2.md` removed.

## Next steps

1. Human review of the eval sets; grow the prose set to ~50 questions from 3+ held-out docs; label ~30 real student-vs-base answer pairs for judge calibration (the constructed set is too easy to rank strong judges).
2. Laptop benchmarks for G3/G6: `llama-bench` tokens/s and peak RAM per quant level; accuracy per quant via the eval harness on the GGUF models.
3. Day 1 on Leonardo: `setup_login.sh`, `smoke_teacher.sbatch`, `calibrate.sbatch` for both judges; fill in the account/reservation in `slurm/env.sh`.
4. Baselines: Qwen3-4B-Instruct-2507 untrained on both eval slices.
