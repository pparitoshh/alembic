# Execution-based Slurm evaluation on a real cluster (Oct 26)

Extends Paritosh's Docker sandbox evaluation (branch `research/slurm-sandbox-eval`: 10 prompts, answers run in a
Slurm 23.11 container) to 30 tasks graded against Leonardo's real Slurm.

- `tasks.jsonl`: his 10 prompts plus 20 new ones (arrays, requeue, signals, dependencies, GPU/MPI directives,
  `scontrol update`, `sacct`/`squeue` filters, OpenMP), each with required and forbidden patterns.
- `answer_tasks.py`, `answer_task.sh`: every model answers with the evaluation system prompt, no documentation excerpts
  (as in the sandbox eval), greedy (run on Curiosity, 8 × B300). `answer_leonardo.sbatch` runs the same answering for
  one model on a Leonardo GPU node.
- `grade.py`: two checks per answer, on a Slurm login node.
  - **Rules:** every required pattern is in the answer's code; no forbidden pattern (e.g. `--array=1-10:3`) in the fenced code
    the user would run.
  - **Slurm:** the answer runs as-is. Scripts and `#SBATCH` lines go through `sbatch --test-only`, `srun` lines through
    `srun --test-only`, and query and job-control commands run against a held fixture array job (start date a week
    away, so a `release` cannot make it run). Refusals caused by the cluster's own limits or configuration (QoS submit
    and CPU caps, disabled requeue, `seff` not installed, partition time limit) are not counted against the answer.
  - Correct = rules pass and Slurm accepts it; partly correct = rules pass but Slurm rejects it, or at least half of
    the rules pass; wrong = otherwise.
- `reference_answers.jsonl`: textbook answers; they score 30/30 (checks the grader, not the models).

## Results (Oct 26, Leonardo, 30 tasks)

| Model | Correct | Partly | Strict | Lenient | Wilson 95% (strict) | Slurm accepted |
|---|---|---|---|---|---|---|
| Qwen3-235B-A22B (FP8) | 26/30 | 2 | 0.87 | 0.90 | [0.70, 0.95] | 27/30 |
| **ClusterPilot-4B kd1 (HF main)** | **20/30** | 6 | **0.67** | **0.77** | [0.49, 0.81] | 22/30 |
| ClusterPilot-4B round 27 | 17/30 | 10 | 0.57 | 0.73 | [0.39, 0.73] | 19/30 |
| gpt-oss-20b | 14/30 | 1 | 0.47 | 0.48 | [0.30, 0.64] | 18/30 |
| Qwen3-4B-Instruct-2507 (base) | 10/30 | 10 | 0.33 | 0.50 | [0.19, 0.51] | 16/30 |

gpt-oss-20b reasons before answering, and 2 of its answers were empty at the 1,024-token limit. Per-task ratings and
Slurm's output for every answer are in `results/2026-10-26/`. Still wrong for most models: `scontrol requeuehold`
(task 14) and the array throttle `ArrayTaskThrottle` (task 30).

## Results (Oct 27, Leonardo, same 30 tasks and grader)

| Model | Correct | Partly | Strict | Lenient | Wilson 95% (strict) | Slurm accepted |
|---|---|---|---|---|---|---|
| **ClusterPilot-4B 1.3 (HF main, `v13`)** | **21/30** | 5 | **0.70** | **0.78** | [0.52, 0.83] | 24/30 |
| ClusterPilot-4B 1.2 (`kd2`) | 20/30 | 6 | 0.67 | 0.77 | [0.49, 0.81] | 24/30 |
| B300 round `kd3` (not released) | 21/30 | 5 | 0.70 | 0.78 | [0.52, 0.83] | 23/30 |

1.3 was answered on Leonardo (`answer_leonardo.sbatch`), 1.2 and `kd3` on Curiosity (`../curiosity_b300/slurm_exec_answers.sh`).
The differences between versions are one task and within the Wilson intervals. Files: `results/2026-10-27/`.

## Result with the fixed grader (Dec 28)

**ClusterPilot-4B 1.3: 26/30** (0.87, Wilson 95% [0.70, 0.95]), 21/30 with the old grader. Reported by Vaibhav Mangroliya
from a run on a cluster; the result files are still to be added here. The model did not change, only the grading. The other
models have not been graded again, so do not compare 26/30 with the tables above.

## Known problem of the scores above (found Dec 28)

Until Dec 28 the grader also ran `inline code` from the explanation. An answer with the right command in a code block
was marked down when the prose named a bare `sbatch` or `scontrol update`, which Slurm refuses. For 1.3 this touches
tasks 3, 15, 19, 23 and 27, so 21/30 was too low, and the other rows are affected too. `grade.py` now runs only the
fenced code when there is any. The tables above are the old grading: the other models need a rerun on a cluster.

The stored Slurm output of some answers listed other users' jobs. It is removed from the result files, and the grader no
longer stores the output of accepted queries. Ratings and counts are unchanged.
