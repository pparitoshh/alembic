# Out of memory: GPU memory (CUDA out of memory) or node memory (oom-kill)

First find out which memory ran out, because the fixes are different.

| What you see | Which memory | First step |
|---|---|---|
| `CUDA out of memory`, `torch.OutOfMemoryError`, `hipErrorOutOfMemory` | the GPU's own memory | make the model or batch smaller per GPU |
| job state `OUT_OF_MEMORY`, `oom-kill event`, `Killed`, exit code 137 | main memory of the node | ask for more with `--mem` |

`--mem` and `--mem-per-cpu` set the main memory only. They never give a job more GPU memory: for that you need a larger
GPU, more GPUs, or a program that uses less.

**GPU memory (PyTorch), in this order:**
1. Check that nothing else uses the GPU: `nvidia-smi`. A crashed earlier process can still hold memory.
2. Smaller batch size; keep the effective batch size with gradient accumulation.
3. Mixed precision: `torch.autocast("cuda", dtype=torch.bfloat16)`.
4. Activation checkpointing (`torch.utils.checkpoint`): less memory for more compute time.
5. Memory that grows every step is a leak in the script: add up `loss.item()` instead of `loss`, and run validation
   under `torch.no_grad()`.
6. If the message shows much memory "reserved but unallocated", it is fragmentation:
   `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (newer versions also accept `PYTORCH_ALLOC_CONF`).
7. Model too large for one GPU: DDP does not help, since it keeps a full copy on every GPU. Use FSDP or another way to
   split the model.

`torch.cuda.empty_cache()` does not free memory that your tensors still use. Measure the peak with
`torch.cuda.max_memory_allocated()`.

**Node memory:** compare use and request with `sacct -j <jobid> --format=JobID,State,ExitCode,ReqMem,MaxRSS`, then ask
for a little more than `MaxRSS`. In PyTorch every `DataLoader` worker needs its own main memory: fewer workers help.
With MPI, memory per node grows with the ranks per node: spread the ranks over more nodes.

Sources: https://docs.pytorch.org/docs/stable/notes/cuda.html, https://docs.pytorch.org/docs/stable/checkpoint.html,
https://slurm.schedmd.com/sbatch.html
