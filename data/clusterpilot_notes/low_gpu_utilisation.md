# Slow GPU jobs: low or jumping GPU utilisation, data loading, waiting for the CPU

`GPU-Util` in `nvidia-smi` is the share of time in which at least one kernel was running. It does not say how much of the
GPU that kernel used: 100% can still be slow code, and 0-30% means the GPU mostly waits.

**Watch it during the job:** `srun --jobid=<jobid> --overlap nvidia-smi dmon -s um` (utilisation and memory, one line
per second).

**Utilisation jumps between 0% and 100%:** the GPU waits for data. Test it: run a few hundred steps with random data
that is already on the GPU. If that is much faster, the input is the problem:
- PyTorch loads data in the main process by default (`num_workers=0`). Use
  `DataLoader(..., num_workers=8, pin_memory=True, persistent_workers=True)` and copy with
  `x.to(device, non_blocking=True)`.
- The job must have the cores for the workers: `--cpus-per-task` at least workers + 1 for each GPU process. One core per
  GPU is a very common cause of slow training.
- Millions of small files are slow on a parallel file system. Pack them (tar shards, HDF5, Parquet) or copy them to the
  node's local disk at the start of the job.

**Utilisation is steady but low:**
- The batch is too small, or the work per kernel is too short: raise the batch size, use mixed precision.
- The CPU does too much between kernels: `loss.item()`, `print` and `.cpu()` in every step make the CPU wait for the GPU.
  Log every 50 or 100 steps.
- In CUDA code: many small host-device copies. Keep data on the GPU, copy in large blocks, use pinned memory.

**Only one of several GPUs is busy:** the program does not use the others by itself. PyTorch needs DDP (one process per
GPU); other codes need one MPI rank per GPU.

**Several GPUs are barely faster than one:** too little work per GPU, or slow communication. Measure one GPU first, then
2 and 4 with the same work per GPU, and profile a few steps before changing code.

Sources: https://docs.nvidia.com/deploy/nvidia-smi/, https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html
