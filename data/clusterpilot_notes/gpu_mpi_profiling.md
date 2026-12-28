# Profiling GPU and MPI programs: Nsight Systems (nsys), Nsight Compute (ncu), PyTorch profiler, rocprofv3

Work from the outside in: first the timeline of the whole program, then one slow kernel. Profile a short run (1-3
minutes, few steps), because traces grow fast.

**1. Timeline: where does the time go?** (NVIDIA)

```bash
srun nsys profile --trace=cuda,nvtx,mpi --mpi-impl=mpich \
     -o prof_%q{SLURM_PROCID} ./app        # one report per rank; --mpi-impl=openmpi for Open MPI
nsys stats prof_0.nsys-rep                 # text summary; open the file in the Nsight Systems GUI for the timeline
```

`--delay=60 --duration=30` skips the start-up phase. In the timeline look for: gaps between kernels (the GPU waits for the
CPU or for data), long memory copies, and long MPI calls on some ranks only (load imbalance: the fast ranks wait).

**2. One kernel: why is it slow?** `ncu --set full --kernel-name <name> --launch-count 5 -o kernel ./app`. It runs each
kernel several times, so it is slow: limit it to one kernel and a few launches. It shows whether memory or compute
limits the kernel.

**PyTorch:** `torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=...)` around the
training loop; print `prof.key_averages().table(sort_by="cuda_time_total")`. Skip the first steps, they include warm-up.

**AMD GPUs:** `rocprofv3 --sys-trace --output-format pftrace -- ./app` writes a timeline, `rocprofv3 --kernel-trace
--output-format csv -- ./app` a list of kernels.

**CPU part and MPI:** start with timers: `MPI_Wtime()` around compute and communication, then print the minimum and the
maximum over all ranks. A large gap between them is load imbalance, not a slow network. On one core use
`perf record -g ./app` and `perf report`.

**Timing GPU code by hand:** kernels start asynchronously. Call `cudaDeviceSynchronize()` or `torch.cuda.synchronize()`
before you read the clock, otherwise you only measure the launch.

Sources: https://docs.nvidia.com/nsight-systems/UserGuide/, https://docs.nvidia.com/nsight-compute/,
https://docs.pytorch.org/docs/stable/profiler.html, https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/
