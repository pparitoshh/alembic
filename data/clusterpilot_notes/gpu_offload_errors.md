# CUDA, OpenACC and OpenMP offload: code that runs on the CPU, wrong timings, GPU errors that are hard to find

**Does my OpenACC or OpenMP code really run on the GPU?** Offload code can fall back to the CPU without an error.
- NVIDIA HPC compilers: compile with `nvc -acc=gpu -Minfo=accel` or `nvc -mp=gpu -Minfo=mp` (also `nvc++`, `nvfortran`)
  and read the messages for each loop. At run time `export NVCOMPILER_ACC_NOTIFY=1` prints every kernel launch, `3` also
  the data transfers.
- OpenMP: `export OMP_TARGET_OFFLOAD=MANDATORY` stops the program instead of using the CPU; `omp_is_initial_device()`
  inside a target region returns true on the CPU.
- Clang: `clang -fopenmp --offload-arch=<gpu>`, for example `gfx90a` (AMD MI250X). Without the option for the GPU the
  code is compiled for the CPU only.

**Offload code is slower than the CPU:** usually the data is copied for every loop. Put one data region around the whole
iteration loop (`#pragma acc data copy(a)` or `#pragma omp target data map(tofrom: a)`), and use `update` only where the
host needs values. Small loops do not pay off on a GPU.

**Results differ or are wrong:** missing `reduction`, variables that should be private, loops with dependencies that were
marked `independent`, or a missing `update` between host and device copies.

**CUDA/HIP errors appear in the wrong place** because kernels run asynchronously:
- `CUDA_LAUNCH_BLOCKING=1` makes every launch wait, so the error is reported at the right line. Only for debugging: it
  is slow.
- `compute-sanitizer ./app` finds out-of-bounds and misaligned access in kernels; `--tool racecheck` finds races in
  shared memory. Compile with `-g -lineinfo`.
- Check the return value of every CUDA call. After the first failed kernel later calls return errors too: look for the
  first one.
- `device-side assert triggered` in PyTorch is often a class label or an index outside the valid range. Run the same step
  on the CPU to get a clear message.

**Faster copies:** use pinned (page-locked) host memory (`cudaMallocHost`, `pin_memory=True`), one large copy instead of
many small ones, and `cudaMemcpyAsync` to overlap copies with kernels.

Sources: https://docs.nvidia.com/hpc-sdk/compilers/hpc-compilers-user-guide/, https://www.openmp.org/specifications/,
https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/, https://docs.nvidia.com/cuda/cuda-programming-guide/
