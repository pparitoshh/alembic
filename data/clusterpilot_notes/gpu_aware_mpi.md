# GPU-aware MPI: sending GPU buffers directly (CUDA-aware, ROCm-aware)

With a GPU-aware MPI you pass a GPU pointer to `MPI_Send`, `MPI_Recv` or `MPI_Allreduce`, and the library moves the data
without a copy through your own host buffer. Without it, a device pointer in an MPI call usually ends in a segmentation
fault (signal 11); copy to host memory first, or use a GPU-aware build.

**Is my MPI GPU-aware?** It depends on how the library was built, not on your code. Read the site documentation, then
test it: `srun -N 2 --ntasks-per-node=1 --gpus-per-task=1 ./osu_bw D D` from the OSU micro-benchmarks sends from device
to device (`H H` = host to host). The benchmarks must be configured with `--enable-cuda` or `--enable-rocm`.

**Switching it on:**
- Cray MPICH (HPE Cray systems): load the accelerator module before you compile (for example
  `craype-accel-amd-gfx90a`), so that the GPU transfer library is linked, and set `export MPICH_GPU_SUPPORT_ENABLED=1`
  in the job.
- MPI libraries on UCX: `ucx_info -d` lists the transports. `cuda_copy`, `cuda_ipc` or `rocm_copy` must be there. If
  `UCX_TLS` is set by hand without them, GPU buffers fail or are slow; unset it.

**In the code:**
- Finish the kernel that writes the buffer before the MPI call: `cudaStreamSynchronize(stream)` (HIP:
  `hipStreamSynchronize`). MPI does not know about your streams, and a missing synchronisation sends old data.
- OpenACC: `#pragma acc host_data use_device(buf)` around the MPI call. OpenMP: `#pragma omp target data
  use_device_ptr(buf)`.
- Python: mpi4py takes CuPy arrays in the upper-case methods (`comm.Send`, `comm.Allreduce`) when it was built against a
  GPU-aware MPI.
- Use one rank per GPU, with each rank on cores close to its GPU.

GPU-aware MPI helps most with large messages between GPUs. If transfers stay slow, compare `osu_bw D D` with
`osu_bw H H` on the same nodes before you change your code.

Sources: https://docs.lumi-supercomputer.eu/development/compiling/prgenv/, https://openucx.readthedocs.io/en/master/faq.html,
https://mvapich.cse.ohio-state.edu/benchmarks/, https://mpi4py.readthedocs.io/en/stable/tutorial.html
