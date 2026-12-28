# Hybrid MPI and OpenMP: number of threads, thread pinning, NUMA and thread support

**Start values:** ranks per node x threads per rank = physical cores per node. One rank per NUMA domain or per socket is
a good first try; a single rank across a whole node often runs slower because threads use memory of the other socket.

```bash
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PLACES=cores
export OMP_PROC_BIND=close          # spread = far apart, for memory-bound code with fewer threads than cores
srun --cpus-per-task=$SLURM_CPUS_PER_TASK --hint=nomultithread ./app   # one thread per physical core
```

Do not add `--cpu-bind=cores` to `--hint`: Slurm then ignores the hint. Only `--cpu-bind=verbose` goes with it.

**Program is slower with more threads, or all threads share one core:** check the binding first.
- `export OMP_DISPLAY_AFFINITY=true` prints where each thread runs; `srun --cpu-bind=verbose` prints the mask of
  every rank; `lscpu` and `numactl --hardware` show sockets and NUMA domains.
- If `OMP_NUM_THREADS` is not set, many programs start one thread per visible core in every rank, which overloads the
  node. The same happens with MKL, OpenBLAS and NumPy inside MPI ranks: set `OMP_NUM_THREADS=1` for pure MPI runs.
- First touch: memory belongs to the NUMA domain of the thread that writes it first. Initialise arrays in a parallel
  loop with the same `schedule(static)` as the compute loop.
- False sharing: threads that write to neighbouring array elements slow each other down. Use private variables or a
  `reduction`.
- Memory-bound code stops scaling when the memory bandwidth is used up, often well before all cores are busy.

**MPI calls and threads:** start MPI with `MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided)` and check
`provided`, because the library may give a lower level than you asked for. FUNNELED: only the main thread calls MPI.
SERIALIZED: one thread at a time. MULTIPLE: any thread at any time, which can be slower.

A segmentation fault only with OpenMP switched on is often a stack that is too small: try `export OMP_STACKSIZE=64M`
and `ulimit -s unlimited`.

Sources: https://www.openmp.org/specifications/ (OpenMP 5.2, chapter 21), https://slurm.schedmd.com/srun.html,
https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/distribution-binding/, https://www.mpi-forum.org/docs/
