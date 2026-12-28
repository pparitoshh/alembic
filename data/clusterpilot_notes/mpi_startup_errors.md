# MPI programs that do not start correctly: every process is rank 0, PMI errors, missing libmpi

**Every process prints "rank 0 of 1".** The processes started, but the MPI library did not connect to the launcher, so
each one runs alone. The launcher and the library the program was built with do not match. Check in this order:

1. Load the same compiler and MPI modules in the job script as when you compiled, and look at what is really used:
   `ldd ./app | grep -i mpi`. "not found" or a path outside the module means the wrong environment.
2. Ask Slurm which interfaces it offers with `srun --mpi=list`, then try `srun --mpi=pmix ./app` or
   `srun --mpi=pmi2 ./app`. Which one works depends on how the site's MPI was built.
3. Test the launcher without your program: `srun -n 4 hostname` must print 4 lines. Then test a small MPI hello world.

**`error while loading shared libraries: libmpi.so...: cannot open shared object file`**: the MPI module is not loaded
inside the job. Put `module load` in the job script itself, not only in your login shell.

**Python (mpi4py)**: a ready-made wheel or a conda package can bring its own MPI, which does not know the cluster's
launcher or network. Build it against the site's MPI, with the MPI module loaded:
`python -m pip install --no-cache-dir --no-binary=mpi4py mpi4py`. Check it with
`srun -n 2 python -c "from mpi4py import MPI; print(MPI.COMM_WORLD.rank, MPI.COMM_WORLD.size, MPI.Get_library_version())"`.

**Containers**: `srun apptainer exec image.sif ./app` starts one container per rank. The MPI inside the image must be
compatible with the one on the host; N times "rank 0" means it is not.

Do not start MPI programs on a login node; ask for an allocation first. `srun` or `mpirun` starts the ranks: use one of
them, not one inside the other.

Sources: https://slurm.schedmd.com/mpi_guide.html, https://mpi4py.readthedocs.io/en/stable/install.html,
https://apptainer.org/docs/user/latest/mpi.html
