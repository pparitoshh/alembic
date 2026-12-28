# GPU not found (no CUDA GPUs are available) or all ranks on the same GPU: visible devices and local rank

**`No CUDA GPUs are available`, `torch.cuda.is_available()` is False, `no CUDA-capable device is detected`.** Check on the
compute node, inside the job:

1. `nvidia-smi -L` (AMD: `rocm-smi`). No GPU listed: you are on a login node, or the job did not ask for one. Add
   `--gpus-per-node=1` or `--gres=gpu:1` and a GPU partition.
2. `echo $CUDA_VISIBLE_DEVICES`. Slurm sets it for the job. Do not overwrite it in scripts: an empty value or a wrong
   number hides the GPU.
3. `python -c "import torch; print(torch.__version__, torch.version.cuda)"`. `None` means a CPU-only build of PyTorch:
   install a CUDA build (AMD GPUs need the ROCm build).
4. In a container: `apptainer exec --nv image.sif ...` (AMD: `--rocm`), otherwise the driver is not visible inside.

**Numbers start at 0 in every job.** With two GPUs in the job the program sees `cuda:0` and `cuda:1`, whatever their
number in the node is. `invalid device ordinal` means the program asks for a GPU the process cannot see, for example
`cuda:1` when each task was given one GPU.

**All MPI ranks use GPU 0** (`nvidia-smi` shows several processes on one GPU and none on the others): choose the GPU by
the rank inside the node, not by the global rank. Two ways, use only one of them:
- Slurm does it: `srun --ntasks=4 --gpus-per-task=1 ./app`. Every rank then sees one GPU, and its number is 0. Do not add
  another `--gpu-bind`: it replaces this rule, and ranks can share a GPU again.
- The program does it, all GPUs being visible to all ranks: `device = local_rank % number_of_gpus`. Get the local rank
  from `SLURM_LOCALID`, or in MPI with `MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node)` and
  the rank in `node`.

AMD GPUs: `ROCR_VISIBLE_DEVICES` has the role of `CUDA_VISIBLE_DEVICES`.

GPU numbers in CUDA can differ from `nvidia-smi`: CUDA lists the fastest first. `export CUDA_DEVICE_ORDER=PCI_BUS_ID`
gives both the same order.

Check the result before a long run: `srun bash -c 'echo $(hostname) rank $SLURM_PROCID local $SLURM_LOCALID GPU
$CUDA_VISIBLE_DEVICES'`.

Sources: https://slurm.schedmd.com/gres.html, https://apptainer.org/docs/user/latest/gpu.html,
https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/distribution-binding/,
https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html
