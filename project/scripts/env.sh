module load PrgEnv-gnu cudatoolkit/12.9 cmake nvshmem/3.2.5-1
module swap cudatoolkit cudatoolkit/12.9 2>/dev/null
export PATH=$CUDA_HOME/bin:$PATH
export CUDACXX=$CUDA_HOME/bin/nvcc
export PATH=$HOME/.local/bin:$PATH
export NVSHMEM_LIB_HOME=/global/common/software/nersc9/nvshmem/3.2.5-1-25.03/lib
# jbr266's tree is not readable from every account. fetch_mathdx.sh installs the
# same 25.12 layout under $SCRATCH/mathdx; prefer that when it is present.
_MATHDX_SCRATCH="${SCRATCH:-}/mathdx/nvidia-mathdx-25.12.0-cuda12/nvidia/mathdx/25.12"
_MATHDX_HOME=/global/homes/j/jbr266/.local/mathdx/nvidia-mathdx-25.12.0-cuda12/nvidia/mathdx/25.12
if [ -f "${_MATHDX_SCRATCH}/lib/cmake/mathdx/mathdx-config.cmake" ]; then
  export MATHDX_ROOT="${_MATHDX_SCRATCH}"
elif [ -d "${_MATHDX_HOME}" ]; then
  export MATHDX_ROOT="${_MATHDX_HOME}"
else
  export MATHDX_ROOT="${_MATHDX_SCRATCH}"
fi
unset _MATHDX_SCRATCH _MATHDX_HOME
export CMAKE_PREFIX_PATH=$NVSHMEM_HOME:$NVSHMEM_LIB_HOME:$MATHDX_ROOT:$CMAKE_PREFIX_PATH
export LD_LIBRARY_PATH=$NVSHMEM_LIB_HOME:$LD_LIBRARY_PATH
export NVSHMEM_BOOTSTRAP=MPI
export SLURM_MPI_TYPE=cray_shasta
export MPICH_GPU_SUPPORT_ENABLED=0
export NVSHMEM_REMOTE_TRANSPORT=none   # single-node default; multi-node scripts override to libfabric
export NVSHMEM_DISABLE_GDRCOPY=1
export NVSHMEM_DISABLE_NCCL=1
export NVSHMEM_REMOTE_TRANSPORT=none   # single-node default; multi-node scripts override to libfabric
export NVSHMEM_DISABLE_GDRCOPY=1
export NVSHMEM_DISABLE_NCCL=1
