#!/bin/bash
#SBATCH -c 32
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH --export=ALL
#
# BT-PROF-5: does Slingshot put bandwidth scale when all 4 GPUs of a node send at once?
# Runs N concurrent 2-PE shmem_put_bw steps (one per GPU/NIC, node0 GPU g -> node1 GPU g),
# N = 1, 2, 4, and a few NVSHMEM/libfabric env variants at N = 4. Submitted via the broker.
set -uo pipefail
P=/pscratch/sd/r/rmf253/moe-exp/bt/profiler
# shellcheck disable=SC1091
source "$P/repo-epi/project/scripts/env.sh"
module load libfabric/1.20.1 2>/dev/null || true
OUT=$P/out/${SLURM_JOB_ID}
mkdir -p "$OUT/comm"
PT=/global/common/software/nersc9/nvshmem/3.2.5-1-25.03/bin/perftest
DEV=$PT/device/pt-to-pt
export NVSHMEM_REMOTE_TRANSPORT=libfabric NVSHMEM_LIBFABRIC_PROVIDER=cxi FI_CXI_DISABLE_HOST_REGISTER=1
SZ="-b 262144 -e 4194304 -f 4"
echo "job=$SLURM_JOB_ID nodes=${SLURM_JOB_NUM_NODES}"

conc() {  # tag npairs [env assignments...]
  local tag=$1 n=$2; shift 2
  local g
  for g in $(seq 0 $((n - 1))); do
    timeout -k 15 240 srun --overlap --mpi=cray_shasta -N 2 -n 2 --ntasks-per-node=1 --gpus-per-node=4 --gpu-bind=none -c 8 \
      env CUDA_VISIBLE_DEVICES=$g "$@" "$DEV/shmem_put_bw" $SZ -c 8 -t 1024 > "$OUT/comm/${tag}_p${g}.txt" 2>&1 &
  done
  wait
  echo "conc $tag n=$n done"
}

conc c_n1 1
conc c_n2 2
conc c_n4 4
conc c_n4_nicmap 4 NVSHMEM_ENABLE_NIC_PE_MAPPING=1
conc c_n4_maxnic1 4 NVSHMEM_LIBFABRIC_MAX_NIC_PER_PE=1
conc c_n4_txsize 4 FI_CXI_DEFAULT_TX_SIZE=1024
echo DONE
