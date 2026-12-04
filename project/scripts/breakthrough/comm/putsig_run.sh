#!/bin/bash
#SBATCH -c 32
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH --export=ALL
# BT-COMM-4: device put/put_signal throughput under the kernel's all-PEs-remote traffic pattern.
set -uo pipefail
BT=/pscratch/sd/r/rmf253/moe-exp/bt
OUT=$BT/comm/out/putsig-${SLURM_JOB_ID}; mkdir -p "$OUT"
source "${ENV_SH:-$BT/broker/repo/project/scripts/env.sh}"
module load libfabric/1.20.1 2>/dev/null || true
export NVSHMEM_REMOTE_TRANSPORT=libfabric NVSHMEM_LIBFABRIC_PROVIDER=cxi FI_CXI_DISABLE_HOST_REGISTER=1
NN=$SLURM_JOB_NUM_NODES
BIN=${MB_BIN:-$BT/comm/mb/putsig_bw}
FANS=${FANS:-$([[ $NN == 2 ]] && echo "4:4 2:8 1:16" || echo "12:2.1 3:8.4 1:25.2")}
for fp in $FANS; do
  F=${fp%%:*}; PP=${fp#*:}
  for r in 1 2; do
    timeout -k 15 240 srun --overlap --mpi=cray_shasta -N "$NN" -n $((NN*4)) --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none -c 8 \
      env CUDA_VISIBLE_DEVICES=0,1,2,3 "$BIN" "$PP" "$F" > "$OUT/F${F}_run$r.txt" 2>&1
    echo "F=$F rc=$?"
  done
done
for f in "$OUT"/F*_run*.txt; do echo "== $f"; grep -h "^PE0 \|^npes" "$f"; done
echo DONE
