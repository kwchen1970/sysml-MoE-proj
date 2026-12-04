#!/bin/bash
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH -c 32
# Expert-shaped GEMM microbench on one A100 (BT-GEMM-1). Enqueued through the broker (TIER=PROF).
#   GEMM_BIN  binary (default $BT/gemm/bins/gemm_expert)
#   SHAPES    "E,EC,H,I ..." (default: 1-GPU anchor, 4-GPU-like, E=128-like)
set -uo pipefail
BT=/pscratch/sd/r/rmf253/moe-exp/bt
BIN=${GEMM_BIN:-$BT/gemm/bins/gemm_expert}
SHAPES=${SHAPES:-"32,256,2048,2048 8,1024,2048,2048 32,128,2048,2048"}
RUNS=${RUNS:-30}
echo "host $(hostname) job ${SLURM_JOB_ID:-none} bin $BIN"
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv
rc=0
for s in $SHAPES; do
  IFS=, read -r E EC H I <<<"$s"
  echo "=== shape E=$E EC=$EC H=$H I=$I"
  srun -n 1 --gpus=1 "$BIN" "$E" "$EC" "$H" "$I" "$RUNS" || rc=$?
done
echo "RUN_RC=$rc"
exit $rc
