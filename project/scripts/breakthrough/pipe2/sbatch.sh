#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
# Account m4999_g. The GPU debug QOS (sbatch -q debug) is what this account's
# 2-node jobs actually run as; there is no Slurm QOS named m4999_g.
#SBATCH -q debug
#SBATCH --job-name=bt-pipe2
#SBATCH -t 00:30:00
#SBATCH -N 2
#SBATCH -G 8
#SBATCH --ntasks-per-node=4
#SBATCH -c 32
#SBATCH --export=ALL
#SBATCH -o /pscratch/sd/r/rmf253/moe-exp/bt/pipe2/out/bt-pipe2-%j.out
# Two independent microbatches in one FlashMoE launch.
# 1 GPU is the no-wire control (two-batch makespan should be ~2x one batch).
# 8 GPU is the Slingshot case (success: makespan < 1.7x one batch, error_pct <= 0.25).
# Each srun is killed at 6 minutes so a scheduler hang cannot spin to the walltime.

set -euo pipefail
ROOT=/pscratch/sd/r/rmf253/moe-exp/bt/pipe2/repo
BIN=${ROOT}/csrc/cmake-build-release/testFlashMoE
OUT=/pscratch/sd/r/rmf253/moe-exp/bt/pipe2/out
mkdir -p "$OUT"
# shellcheck disable=SC1091
source "${ROOT}/project/scripts/env.sh"
module load libfabric/1.20.1

S=4096
H=2048
I=2048
E=32
K=2
GRAPH=0
WARMUP=1
RUNS=3

run_one() {
  local tag=$1 ngpu=$2 pipe=$3
  local nodes gpn
  if (( ngpu <= 4 )); then
    nodes=1
    gpn=$ngpu
  else
    nodes=$(( ngpu / 4 ))
    gpn=4
  fi
  if (( nodes > 1 )); then
    export NVSHMEM_REMOTE_TRANSPORT=libfabric
    export NVSHMEM_LIBFABRIC_PROVIDER=cxi
    export FI_CXI_DISABLE_HOST_REGISTER=1
  else
    export NVSHMEM_REMOTE_TRANSPORT=none
    unset NVSHMEM_LIBFABRIC_PROVIDER || true
  fi
  if (( pipe == 1 )); then
    export BT_PIPE2=1
  else
    unset BT_PIPE2 || true
  fi
  local cvd log
  cvd=$(seq -s, 0 $((gpn - 1)))
  log="${OUT}/${tag}.log"
  echo "=== ${tag} ngpu=${ngpu} pipe=${pipe} transport=${NVSHMEM_REMOTE_TRANSPORT} ==="
  set +e
  timeout --signal=TERM 360 srun --overlap --mpi=cray_shasta \
    -N "$nodes" -n "$ngpu" --ntasks-per-node="$gpn" \
    --gpus-per-node="$gpn" --gpu-bind=none -c 8 \
    env CUDA_VISIBLE_DEVICES="$cvd" BT_PIPE2="${BT_PIPE2:-}" \
    "$BIN" "$S" "$H" "$I" "$E" "$K" "$GRAPH" "$WARMUP" "$RUNS" \
    > "$log" 2>&1
  local rc=$?
  set -e
  echo "srun rc=${rc} log=${log}"
  return "$rc"
}

rc=0
run_one g1_single 1 0 || rc=1
run_one g1_pipe2 1 1 || rc=1
run_one g8_single 8 0 || rc=1
run_one g8_pipe2 8 1 || rc=1
echo "pipe2 job done rc=${rc}"
exit "$rc"
