#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -q gpu_debug
#SBATCH -C gpu&hbm40g
#SBATCH --job-name=bt-replica
#SBATCH -t 00:30:00
#SBATCH -N 2
#SBATCH -G 8
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH -c 32
#SBATCH --export=ALL
#SBATCH -o /pscratch/sd/r/rmf253/moe-exp/bt/replica/out/replica-%j.out
# Placement change, not a routing change: node-local replica of every expert.
# g8 S=4096 H=2048 I=2048 E=32 k=2 versus the dedup keep binary, plus a 1-node
# g4 row (replica mode is a no-op there). This allocation is 2 nodes, so no g16.
set -uo pipefail
BT=/pscratch/sd/r/rmf253/moe-exp/bt
REPL=$BT/replica
KEEP=$BT/keep/testFlashMoE.dedupf5e32.keep
BIN=$REPL/testFlashMoE.replica
# shellcheck disable=SC1091
source "$REPL/repo/project/scripts/env.sh"
module load libfabric/1.20.1

export NVSHMEM_SYMMETRIC_SIZE="${NVSHMEM_SYMMETRIC_SIZE:-4G}"
export NVSHMEM_DISABLE_GDRCOPY=1
export NVSHMEM_DISABLE_NCCL=1
export NVSHMEM_BOOTSTRAP=MPI
export SLURM_MPI_TYPE=cray_shasta
export MPICH_GPU_SUPPORT_ENABLED=0
export FI_CXI_DISABLE_HOST_REGISTER=1

OUT=$REPL/out/${SLURM_JOB_ID:-manual}
mkdir -p "$OUT"
echo "job=${SLURM_JOB_ID:-manual} keep=$KEEP bin=$BIN" | tee "$OUT/summary.txt"

run_case() {
  local tag=$1 ngpu=$2 mode=$3
  local nodes gpn transport
  if (( ngpu <= 4 )); then
    nodes=1
    gpn=$ngpu
    transport=none
  else
    nodes=$(( ngpu / 4 ))
    gpn=4
    transport=libfabric
  fi
  local bin replica
  if (( mode == 1 )); then
    bin=$BIN
    replica=1
  else
    bin=$KEEP
    replica=0
  fi
  local log="$OUT/${tag}.log"
  echo "=== ${tag} ngpu=${ngpu} replica=${replica} transport=${transport} ===" | tee -a "$OUT/summary.txt"
  set +e
  timeout -k 20 420 srun --overlap --mpi=cray_shasta \
    -N "$nodes" -n "$ngpu" --ntasks-per-node="$gpn" \
    --gpus-per-node="$gpn" --gpu-bind=none -c 8 \
    env CUDA_VISIBLE_DEVICES=0,1,2,3 \
      BT_REPLICA="$replica" \
      NVSHMEM_REMOTE_TRANSPORT="$transport" \
      NVSHMEM_LIBFABRIC_PROVIDER=cxi \
      NVSHMEM_SYMMETRIC_SIZE="$NVSHMEM_SYMMETRIC_SIZE" \
      NVSHMEM_DISABLE_GDRCOPY=1 NVSHMEM_DISABLE_NCCL=1 \
      FI_CXI_DISABLE_HOST_REGISTER=1 \
      NVSHMEM_BOOTSTRAP=MPI SLURM_MPI_TYPE=cray_shasta MPICH_GPU_SUPPORT_ENABLED=0 \
    "$bin" 4096 2048 2048 32 2 0 1 8 \
    > "$log" 2>&1
  local rc=$?
  set -e
  echo "rc=${rc} log=${log}" | tee -a "$OUT/summary.txt"
  awk -F', *' '
    $1 ~ /^[0-9]+$/ {
      t = $8 + 0; e = $9 + 0
      if (n == 0 || t > maxT) maxT = t
      if (n == 0 || e > maxE) maxE = e
      n++
      sumT += t
      printf "  rank %s time %s err %s\n", $1, $8, $9
    }
    END {
      if (n == 0) print "  NO DATA"
      else printf "  n=%d max_ms=%.4f mean_ms=%.4f max_err=%.4f\n", n, maxT, sumT / n, maxE
    }
  ' "$log" | tee -a "$OUT/summary.txt"
}

run_case keep_g8 8 0
run_case replica_g8 8 1
run_case keep_g4 4 0
run_case replica_g4 4 1
echo DONE | tee -a "$OUT/summary.txt"
