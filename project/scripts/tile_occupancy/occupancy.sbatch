#!/bin/bash
#SBATCH --job-name=moe-occupancy
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH -t 00:20:00
#SBATCH --output=occupancy-%j.log
set -eo pipefail
cd "${REPO:-${SLURM_SUBMIT_DIR}}"
source project/scripts/expert_granularity/env.sh
export PATH="/global/homes/k/kc994/.conda/envs/sysml/bin:$PATH"
BM="${BM:-128}"
case "$BM" in 64|128) ;; *) echo "BM must be 64 or 128" >&2; exit 2;; esac
BUILD="csrc/cmake-build-occupancy-bm$BM"
# Separate build preserves the existing baseline/trace executables.
srun --nodes=1 --ntasks=1 --cpus-per-task=8 --gpus-per-task=1 \
  cmake -S csrc -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DFLASHMOE_PROJECT_TRACE=ON -DFLASHMOE_TEST_BM="$BM"
srun --nodes=1 --ntasks=1 --cpus-per-task=8 --gpus-per-task=1 \
  cmake --build "$BUILD" --target testFlashMoE --parallel 8
python3 project/scripts/expert_granularity/run.py \
  --binary "$BUILD/testFlashMoE" --gpus 1 --experts 64 128 --repetitions 3 \
  --device-trace --tile-occupancy \
  --output "${OCCUPANCY_OUTPUT:-$SCRATCH/moe/tile_occupancy/$SLURM_JOB_ID}" "$@"
