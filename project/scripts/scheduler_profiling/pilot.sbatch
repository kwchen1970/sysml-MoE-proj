#!/bin/bash
#SBATCH --job-name=moe-causal-pilot
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -t 00:15:00
#SBATCH --output=causal-pilot-%j.log
set -eo pipefail
cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
source project/scripts/expert_granularity/env.sh
export PATH="/global/homes/k/kc994/.conda/envs/sysml/bin:$PATH"
OUT="${OUT:-${SCRATCH:?}/moe/scheduler_profiling/pilot-${SLURM_JOB_ID}}"
# Separate directories; neither existing benchmark binaries nor results overwritten.
python3 project/scripts/expert_granularity/run.py --gpus 1 --experts 64 128 \
  --top-k 6 --repetitions 2 --binary csrc/cmake-build-scheduler-baseline/testFlashMoE --output "$OUT/baseline"
python3 project/scripts/expert_granularity/run.py --gpus 1 --experts 64 128 \
  --top-k 6 --repetitions 2 --binary csrc/cmake-build-scheduler-trace/testFlashMoE --causal-trace --output "$OUT/trace"
python3 project/analysis/scheduler_profiling/analyze_causal.py "$OUT/trace" --output "$OUT/analysis"
echo "Pilot outputs: $OUT"
