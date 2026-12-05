#!/bin/bash
#SBATCH --job-name=moe-bitmap-pilot
#SBATCH -C gpu&hbm40g
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH -t 00:25:00
#SBATCH --output=bitmap-pilot-%j.log
set -eo pipefail
cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
source project/scripts/expert_granularity/env.sh
export PATH="/global/homes/k/kc994/.conda/envs/sysml/bin:$PATH"
# No build, download, dependency installation or larger follow-up submission.
srun --ntasks=1 --gpus-per-task=1 --gpu-bind=closest --time=00:03:00 --kill-on-bad-exit=1 \
  csrc/cmake-build-bitmap-bitmap-perf/testProcessorAvailability
OUT="${OUT:-$PWD/project/results/processor_bitmap/raw/pilot-${SLURM_JOB_ID}}"
python3 project/scripts/processor_bitmap/run.py --output "$OUT" "$@"
python3 project/analysis/processor_bitmap/analyze.py "$OUT" --output "$OUT/figures"
echo "Outputs: $OUT"
