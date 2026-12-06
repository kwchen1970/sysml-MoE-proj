#!/bin/bash
#SBATCH --job-name=bitmap-followup-primary
#SBATCH -C gpu&hbm40g
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH --output=bitmap-followup-primary-%j.log
set -eo pipefail
cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
source project/scripts/expert_granularity/env.sh
export PATH="/global/homes/k/kc994/.conda/envs/sysml/bin:$PATH"
: "${QUOTA_REPORT:?Create and export a login-node quota preflight JSON before submission}"
export TMPDIR="${SCRATCH:?}/moe/processor_bitmap/temporary-${SLURM_JOB_ID}"
export CUDA_CACHE_PATH="$TMPDIR/cuda-cache"
mkdir -p "$CUDA_CACHE_PATH"
prior_args=()
if [[ -n "${PROFILE_JOB_ID:-}" ]]; then prior_args=(--prior-profile "$PROFILE_JOB_ID"); fi
python3 project/scripts/processor_bitmap/followup.py "${prior_args[@]}" --phase primary --repetitions 8 --budget-seconds 1590 \
 --criterion bf16-order --validation "$PWD/project/results/processor_bitmap/replay/validation-62708578" "$@"
