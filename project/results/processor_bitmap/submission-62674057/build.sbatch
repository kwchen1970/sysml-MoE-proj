#!/bin/bash
#SBATCH --job-name=moe-bitmap-build
#SBATCH -C gpu&hbm40g
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH -t 00:45:00
#SBATCH --output=bitmap-build-%j.log
set -eo pipefail
cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
source project/scripts/expert_granularity/env.sh
for mode in perf profile causal; do
  for variant in baseline bitmap; do
    bitmap=OFF;profile=OFF;causal=OFF
    [[ "$variant" == bitmap ]] && bitmap=ON
    [[ "$mode" == profile ]] && profile=ON
    [[ "$mode" == causal ]] && causal=ON
    dir="csrc/cmake-build-bitmap-$variant-$mode"
    cmake -S csrc -B "$dir" -DCMAKE_BUILD_TYPE=Release -DFLASHMOE_TEST_BM=128 \
      -DFLASHMOE_PROCESSOR_BITMAP="$bitmap" -DFLASHMOE_SELECTION_PROFILE="$profile" \
      -DFLASHMOE_PROJECT_TRACE=OFF -DFLASHMOE_SCHED_TRACE="$causal"
    cmake --build "$dir" --target testFlashMoE --parallel 8
  done
done
cmake --build csrc/cmake-build-bitmap-bitmap-perf --target testProcessorAvailability --parallel 8
