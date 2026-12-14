#!/bin/bash
#SBATCH --job-name=bitmap-replay-perf-build
#SBATCH -C gpu&hbm40g
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH -t 00:25:00
#SBATCH --output=bitmap-replay-perf-build-%j.log
set -eo pipefail
cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
source project/scripts/expert_granularity/env.sh
ARCHIVE="$PWD/project/results/processor_bitmap/replay/build-${SLURM_JOB_ID}"
mkdir -p "$ARCHIVE"
for mode in perf profile; do
 for variant in baseline bitmap; do
  bitmap=OFF;profile=OFF
  [[ "$variant" == bitmap ]] && bitmap=ON
  [[ "$mode" == profile ]] && profile=ON
  dir="csrc/cmake-build-bitmap-$variant-$mode"
  if [[ -f "$dir/testFlashMoE" ]]; then
  cp "$dir/testFlashMoE" "$ARCHIVE/previous-${variant}-${mode:-causal}-testFlashMoE"
  cp "$dir/CMakeCache.txt" "$ARCHIVE/previous-${variant}-${mode:-causal}-CMakeCache.txt"
 fi
 cmake -S csrc -B "$dir" -DCMAKE_BUILD_TYPE=Release -DFLASHMOE_TEST_BM=128 \
    -DFLASHMOE_PROCESSOR_BITMAP="$bitmap" -DFLASHMOE_SELECTION_PROFILE="$profile" \
    -DFLASHMOE_PROJECT_TRACE=OFF -DFLASHMOE_SCHED_TRACE=OFF
  cmake --build "$dir" --target testFlashMoE --parallel 8
 done
done
