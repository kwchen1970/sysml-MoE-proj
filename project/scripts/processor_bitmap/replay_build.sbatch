#!/bin/bash
#SBATCH --job-name=bitmap-replay-build
#SBATCH -C gpu&hbm40g
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH -t 00:15:00
#SBATCH --output=bitmap-replay-build-%j.log
set -eo pipefail
cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
source project/scripts/expert_granularity/env.sh
ARCHIVE="$PWD/project/results/processor_bitmap/replay/build-${SLURM_JOB_ID}"
mkdir -p "$ARCHIVE"
# Reuse previous dependency/build caches; rebuild just two validation binaries.
for variant in baseline bitmap; do
 bitmap=OFF;[[ "$variant" == bitmap ]] && bitmap=ON
 dir="csrc/cmake-build-bitmap-$variant-causal"
 if [[ -f "$dir/testFlashMoE" ]]; then
  cp "$dir/testFlashMoE" "$ARCHIVE/previous-${variant}-causal-testFlashMoE"
  cp "$dir/CMakeCache.txt" "$ARCHIVE/previous-${variant}-causal-CMakeCache.txt"
 fi
 cmake -S csrc -B "$dir" -DCMAKE_BUILD_TYPE=Release -DFLASHMOE_TEST_BM=128 \
   -DFLASHMOE_PROCESSOR_BITMAP="$bitmap" -DFLASHMOE_PROJECT_TRACE=OFF \
   -DFLASHMOE_SCHED_TRACE=ON -DFLASHMOE_SELECTION_PROFILE=OFF
 cmake --build "$dir" --target testFlashMoE --parallel 8
done
# Unchanged stress binary can be reused; rebuild target only if it is absent.
if [[ ! -x csrc/cmake-build-bitmap-bitmap-perf/testProcessorAvailability ]]; then
 cmake --build csrc/cmake-build-bitmap-bitmap-perf --target testProcessorAvailability --parallel 8
fi
