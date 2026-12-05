#!/bin/bash
#SBATCH --job-name=moe-causal-build
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -t 00:30:00
#SBATCH --output=causal-build-%j.log
set -eo pipefail
cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
source project/scripts/expert_granularity/env.sh
for mode in baseline trace; do
  enabled=OFF
  if [[ "$mode" == trace ]]; then enabled=ON; fi
  cmake -S csrc -B "csrc/cmake-build-scheduler-$mode" -DCMAKE_BUILD_TYPE=Release \
    -DFLASHMOE_TEST_BM=128 -DFLASHMOE_PROJECT_TRACE=OFF -DFLASHMOE_SCHED_TRACE="$enabled"
  cmake --build "csrc/cmake-build-scheduler-$mode" --target testFlashMoE --parallel 8
done
