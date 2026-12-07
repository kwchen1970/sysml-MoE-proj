#!/bin/bash
#SBATCH -J moe-trace3
#SBATCH -A m4999
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 03:00:00
#SBATCH -o logs/trace-%j.log
# Granularity setup: S=4096/GPU, H=2048, I=1408, bM=128, E in {16,64,128}, 1 and 4 GPUs, 5 repetitions.
# For each version: one traced capture per invocation (trace build) and an untraced timing run (release build).
# All versions use main's run.py (same logic; adds --top-k); cwd = the version, so metadata records its revision.
set -o pipefail
W=$PSCRATCH/moe_work
source $PSCRATCH/moe_env.sh
RUN=$W/src/main/project/scripts/expert_granularity/run.py
step() {  # version k mode
  local v=$1 k=$2 mode=$3 out=$W/runs/$1-k$2-$3 extra=""
  [[ $mode == trace ]] && extra=--device-trace
  [[ -e $out ]] && { echo "SKIP $out exists"; return 0; }
  echo "=== $(date +%T) $v k=$k $mode"
  ( cd $W/src/$v && source project/scripts/expert_granularity/env.sh && \
    python3 $RUN --binary csrc/cmake-build-$mode/testFlashMoE $extra --top-k $k \
      --gpus 1 4 --experts 16 64 128 --repetitions 5 --output $out ) > $W/logs/run-$v-k$k-$mode.log 2>&1 \
    && echo "OK   $v k=$k $mode" || echo "FAIL $v k=$k $mode (see logs/run-$v-k$k-$mode.log)"
}
# Priority order: traced runs first, then untraced timing, top-6 before top-2.
for k in 6 2; do for mode in trace release; do for v in base main fuse5; do step $v $k $mode; done; done; done
echo "=== $(date +%T) done"
