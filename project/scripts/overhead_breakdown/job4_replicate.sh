#!/bin/bash
set -o pipefail
W=$PSCRATCH/moe_work
source $PSCRATCH/moe_env.sh
RUN=$W/src/main/project/scripts/expert_granularity/run.py
echo "=== $(date +%T) job4 replicate"
for v in base fuse5; do for mode in trace release; do
  out=$W/runs_rep/$v-k2-$mode; extra=""; [[ $mode == trace ]] && extra=--device-trace
  ( cd $W/src/$v && source project/scripts/expert_granularity/env.sh >/dev/null 2>&1 &&
    python3 $RUN --binary csrc/cmake-build-$mode/testFlashMoE $extra --top-k 2 --gpus 4 \
      --experts 16 32 64 128 --repetitions 5 --output $out ) > $W/logs/rep-$v-k2-$mode.log 2>&1 \
    && echo "OK   rep $v k=2 $mode" || echo "FAIL rep $v k=2 $mode"
done; done
echo "=== $(date +%T) job4 done"
