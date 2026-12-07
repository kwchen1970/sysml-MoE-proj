#!/bin/bash
# Rebuild fuse5 trace binary (driver patched to v2 trace protocol) and rerun its two traced steps.
# Meant to run inside an allocation: salloc ... bash fuse5_rerun.sh. The allocation ends when this exits.
set -o pipefail
W=$PSCRATCH/moe_work
source $PSCRATCH/moe_env.sh
echo "=== $(date +%T) rebuild fuse5 trace"
( cd $W/src/fuse5 && source project/scripts/expert_granularity/env.sh && \
  cmake --build csrc/cmake-build-trace --target testFlashMoE --parallel 8 ) > $W/logs/build-fuse5-rerun.log 2>&1 \
  && echo "BUILD OK fuse5 trace" || { echo "BUILD FAIL fuse5 trace (see logs/build-fuse5-rerun.log)"; exit 1; }
RUN=$W/src/main/project/scripts/expert_granularity/run.py
for k in 6 2; do
  out=$W/runs/fuse5-k$k-trace
  [[ -d $out && ! -f $out/events.csv ]] && mv $out $W/runs/failed-fuse5-k$k-trace-$(date +%H%M%S)
  echo "=== $(date +%T) fuse5 k=$k trace"
  ( cd $W/src/fuse5 && source project/scripts/expert_granularity/env.sh && \
    python3 $RUN --binary csrc/cmake-build-trace/testFlashMoE --device-trace --top-k $k \
      --gpus 1 4 --experts 16 64 128 --repetitions 5 --output $out ) > $W/logs/run-fuse5-k$k-trace.log 2>&1 \
    && echo "OK   fuse5 k=$k trace" || echo "FAIL fuse5 k=$k trace (see logs/run-fuse5-k$k-trace.log)"
done
echo "=== $(date +%T) done"
