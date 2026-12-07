#!/bin/bash
# git bisect run helper: exit 0 = good (correct on 4 GPUs), 1 = bad (wrong output), 125 = skip (no build).
# Runs inside $W/src/bisect at the commit under test, inside a GPU allocation.
W=$PSCRATCH/moe_work
LAUNCH=$W/src/main/project/scripts/expert_granularity/launch_single_node.sh
rev=$(git rev-parse --short HEAD)
log=$W/logs/bisect/$rev
mkdir -p $W/logs/bisect
source project/scripts/expert_granularity/env.sh >/dev/null 2>&1 || source $W/src/main/project/scripts/expert_granularity/env.sh >/dev/null 2>&1
if ! { srun --overlap -N 1 -n 1 -c 64 --gpus-per-node=4 --gpu-bind=none cmake -S csrc -B csrc/cmake-build-bisect -DCMAKE_BUILD_TYPE=Release > $log.build 2>&1 &&
       srun --overlap -N 1 -n 1 -c 64 --gpus-per-node=4 --gpu-bind=none cmake --build csrc/cmake-build-bisect --target testFlashMoE --parallel 32 >> $log.build 2>&1; }; then
  echo "$rev SKIP (build failed)" | tee -a $W/logs/bisect/summary.txt
  exit 125
fi
worst=0
for k in 2 6; do
  timeout 300 bash $LAUNCH 4 csrc/cmake-build-bisect/testFlashMoE 4096 2048 1408 16 $k 8 128 128 > $log.k$k.out 2>&1
  rc=$?
  err=$(awk -F, '$1 ~ /^[0-9]+$/ {gsub(/ /,"",$9); if ($9+0 > m) m = $9+0} END {print m+0}' $log.k$k.out)
  rows=$(grep -cE '^[0-9]+,' $log.k$k.out)
  if [[ $rc -ne 0 || $rows -ne 4 ]]; then
    echo "$rev SKIP (run failed rc=$rc rows=$rows k=$k)" | tee -a $W/logs/bisect/summary.txt
    exit 125
  fi
  worst=$(awk -v a=$worst -v b=$err 'BEGIN {print (b > a) ? b : a}')
done
if awk -v e=$worst 'BEGIN {exit !(e > 1.0)}'; then
  echo "$rev BAD  worst error ${worst}%  $(git log -1 --format=%s)" | tee -a $W/logs/bisect/summary.txt
  exit 1
fi
echo "$rev GOOD worst error ${worst}%  $(git log -1 --format=%s)" | tee -a $W/logs/bisect/summary.txt
exit 0
