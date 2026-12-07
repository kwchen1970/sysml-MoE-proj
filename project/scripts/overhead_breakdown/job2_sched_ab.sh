#!/bin/bash
# Job 2 (1 node): A/B of the team's scheduler changes on 1 GPU, where main is correct.
# Variants are built from alyssa-hotpair (= main + Alyssa's scheduler options):
#   ctrl     FLASHMOE_AFFINITY_TRIAL=0 (her corrected control)
#   dispatch FLASHMOE_AFFINITY_TRIAL=2 (empty-dispatch vote)
#   hotpair  FLASHMOE_AFFINITY_TRIAL=3
#   early    FLASHMOE_AFFINITY_TRIAL=5
#   bitmap   FLASHMOE_AFFINITY_TRIAL=0 + FLASHMOE_PROCESSOR_BITMAP=ON (Kathy's processor bitmap)
# Interleaved: each round runs every variant once per config in a fresh random order.
set -o pipefail
W=$PSCRATCH/moe_work
source $PSCRATCH/moe_env.sh
REPO=$PSCRATCH/sysml-MoE-proj
H=$W/src/hotpair
echo "=== $(date +%T) job2 on $(hostname)"
[[ -d $H/repo ]] || { mkdir -p $H; git -C $REPO worktree add -q --detach $H/repo origin/alyssa-hotpair; }
cd $H/repo && source project/scripts/expert_granularity/env.sh >/dev/null 2>&1
declare -A FLAGS=([ctrl]="-DFLASHMOE_AFFINITY_TRIAL=0" [dispatch]="-DFLASHMOE_AFFINITY_TRIAL=2"
  [hotpair]="-DFLASHMOE_AFFINITY_TRIAL=3" [early]="-DFLASHMOE_AFFINITY_TRIAL=5"
  [bitmap]="-DFLASHMOE_AFFINITY_TRIAL=0 -DFLASHMOE_PROCESSOR_BITMAP=ON")
VARS="ctrl dispatch hotpair early bitmap"
for v in $VARS; do [[ -x $H/$v/testFlashMoE ]] && continue
  ( srun --overlap -N 1 -n 1 -c 64 --gpus-per-node=4 --gpu-bind=none cmake -S csrc -B csrc/cmake-build-$v -DCMAKE_BUILD_TYPE=Release ${FLAGS[$v]} &&
    srun --overlap -N 1 -n 1 -c 64 --gpus-per-node=4 --gpu-bind=none cmake --build csrc/cmake-build-$v --target testFlashMoE --parallel 24 &&
    mkdir -p $H/$v && cp csrc/cmake-build-$v/testFlashMoE $H/$v/ ) > $W/logs/build-hotpair-$v.log 2>&1 &
done
wait
ok=""
for v in $VARS; do
  if [[ -x $H/$v/testFlashMoE ]]; then echo "BUILD OK   $v"; ok="$ok $v"; else echo "BUILD FAIL $v"; fi
done
[[ -z $ok ]] && exit 1
OUT=$W/runs_ab/sched_ab.csv
mkdir -p $W/runs_ab
[[ -f $OUT ]] || echo "round,variant,k,E,time_ms,error_pct" > $OUT
LAUNCH=$W/src/main/project/scripts/expert_granularity/launch_single_node.sh
for round in $(seq 1 8); do
  for cfg in "2 16" "2 64" "2 128" "6 16" "6 128"; do
    set -- $cfg
    for v in $(printf "%s\n" $ok | shuf); do
      line=$(timeout 300 bash $LAUNCH 1 $H/$v/testFlashMoE 4096 2048 1408 $2 $1 8 128 128 2>/dev/null | grep -E '^0,' | head -1)
      t=$(cut -d, -f8 <<<"$line" | tr -d ' '); e=$(cut -d, -f9 <<<"$line" | tr -d ' ')
      echo "$round,$v,$1,$2,${t:-NA},${e:-NA}" >> $OUT
    done
  done
  echo "round $round done $(date +%T)"
done
echo "=== $(date +%T) job2 done"
