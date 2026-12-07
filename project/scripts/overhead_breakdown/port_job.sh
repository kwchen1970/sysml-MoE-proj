#!/bin/bash
# FUSE5 + ported scheduler changes (bitmap, hotpair + empty-dispatch). One interactive GPU node.
# Stages: build -> correctness (1/2/4 GPUs) -> traces (non-task share) -> interleaved latency A/B.
# Launch: salloc -N 1 -C gpu -q interactive -t 03:00:00 --gpus-per-node=4 -A m4999 bash port_job.sh
set -o pipefail
W=${W:-$PSCRATCH/moe_work}
source ${MOE_ENV:-$PSCRATCH/moe_env.sh}
REPO=${REPO:-$PSCRATCH/sysml-MoE-proj}
P=$W/src/port
OUT=$W/runs_port
BIN=$W/port/bin
LAUNCH=$W/src/main/project/scripts/expert_granularity/launch_single_node.sh
RUN=$W/src/main/project/scripts/expert_granularity/run.py
SR="srun --overlap -N 1 -n 1 -c 64 --gpus-per-node=4 --gpu-bind=none"
BUDGET=${BUDGET:-9600}   # stop starting A/B rounds after this many seconds (job limit 3 h)
mkdir -p $OUT $BIN $W/logs
echo "=== $(date +%T) port job on $SLURM_JOB_NODELIST"

# ---- source tree --------------------------------------------------------------------------
if [[ ! -d $P ]]; then
  git -C $REPO worktree add -q --detach $P b4aae87 || exit 1
  git -C $P apply $W/port/0001-*.patch $W/port/0002-*.patch || { echo "PATCH FAILED"; exit 1; }
  cp -r $W/src/fuse5/csrc/cmake/cache $P/csrc/cmake/
fi
git -C $P status --short
cd $P && source project/scripts/expert_granularity/env.sh >/dev/null 2>&1

# ---- builds ----------------------------------------------------------------------------------
declare -A FL=(
  [ctrl]=""
  [affinity]="-DFLASHMOE_HOTPAIR=ON -DFLASHMOE_EMPTY_DISPATCH=ON"
  [bitmap]="-DFLASHMOE_PROCESSOR_BITMAP=ON"
  [all]="-DFLASHMOE_PROCESSOR_BITMAP=ON -DFLASHMOE_HOTPAIR=ON -DFLASHMOE_EMPTY_DISPATCH=ON")
BUILDS="ctrl:release affinity:release bitmap:release all:release ctrl:trace all:trace"
for b in $BUILDS; do
  v=${b%%:*}; m=${b##*:}
  [[ -x $BIN/$v-$m/testFlashMoE ]] && continue
  extra=""; [[ $m == trace ]] && extra="-DFLASHMOE_PROJECT_TRACE=ON"
  ( $SR cmake -S csrc -B csrc/cmake-build-$v-$m -DCMAKE_BUILD_TYPE=Release ${FL[$v]} $extra &&
    $SR cmake --build csrc/cmake-build-$v-$m --target testFlashMoE --parallel 20 &&
    mkdir -p $BIN/$v-$m && cp csrc/cmake-build-$v-$m/testFlashMoE $BIN/$v-$m/ ) > $W/logs/port-build-$v-$m.log 2>&1 &
done
wait
for b in $BUILDS; do
  v=${b%%:*}; m=${b##*:}
  [[ -x $BIN/$v-$m/testFlashMoE ]] && echo "BUILD OK   $v-$m" || echo "BUILD FAIL $v-$m"
done
mkdir -p $BIN/fuse5-release && cp $W/src/fuse5/csrc/cmake-build-release/testFlashMoE $BIN/fuse5-release/
echo "=== $(date +%T) builds done"

# one launch: prints "max_ms max_err nrows"
one() {  # ngpu binary E k   (the team launcher supports only 1 or 4 GPUs; 2 GPUs uses srun directly)
  if [[ $1 == 2 ]]; then
    timeout 300 srun --nodes=1 --ntasks=2 --gpus-per-node=4 --gpu-bind=none --kill-on-bad-exit=1 \
      $2 4096 2048 1408 $3 $4 8 128 128 2>/dev/null
  else
    timeout 300 bash $LAUNCH $1 $2 4096 2048 1408 $3 $4 8 128 128 2>/dev/null
  fi |
    awk -F, '$1 ~ /^ *[0-9]+$/ {gsub(/ /,""); if ($8+0 > t) t = $8+0; if ($9+0 > e) e = $9+0; n++}
             END {printf "%.6f %.6f %d\n", t, e, n}'
}

# ---- correctness -----------------------------------------------------------------------------
C=$OUT/correctness.csv
[[ -f $C ]] || echo "variant,ngpu,k,E,time_ms,error_pct,ranks" > $C
VARS=""
for v in fuse5 ctrl affinity bitmap all; do
  [[ -x $BIN/$v-release/testFlashMoE ]] || continue
  ok=1
  for cfg in "1 2 16" "1 6 16" "2 2 16" "2 6 16" "4 2 16" "4 6 16" "4 2 128"; do
    set -- $cfg
    read t e n <<<"$(one $1 $BIN/$v-release/testFlashMoE $3 $2)"
    echo "$v,$1,$2,$3,$t,$e,$n" >> $C
    awk -v e=$e -v n=$n -v g=$1 'BEGIN {exit !(n == g && e < 1.0)}' || ok=0
  done
  [[ $ok == 1 ]] && { VARS="$VARS $v"; echo "CORRECT    $v"; } || echo "WRONG/FAIL $v (see $C)"
done
echo "=== $(date +%T) correctness done; A/B variants:$VARS"

# ---- traces: non-task share, ctrl vs all (top-2, 1 and 4 GPUs) ----------------------------------
for v in ctrl all; do
  d=$OUT/port$v-k2-trace
  [[ -e $d ]] && continue
  [[ " $VARS " == *" $v "* ]] || continue
  python3 $RUN --binary $BIN/$v-trace/testFlashMoE --device-trace --top-k 2 --gpus 1 4 \
    --experts 16 64 128 --repetitions 5 --output $d > $W/logs/port-trace-$v.log 2>&1 \
    && echo "TRACE OK   $v" || echo "TRACE FAIL $v"
done
python3 $W/coord_split.py $OUT $W/src/main/project/analysis/expert_granularity > $W/logs/port-coord.log 2>&1 \
  && cat $W/logs/port-coord.log
echo "=== $(date +%T) traces done"

# ---- interleaved latency A/B ---------------------------------------------------------------------
AB=$OUT/ab.csv
[[ -f $AB ]] || echo "round,variant,ngpu,k,E,time_ms,error_pct,ranks" > $AB
CFGS=("1 2 16" "1 2 64" "1 2 128" "1 6 16" "1 6 128" "4 2 16" "4 2 64" "4 2 128" "4 6 128")
for round in $(seq 1 8); do
  if (( SECONDS > BUDGET )); then echo "budget reached before round $round"; break; fi
  for cfg in "${CFGS[@]}"; do
    set -- $cfg
    for v in $(printf "%s\n" $VARS | shuf); do
      read t e n <<<"$(one $1 $BIN/$v-release/testFlashMoE $3 $2)"
      echo "$round,$v,$1,$2,$3,$t,$e,$n" >> $AB
    done
  done
  echo "round $round done $(date +%T)"
done
echo "=== $(date +%T) port job done"
