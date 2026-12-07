#!/bin/bash
# Job 1 (1 node): (a) bisect which commit between 2e577e9 and 148f1e6 breaks 4-GPU correctness;
# (b) 2-GPU correctness of main, alyssa-hotpair control and fuse5 (the poster's affinity numbers use 2 GPUs);
# (c) replicate base vs fuse5 at top-2 on 4 GPUs (traced + untraced) on a different node, E = 16/32/64/128.
set -o pipefail
W=$PSCRATCH/moe_work
source $PSCRATCH/moe_env.sh
echo "=== $(date +%T) job1 on $(hostname)"

# (a) bisect
REPO=$PSCRATCH/sysml-MoE-proj
[[ -d $W/src/bisect ]] || git -C $REPO worktree add -q --detach $W/src/bisect 148f1e6
cd $W/src/bisect && git bisect reset -q 2>/dev/null; git checkout -q --detach 148f1e6
git bisect start 148f1e6 2e577e9 > /dev/null
git bisect run bash $W/overnight/bisect_test.sh > $W/logs/bisect/run.log 2>&1
git bisect log > $W/logs/bisect/bisect.log
grep -E "is the first bad commit" -A 8 $W/logs/bisect/run.log | head -12
git bisect reset -q
echo "=== $(date +%T) bisect done"

# (b) 2-GPU correctness
two_gpu() {  # name binary
  for k in 2 6; do
    out=$W/logs/twogpu-$1-k$k.out
    ( cd $W/src/main && source project/scripts/expert_granularity/env.sh >/dev/null 2>&1 &&
      timeout 300 srun --nodes=1 --ntasks=2 --gpus-per-node=4 --gpu-bind=none --kill-on-bad-exit=1 \
        $2 4096 2048 1408 16 $k 8 128 128 ) > $out 2>&1
    echo "2GPU $1 k=$k: $(awk -F, '$1 ~ /^[0-9]+$/ {gsub(/ /,""); printf "rank%s %sms err%s%%  ", $1, $8, $9}' $out)"
  done
}
two_gpu main $W/src/main/csrc/cmake-build-release/testFlashMoE
two_gpu fuse5 $W/src/fuse5/csrc/cmake-build-release/testFlashMoE
[[ -x $W/src/hotpair/ctrl/testFlashMoE ]] && two_gpu hotpair-ctrl $W/src/hotpair/ctrl/testFlashMoE
echo "=== $(date +%T) 2-GPU checks done"

# (c) replication on this node
RUN=$W/src/main/project/scripts/expert_granularity/run.py
for v in base fuse5; do
  for mode in trace release; do
    out=$W/runs_rep/$v-k2-$mode
    extra=""; [[ $mode == trace ]] && extra=--device-trace
    [[ -e $out ]] && continue
    ( cd $W/src/$v && source project/scripts/expert_granularity/env.sh >/dev/null 2>&1 &&
      python3 $RUN --binary csrc/cmake-build-$mode/testFlashMoE $extra --top-k 2 --gpus 4 \
        --experts 16 32 64 128 --repetitions 5 --output $out ) > $W/logs/rep-$v-k2-$mode.log 2>&1 \
      && echo "OK   rep $v k=2 $mode" || echo "FAIL rep $v k=2 $mode"
  done
done
echo "=== $(date +%T) job1 done"
