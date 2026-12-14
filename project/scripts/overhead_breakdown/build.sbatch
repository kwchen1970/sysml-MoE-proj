#!/bin/bash
#SBATCH -J moe-build3
#SBATCH -A m4999
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -t 00:50:00
#SBATCH -o logs/build-%j.log
# Builds release + trace testFlashMoE for three code versions: base (2e577e9, pre-optimization),
# main (148f1e6), fuse5 (b4aae87, the stack behind the poster speedup). Each version builds in parallel.
set -o pipefail
W=$PSCRATCH/moe_work
source $PSCRATCH/moe_env.sh
build() {
  local v=$1
  cd "$W/src/$v" && source project/scripts/expert_granularity/env.sh || return 1
  for MODE in release trace; do
    T=OFF; [[ $MODE == trace ]] && T=ON
    cmake -S csrc -B "csrc/cmake-build-$MODE" -DCMAKE_BUILD_TYPE=Release -DFLASHMOE_PROJECT_TRACE=$T || return 1
    cmake --build "csrc/cmake-build-$MODE" --target testFlashMoE --parallel 16 || return 1
  done
}
declare -A pid
for v in base main fuse5; do (build $v) > "$W/logs/build-$v.log" 2>&1 & pid[$v]=$!; done
fail=0
for v in base main fuse5; do
  if wait ${pid[$v]}; then echo "BUILD OK   $v"; else echo "BUILD FAIL $v (see logs/build-$v.log)"; fail=1; fi
done
ls -l $W/src/*/csrc/cmake-build-*/testFlashMoE
exit $fail
