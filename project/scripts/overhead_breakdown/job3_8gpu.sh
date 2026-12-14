#!/bin/bash
# Job 3 (2 nodes, 8 GPUs): base vs fuse5 at top-2, traced (one post-timing launch) + timing, E = 16/64/128, 3 reps.
# Multi-node launch follows the team's bench_lib.sh (libfabric cxi, every rank sees all local GPUs).
set -o pipefail
W=$PSCRATCH/moe_work
source $PSCRATCH/moe_env.sh
cd $W/src/main && source project/scripts/expert_granularity/env.sh >/dev/null 2>&1
export NVSHMEM_REMOTE_TRANSPORT=libfabric NVSHMEM_LIBFABRIC_PROVIDER=cxi FI_CXI_DISABLE_HOST_REGISTER=1
echo "=== $(date +%T) job3 on $SLURM_JOB_NODELIST ($(module list 2>&1 | grep -o 'libfabric/[0-9.]*'))"
for v in base fuse5; do
  for mode in trace release; do
    out=$W/runs_8gpu/$v-k2-$mode; mkdir -p $out
    inv=0
    for rep in 1 2 3; do
      for E in 16 64 128; do
        env_extra=""
        [[ $mode == trace ]] && env_extra="FLASHMOE_TRACE_PREFIX=$out/events-$(printf %03d $inv) FLASHMOE_TRACE_RUN_ID=8gpu-$v FLASHMOE_TRACE_INVOCATION=$inv"
        timeout 300 srun --overlap --mpi=cray_shasta -N 2 -n 8 --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none -c 8 \
          env CUDA_VISIBLE_DEVICES=0,1,2,3 $env_extra \
          $W/src/$v/csrc/cmake-build-$mode/testFlashMoE 4096 2048 1408 $E 2 8 128 128 > $out/$(printf %03d $inv).out 2>&1
        rc=$?
        echo "$v $mode rep$rep E=$E rc=$rc $(awk -F, '$1 ~ /^[0-9]+$/ {gsub(/ /,""); if ($8+0 > t) t = $8+0; if ($9+0 > e) e = $9+0; n++} END {printf "ranks=%d max_ms=%.3f max_err=%.3f%%", n, t, e}' $out/$(printf %03d $inv).out)"
        inv=$((inv + 1))
      done
    done
    if [[ $mode == trace ]]; then  # merge rank CSVs into one events.csv for the analysis scripts
      f=$(ls $out/events-*.csv 2>/dev/null | head -1)
      [[ -n $f ]] && { head -1 $f > $out/events.csv; for g in $out/events-*.csv; do tail -n +2 $g >> $out/events.csv; done; }
    fi
  done
done
echo "=== $(date +%T) job3 done"
