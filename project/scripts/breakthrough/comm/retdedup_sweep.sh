#!/bin/bash
#SBATCH -c 32
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH --export=ALL
# Paired FUSE5 vs retdedup (BT_RETURN_DEDUP=1) timing.
# Primary: CASES="g8:4096:32 g8:8192:32 g8:16384:32" or "g16:4096:32"
# Smoke:   CASES="g1:4096:32 g4:4096:32"
set -uo pipefail
BT=/pscratch/sd/r/rmf253/moe-exp/bt
OUT=$BT/comm/out/retdedup-${SLURM_JOB_ID}
mkdir -p "$OUT"
source "${ENV_SH:-$BT/broker/repo/project/scripts/env.sh}"
module load libfabric/1.20.1 2>/dev/null || true
export NVSHMEM_REMOTE_TRANSPORT=libfabric NVSHMEM_LIBFABRIC_PROVIDER=cxi FI_CXI_DISABLE_HOST_REGISTER=1
REPS=${REPS:-5}
STEP_TIMEOUT=${STEP_TIMEOUT:-180}
KEEP=${KEEP_BIN:-$BT/keep/testFlashMoE.fuse5.keep}
CAND=${CAND_BIN:-$BT/comm/bins/testFlashMoE.retdedup1}
CASES=${CASES:-"g8:4096:32 g8:8192:32 g8:16384:32"}
declare -a NAMES=(fuse5 retdedup)
declare -A BIN=([fuse5]="$KEEP" [retdedup]="$CAND")
echo "RETDEDUP_SWEEP job=$SLURM_JOB_ID keep=$KEEP cand=$CAND cases=$CASES reps=$REPS step_timeout=$STEP_TIMEOUT"
sha256sum "$KEEP" "$CAND" | sed 's/^/BINSHA /'
date -Is | sed 's/^/START /'
for c in $CASES; do
  IFS=: read -r g S E <<<"$c"
  ng=${g#g}; nodes=$(( (ng + 3) / 4 ))
  [[ $nodes -lt 1 ]] && nodes=1
  for r in $(seq 1 "$REPS"); do
    n=${#NAMES[@]}; off=$(( (r-1) % n ))
    for i in $(seq 0 $((n-1))); do
      v=${NAMES[$(( (i+off) % n ))]}
      log=$OUT/${v}_${g}_S${S}_E${E}_r${r}.log
      env_extra=()
      if [[ $v == retdedup ]]; then
        env_extra+=(BT_RETURN_DEDUP=1)
      fi
      echo "STEP_BEGIN $v $c r$r $(date -Is)"
      # g1 uses single process without multi-node fabric constraints
      if [[ $ng -eq 1 ]]; then
        timeout --signal=TERM "$STEP_TIMEOUT" srun --overlap --mpi=cray_shasta -N 1 -n 1 \
          --ntasks-per-node=1 --gpus-per-node=1 --gpu-bind=none -c 8 \
          env CUDA_VISIBLE_DEVICES=0 "${env_extra[@]}" "${BIN[$v]}" "$S" 2048 2048 "$E" 2 0 1 4 \
          > "$log" 2>&1 || echo "STEP_TIMEOUT_OR_FAIL $v $c r$r rc=$?"
      else
        timeout --signal=TERM "$STEP_TIMEOUT" srun --overlap --mpi=cray_shasta -N "$nodes" -n "$ng" \
          --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none -c 8 \
          env CUDA_VISIBLE_DEVICES=0,1,2,3 "${env_extra[@]}" "${BIN[$v]}" "$S" 2048 2048 "$E" 2 0 1 4 \
          > "$log" 2>&1 || echo "STEP_TIMEOUT_OR_FAIL $v $c r$r rc=$?"
      fi
      echo "STEP_END $v $c r$r $(date -Is) bytes=$(wc -c <"$log" 2>/dev/null || echo 0)"
      awk -F', *' -v v="$v" -v c="$c" -v r="$r" \
        '$1 ~ /^[0-9]+$/ && $2 ~ /^(bf16|fp16|fp32|float)/ {
           n++; s+=$8; if ($9+0>e) e=$9+0
         }
         END {
           if (n) printf "RET,%s,%s,r%d,lat_ms=%.4f,err=%.3f,ranks=%d\n", v,c,r,s/n,e,n;
           else print "RET_FAIL," v "," c "," r
         }' "$log"
    done
  done
done
echo DONE
date -Is | sed 's/^/FINISH /'
