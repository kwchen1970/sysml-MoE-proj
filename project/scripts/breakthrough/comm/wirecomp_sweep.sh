#!/bin/bash
#SBATCH -c 32
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH --export=ALL
# Paired keep (DEDUPF5E32) vs wirecomp timing. CASES="g8:4096:32 g8:16384:32 g16:4096:32" REPS=6
set -uo pipefail
BT=/pscratch/sd/r/rmf253/moe-exp/bt
OUT=$BT/comm/out/wirecomp-${SLURM_JOB_ID}
mkdir -p "$OUT"
source "${ENV_SH:-$BT/broker/repo/project/scripts/env.sh}"
module load libfabric/1.20.1 2>/dev/null || true
export NVSHMEM_REMOTE_TRANSPORT=libfabric NVSHMEM_LIBFABRIC_PROVIDER=cxi FI_CXI_DISABLE_HOST_REGISTER=1
REPS=${REPS:-6}
KEEP=${KEEP_BIN:-$BT/keep/testFlashMoE.dedupf5e32.keep}
CAND=${CAND_BIN:-$BT/comm/bins/testFlashMoE.wirecomp9}
CAND_NAME=${CAND_NAME:-wirecomp9}
CASES=${CASES:-"g8:4096:32 g8:16384:32"}
declare -a NAMES=(keep "$CAND_NAME")
declare -A BIN=([keep]="$KEEP" ["$CAND_NAME"]="$CAND")
echo "WIRECOMP_SWEEP job=$SLURM_JOB_ID keep=$KEEP cand=$CAND name=$CAND_NAME cases=$CASES reps=$REPS"
for c in $CASES; do
  IFS=: read -r g S E <<<"$c"
  ng=${g#g}; nodes=$((ng/4))
  for r in $(seq 1 "$REPS"); do
    n=${#NAMES[@]}; off=$(( (r-1) % n ))
    for i in $(seq 0 $((n-1))); do
      v=${NAMES[$(( (i+off) % n ))]}
      log=$OUT/${v}_${g}_S${S}_E${E}_r${r}.log
      timeout --signal=TERM 300 srun --overlap --mpi=cray_shasta -N "$nodes" -n "$ng" \
        --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none -c 8 \
        env CUDA_VISIBLE_DEVICES=0,1,2,3 "${BIN[$v]}" "$S" 2048 2048 "$E" 2 0 1 4 \
        > "$log" 2>&1
      awk -F', *' -v v="$v" -v c="$c" -v r="$r" \
        '$1 ~ /^[0-9]+$/ && $2 ~ /^(bf16|fp16|fp32|float)/ {
           n++; s+=$8; if ($9>e) e=$9
         }
         END {
           if (n) printf "WIRE,%s,%s,r%d,lat_ms=%.4f,err=%.3f,ranks=%d\n", v,c,r,s/n,e,n;
           else print "WIRE_FAIL," v "," c "," r
         }' "$log"
      if [[ "$v" != keep ]]; then
        awk -F, -v c="$c" -v r="$r" -v v="$v" '
          $1=="WIRE_BYTES" {
            split($2,a,"="); split($3,b,"="); split($4,p,"="); split($5,f,"="); split($6,ratio,"=");
            n++; pb+=p[2]; fb+=f[2]; if(ratio[2]+0>mr) mr=ratio[2]+0; np+=b[2];
          }
          END {
            if(n) printf "BYTES,%s,%s,r%d,ranks=%d,nPuts=%.0f,putBytes=%.0f,fullBytes=%.0f,ratio_max=%.4f\n", v,c,r,n,np/n,pb/n,fb/n,mr;
          }' "$log"
      fi
    done
  done
done
echo DONE
