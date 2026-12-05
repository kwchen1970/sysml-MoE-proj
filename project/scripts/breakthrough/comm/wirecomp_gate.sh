#!/bin/bash
#SBATCH -c 32
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH --export=ALL
# Correctness smoke: g1 and g4 (NVLink / single-node — wire path idle; err must be ~0).
set -uo pipefail
BT=/pscratch/sd/r/rmf253/moe-exp/bt
OUT=$BT/comm/out/wirecomp-gate-${SLURM_JOB_ID}
mkdir -p "$OUT"
source "${ENV_SH:-$BT/broker/repo/project/scripts/env.sh}"
module load libfabric/1.20.1 2>/dev/null || true
export NVSHMEM_REMOTE_TRANSPORT=libfabric NVSHMEM_LIBFABRIC_PROVIDER=cxi FI_CXI_DISABLE_HOST_REGISTER=1
CAND=${CAND_BIN:-$BT/comm/bins/testFlashMoE.wirecomp1}
echo "WIRECOMP_GATE job=$SLURM_JOB_ID cand=$CAND"
for c in g1:4096:32 g4:4096:32; do
  IFS=: read -r g S E <<<"$c"
  ng=${g#g}; nodes=$(( (ng+3)/4 ))
  log=$OUT/${g}_S${S}_E${E}.log
  timeout --signal=TERM 180 srun --overlap --mpi=cray_shasta -N "$nodes" -n "$ng" \
    --ntasks-per-node=$(( ng < 4 ? ng : 4 )) --gpus-per-node=$(( ng < 4 ? ng : 4 )) \
    --gpu-bind=none -c 8 \
    env CUDA_VISIBLE_DEVICES=0,1,2,3 "$CAND" "$S" 2048 2048 "$E" 2 0 1 2 \
    > "$log" 2>&1
  awk -F', *' -v c="$c" \
    '$1 ~ /^[0-9]+$/ && $2 ~ /^(bf16|fp16|fp32|float)/ {
       n++; s+=$8; if ($9>e) e=$9
     }
     END {
       if (n) printf "GATE,%s,lat_ms=%.4f,err_max=%.3f,ranks=%d\n", c,s/n,e,n;
       else print "GATE_FAIL," c
     }' "$log"
done
echo DONE
