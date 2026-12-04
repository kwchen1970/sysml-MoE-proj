#!/bin/bash
#SBATCH -c 32
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH --export=ALL
# BT-COMM-3: all-PE Slingshot throughput under NVSHMEM PE->NIC mapping variants (2 nodes, 8 PEs).
# Same env is applied to both EPI47F and PAPER_MN, so this is a launcher-level comparison only.
set -uo pipefail
BT=/pscratch/sd/r/rmf253/moe-exp/bt
OUT=$BT/comm/out/nic-${SLURM_JOB_ID}
mkdir -p "$OUT"
source "${ENV_SH:-$BT/broker/repo/project/scripts/env.sh}"
module load libfabric/1.20.1 2>/dev/null || true
PT=/global/common/software/nersc9/nvshmem/3.2.5-1-25.03/bin/perftest
EPI=$(. $BT/keep_bar.env 2>/dev/null; echo "${KEEP_BIN}")
PAP=${PAPER_MN_BIN:-/pscratch/sd/r/rmf253/moe-exp/ab/paper_mn/bins/testFlashMoE.paper_mn}
CAND=${CAND_BIN:-}
export NVSHMEM_REMOTE_TRANSPORT=libfabric NVSHMEM_LIBFABRIC_PROVIDER=cxi FI_CXI_DISABLE_HOST_REGISTER=1

{
  echo "== nvidia-smi topo"; nvidia-smi topo -m
  echo "== fi_info cxi"; fi_info -p cxi 2>&1 | grep -E "domain:|fabric:" | sort | uniq -c
  echo "== cxi sysfs"; ls /sys/class/cxi 2>&1
  echo "== numactl"; numactl -H 2>&1 | head -20
} > "$OUT/topo.txt" 2>&1

declare -A CFG
CFG[default]=""
CFG[nicmap]="NVSHMEM_ENABLE_NIC_PE_MAPPING=1"
CFG[hcapem_fwd]="NVSHMEM_ENABLE_NIC_PE_MAPPING=1 NVSHMEM_HCA_PE_MAPPING=cxi0:1:1,cxi1:1:1,cxi2:1:1,cxi3:1:1"
CFG[hcapem_rev]="NVSHMEM_ENABLE_NIC_PE_MAPPING=1 NVSHMEM_HCA_PE_MAPPING=cxi3:1:1,cxi2:1:1,cxi1:1:1,cxi0:1:1"
CFG[hcalist]="NVSHMEM_ENABLE_NIC_PE_MAPPING=1 NVSHMEM_HCA_LIST=cxi0,cxi1,cxi2,cxi3"
ORDER=${CONFIGS:-default nicmap hcapem_fwd hcapem_rev hcalist}

for c in $ORDER; do
  timeout -k 15 240 srun --overlap --mpi=cray_shasta -N 2 -n 8 --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none -c 8 \
    env CUDA_VISIBLE_DEVICES=0,1,2,3 ${CFG[$c]} "$PT/host/coll/alltoall_on_stream" -b 16777216 -e 67108864 -f 4 \
    > "$OUT/a2a_$c.txt" 2>&1
  echo "a2a $c rc=$?"
  grep -E "^(16777216|67108864)" "$OUT/a2a_$c.txt" | sed "s/^/a2a,$c,/"
done

bench() { # cfg label bin S E
  local c=$1 lab=$2 bin=$3 S=$4 E=$5
  local log=$OUT/bench_${c}_${lab}_S${S}_E${E}_$RANDOM.log
  timeout --signal=TERM 300 srun --overlap --mpi=cray_shasta -N 2 -n 8 --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none -c 8 \
    env CUDA_VISIBLE_DEVICES=0,1,2,3 ${CFG[$c]} "$bin" "$S" 2048 2048 "$E" 2 0 1 4 > "$log" 2>&1
  awk -F', *' -v c="$c" -v l="$lab" -v S="$S" -v E="$E" '$1 ~ /^[0-9]+$/ && $2 ~ /^(bf16|fp16|fp32|float)/ {n++; s+=$8; if ($9>e) e=$9} END {if (n) printf "BENCH,%s,%s,S=%s,E=%s,lat_ms=%.4f,err=%.4f,ranks=%d\n", c,l,S,E,s/n,e,n; else print "BENCH_FAIL," c "," l}' "$log"
}
if [[ ${SKIP_BENCH:-0} != 1 ]]; then
  for r in 1 2 3; do
    for c in $ORDER; do
      bench "$c" EPI47F "$EPI" 4096 32
      bench "$c" PAPER "$PAP" 4096 32
      [[ -n $CAND ]] && bench "$c" CAND "$CAND" 4096 32
    done
  done
  for c in $ORDER; do bench "$c" EPI47F "$EPI" 16384 32; bench "$c" PAPER "$PAP" 16384 32; done
fi
echo DONE
