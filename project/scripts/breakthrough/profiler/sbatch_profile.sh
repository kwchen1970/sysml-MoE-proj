#!/bin/bash
#SBATCH -c 32
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH --export=ALL
#
# Profiler lane job (BT-PROF-*). Submitted only through the broker queue.
# Node count picks the work:
#   1 node : traces g1 S4096 E32, g4 E32, g4 E128 (EPI47F + PAPER), NCU on EPI47F, NVLink perftests
#   2 nodes: traces g8 S4096, g8 S16384 (EPI47F + PAPER_MN), Slingshot perftests (2 nodes)
#   4 nodes: trace g16 S4096 (EPI47F + PAPER_MN), Slingshot perftests (4 nodes)
# STEPS (optional, space or comma separated) restricts work: any of "trace ncu ncu4 comm".
set -uo pipefail
P=/pscratch/sd/r/rmf253/moe-exp/bt/profiler
REPO=$P/repo-epi
# shellcheck disable=SC1091
source "$REPO/project/scripts/benchmark_confirmation/bench_lib.sh"
OUT=$P/out/${SLURM_JOB_ID}
export RESULT_DIR=$OUT RAW_DIR=$OUT/raw
mkdir -p "$RAW_DIR"
NN=${SLURM_JOB_NUM_NODES}
STEPS=${STEPS:-trace ncu ncu4 comm}
EPI_T=$P/bins/testFlashMoE.epi47f.trace
PAP_T=$P/bins/testFlashMoE.paper_mn.trace
EPI_BIN=$(. /pscratch/sd/r/rmf253/moe-exp/bt/keep_bar.env 2>/dev/null; echo "${KEEP_BIN:-/pscratch/sd/r/rmf253/moe-exp/ab/epi/bins/testFlashMoE.epi47.fixed}")
NCU=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/profilers/13.2/Nsight_Compute/ncu
PT=/global/common/software/nersc9/nvshmem/3.2.5-1-25.03/bin/perftest
echo "job=$SLURM_JOB_ID nodes=$NN steps=$STEPS epi_bin=$EPI_BIN"
STEPS=${STEPS//,/ }
has() { [[ " $STEPS " == *" $1 "* ]]; }

trace_case() {  # variant bin ngpu S E [I]
  local v=$1 b=$2 g=$3 S=$4 E=$5 I=${6:-2048}
  export BIN=$b FLASHMOE_TRACE_PREFIX=$OUT/trace/${v}_g${g}_S${S}_E${E}_I${I}/t FLASHMOE_TRACE_ITERS=3
  run_case "${v}_g${g}_S${S}_E${E}_I${I}" "$g" "$S" 2048 "$I" "$E" 2
  unset FLASHMOE_TRACE_PREFIX
}

if has trace; then
  case $NN in
    1) for c in "1 4096 32" "4 4096 32" "4 4096 128"; do
         set -- $c
         trace_case EPI47F "$EPI_T" "$1" "$2" "$3"
         trace_case PAPER "$PAP_T" "$1" "$2" "$3"
       done ;;
    2) for S in 4096 16384; do
         trace_case EPI47F "$EPI_T" 8 "$S" 32
         trace_case PAPER "$PAP_T" 8 "$S" 32
       done ;;
    4) trace_case EPI47F "$EPI_T" 16 4096 32
       trace_case PAPER "$PAP_T" 16 4096 32 ;;
  esac
  for d in "$OUT"/trace/*/; do
    n=$(basename "$d"); log=$(ls "$RAW_DIR"/"${n}"_n*.log 2>/dev/null | head -1)
    E=$(echo "$n" | sed -E 's/.*_E([0-9]+)_.*/\1/')
    python3 "$REPO/project/analysis/profiler/trace_phases.py" "$d" --log "$log" --E "$E" \
      --label "$n" --json "$OUT/trace/$n.json" || echo "analysis failed for $n"
  done
fi

if has ncu && (( NN == 1 )); then
  export NVSHMEM_REMOTE_TRANSPORT=none
  mkdir -p "$OUT/ncu"
  dcgmi profile --pause >/dev/null 2>&1 || true
  # 1 GPU: full set + source-level sampling, warm launch (skip correctness launch).
  for E in 32 128; do
    srun --overlap -N 1 -n 1 --gpus-per-node=1 --gpu-bind=none -c 8 \
      "$NCU" --kernel-name regex:moe::forward --kernel-name-base demangled \
      --launch-skip 1 --launch-count 1 --set full --import-source no \
      -f -o "$OUT/ncu/epi47f_g1_S4096_E${E}" "$EPI_BIN" 4096 2048 2048 "$E" 2 0 1 1 > "$OUT/ncu/epi47f_g1_E${E}.log" 2>&1
    echo "ncu g1 E=$E rc=$?"
  done
  dcgmi profile --resume >/dev/null 2>&1 || true
fi

# 4 GPU: every rank profiles its own launch. Multi-pass replay deadlocks against live
# peers, so each metric group is small enough for one pass; timeout -k reaps a hang
# without cancelling the step (a step cancel fails the whole batch).
if has ncu4 && (( NN == 1 )); then
  export NVSHMEM_REMOTE_TRANSPORT=none
  mkdir -p "$OUT/ncu"
  dcgmi profile --pause >/dev/null 2>&1 || true
  MG_mem=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct
  MG_sm=gpu__time_duration.sum,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__inst_executed_pipe_tensor_op_hmma.sum
  for E in 128 32; do
    for g in mem sm; do
      m=MG_$g
      timeout -k 15 240 srun --overlap --mpi=cray_shasta -N 1 -n 4 --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none -c 8 \
        env CUDA_VISIBLE_DEVICES=0,1,2,3 "$NCU" --kernel-name regex:moe::forward --kernel-name-base demangled \
        --launch-skip 1 --launch-count 1 --metrics "${!m}" --cache-control none --clock-control none \
        -f -o "$OUT/ncu/epi47f_g4_E${E}_${g}_r%q{SLURM_PROCID}" "$EPI_BIN" 4096 2048 2048 "$E" 2 0 1 1 > "$OUT/ncu/epi47f_g4_E${E}_${g}.log" 2>&1
      echo "ncu g4 E=$E $g rc=$?"
    done
  done
  dcgmi profile --resume >/dev/null 2>&1 || true
fi

if [[ -d "$OUT/ncu" ]]; then
  for r in "$OUT"/ncu/*.ncu-rep; do
    "$NCU" --import "$r" --page details --print-units base > "${r%.ncu-rep}.details.txt" 2>&1
    "$NCU" --import "$r" --page raw --csv > "${r%.ncu-rep}.raw.csv" 2>&1
  done
  for r in "$OUT"/ncu/epi47f_g1_*.ncu-rep; do
    "$NCU" --import "$r" --page source --print-source sass --csv > "${r%.ncu-rep}.sass.csv" 2>&1 || true
  done
fi

if has comm; then
  mkdir -p "$OUT/comm"
  DEV=$PT/device/pt-to-pt
  ptrun() {  # tag nodes ntasks cmd...
    local tag=$1 n=$2 t=$3; shift 3
    timeout -k 15 300 srun --overlap --mpi=cray_shasta -N "$n" -n "$t" --ntasks-per-node=$(( (t + n - 1) / n )) \
      --gpus-per-node=4 --gpu-bind=none -c 8 env CUDA_VISIBLE_DEVICES=0,1,2,3 "$@" > "$OUT/comm/$tag.txt" 2>&1
    echo "comm $tag rc=$?"
  }
  SZ="-b 8 -e 67108864 -f 2"
  if (( NN == 1 )); then
    export NVSHMEM_REMOTE_TRANSPORT=none
    for c in 1 8 32 108; do ptrun nvl_put_bw_c$c 1 2 "$DEV/shmem_put_bw" $SZ -c "$c" -t 1024; done
    ptrun nvl_put_lat 1 2 "$DEV/shmem_put_latency" -b 8 -e 4194304 -f 2
    ptrun nvl_sig_pingpong 1 2 "$DEV/shmem_put_signal_ping_pong_latency" -b 8 -e 4194304 -f 2
    ptrun nvl_alltoall4 1 4 "$PT/host/coll/alltoall_on_stream" -b 1024 -e 67108864 -f 4
  else
    export NVSHMEM_REMOTE_TRANSPORT=libfabric NVSHMEM_LIBFABRIC_PROVIDER=cxi FI_CXI_DISABLE_HOST_REGISTER=1
    for c in 1 8 32 108; do ptrun ss_put_bw_c$c 2 2 "$DEV/shmem_put_bw" $SZ -c "$c" -t 1024; done
    ptrun ss_put_lat 2 2 "$DEV/shmem_put_latency" -b 8 -e 4194304 -f 2
    ptrun ss_sig_pingpong 2 2 "$DEV/shmem_put_signal_ping_pong_latency" -b 8 -e 4194304 -f 2
    ptrun ss_put_bw_c32_bidir 2 2 "$DEV/shmem_put_bw" $SZ -c 32 -t 1024 --bidir
    ptrun ss_alltoall$((NN * 4)) "$NN" $((NN * 4)) "$PT/host/coll/alltoall_on_stream" -b 1024 -e 67108864 -f 4
    # env variants on the 32-CTA put bandwidth
    FI_CXI_DISABLE_HOST_REGISTER=0 ptrun ss_put_bw_c32_hostreg 2 2 "$DEV/shmem_put_bw" $SZ -c 32 -t 1024
    NVSHMEM_DISABLE_GDRCOPY=0 ptrun ss_put_bw_c32_gdrcopy 2 2 "$DEV/shmem_put_bw" $SZ -c 32 -t 1024
    FI_CXI_RDZV_THRESHOLD=65536 ptrun ss_put_bw_c32_rdzv64k 2 2 "$DEV/shmem_put_bw" $SZ -c 32 -t 1024
  fi
fi
echo DONE
