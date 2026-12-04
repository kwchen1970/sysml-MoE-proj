#!/bin/bash
#SBATCH -q regular
#SBATCH -t 01:30:00
#SBATCH -c 32
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#
# Multi-round paired paper-suite harness for the breakthrough hunt (submit via the broker).
#   VARIANTS="CAND=/path/bin EPI47F=/path/bin PAPER=/path/bin"   name=binary pairs (names [A-Za-z0-9_])
#   VARIANTS_MN="PAPER=/path/paper_mn"   overrides for cases with >4 GPUs (default maps PAPER to
#                                        paper_mn: stock origin/main is single-node only)
#   ROUNDS=8     each round runs every case once per variant; variant order rotates each round
#   CASES="g1_S4096_E32_I2048 g4_S4096_E128_I2048 ..."   default: the paper suite cases for this
#                node count (1 node: 12 cases at 1/4 GPU, 2 nodes: 7 at 8 GPU, 4 nodes: 1 at 16 GPU).
#                Explicit cases run if the allocation has enough nodes. Format g<ngpu>_S<S>_E<E>_I<I>
#                (H=2048 k=2); suffix _util = the paper util case (8 warmup, 800 runs).
#   ERROR_MAX=0.25   job exits 2 if any invocation has error_pct > ERROR_MAX on any rank, or fails.
#   BT_RUN_DIR       raw logs (default bt/broker/runs/<jobid>)
# Every invocation keeps the paper protocol: testFlashMoE S H I E k 0 1 4 (eager, 1 warmup, 4 timed).
# Output rows (stdout + $BT_RUN_DIR/rows.csv):
#   ROW,variant,round,case,ngpu,S,H,I,E,k,warmup,runs,lat_mean_ms,lat_max_ms,err_max,nranks
set -euo pipefail
BT=${BT:-/pscratch/sd/r/rmf253/moe-exp/bt}
ENV_SH=${ENV_SH:-$BT/broker/repo/project/scripts/env.sh}
# shellcheck disable=SC1090
source "$ENV_SH"
module load libfabric/1.20.1 2>/dev/null || true

PAPER_MN_BIN=${PAPER_MN_BIN:-/pscratch/sd/r/rmf253/moe-exp/ab/paper_mn/bins/testFlashMoE.paper_mn}
VARIANTS=${VARIANTS:?set VARIANTS="NAME=/bin ..."}
VARIANTS_MN=${VARIANTS_MN:-PAPER=$PAPER_MN_BIN}
ROUNDS=${ROUNDS:-8}
ERROR_MAX=${ERROR_MAX:-0.25}
NNODES=${SLURM_JOB_NUM_NODES:-1}
RUN_DIR=${BT_RUN_DIR:-$BT/broker/runs/${SLURM_JOB_ID:-manual}}
mkdir -p "$RUN_DIR/raw"
ROWS=$RUN_DIR/rows.csv

declare -A BIN BIN_MN
NAMES=()
for kv in $VARIANTS; do
  n=${kv%%=*} b=${kv#*=}
  [[ $n =~ ^[A-Za-z0-9_]+$ && -x $b ]] || { echo "bad variant or missing binary: $kv" >&2; exit 1; }
  BIN[$n]=$b; NAMES+=("$n")
done
for kv in $VARIANTS_MN; do BIN_MN[${kv%%=*}]=${kv#*=}; done

if [[ -z ${CASES:-} ]]; then
  case $NNODES in
    1) CASES="g1_S4096_E32_I2048 g1_S4096_E32_I2048_util"
       for S in 1024 4096 8192 16384; do CASES+=" g4_S${S}_E32_I2048"; done
       for E in 8 16 128; do CASES+=" g4_S4096_E${E}_I2048"; done
       for I in 1024 4096 8192; do CASES+=" g4_S4096_E32_I${I}"; done ;;
    2) CASES=""
       for S in 1024 4096 8192 16384; do CASES+=" g8_S${S}_E32_I2048"; done
       for E in 8 16 128; do CASES+=" g8_S4096_E${E}_I2048"; done ;;
    4) CASES="g16_S4096_E32_I2048" ;;
    *) echo "no default suite for ${NNODES} nodes; set CASES" >&2; exit 1 ;;
  esac
fi

echo "META job=${SLURM_JOB_ID:-} reg=${BT_REG_ID:-} nnodes=$NNODES rounds=$ROUNDS variants=${NAMES[*]} host=$(hostname) nodelist=${SLURM_JOB_NODELIST:-} hbm=$(scontrol show node "$(hostname)" 2>/dev/null | grep -o "hbm[0-9]*g" | head -1)"
for n in "${NAMES[@]}"; do echo "META bin $n=${BIN[$n]} mn=${BIN_MN[$n]:-${BIN[$n]}}"; done
echo "META cases=$(echo $CASES)"
[[ -s $ROWS ]] || echo "kind,variant,round,case,ngpu,S,H,I,E,k,warmup,runs,lat_mean_ms,lat_max_ms,err_max,nranks" > "$ROWS"

BAD=0
run_one() {  # variant round case
  local v=$1 r=$2 c=$3
  [[ $c =~ ^g([0-9]+)_S([0-9]+)_E([0-9]+)_I([0-9]+)(_util)?$ ]] || { echo "bad case $c" >&2; BAD=1; return; }
  local ngpu=${BASH_REMATCH[1]} S=${BASH_REMATCH[2]} E=${BASH_REMATCH[3]} I=${BASH_REMATCH[4]}
  local H=2048 k=2 warm=1 runs=4
  [[ -n ${BASH_REMATCH[5]} ]] && { warm=8; runs=800; }
  local nodes gpn
  if (( ngpu <= 4 )); then nodes=1 gpn=$ngpu; else nodes=$((ngpu / 4)) gpn=4; fi
  local bin=${BIN[$v]}
  if (( nodes > 1 )); then
    bin=${BIN_MN[$v]:-$bin}
    export NVSHMEM_REMOTE_TRANSPORT=libfabric NVSHMEM_LIBFABRIC_PROVIDER=cxi FI_CXI_DISABLE_HOST_REGISTER=1
  else
    export NVSHMEM_REMOTE_TRANSPORT=none
  fi
  local log=$RUN_DIR/raw/${v}_r${r}_${c}.log
  local cvd; cvd=$(seq -s, 0 $((gpn - 1)))
  set +e
  timeout --signal=TERM 300 srun --overlap --mpi=cray_shasta -N "$nodes" -n "$ngpu" --ntasks-per-node="$gpn" \
    --gpus-per-node="$gpn" --gpu-bind=none -c 8 env CUDA_VISIBLE_DEVICES="$cvd" \
    "$bin" "$S" "$H" "$I" "$E" "$k" 0 "$warm" "$runs" > "$log" 2>&1
  local rc=$?
  set -e
  local stats
  stats=$(awk -F', *' '$1 ~ /^[0-9]+$/ && $2 ~ /^(bf16|fp16|fp32|float)/ {n++; s+=$8; if ($8>m) m=$8; if ($9>e) e=$9}
          END {if (n) printf "%.6f,%.6f,%.6f,%d", s/n, m, e, n}' "$log")
  local nr=${stats##*,}
  if [[ -z $stats || $nr != "$ngpu" ]]; then
    echo "FAIL,$v,$r,$c,$ngpu,$S,$H,$I,$E,$k,rc=$rc,ranks=${nr:-0},log=$log" | tee -a "$ROWS"
    BAD=1; return
  fi
  local row="ROW,$v,$r,$c,$ngpu,$S,$H,$I,$E,$k,$warm,$runs,$stats"
  echo "$row" | tee -a "$ROWS"
  local err; err=$(cut -d, -f15 <<<"$row")
  awk -v e="$err" -v m="$ERROR_MAX" 'BEGIN{exit !(e>m)}' && { echo "ERROR_GATE $v $c error_pct=$err > $ERROR_MAX"; BAD=1; }
  return 0
}

nv=${#NAMES[@]}
for (( r = 0; r < ROUNDS; r++ )); do
  echo "==== ROUND $r $(date -Is) ===="
  for c in $CASES; do
    [[ $c =~ ^g([0-9]+)_ ]] || { echo "bad case $c" >&2; BAD=1; continue; }
    g=${BASH_REMATCH[1]}; need=$(( g <= 4 ? 1 : g / 4 ))
    (( need <= NNODES )) || { (( r == 0 )) && echo "SKIP $c needs $need nodes"; continue; }
    for (( i = 0; i < nv; i++ )); do
      run_one "${NAMES[$(( (i + r) % nv ))]}" "$r" "$c"
    done
  done
done
echo "==== END $(date -Is) rows=$ROWS bad=$BAD ===="
(( BAD == 0 )) || { echo "SUITE GATE FAILED (error_pct > $ERROR_MAX or failed invocation)"; exit 2; }
echo "SUITE GATE OK"
