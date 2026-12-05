#!/bin/bash
#SBATCH -q debug
#SBATCH -A m4999_g
#SBATCH -C gpu&hbm40g
#SBATCH -t 00:25:00
#SBATCH -c 32
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH --export=ALL
#
# Locality-biased gate λ sweep vs FUSE5 keep.
#   CAND_BIN=... KEEP_BIN=... LAMBDAS="0 0.01 0.05 0.1 0.5 1 10" sbatch -N 2 -G 8 ...
#   same with -N 4 -G 16 for g16.
set -euo pipefail
BT=${BT:-/pscratch/sd/r/rmf253/moe-exp/bt}
# shellcheck disable=SC1090
source "${ENV_SH:-$BT/broker/repo/project/scripts/env.sh}"
module load libfabric/1.20.1 2>/dev/null || true
export NVSHMEM_REMOTE_TRANSPORT=libfabric
export FI_CXI_DISABLE_HOST_REGISTER=1

CAND_BIN=${CAND_BIN:?set CAND_BIN to locality-biased testFlashMoE}
KEEP_BIN=${KEEP_BIN:-$BT/keep/testFlashMoE.fuse5.keep}
LAMBDAS=${LAMBDAS:-"0 0.01 0.05 0.1 0.5 1 10"}
ROUNDS=${ROUNDS:-3}
S=${S:-4096}
E=${E:-32}
I=${I:-2048}
H=${H:-2048}
K=${K:-2}
OUT=${OUT:-$BT/locality/out/${SLURM_JOB_ID}}
mkdir -p "$OUT"
NNODES=${SLURM_JOB_NUM_NODES:-1}
NGPU=$((NNODES * 4))
echo "JOB=${SLURM_JOB_ID} nnodes=$NNODES ngpu=$NGPU S=$S E=$E OUT=$OUT"
echo "CAND=$CAND_BIN KEEP=$KEEP_BIN LAMBDAS=$LAMBDAS"

run_one() {
  local tag=$1 bin=$2 lam=$3 round=$4
  local log=$OUT/${tag}_lam${lam}_r${round}.log
  # shellcheck disable=SC2086
  BT_LOCALITY_LAMBDA=$lam srun --mpi=cray_shasta -N "$NNODES" -n "$NGPU" \
    --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none -c 8 \
    env CUDA_VISIBLE_DEVICES=0,1,2,3 BT_LOCALITY_LAMBDA="$lam" \
    "$bin" "$S" "$H" "$I" "$E" "$K" 0 1 4 \
    >"$log" 2>&1 || { echo "FAIL $tag lam=$lam r=$round rc=$?"; return 0; }
  # Extract LOCSTAT + latency row (rank 0 CSV line starts with "0, ")
  local loc lat err frac_r frac_n frac_g
  loc=$(grep -m1 '^LOCSTAT,' "$log" || true)
  lat=$(awk -F', ' '/^0, /{print $8; exit}' "$log" || true)
  err=$(awk -F', ' '/^0, /{print $9; exit}' "$log" || true)
  frac_r=$(echo "$loc" | sed -n 's/.*frac_remote=\([^,]*\).*/\1/p')
  frac_n=$(echo "$loc" | sed -n 's/.*frac_same_node=\([^,]*\).*/\1/p')
  frac_g=$(echo "$loc" | sed -n 's/.*frac_same_gpu=\([^,]*\).*/\1/p')
  echo "ROW,$tag,$lam,$round,$NGPU,$S,$E,${lat:-},${err:-},${frac_g:-},${frac_n:-},${frac_r:-}"
}

{
  echo "ROW,variant,lambda,round,ngpu,S,E,lat_ms,err_pct,frac_same_gpu,frac_same_node,frac_remote"
  for r in $(seq 1 "$ROUNDS"); do
    # keep once per round at lambda=0 (unbiased FUSE5)
    run_one KEEP "$KEEP_BIN" 0 "$r"
    for lam in $LAMBDAS; do
      run_one CAND "$CAND_BIN" "$lam" "$r"
    done
  done
} | tee "$OUT/rows.csv"

echo DONE
python3 - <<'PY' "$OUT/rows.csv" "$OUT/summary.csv"
import csv,sys,statistics
from collections import defaultdict
path,out=sys.argv[1],sys.argv[2]
rows=[]
with open(path) as f:
    rd=csv.DictReader(f)
    for r in rd:
        try:
            rows.append(dict(
                var=r["variant"], lam=float(r["lambda"]),
                lat=float(r["lat_ms"]), err=float(r["err_pct"]),
                frac_remote=float(r["frac_remote"]) if r.get("frac_remote") not in (None,"") else None,
                frac_same_node=float(r["frac_same_node"]) if r.get("frac_same_node") not in (None,"") else None,
                frac_same_gpu=float(r["frac_same_gpu"]) if r.get("frac_same_gpu") not in (None,"") else None,
                ngpu=int(r["ngpu"]), S=int(r["S"]), E=int(r["E"])))
        except Exception:
            continue
by=defaultdict(list)
for r in rows: by[(r["var"],r["lam"])].append(r)
with open(out,"w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["variant","lambda","n","lat_med_ms","lat_mean_ms","err_max",
                "frac_same_gpu_med","frac_same_node_med","frac_remote_med","ngpu","S","E"])
    for (var,lam),rs in sorted(by.items(), key=lambda x:(x[0][0], x[0][1])):
        lats=[r["lat"] for r in rs]
        errs=[r["err"] for r in rs]
        def med(key):
            xs=[r[key] for r in rs if r[key] is not None]
            return statistics.median(xs) if xs else ""
        w.writerow([var,lam,len(rs),
                    statistics.median(lats), statistics.mean(lats), max(errs),
                    med("frac_same_gpu"), med("frac_same_node"), med("frac_remote"),
                    rs[0]["ngpu"], rs[0]["S"], rs[0]["E"]])
print("wrote", out)
PY
