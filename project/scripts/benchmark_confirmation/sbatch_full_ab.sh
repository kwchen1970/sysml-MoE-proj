#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH --job-name=fm-full-ab
#SBATCH -t 01:30:00
#SBATCH -c 32
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH -o /pscratch/sd/r/rmf253/sysml-MoE-proj/project/results/raw/fm-full-ab-%j.out
#SBATCH --export=ALL
#
# Full paper-protocol A/B: stock paper binary vs fixed EPI47 keep stack, same allocation.
# Submit one job per scale (the sweeps are chosen from the allocation size):
#   sbatch -N 1 -G 4  sbatch_full_ab.sh   # 1-GPU scale+util, 4-GPU token/expert/ffn sweeps
#   sbatch -N 2 -G 8  sbatch_full_ab.sh   # 8-GPU token/expert sweeps
#   sbatch -N 4 -G 16 sbatch_full_ab.sh   # 16-GPU anchor
# Stock origin/main is single-node only (single_node_init.cuh), so the 8/16-GPU paper baseline
# is stock kernels with the launcher init swapped to nvshmem_init() (PAPER_BIN=.../testFlashMoE.paper_mn,
# VARIANTS=paper).
# Submit from this directory (sbatch copies the script to a spool dir).
# The job exits non-zero if any row has error_pct > ERROR_MAX (default 0.25).

set -euo pipefail
SCRIPT_DIR="${BENCH_SCRIPT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/bench_lib.sh"

AB_ROOT="${AB_ROOT:-/pscratch/sd/r/rmf253/moe-exp/ab}"
PAPER_BIN="${PAPER_BIN:-${AB_ROOT}/paper/bins/testFlashMoE.paper}"
EPI47_BIN="${EPI47_BIN:-${AB_ROOT}/epi/bins/testFlashMoE.epi47.fixed}"
ERROR_MAX="${ERROR_MAX:-0.25}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/project/results/full_ab}"
NNODES=${SLURM_JOB_NUM_NODES}

VARIANTS="${VARIANTS:-paper epi47}"
for v in $VARIANTS; do
  if [[ $v == paper ]]; then b="$PAPER_BIN"; else b="$EPI47_BIN"; fi
  [[ -x "$b" ]] || { echo "missing binary: $b" >&2; exit 1; }
done

sweeps() {
  case "$NNODES" in
    1)
      run_case scale 1 4096 2048 2048 32 2
      run_case util 1 4096 2048 2048 32 2 0 8 800
      for S in 1024 4096 8192 16384; do run_case tokens 4 "$S" 2048 2048 32 2; done
      for E in 8 16 128; do run_case experts 4 4096 2048 2048 "$E" 2; done
      for I in 1024 4096 8192; do run_case ffn 4 4096 2048 "$I" 32 2; done
      ;;
    2)
      for S in 1024 4096 8192 16384; do run_case tokens 8 "$S" 2048 2048 32 2; done
      for E in 8 16 128; do run_case experts 8 4096 2048 2048 "$E" 2; done
      ;;
    4)
      run_case scale 16 4096 2048 2048 32 2
      ;;
    *) echo "unsupported node count ${NNODES}" >&2; exit 1 ;;
  esac
}

for variant in $VARIANTS; do
  echo "===== ${variant} (${NNODES} node(s)) ====="
  if [[ $variant == paper ]]; then export BIN="$PAPER_BIN"; else export BIN="$EPI47_BIN"; fi
  export RESULT_DIR="${OUT_ROOT}/${variant}_n${NNODES}"
  export RAW_DIR="${RESULT_DIR}/raw"
  mkdir -p "$RAW_DIR"
  sweeps
done

echo "===== error gate (max error_pct=${ERROR_MAX}) ====="
python3 - "$OUT_ROOT" "$ERROR_MAX" "$NNODES" <<'PY'
import csv, sys
from pathlib import Path
root, lim, n = Path(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
bad = []
rows = 0
for p in sorted(root.glob(f"*_n{n}/bench_*.csv")):
    with p.open() as f:
        for row in csv.DictReader(f):
            try:
                e = float(row.get("error_pct", "nan"))
            except ValueError:
                continue
            rows += 1
            if e > lim:
                bad.append((p.parent.name, p.name, row.get("ngpu"), row.get("rank"), e))
if bad:
    print("ERROR GATE FAILED:")
    for b in bad:
        print(" ", b)
    sys.exit(2)
print(f"error gate OK ({rows} rows)")
PY
