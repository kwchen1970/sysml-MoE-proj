#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH --job-name=fm-paper-vs-epi47
#SBATCH -t 01:00:00
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -G 4
#SBATCH -c 32
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH -o /pscratch/sd/r/rmf253/sysml-MoE-proj/project/results/raw/fm-paper-vs-epi47-%j.out
#SBATCH --export=ALL
#
# Paper-stock (origin/main) vs combined EPI47 keep tip on the paper §4 protocol.
# Includes 1-GPU and 4-GPU. Fail the job if any case has error_pct > ERROR_MAX (default 0.25).
# Pre-build both binaries on Perlmutter, then:
#   PAPER_BIN=... EPI47_BIN=... sbatch sbatch_paper_vs_epi47.sh

set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/bench_lib.sh"

AB_ROOT="${AB_ROOT:-/pscratch/sd/r/rmf253/moe-exp/ab}"
PAPER_BIN="${PAPER_BIN:-${AB_ROOT}/paper/bins/testFlashMoE.paper}"
EPI47_BIN="${EPI47_BIN:-${AB_ROOT}/epi/bins/testFlashMoE.epi47}"
ERROR_MAX="${ERROR_MAX:-0.25}"

for b in "$PAPER_BIN" "$EPI47_BIN"; do
  if [[ ! -x "$b" ]]; then
    echo "missing binary: $b" >&2
    echo "Build origin/main → testFlashMoE.paper and this branch → testFlashMoE.epi47" >&2
    exit 1
  fi
done

RESULT_DIR="${REPO_ROOT}/project/results/paper_vs_epi47"
export RESULT_DIR
mkdir -p "$RESULT_DIR/raw"

echo "===== PAPER stock ====="
export BIN="$PAPER_BIN"
run_case paper_scale 1 4096 2048 2048 32 2
run_case paper_util 1 4096 2048 2048 32 2 0 8 800
run_case paper_scale4 4 4096 2048 2048 32 2

echo "===== EPI47 combined keep ====="
export BIN="$EPI47_BIN"
run_case epi47_scale 1 4096 2048 2048 32 2
run_case epi47_util 1 4096 2048 2048 32 2 0 8 800
run_case epi47_scale4 4 4096 2048 2048 32 2

echo "===== error gate (max allowed error_pct=${ERROR_MAX}) ====="
python3 - <<'PY' "$RESULT_DIR" "$ERROR_MAX"
import csv, sys
from pathlib import Path
root, lim = Path(sys.argv[1]), float(sys.argv[2])
bad = []
for p in sorted(root.glob("bench_*.csv")):
    with p.open() as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                e = float(row.get("error_pct", "nan"))
            except ValueError:
                continue
            if e > lim:
                bad.append((p.name, row.get("tag"), row.get("ngpu"), row.get("rank"), e))
if bad:
    print("ERROR GATE FAILED:")
    for b in bad:
        print(" ", b)
    sys.exit(2)
print("error gate OK")
PY

echo "Done. Compare paper_* vs epi47_* in ${RESULT_DIR}/bench_*.csv"
