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
# Pre-build both binaries on Perlmutter, then:
#   PAPER_BIN=... EPI47_BIN=... sbatch sbatch_paper_vs_epi47.sh

set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/bench_lib.sh"

AB_ROOT="${AB_ROOT:-/pscratch/sd/r/rmf253/moe-exp/ab}"
PAPER_BIN="${PAPER_BIN:-${AB_ROOT}/paper/bins/testFlashMoE.paper}"
EPI47_BIN="${EPI47_BIN:-${AB_ROOT}/epi/bins/testFlashMoE.epi47}"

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

echo "Done. Compare paper_* vs epi47_* in ${RESULT_DIR}/bench_*.csv"
