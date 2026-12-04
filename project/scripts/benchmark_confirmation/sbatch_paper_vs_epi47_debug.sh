#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH --job-name=fm-p-e47
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -G 4
#SBATCH -c 32
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH -o /pscratch/sd/r/rmf253/sysml-MoE-proj/project/results/raw/fm-paper-vs-epi47-%j.out
#SBATCH --export=ALL
set -euo pipefail
SCRATCH=/pscratch/sd/r/rmf253/sysml-MoE-proj
source "$SCRATCH/project/scripts/benchmark_confirmation/bench_lib.sh"
AB_ROOT=/pscratch/sd/r/rmf253/moe-exp/ab
PAPER_BIN=${PAPER_BIN:-$AB_ROOT/paper/bins/testFlashMoE.paper}
EPI47_BIN=${EPI47_BIN:-$AB_ROOT/epi/bins/testFlashMoE.epi47}
for b in "$PAPER_BIN" "$EPI47_BIN"; do test -x "$b" || { echo missing $b; exit 1; }; done
# Override dirs after source (bench_lib sets them once)
RESULT_DIR=$SCRATCH/project/results/paper_vs_epi47
RAW_DIR=$RESULT_DIR/raw
mkdir -p "$RAW_DIR"
# Clear old mismatched CSVs
rm -f $RESULT_DIR/bench_*.csv $RESULT_DIR/failures.csv
export BIN="$PAPER_BIN"
run_case paper_scale 1 4096 2048 2048 32 2
run_case paper_util 1 4096 2048 2048 32 2 0 8 200
run_case paper_scale4 4 4096 2048 2048 32 2
export BIN="$EPI47_BIN"
run_case epi47_scale 1 4096 2048 2048 32 2
run_case epi47_util 1 4096 2048 2048 32 2 0 8 200
run_case epi47_scale4 4 4096 2048 2048 32 2
echo DONE_PAPER_VS_EPI47
