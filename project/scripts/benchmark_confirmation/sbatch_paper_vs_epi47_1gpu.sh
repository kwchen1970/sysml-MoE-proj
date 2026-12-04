#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH --job-name=fm-pe47-1g
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH -G 1
#SBATCH --gpu-bind=none
#SBATCH -o /pscratch/sd/r/rmf253/sysml-MoE-proj/project/results/raw/fm-paper-vs-epi47-%j.out
#SBATCH --export=ALL
set -euo pipefail
SCRATCH=/pscratch/sd/r/rmf253/sysml-MoE-proj
source "$SCRATCH/project/scripts/benchmark_confirmation/bench_lib.sh"
AB_ROOT=/pscratch/sd/r/rmf253/moe-exp/ab
PAPER_BIN=${PAPER_BIN:-$AB_ROOT/paper/bins/testFlashMoE.paper}
EPI47_BIN=${EPI47_BIN:-$AB_ROOT/epi/bins/testFlashMoE.epi47}
RESULT_DIR=$SCRATCH/project/results/paper_vs_epi47
RAW_DIR=$RESULT_DIR/raw
mkdir -p "$RAW_DIR"
export BIN="$PAPER_BIN"
run_case paper_scale 1 4096 2048 2048 32 2
run_case paper_util 1 4096 2048 2048 32 2 0 8 200
export BIN="$EPI47_BIN"
run_case epi47_scale 1 4096 2048 2048 32 2
run_case epi47_util 1 4096 2048 2048 32 2 0 8 200
echo DONE_1GPU
