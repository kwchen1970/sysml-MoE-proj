#!/bin/bash
#SBATCH -c 32
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH --export=ALL
#
# BT-PROF-6: why is EPI47F ~1% (up to 3%) slower than PAPER_MN at 8 GPU S=16384 E=32 I=2048?
# Runs bt_suite.sh (paper protocol, rotated-order paired rounds) on g8_S16384 only with:
#   PAPER (paper_mn), EPI47F (orig epi47.fixed), A0 (ablation build, FLASHMOE_ABLATE=0 = EPI47F code),
#   A1 (=1 affinity scheduler off), A2 (=2 dispatch CTAs 75%), A4 (=4 paper tile config:
#   bN0=128 pS=2/2 instead of shared-A bN0=64 pS1=1), A7 (=7 all three: ~PAPER code on EPI47F base).
set -uo pipefail
P=/pscratch/sd/r/rmf253/moe-exp/bt/profiler
BT=/pscratch/sd/r/rmf253/moe-exp/bt
ABL=$P/bins/testFlashMoE.abl
EPI=/pscratch/sd/r/rmf253/moe-exp/ab/epi/bins/testFlashMoE.epi47.fixed
W=$P/out/${SLURM_JOB_ID:-manual}/wrap
mkdir -p "$W"
VAR="EPI47F=$EPI"
for b in ${ABL_SET:-0 1 2 4 7}; do
  printf '#!/bin/bash\nexport FLASHMOE_ABLATE=%s\nexec %s "$@"\n' "$b" "$ABL" > "$W/a$b.sh"
  chmod +x "$W/a$b.sh"
  VAR+=" A$b=$W/a$b.sh"
done
VAR+=" PAPER=${PAPER_MN_BIN:-/pscratch/sd/r/rmf253/moe-exp/ab/paper_mn/bins/testFlashMoE.paper_mn}"
export VARIANTS="$VAR"
export CASES="${CASES:-g8_S16384_E32_I2048}"
export ROUNDS=${ROUNDS:-10}
export ENV_SH=$P/repo-epi/project/scripts/env.sh
export BT_RUN_DIR=$P/out/${SLURM_JOB_ID:-manual}/suite
exec bash "$BT/broker/repo/project/scripts/breakthrough/bt_suite.sh"
