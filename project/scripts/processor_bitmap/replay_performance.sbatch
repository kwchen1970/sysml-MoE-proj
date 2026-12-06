#!/bin/bash
#SBATCH --job-name=bitmap-replay-performance
#SBATCH -C gpu&hbm40g
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH -t 00:15:00
#SBATCH --output=bitmap-replay-performance-%j.log
set -eo pipefail
cd "${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
source project/scripts/expert_granularity/env.sh
export PATH="/global/homes/k/kc994/.conda/envs/sysml/bin:$PATH"
OUT="$PWD/project/results/processor_bitmap/replay/performance-${SLURM_JOB_ID}"
python3 project/scripts/processor_bitmap/replay_performance.py --output "$OUT" --profile "$@"
python3 - "$OUT" <<'PYCODE'
import json,sys,subprocess
from pathlib import Path
out=Path(sys.argv[1]);gate=json.loads((out/'validation.json').read_text())
if gate.get('performance_complete') and gate.get('selected_criterion_pass',gate['reference_tolerance_pass'] and gate['paired_tolerance_pass']):
 subprocess.run([sys.executable,'project/analysis/processor_bitmap/analyze.py',str(out),'--output',str(out/'figures')],check=True)
else:
 (out/'NO_VALID_PERFORMANCE_FIGURES.txt').write_text('Correctness or completeness gate failed; poster performance figures were not generated.\n')
 print('No valid performance figures: inspect validation.json.')
PYCODE
