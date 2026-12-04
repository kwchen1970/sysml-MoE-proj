#!/usr/bin/env bash
# Run on Perlmutter login (via: perlmutter 'bash -s' < this file)
# Builds paper stock (main) + combined EPI47 tip, submits paper A/B, waits, plots.
set -euo pipefail

REPO_SCRATCH="${REPO_SCRATCH:-/pscratch/sd/r/rmf253/sysml-MoE-proj}"
AB="${AB:-/pscratch/sd/r/rmf253/moe-exp/ab}"
KEEP_REF="${KEEP_REF:-cursor/epi47-combined-keep-b4ea}"
# If remote lacks the push, fall back to tip SHA already on GitHub.
KEEP_SHA="${KEEP_SHA:-729097a79da35642bcd7b0b4e1941fafb0ba6efa}"

module load cmake ninja 2>/dev/null || true
module load PrgEnv-gnu cudatoolkit 2>/dev/null || true

mkdir -p "$AB/paper/bins" "$AB/epi/bins" "$REPO_SCRATCH"
cd "$REPO_SCRATCH"

if [[ ! -d .git ]]; then
  git clone https://github.com/kwchen1970/sysml-MoE-proj.git "$REPO_SCRATCH"
  cd "$REPO_SCRATCH"
fi

git fetch origin main "$KEEP_SHA" 2>/dev/null || git fetch origin
git fetch origin "$KEEP_REF" 2>/dev/null || true

echo "=== Build PAPER stock (origin/main) ==="
git checkout -f origin/main
bash project/scripts/benchmark_confirmation/build_perlmutter.sh
cp -f csrc/cmake-build-release/testFlashMoE "$AB/paper/bins/testFlashMoE.paper"

echo "=== Build EPI47 combined keep ==="
if git rev-parse --verify "origin/${KEEP_REF}" >/dev/null 2>&1; then
  git checkout -f "origin/${KEEP_REF}"
else
  git checkout -f "$KEEP_SHA"
fi
bash project/scripts/benchmark_confirmation/build_perlmutter.sh
cp -f csrc/cmake-build-release/testFlashMoE "$AB/epi/bins/testFlashMoE.epi47"

echo "=== Submit paper vs epi47 ==="
mkdir -p project/results/raw project/results/paper_vs_epi47
JOB=$(PAPER_BIN="$AB/paper/bins/testFlashMoE.paper" \
  EPI47_BIN="$AB/epi/bins/testFlashMoE.epi47" \
  sbatch --parsable project/scripts/benchmark_confirmation/sbatch_paper_vs_epi47.sh)
echo "submitted job ${JOB}"
echo "$JOB" > project/results/paper_vs_epi47/jobid.txt

# Wait up to ~2h
for i in $(seq 1 120); do
  st=$(squeue -j "$JOB" -h -o '%T' 2>/dev/null || true)
  if [[ -z "$st" ]]; then
    echo "job ${JOB} left queue"
    break
  fi
  echo "job ${JOB} state=${st} (${i}/120)"
  sleep 60
done

sacct -j "$JOB" --format=JobID,State,Elapsed,ExitCode -P | head -20

echo "=== Plot paper confirmation style if CSVs present ==="
if [[ -f project/analysis/benchmark_confirmation/plot_paper.py ]]; then
  # Also try a quick paper_vs_epi47 compare plot from CSVs
  python3 - <<'PY' || true
from pathlib import Path
import csv
root = Path("project/results/paper_vs_epi47")
alts = list(Path("project/results").glob("bench_*.csv"))
print("csv candidates:", [str(p) for p in alts[:20]])
for p in alts:
    print(p.name, "lines", sum(1 for _ in p.open())-1)
PY
  # Existing paper plotter expects benchmark_confirmation layout; copy tagged CSVs if needed.
  mkdir -p project/results/benchmark_confirmation
fi

echo "DONE. Inspect project/results/paper_vs_epi47 and SLURM out under project/results/raw/"
