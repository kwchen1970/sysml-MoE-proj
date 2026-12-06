#!/bin/bash
# Run on Perlmutter. Each named output directory is new.
set -euo pipefail
account=${1:?Usage: submit.sh GPU_ACCOUNT NEW_STUDY_DIR [tail hotpair]}
study=${2:?A new output directory on scratch is required}
shift 2
if (( $# == 0 )); then set -- tail; fi
for variant in "$@"; do
  case "$variant" in tail|residual|dispatch|hotpair|tail-hotpair|refill-guard|scanexit|early) ;; *) exit 2 ;; esac
done
study=$(realpath -m "$study")
mkdir -p "$(dirname "$study")"
mkdir "$study"
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export REPO="$PWD"
driver=project/scripts/scheduler/study.sbatch
submit() {
  local label=$1
  shift
  job=$(sbatch --parsable -A "$account" "$@")
  job=${job%%;*}
  printf '%s %s\n' "$label" "$job" | tee -a "$study/jobs.txt"
}
submit build "$driver" build release baseline "$@"
build_job=$job
submit units --dependency="afterok:$build_job" "$driver" test baseline "$@"
unit_job=$job
submit check --dependency="afterok:$unit_job" "$driver" check --gpus 1 --variants "$@" \
  --cases small top2 --output "$study/check"
check_job=$job
submit screen1 --dependency="afterok:$check_job" "$driver" screen --gpus 1 \
  --variants "$@" --cases small top2 --output "$study/screen1"
printf 'Study %s\n' "$study"
