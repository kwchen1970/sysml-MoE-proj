#!/bin/bash
#SBATCH --job-name=moe-scheduler
#SBATCH -C gpu&hbm40g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -t 02:00:00
#SBATCH -o scheduler-%j.log
set -eo pipefail
cd "${REPO:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
source project/scripts/expert_granularity/env.sh
set -u
export BUILD_ROOT="${BUILD_ROOT:-$PWD/csrc/cmake-build-scheduler}"
stage=${1:?Use build, test, check, screen, confirm or profile}
shift
case "$stage" in
  build)
    flavor=${1:?Use release or profile}
    shift
    case "$flavor" in release) instrument=OFF ;; profile) instrument=ON ;; *) exit 2 ;; esac
    if (( $# == 0 )); then set -- baseline residual dispatch tail hotpair scanexit; fi
    cache_args=()
    if [[ -n "${CPM_SOURCE_CACHE:-}" ]]; then cache_args=(-DCPM_SOURCE_CACHE:PATH="$CPM_SOURCE_CACHE"); fi
    for variant in "$@"; do
      tail=OFF; trial=0
      case "$variant" in
        baseline) ;; tail) tail=ON ;; residual) trial=1 ;; dispatch) trial=2 ;;
        hotpair) trial=3 ;; tail-hotpair) trial=3; tail=ON ;; scanexit) trial=4 ;; early) trial=5 ;;
        refill-guard) trial=6; tail=ON ;;
        *) echo "Unknown variant: $variant" >&2; exit 2 ;;
      esac
      build="$BUILD_ROOT/$flavor/$variant"
      mkdir -p "$build"
      step=(srun -N1 -n1 -c "${SLURM_CPUS_PER_TASK:-16}" --gpus-per-task=1 --gpu-bind=closest)
      "${step[@]}" cmake -S csrc -B "$build" "${cache_args[@]}" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DFLASHMOE_PROJECT_TRACE=OFF -DFLASHMOE_TEST_BM=128 \
        -DFLASHMOE_AFFINITY_TRIAL="$trial" -DFLASHMOE_SCHED_SKIP_TAIL="$tail" -DFLASHMOE_SCHED_EMPTY_VOTE=OFF \
        -DFLASHMOE_SCHED_GUARDED_POLL=OFF -DFLASHMOE_SCHED_PROFILE="$instrument"
      "${step[@]}" cmake --build "$build" --target testScheduler testFlashMoE \
        --parallel "${BUILD_JOBS:-2}" 2>&1 | tee "$build/build-${SLURM_JOB_ID}.log"
    done
    ;;
  test)
    if (( $# == 0 )); then set -- baseline residual dispatch tail hotpair scanexit; fi
    for variant in "$@"; do
      binary="$BUILD_ROOT/release/$variant/testScheduler"
      # One resident OS CTA plus independent consumers. Cover 1, 7, 31, 32,
      # 33 and 63 processors and 0, 1, 32, 63, 64, 65 and 96 active queues.
      while read -r blocks width active skew; do
        timeout --kill-after=10s 90s bash project/scripts/expert_granularity/launch_single_node.sh \
          1 "$binary" "$blocks" "$width" 3 "$active" "$skew"
      done <<'CASES'
2 0 0 0
8 0 1 0
32 1 32 0
33 4 63 0
34 3 64 0
64 8 65 1
34 17 96 1
2 5 64 1
CASES
    done
    ;;
  check|screen|confirm|profile)
    python3 project/scripts/scheduler/paired.py "$stage" "$@"
    ;;
  *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
