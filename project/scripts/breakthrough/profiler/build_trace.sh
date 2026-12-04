#!/bin/bash
# Login-node build of the profiler-lane binaries (BT-PROF-1).
#   EPI47F trace : this branch, -DFLASHMOE_PROJECT_TRACE=ON
#   EPI47F off   : this branch, default build (SASS must match the keep binary)
#   PAPER trace  : stock paper repo + paper_trace.patch + paper_mn launcher, trace ON
# Usage (on Perlmutter): build_trace.sh [epi|paper|off|all]
set -euo pipefail
P=/pscratch/sd/r/rmf253/moe-exp/bt/profiler
AB=/pscratch/sd/r/rmf253/moe-exp/ab
EPI=$P/repo-epi
PAPER=$P/repo-paper
mkdir -p "$P/bins" "$P/logs"
what=${1:-all}

# shellcheck disable=SC1091
set +u; source "$EPI/project/scripts/env.sh"; set -u
export MATHDX_ROOT=/pscratch/sd/r/rmf253/mathdx/nvidia-mathdx-25.12.0-cuda12/nvidia/mathdx/25.12
export mathdx_DIR=$MATHDX_ROOT/lib/cmake/mathdx
export CMAKE_PREFIX_PATH=$MATHDX_ROOT:${CMAKE_PREFIX_PATH:-}
[[ -d $EPI/csrc/cmake/cache ]] || cp -r "$AB/paper/repo/csrc/cmake/cache" "$EPI/csrc/cmake/"

cfg_build() {  # repo builddir trace(ON|OFF) outbin
  local repo=$1 b=$2 tr=$3 out=$4
  cmake -DCMAKE_BUILD_TYPE=Release -Wno-dev -G Ninja -Dmathdx_DIR="$mathdx_DIR" -S "$repo/csrc" -B "$repo/csrc/$b" \
    -DFLASHMOE_PROJECT_TRACE="$tr" > "$P/logs/$out.cmake.log" 2>&1
  cmake --build "$repo/csrc/$b" --target testFlashMoE --parallel "${BUILD_JOBS:-16}" > "$P/logs/$out.build.log" 2>&1
  cp -f "$repo/csrc/$b/testFlashMoE" "$P/bins/$out"
  echo "built $P/bins/$out"
}

if [[ $what == epi || $what == all ]]; then
  cfg_build "$EPI" cmake-build-trace ON testFlashMoE.epi47f.trace
fi
if [[ $what == off || $what == all ]]; then
  cfg_build "$EPI" cmake-build-off OFF testFlashMoE.epi47f.off
fi
if [[ $what == paper || $what == all ]]; then
  if [[ ! -f $PAPER/.patched ]]; then
    rm -rf "$PAPER"; mkdir -p "$PAPER"
    rsync -a --exclude 'cmake/cache' --exclude 'cmake-build-*' "$AB/paper/repo/csrc" "$AB/paper/repo/project" "$PAPER/"
    ln -s "$EPI/csrc/cmake/cache" "$PAPER/csrc/cmake/cache"
    (cd "$PAPER" && patch -p1 < "$EPI/project/scripts/breakthrough/profiler/paper_trace.patch")
    python3 - "$PAPER/csrc/tests/flashmoe.cu" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
s = s.replace('#include "single_node_init.cuh"\n', '', 1)
s = s.replace('  const auto runtime = flashmoe_bench::initialize();\n  const uint devId = runtime.device;\n',
              '  nvshmem_init();\n  const uint devId = nvshmem_team_my_pe(NVSHMEMX_TEAM_NODE);\n  CHECK_CUDA(cudaSetDevice(devId));\n', 1)
s = s.replace('  if (runtime.owns_mpi) MPI_Finalize();\n', '', 1)
open(p, "w").write(s)
PY
    touch "$PAPER/.patched"
  fi
  cfg_build "$PAPER" cmake-build-trace ON testFlashMoE.paper_mn.trace
fi
