#!/bin/bash
# Mac-side: copy a lane worktree to Perlmutter and build testFlashMoE on a login node.
#   bt_sync_build.sh <lane> <tag> <local_worktree>
# -> /pscratch/sd/r/rmf253/moe-exp/bt/<lane>/bins/testFlashMoE.<tag>
#
# rsync never uses --delete and excludes .git, csrc/cmake-build-*, csrc/cmake/cache: the remote
# CCCL/CPM cache must survive (EPI45 lost it to an rsync --delete). A missing cache is seeded
# from the EPI repo. Each tag builds in its own dir bt/<lane>/build-<tag> (incremental on rerun).
# Build flow = benchmark_confirmation/build_perlmutter.sh with the MathDx override used by the
# EPI builds. Log: bt/<lane>/build-<tag>.log.
set -euo pipefail
(( $# == 3 )) || { sed -n '2,10p' "$0"; exit 1; }
lane=$1 tag=$2 src=${3%/}
[[ $lane =~ ^[a-z0-9]+$ && $tag =~ ^[A-Za-z0-9.+-]+$ ]] || { echo "LANE [a-z0-9]+, TAG [A-Za-z0-9.+-]+" >&2; exit 1; }
[[ -d $src/csrc ]] || { echo "$src has no csrc/" >&2; exit 1; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PM=${PM:-$HERE/pm}
[[ -x $PM ]] || PM=/Users/ryanfujii/CS5470/worktrees/bt-base/project/scripts/breakthrough/pm
BT=/pscratch/sd/r/rmf253/moe-exp/bt
DST=$BT/$lane/repo

"$PM" "mkdir -p $DST $BT/$lane/bins $BT/$lane/out" >/dev/null 2>&1
rsync -a --exclude .git --exclude 'csrc/cmake-build-*' --exclude csrc/cmake/cache \
  --exclude 'project/results' --exclude '__pycache__' --exclude '.DS_Store' \
  -e "ssh -q -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-bt-%r@%h:%p -o ControlPersist=2h" \
  "$src/" "perlmutter.nersc.gov:$DST/"
rev=$(git -C "$src" rev-parse --short HEAD 2>/dev/null || echo nogit)
dirty=$(git -C "$src" status --porcelain -- csrc 2>/dev/null | wc -l | tr -d ' ')

"$PM" "bash -s" <<EOF 2>&1 | grep -v -i -E 'hugging ?face|token|login successful|git credential'
set -euo pipefail
cd $DST
if [[ ! -d csrc/cmake/cache/cccl ]]; then
  echo "seeding csrc/cmake/cache from EPI repo"
  mkdir -p csrc/cmake/cache
  cp -an /pscratch/sd/r/rmf253/moe-exp/ab/epi/repo/csrc/cmake/cache/. csrc/cmake/cache/
fi
BUILD=$BT/$lane/build-$tag
LOGF=$BT/$lane/build-$tag.log
{
  echo "=== bt build lane=$lane tag=$tag rev=$rev dirty_csrc_files=$dirty \$(date -Is) ==="
  source project/scripts/env.sh
  export MATHDX_ROOT=/pscratch/sd/r/rmf253/mathdx/nvidia-mathdx-25.12.0-cuda12/nvidia/mathdx/25.12
  export mathdx_DIR=\$MATHDX_ROOT/lib/cmake/mathdx
  export CMAKE_PREFIX_PATH=\$MATHDX_ROOT:\${CMAKE_PREFIX_PATH:-}
  nvcc --version | tail -1
  cd csrc
  cmake -DCMAKE_BUILD_TYPE=Release -Wno-dev -G Ninja -Dmathdx_DIR="\$mathdx_DIR" -S . -B "\$BUILD"
  cmake --build "\$BUILD" --target testFlashMoE --parallel \${BUILD_JOBS:-16}
} > "\$LOGF" 2>&1 || { echo "BUILD FAILED lane=$lane tag=$tag (log \$LOGF)"; tail -30 "\$LOGF"; exit 1; }
cp -f "\$BUILD/testFlashMoE" $BT/$lane/bins/testFlashMoE.$tag
echo "rev=$rev dirty_csrc_files=$dirty built=\$(date -Is)" > $BT/$lane/bins/testFlashMoE.$tag.info
ls -la $BT/$lane/bins/testFlashMoE.$tag
echo "BUILD_OK $BT/$lane/bins/testFlashMoE.$tag"
EOF
