#!/bin/bash
# Mac-side: copy a lane worktree to Perlmutter and build testFlashMoE on a login node.
#   bt_sync_build.sh <lane> <tag> <local_worktree>
# -> /pscratch/sd/r/rmf253/moe-exp/bt/<lane>/bins/testFlashMoE.<tag>
#
# rsync never uses --delete and excludes .git, csrc/cmake-build-*, csrc/cmake/cache: the remote
# CCCL/CPM cache must survive (EPI45 lost it to an rsync --delete). A lane repo without a cache
# gets csrc/cmake/cache -> bt/cpm-cache, one seeded copy shared by all lanes (copying 434 MB
# per lane takes >10 min on pscratch). Each tag builds in its own dir bt/<lane>/build-<tag> (incremental on rerun).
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
  --exclude 'project/results' --exclude '__pycache__' --exclude '.DS_Store' --exclude '.venv*' --exclude '*.nsys-rep' --exclude '*.ncu-rep' \
  -e "ssh -q -o BatchMode=yes -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-bt-%r@%h:%p -o ControlPersist=2h" \
  "$src/" "perlmutter.nersc.gov:$DST/"
rev=$(git -C "$src" rev-parse --short HEAD 2>/dev/null || echo nogit)
dirty=$(git -C "$src" status --porcelain -- csrc 2>/dev/null | wc -l | tr -d ' ')

"$PM" "bash -s" <<EOF 2>&1 | grep -v -i -E 'hugging ?face|token|login successful|git credential'
set -euo pipefail
cd $DST
if [[ ! -e csrc/cmake/cache && ! -L csrc/cmake/cache ]]; then
  ln -s $BT/cpm-cache csrc/cmake/cache
  echo "linked csrc/cmake/cache -> $BT/cpm-cache"
fi
[[ -d csrc/cmake/cache/cccl ]] || { echo "csrc/cmake/cache has no cccl/ (ask the broker lane)"; exit 1; }
BUILD=$BT/$lane/build-$tag
LOGF=$BT/$lane/build-$tag.log
fail() { echo "BUILD FAILED lane=$lane tag=$tag (\$1; log \$LOGF)"; tail -30 "\$LOGF"; exit 1; }
echo "=== bt build lane=$lane tag=$tag rev=$rev dirty_csrc_files=$dirty \$(date -Is) ===" > "\$LOGF"
set +u
source project/scripts/env.sh >> "\$LOGF" 2>&1
set -u
export MATHDX_ROOT=/pscratch/sd/r/rmf253/mathdx/nvidia-mathdx-25.12.0-cuda12/nvidia/mathdx/25.12
export mathdx_DIR=\$MATHDX_ROOT/lib/cmake/mathdx
export CMAKE_PREFIX_PATH=\$MATHDX_ROOT:\${CMAKE_PREFIX_PATH:-}
nvcc --version | tail -1 >> "\$LOGF"
cd csrc
cmake -DCMAKE_BUILD_TYPE=Release -Wno-dev -G Ninja -Dmathdx_DIR="\$mathdx_DIR" -S . -B "\$BUILD" >> "\$LOGF" 2>&1 || fail configure
cmake --build "\$BUILD" --target testFlashMoE --parallel \${BUILD_JOBS:-16} >> "\$LOGF" 2>&1 || fail compile
cp -f "\$BUILD/testFlashMoE" $BT/$lane/bins/testFlashMoE.$tag
echo "rev=$rev dirty_csrc_files=$dirty built=\$(date -Is)" > $BT/$lane/bins/testFlashMoE.$tag.info
ls -la $BT/$lane/bins/testFlashMoE.$tag
echo "BUILD_OK $BT/$lane/bins/testFlashMoE.$tag"
EOF
