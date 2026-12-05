#!/usr/bin/env bash
# Build locality-biased FlashMoE on Perlmutter pscratch (run on a login or build node).
set -euo pipefail
BT=${BT:-/pscratch/sd/r/rmf253/moe-exp/bt}
LANE=$BT/locality
REPO=${REPO:-$LANE/repo}
TAG=${TAG:-loc1}
# shellcheck disable=SC1090
source "${ENV_SH:-$BT/broker/repo/project/scripts/env.sh}"
module load libfabric/1.20.1 2>/dev/null || true
mkdir -p "$LANE/bins" "$LANE/build-$TAG"
cd "$REPO/csrc"
cmake -S . -B "$LANE/build-$TAG" -DFLASHMOE_PROJECT_TRACE=OFF
cmake --build "$LANE/build-$TAG" -j 8 --target testFlashMoE
cp -f "$LANE/build-$TAG/testFlashMoE" "$LANE/bins/testFlashMoE.$TAG"
chmod +x "$LANE/bins/testFlashMoE.$TAG"
echo "BIN=$LANE/bins/testFlashMoE.$TAG"
"$LANE/bins/testFlashMoE.$TAG" --help 2>/dev/null | head -2 || true
git -C "$REPO" rev-parse --short HEAD | tee "$LANE/bins/testFlashMoE.$TAG.info"
