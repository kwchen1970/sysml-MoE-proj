#!/usr/bin/env bash
# BT-FUSE-8 Phase A: delay-enqueue until all NVLink peers ready for each local expert.
# Binary host-gates to E>=128 (fuse8::MIN_E); E=32 / world=1 stay on stock path.
export FLASHMOE_F8=1
exec "$(dirname "$0")/testFlashMoE.fuse8" "$@"
