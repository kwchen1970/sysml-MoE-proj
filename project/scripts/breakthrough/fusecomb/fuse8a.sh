#!/usr/bin/env bash
# BT-FUSE-8 Phase A: delay-enqueue until all NVLink peers ready for each local expert.
export FLASHMOE_F8=1
exec "$(dirname "$0")/testFlashMoE.fuse8" "$@"
