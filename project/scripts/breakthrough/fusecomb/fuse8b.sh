#!/usr/bin/env bash
# BT-FUSE-8 Phase B: Phase A + gathered-A multi-peer M-tile (E>=128).
export FLASHMOE_F8=2
exec "$(dirname "$0")/testFlashMoE.fuse8" "$@"
