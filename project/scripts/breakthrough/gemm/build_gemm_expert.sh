#!/bin/bash
# Build the expert-shaped GEMM microbench (csrc/tests/gemm_expert.cu) on a Perlmutter login node.
#   build_gemm_expert.sh <src_root> <out_binary>
# src_root holds csrc/include and csrc/tests/gemm_expert.cu.
set -euo pipefail
SRC=${1:-/pscratch/sd/r/rmf253/moe-exp/bt/gemm/micro}
OUT=${2:-/pscratch/sd/r/rmf253/moe-exp/bt/gemm/bins/gemm_expert}
BASE=/pscratch/sd/r/rmf253/moe-exp
CUDA=/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9
MATHDX=/pscratch/sd/r/rmf253/mathdx/nvidia-mathdx-25.12.0-cuda12/nvidia/mathdx/25.12
CCCL="$BASE/single/csrc/cmake/cache/cccl/4f9d"
MATHLIB=/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/math_libs/12.9/targets/x86_64-linux/lib
"$CUDA/bin/nvcc" -O3 -std=c++20 -arch=sm_80 --expt-relaxed-constexpr -Xptxas -v \
  -DCURANDDX_DISABLE_CUTLASS_DEPENDENCY \
  -isystem "$CUDA/targets/x86_64-linux/include" \
  -isystem /opt/nvidia/hpc_sdk/Linux_x86_64/25.5/math_libs/12.9/include \
  -isystem "$CCCL/libcudacxx/include" -isystem "$CCCL/cub" -isystem "$CCCL/thrust" \
  -isystem "$MATHDX/include" -isystem "$MATHDX/external/cutlass/include" \
  "$SRC/csrc/tests/gemm_expert.cu" -o "$OUT" \
  -L"$MATHLIB" -Xlinker -rpath="$MATHLIB" -lcublas
echo "BUILD_OK $OUT"
