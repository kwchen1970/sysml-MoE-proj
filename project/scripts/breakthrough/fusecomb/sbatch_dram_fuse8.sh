#!/bin/bash
#SBATCH -c 32
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none
#SBATCH --export=ALL
# BT-FUSE-8 F8A-only: per-rank DRAM read of fuse8a (F8=1, E>=128 gated) vs DEDUP keep
# at 4 GPU E=128 (primary) and E=32 (control; F8 off so should match keep).
# Pin hbm40g via broker BT_CONSTRAINT / -C gpu&hbm40g (do not put bare -C in SBATCH_ARGS).
set -uo pipefail
B=/pscratch/sd/r/rmf253/moe-exp/bt
# shellcheck disable=SC1091
source "$B/broker/repo/project/scripts/env.sh"
OUT=$B/fusecomb/out/prof-fuse8a-${SLURM_JOB_ID}
mkdir -p "$OUT"
NCU=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/profilers/13.2/Nsight_Compute/ncu
MG=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct
export NVSHMEM_REMOTE_TRANSPORT=none
KEEP=$B/keep/testFlashMoE.dedupf5e32.keep
F8A=$B/fusecomb/bins/fuse8a.sh
dcgmi profile --pause >/dev/null 2>&1 || true
for V in keep fuse8a; do
  if [[ $V == keep ]]; then BIN=$KEEP; else BIN=$F8A; fi
  for E in 128 32; do
    timeout -k 15 240 srun --overlap --mpi=cray_shasta -N 1 -n 4 --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none -c 8 \
      env CUDA_VISIBLE_DEVICES=0,1,2,3 "$NCU" --kernel-name regex:moe::forward --kernel-name-base demangled \
      --launch-skip 1 --launch-count 1 --metrics "$MG" --cache-control none --clock-control none \
      -f -o "$OUT/${V}_g4_E${E}_r%q{SLURM_PROCID}" "$BIN" 4096 2048 2048 "$E" 2 0 1 1 > "$OUT/${V}_g4_E${E}.log" 2>&1
    echo "ncu $V g4 E=$E rc=$?"
  done
done
dcgmi profile --resume >/dev/null 2>&1 || true
for r in "$OUT"/*.ncu-rep; do
  [[ -f $r ]] || continue
  "$NCU" --import "$r" --page raw --csv --metrics "$MG" > "${r%.ncu-rep}.csv" 2>&1
  echo "== $(basename "$r")"; grep -E 'gpu__time_duration|dram__bytes_read|dram__bytes_write|lts__t_sector_hit' "${r%.ncu-rep}.csv" | cut -c1-200
done
echo DONE
