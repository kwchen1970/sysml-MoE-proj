# Expert-major hard evidence (FUSE1 vs FUSE3 NCU)

Source job: **62714860** (`hard-dram`) on Perlmutter, 4 GPU, bins `testFlashMoE.fuse1` / `testFlashMoE.fuse3`.

Raw per-rank NCU exports: `$BT/fusecomb/out/prof-62714860/*.csv`  
Aggregated table: [`ncu_fuse1_fuse3_g4.csv`](./ncu_fuse1_fuse3_g4.csv)

## Figures

| File | Meaning |
|---|---|
| [`01_dram_ideal_vs_fuse1_vs_fuse3.png`](./01_dram_ideal_vs_fuse1_vs_fuse3.png) | g4 E=128 DRAM read/rank: ideal weights once (0.805 GB) vs FUSE1 mean **3.36 GB** vs FUSE3 mean **3.22 GB** |
| [`02_l2_hit_rate.png`](./02_l2_hit_rate.png) | g4 E=32 / E=128 L2 sector hit % (FUSE1 vs FUSE3 means) |

## Means (4 ranks)

| case | ideal weights GB | FUSE1 DRAM GB | FUSE3 DRAM GB | FUSE1 L2 % | FUSE3 L2 % |
|---|---:|---:|---:|---:|---:|
| g4 E=128 | 0.805 | 3.356 | 3.217 | 76.5 | 77.2 |
| g4 E=32 | 0.201 (local) | 1.127 | 1.177 | 80.8 | 83.5 |

Honest read: expert-major (FUSE3) only slightly reduces DRAM vs FUSE1 at E=128 (~4%); still ~4× ideal. Matches registry BT-FUSE-4 note (still ~3× after FUSE3).
