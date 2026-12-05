# Locality λ=0.2 vs paper (absolute ms)

Same style as the FUSE5 paper-suite plots, but **only the wire cases locality actually measured**. Paper/FUSE5 numbers are from FUSE5 T2C; locality from jobs `62715817` / `62715818` / `62715819`. **Not paired in one job.**

| Case | Paper | FUSE5 | Loc λ=0.2 | Loc vs paper |
|---|---:|---:|---:|---:|
| g8 S4096 E32 | 3.03 ms | 3.05 | 1.96 | **1.54×** |
| g8 S16384 E32 | 12.10 | 12.25 | 7.61 | **1.59×** |
| g16 S4096 E32 | 5.03 | 4.86 | 3.03 | **1.66×** |

## Graphs
- `latency_wire_cases.png` — all three cases, paper / FUSE5 / locality
- `latency_vs_tokens.png` — 8 GPU S∈{4096,16384}
- `latency_vs_gpus.png` — S=4096, 8 vs 16 GPU
- `speedup_vs_paper.png` — FUSE5 and locality speedups

No experts/FFN suite panels: locality was not swept on those axes.

Caveat: λ bias changes expert choice; `error_pct=0` is same-bias kernel check, not quality-matched to unbiased MoE.
