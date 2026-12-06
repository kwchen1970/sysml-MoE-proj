# Locality λ=0.2 vs paper

Same style as the FUSE5 paper-suite plots: **Paper** baseline + **Locality λ=0.2** only (no FUSE5 bars). Wire cases locality actually measured.

| Case | Paper | Loc λ=0.2 | Loc vs paper |
|---|---:|---:|---:|
| g8 S4096 E32 | 3.03 ms | 1.96 | **1.54×** |
| g8 S16384 E32 | 12.10 | 7.61 | **1.59×** |
| g16 S4096 E32 | 5.03 | 3.03 | **1.66×** |

Paper ms from FUSE5 T2C; locality from jobs `62715817` / `62715818` / `62715819` (absolute ms, not paired).

## Graphs
- `latency_wire_cases.png` — three wire cases, paper vs locality
- `latency_vs_tokens.png` — 8 GPU, S∈{4096,16384}
- `latency_vs_gpus.png` — S=4096, 8 vs 16 GPU
- `speedup_vs_paper.png` — locality speedup vs paper

`compare.csv` still records FUSE5 for provenance; it is not plotted.

Caveat: λ bias changes expert choice; `error_pct=0` is same-bias kernel check, not quality-matched to unbiased MoE.
