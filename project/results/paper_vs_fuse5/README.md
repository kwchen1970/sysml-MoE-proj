# Paper vs FUSE5 sweep plots

Paper stock vs current keep stack **FUSE5** (`BT-FUSE-5`, branch `cursor/bt-fusecomb-f5-ce36` @ `b4aae87`) on the breakthrough 20-case suite.

## Source runs

| Role | Jobs | File |
|---|---|---|
| **T2C confirm (plots)** | `62587467`, `62592525`, `62592526` | `fuse5_t2c_cases.csv` |
| T2 (cross-check only) | `62592596`, `62594930`, `62587625` | `fuse5_t2_cases.csv` |
| Older EPI47F baseline | Dec 1 suite | `paper_vs_epi47_fixed.csv` |

Primary plotting CSV: `compare.csv` (flattened from T2C; excludes the util duplicate). Suite geo vs paper on T2C: **1.177x**. Error bars on FUSE5 are ±1σ from `cand_cv_pct` (n=8).

## Plots

| File | What it shows | Coverage |
|---|---|---|
| `latency_vs_experts.png` | Latency vs E ∈ {8,16,32,128} | **4 & 8 GPU**; S=4096, I=2048 fixed |
| `latency_vs_ffn.png` | Latency vs I ∈ {1024,2048,4096,8192} | **4 GPU only**; S=4096, E=32 fixed |
| `latency_vs_tokens.png` | Latency vs S ∈ {1024,4096,8192,16384} | **4 & 8 GPU**; E=32, I=2048 fixed |
| `latency_vs_gpus.png` | Latency vs GPU count | **1/4/8/16** at S=4096, E=32, I=2048 |
| `speedup_vs_paper.png` | FUSE5/paper at the GPU-scale anchor | same anchor as above |
| `speedup_vs_paper_suite.png` | Per-case speedup across the full suite | all 19 non-util cases |

## Enough data? (honest)

| Axis | Supported? | Notes |
|---|---|---|
| Experts (E) | **Yes** (4/8 GPU) | 1/16 GPU only sample E=32 (scale/util), not a sweep |
| FFN / intermediate (I) | **Partial — 4 GPU only** | 8/16 GPU suite never varies I; do not invent 8-GPU FFN points |
| Tokens (S) | **Yes** (4/8 GPU) | 1/16 GPU only S=4096 |
| GPU count | **Yes** | Anchor point at each of 1/4/8/16 |
| Speedup vs paper | **Yes** | Full suite + anchor scale plot |

## Missing / not fabricated

- FFN sweep at 8 or 16 GPU
- Experts or tokens sweeps at 1 or 16 GPU
- Dedicated H (hidden) or k (top-k) sweeps — suite holds H=2048, k=2

Regenerate: `python project/analysis/paper_vs_fuse5/plot_sweeps.py` (writes into this folder).
