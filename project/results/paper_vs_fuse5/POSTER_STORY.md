# Poster story: profile → decisions → changes → results

One cohesive arc for FlashMoE on Perlmutter A100s. Baseline for profiling: **EPI47F**. Final keep: **FUSE5** (FUSE1+FUSE3+atomic-free pair combine on EPI47F). Suite geo vs paper (T2C): **~1.18×**.

---

## Quick links (copy / open)

### Change diagrams (before → after)

Folder: `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/diagrams/`  
Store: `/Users/ryanfujii/Library/Application Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/media/results-sweeps/diagrams/`

| Diagram | What it shows | Preview | Absolute PNG |
|---|---|---|---|
| Regimes | Why 1/4 vs 8/16 need different levers | ![regimes](diagrams/01_regimes.png) | `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/diagrams/01_regimes.png` |
| Shared-A | One A load for gate+up | ![shared-a](diagrams/02_shared_a.png) | `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/diagrams/02_shared_a.png` |
| FUSE1 tiles | Drop empty half of bM=128 when EC≤64 | ![fuse1](diagrams/03_fuse1_tiles.png) | `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/diagrams/03_fuse1_tiles.png` |
| FUSE3 scan | Peer-major thrash → expert-major L2 reuse | ![fuse3](diagrams/04_fuse3_scan.png) | `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/diagrams/04_fuse3_scan.png` |
| FUSE5 combine | CAS contention → pair buffers + add | ![fuse5](diagrams/05_fuse5_combine.png) | `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/diagrams/05_fuse5_combine.png` |

| Slab / peer glossary | What a slab and peer are; why scan order matters | ![slab peer](diagrams/06_slab_peer_explained.png) | `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/diagrams/06_slab_peer_explained.png` |

SVG originals sit beside each PNG (same basename).

### Glossary (quick)

- **Rank** — GPU’s ID in the job (`0 … W−1`).
- **Peer** — another rank (source GPU), not another expert.
- **Slab** — up to `EC` token rows that **one rank** sends to **one expert** (`EC ≈ S·k/E`).
- **Peers of expert E** — the W slabs arriving for E (one from each rank).
- **Expert-major** — process all peers of E0, then E1, … (weights stay in L2).
- **Peer-major** — process all experts of P0, then P1, … (weights thrash).

### Result graphs (this folder)

| Graph | Preview | Absolute path |
|---|---|---|
| Experts | ![latency vs experts](latency_vs_experts.png) | `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/latency_vs_experts.png` |
| Tokens | ![latency vs tokens](latency_vs_tokens.png) | `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/latency_vs_tokens.png` |
| GPUs | ![latency vs gpus](latency_vs_gpus.png) | `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/latency_vs_gpus.png` |
| Speedup (anchor) | ![speedup vs paper](speedup_vs_paper.png) | `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/speedup_vs_paper.png` |
| Speedup (suite) | ![speedup suite](speedup_vs_paper_suite.png) | `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/speedup_vs_paper_suite.png` |
| FFN (4 GPU only) | ![latency vs ffn](latency_vs_ffn.png) | `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/latency_vs_ffn.png` |

Same PNGs in Project store:

- `/Users/ryanfujii/Library/Application Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/media/results-sweeps/`

### Profiling evidence (motivation)

| Doc | Absolute path |
|---|---|
| Phase timeline (1/4/8/16 regimes) | `/Users/ryanfujii/Library/Application Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/breakthrough/profile-timeline.md` |
| NCU / CAS stalls / DRAM | `/Users/ryanfujii/Library/Application Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/breakthrough/profile-ncu-epi47f.md` |
| Comm / Slingshot microbench | `/Users/ryanfujii/Library/Application Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/breakthrough/profile-comm-microbench.md` |
| g8 S16384 wire analysis | `/Users/ryanfujii/Library/Application Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/breakthrough/epi47f-vs-paper-g8-s16384.md` |
| FUSE5 mechanism deep dive | `/Users/ryanfujii/Library/Application Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/fuse5-explained.md` |
| EPI47F keep base | `/Users/ryanfujii/Library/Application Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/moe-keep-stack-combined.md` |

### Data CSVs

| File | Absolute path |
|---|---|
| Plot CSV (T2C flattened) | `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/compare.csv` |
| FUSE5 T2C cases | `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/fuse5_t2c_cases.csv` |
| FUSE5 T2 cases | `/Users/ryanfujii/CS5470/sysml-MoE-proj/project/results/paper_vs_fuse5/fuse5_t2_cases.csv` |

---

## The three regimes the profiler found

![regimes overview](diagrams/01_regimes.png)

Phase timeline + NCU ([profile-timeline.md](/Users/ryanfujii/Library/Application%20Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/breakthrough/profile-timeline.md), [profile-ncu-epi47f.md](/Users/ryanfujii/Library/Application%20Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/breakthrough/profile-ncu-epi47f.md); jobs 62572652 / 62572022 / 62572023) attributed **95–99%** of CTA time.

| Regime | What dominates | Implication |
|---|---|---|
| **1 / 4 GPU, E=32** | Local compute + combine | On-GPU fuse/combine/tile work can pay |
| **4 GPU, E=128** | DRAM + tile padding | Weights re-streamed; half-empty 128-row tiles |
| **8 / 16 GPU** | Network (`wait_dep` 41–54%) | Local speedups vanish into Slingshot ~12 GB/s |

That split *is* why the keep stack attacked 1/4 GPU hard and why multi-node needed a different lever (bytes on the wire), not more scheduler polish.

**Corroborating result graphs:** [latency_vs_gpus.png](latency_vs_gpus.png) · [speedup_vs_paper.png](speedup_vs_paper.png)

---

## Avenue → profile evidence → change → benchmark proof

### 1. Shared-A gated GEMM0 + smem fuse + dispatch trim (EPI47F base)

![shared-a](diagrams/02_shared_a.png)

- **Profile / prior A/B:** Gate and up both need the same A tile; fuse epilogue skips a gmem round-trip on 1 GPU; too many CTAs stuck in dispatch delays GEMM start. See [moe-keep-stack-combined.md](/Users/ryanfujii/Library/Application%20Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/moe-keep-stack-combined.md).
- **Change:** Load A once (two accumulators); ARCH6 smem-resident fuse (`world≤1`); dispatch share 75%→62.5%.
- **Proof:** EPI47F ~1.11× vs paper (Dec 1 suite); forms the base FUSE1/3/5 stack on. CSV: [paper_vs_epi47_fixed.csv](paper_vs_epi47_fixed.csv).

### 2. Adaptive tile height — FUSE1

![fuse1 tiles](diagrams/03_fuse1_tiles.png)

- **Profile:** At E=128, EC=64 so every `bM=128` tile is **≥50% padding**; useful TF collapses; DRAM at g4 E128 **~4.1 GB/rank vs ~0.8 GB ideal** (~5×). Evidence: [profile-ncu-epi47f.md](/Users/ryanfujii/Library/Application%20Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/breakthrough/profile-ncu-epi47f.md) §3, [profile-timeline.md](/Users/ryanfujii/Library/Application%20Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/breakthrough/profile-timeline.md) §5.
- **Change:** Use `bM=64` **only when** `EC≤64` (leave full tiles on `bM=128`).
- **Proof:** T2C vs paper — g4 E128 **~1.32×**, g4 S1024 **~1.36×**. Graph: [latency_vs_experts.png](latency_vs_experts.png) · data: [fuse5_t2c_cases.csv](fuse5_t2c_cases.csv).

### 3. Expert-major scan — FUSE3

![fuse3 scan](diagrams/04_fuse3_scan.png)

- **Profile:** Peer-major enqueue walks all experts of peer0 then peer1 → same expert’s ~24 MB weights fall out of L2 and are re-read (same DRAM 5× story). Evidence: [profile-ncu-epi47f.md](/Users/ryanfujii/Library/Application%20Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/breakthrough/profile-ncu-epi47f.md), [fuse5-explained.md](/Users/ryanfujii/Library/Application%20Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/fuse5-explained.md) §3.
- **Change:** Visit flags expert-major so all peers of one expert enqueue back-to-back.
- **Proof:** Smaller but real: g4 E128 further ~−4% vs FUSE1; still visible in experts sweep [latency_vs_experts.png](latency_vs_experts.png).

### 4. Atomic-free pair combine — FUSE5

![fuse5 combine](diagrams/05_fuse5_combine.png)

- **Profile:** bf16x2 `ATOMG.CAS` combine = **16.7% of warp-stall samples** at g1 E32; ~**0.27–0.30 ms**; ~**18% of CTA time** in combine at g4 E32. Evidence: [profile-ncu-epi47f.md](/Users/ryanfujii/Library/Application%20Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/breakthrough/profile-ncu-epi47f.md) §2, [profile-timeline.md](/Users/ryanfujii/Library/Application%20Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/breakthrough/profile-timeline.md) §4, [fuse5-explained.md](/Users/ryanfujii/Library/Application%20Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/fuse5-explained.md) §4.
- **Change:** For `k=2`, `E≤32`: write the two contributions to separate buffers, then one add (no CAS).
- **Proof:** vs FUSE1 T2/T2C **+1.8–2.2%** suite; g1 vs paper **~1.40×**. Graphs: [speedup_vs_paper.png](speedup_vs_paper.png) · [speedup_vs_paper_suite.png](speedup_vs_paper_suite.png) · [latency_vs_tokens.png](latency_vs_tokens.png).

### 5. Why not “more scheduler” / more local fuse at 8–16 GPU

![regimes](diagrams/01_regimes.png)

- **Profile:** Compute finishes ~1.6 ms at g8 while kernel ends ~3.0 ms; last return on the wire ~1.25 ms after issue; EPI’s faster GEMM0 **does not move** end-to-end time. Evidence: [profile-timeline.md](/Users/ryanfujii/Library/Application%20Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/breakthrough/profile-timeline.md) §3, [profile-comm-microbench.md](/Users/ryanfujii/Library/Application%20Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/breakthrough/profile-comm-microbench.md), [epi47f-vs-paper-g8-s16384.md](/Users/ryanfujii/Library/Application%20Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/breakthrough/epi47f-vs-paper-g8-s16384.md).
- **Decision:** Kill overlap-only scheduler bets (e.g. remote-first MIXED was marginal). Multi-node headroom is **fewer bytes** (dedup diagnostics), not CTA reordering.
- **Proof:** [latency_vs_gpus.png](latency_vs_gpus.png) · [speedup_vs_paper.png](speedup_vs_paper.png) — clear 1/4 GPU win, near-parity at 8/16.

---

## Poster figure recipe (matches this arc)

| Panel | Role | Open / copy |
|---|---|---|
| A | **Motivation:** regimes (optional new plot from timeline table) | Build from [profile-timeline.md](/Users/ryanfujii/Library/Application%20Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/breakthrough/profile-timeline.md) CTA % table |
| B | **Motivation / result:** E=128 cliff | [latency_vs_experts.png](latency_vs_experts.png) |
| C | **Result:** tokens + scale | [latency_vs_tokens.png](latency_vs_tokens.png), [latency_vs_gpus.png](latency_vs_gpus.png) or [speedup_vs_paper.png](speedup_vs_paper.png) |
| D | **Mechanism sketch** | [fuse5-explained.md](/Users/ryanfujii/Library/Application%20Support/Cursor/AgentStores/cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/docs/fuse5-explained.md) (CAS → pair) |

Skip on poster: [latency_vs_ffn.png](latency_vs_ffn.png) (4 GPU only); [speedup_vs_paper_suite.png](speedup_vs_paper_suite.png) (too dense — fine as backup).

---

## One-sentence through-line

> Profiling showed 1/4 GPU were limited by padded tiles, weight re-reads, and CAS combine stalls, while 8/16 GPU were wire-bound—so we fixed the SM-side bottlenecks (shared-A, adaptive `bM`, expert-major enqueue, atomic-free combine) and the suite confirmed ~1.18× vs paper where local work dominates, with gains fading once the NIC sets the critical path.
