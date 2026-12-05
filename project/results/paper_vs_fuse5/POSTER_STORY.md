# Poster story: profile → decisions → changes → results

One cohesive arc for FlashMoE on Perlmutter A100s. Baseline for profiling: **EPI47F**. Final keep: **FUSE5** (FUSE1+FUSE3+atomic-free pair combine on EPI47F). Suite geo vs paper (T2C): **~1.18×**.

---

## The three regimes the profiler found

Phase timeline + NCU (`docs/breakthrough/profile-timeline.md`, `profile-ncu-epi47f.md`; jobs 62572652 / 62572022 / 62572023) attributed **95–99%** of CTA time.

| Regime | What dominates | Implication |
|---|---|---|
| **1 / 4 GPU, E=32** | Local compute + combine | On-GPU fuse/combine/tile work can pay |
| **4 GPU, E=128** | DRAM + tile padding | Weights re-streamed; half-empty 128-row tiles |
| **8 / 16 GPU** | Network (`wait_dep` 41–54%) | Local speedups vanish into Slingshot ~12 GB/s |

That split *is* why the keep stack attacked 1/4 GPU hard and why multi-node needed a different lever (bytes on the wire), not more scheduler polish.

---

## Avenue → profile evidence → change → benchmark proof

### 1. Shared-A gated GEMM0 + smem fuse + dispatch trim (EPI47F base)

- **Profile / prior A/B:** Gate and up both need the same A tile; fuse epilogue skips a gmem round-trip on 1 GPU; too many CTAs stuck in dispatch delays GEMM start.
- **Change:** Load A once (two accumulators); ARCH6 smem-resident fuse (`world≤1`); dispatch share 75%→62.5%.
- **Proof:** EPI47F ~1.11× vs paper (Dec 1 suite); forms the base FUSE1/3/5 stack on.

### 2. Adaptive tile height — FUSE1

- **Profile:** At E=128, EC=64 so every `bM=128` tile is **≥50% padding**; useful TF collapses; DRAM at g4 E128 **~4.1 GB/rank vs ~0.8 GB ideal** (~5×).
- **Change:** Use `bM=64` **only when** `EC≤64` (leave full tiles on `bM=128`).
- **Proof:** T2C vs paper — g4 E128 **~1.32×**, g4 S1024 **~1.36×**; suite includes those wins in the ~1.18× geo.

### 3. Expert-major scan — FUSE3

- **Profile:** Peer-major enqueue walks all experts of peer0 then peer1 → same expert’s ~24 MB weights fall out of L2 and are re-read (same DRAM 5× story).
- **Change:** Visit flags expert-major so all peers of one expert enqueue back-to-back.
- **Proof:** Smaller but real: g4 E128 further ~−4% vs FUSE1; FUSE-4 NCU still ~3× ideal (full multi-peer batching not built).

### 4. Atomic-free pair combine — FUSE5

- **Profile:** bf16x2 `ATOMG.CAS` combine = **16.7% of warp-stall samples** at g1 E32; ~**0.27–0.30 ms**; ~**18% of CTA time** in combine at g4 E32.
- **Change:** For `k=2`, `E≤32`: write the two contributions to separate buffers, then one add (no CAS).
- **Proof:** vs FUSE1 T2/T2C **+1.8–2.2%** suite; g1 vs paper **~1.40×**. At 8 GPU E32 slightly flat/negative (extra memset/reduce not worth it on the wire path).

### 5. Why not “more scheduler” / more local fuse at 8–16 GPU

- **Profile:** Compute finishes ~1.6 ms at g8 while kernel ends ~3.0 ms; last return on the wire ~1.25 ms after issue; EPI’s faster GEMM0 **does not move** end-to-end time.
- **Decision:** Kill overlap-only scheduler bets (e.g. remote-first MIXED was marginal). Multi-node headroom is **fewer bytes** (dedup diagnostics), not CTA reordering.
- **Proof:** `latency_vs_gpus` / `speedup_vs_paper` — clear 1/4 GPU win, near-parity at 8/16.

---

## Poster figure recipe (matches this arc)

| Panel | Role | Asset |
|---|---|---|
| A | **Motivation:** regimes (optional new plot from timeline table) | CTA %: gemm / combine / wait_dep by GPU count |
| B | **Motivation:** E=128 cliff / DRAM | `latency_vs_experts.png` (+ optional DRAM vs ideal bar from NCU numbers) |
| C | **Result:** tokens + scale | `latency_vs_tokens.png`, `latency_vs_gpus.png` or `speedup_vs_paper.png` |
| D | **Mechanism sketch** | CAS → pair buffers; or shared-A one-liner diagram |

Skip on poster: FFN-only-4GPU plot; full-suite speedup bar (too dense).

---

## One-sentence through-line

> Profiling showed 1/4 GPU were limited by padded tiles, weight re-reads, and CAS combine stalls, while 8/16 GPU were wire-bound—so we fixed the SM-side bottlenecks (shared-A, adaptive `bM`, expert-major enqueue, atomic-free combine) and the suite confirmed ~1.18× vs paper where local work dominates, with gains fading once the NIC sets the critical path.

## Sources

- Profiles: `docs/breakthrough/profile-timeline.md`, `profile-ncu-epi47f.md`, `profile-comm-microbench.md`
- Mechanism deep dive: `docs/fuse5-explained.md`
- Keep base: `docs/moe-keep-stack-combined.md`
- Result plots: `media/results-sweeps/`, `project/results/paper_vs_fuse5/`
