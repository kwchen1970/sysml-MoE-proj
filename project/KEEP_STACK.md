# Combined keep stack (EPI47 tip)

Single consolidated tip of gated keeps from the multi-agent Perlmutter A100 hunt.
Source tip: `729097a` (Job **61510170**). Squashed onto `main` as this branch.

## Promoted stack (in order)

| Step | Change | Gate evidence |
|---|---|---|
| BK64 | `bK=64/pS=1` | Anchor −14.6% vs prior SCHED affinity baseline |
| HYB2 | Shared-A gated GEMM0 (`I<4096 && k<=2`) | ~−5–6% mean vs BK64 |
| HYB17 | Direct rmem→gmem C store | Geo −4.696% vs BK64 / −1.274% vs HYB2 |
| NCU10 | Shared-A ElementC reg-gate → GEMM0 `pS0=2` | Geo −2.011% vs HYB17 (Job 61394275) |
| ARCH6 | Smem-resident fuse | Geo −3.260% vs NCU10 (Job 61423088) |
| **EPI47** | Dispatch CTA share **75%→62.5% (5/8)**; keep shared-A `pS0=2`, default `pS1`, bounds=1 | Geo **−3.838%** vs ARCH6 (Job 61510170) |

Compound suite geo (best-effort): **EPI47 ≈ −13.1% vs BK64**, **≈ −8.8% vs HYB17**. Not a single end-to-end gate.

## Shape locks / bans (do not reopen without new NCU)

No unfuse, PreferL1, CTA doorbell skip, racy steal, `bM=64`, strip-fusion; partner-first, skip fuse pre-copy syncthreads, CTA role-split, dispatch 56.25% — toxic or flat on EPI47 stack.

## Paper benchmark (Perlmutter)

Paper protocol lives under `project/scripts/benchmark_confirmation/` (§4 shapes: H=2048, k=2, BF16 gated, eager).

```bash
# On Perlmutter, after sshproxy:
# 1) Build paper stock (main) and this tip into two binaries
# 2) Submit: project/scripts/benchmark_confirmation/sbatch_paper_vs_epi47.sh
```

See that sbatch for the A/B. Requires A100 allocation (`m4999_g`) — not runnable from Cursor managed cloud without NERSC access.
