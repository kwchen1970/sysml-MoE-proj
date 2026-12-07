# Where FlashMoE's kernel time goes: overhead breakdown (Dec 5–6)

Question: how much time does the in-kernel OS (scheduler, subscribers, coordination) cost,
and when does it become the bottleneck?

All runs: Perlmutter A100 (40 GB), S = 4,096 tokens/GPU, H = 2,048, I = 1,408, bM = 128,
top-2 and top-6, E = 16/32/64/128, 1, 2, 4 GPUs (one node) and 8 GPUs (two nodes).

## Versions

| Name | Commit | What it is |
|---|---|---|
| original / base | `2e577e9` | team code on Nov 4, before the optimization work |
| main | `148f1e6` | main as of Dec 5 |
| FUSE5 | `b4aae87` (`cursor/bt-fusecomb-f5-ce36`) | EPI47F GEMM stack + adaptive tile height (FUSE1) + expert-major enqueue (FUSE3) + atomic-free top-2 combine |
| FUSE5 port | branch `yawen/fuse5-sched-port` | FUSE5 + v2 trace driver + bitmap / hotpair / empty-dispatch behind build flags (all OFF = FUSE5) |

## Method

The team's project tracer (`FLASHMOE_PROJECT_TRACE`, v2 protocol) records one ordinary launch after
warmup and timing; tracing adds at most about 6% to latency. Untraced latency comes from separate
release builds. For each processor block (215 per GPU), `coord_split.py` splits its time inside the
kernel into:

- **task**: inside a GEMM0 / GEMM1 / combine task
- **start-up**: before its first task
- **waiting between tasks** ("steady"): gaps between its first and last task
- **tail**: after its last task

Averages are over the processor blocks of the slowest GPU, then over runs (5; 3 at 8 GPUs).
"Non-task share" = (start-up + waiting + tail) / kernel time.
`analyze_versions.py` gives a second measure (span − task-work bound, `coord_pct`). It differs from the
non-task share by up to 3.5 points. The poster uses the non-task share.

## Results

### 1. Original kernel: 10–15% of the time is outside tasks
`coord_split.csv` (base rows). Top-6 and top-2, 1 and 4 GPUs, every E from 16 to 128: 85–90% task work,
10–15% non-task. In the original code, start-up is the largest non-task part.

### 2. After optimization the non-task share grows (top-2)
| top-2, E = 16 | original | FUSE5 |
|---|---|---|
| 1 GPU | 10% | 18% |
| 4 GPUs | 15% | 39% |
| 8 GPUs (2 nodes) | (base does not launch on 2 nodes) | 79% |

Tasks get 1.2–1.7× faster, but the time between them does not shrink. On 4 GPUs it doubles in
absolute terms (0.21 → 0.48 ms at E = 16), and across nodes it is most of the kernel. Top-6 stays at
8–16% in every version.
Rerun on a second node (`rep_*.csv`, 4 GPUs, top-2, E = 16/32/64/128): within 1.1 points.

### 3. `main` gives wrong outputs on 2+ GPUs
`latency_correctness.csv`, `twogpu/`, `bisect/`:
- `main` (`148f1e6`) is 96–99% wrong on 2 and 4 GPUs, at both top-2 and top-6. 1 GPU is correct.
- `alyssa-hotpair`'s control is equally wrong on 2 GPUs, since it is built on main.
- FUSE5 is correct on 1, 2, 4 and 8 GPUs.
- Bisect over 4-GPU correctness: the first bad commit is **`40c588f` (EPI12)**; its parent `a62cb2f`
  (EPI11) is correct. The automated bisect logged EPI12 as SKIP because its top-6 run crashed
  (`cudaErrorIllegalAddress`), but its top-2 run is 98% wrong on all 4 ranks (`bisect/40c588f.k2.out`),
  so EPI12 is bad.
- Likely cause: EPI12 enabled the fused GEMM1→combine path for every `NVLINK_ONLY` topology, including
  multi-GPU (`os.cuh`). The FUSE line fixed this in `de47a89` ("fuse GEMM1->combine only when world<=1"),
  but the fix was never merged into main.
  **Do not use multi-GPU numbers from main or branches built on it.**

### 4. Scheduler changes on main, 1 GPU (`sched_ab_main_1gpu.csv`)
Variants of `alyssa-hotpair`, 8 interleaved rounds, 1 GPU (where main is correct). Only hotpair gives
a clear (small) gain: −1.06% at top-2 E = 128, −0.51% at top-6 E = 128. The bitmap variant
(`FLASHMOE_PROCESSOR_BITMAP=ON`, default test routing) is neutral to slightly slower.

### 5. Scheduler changes ported onto FUSE5 (`fuse5_sched_port/`)
- **Variants:**
  - ctrl: all flags off
  - affinity: hotpair + empty-dispatch
  - bitmap
  - all
  - stock FUSE5 (as a sanity check)
- **Correctness:** all correct on 1, 2 and 4 GPUs (0% error at top-2, ≤ 0.08% at top-6, i.e. FUSE5's normal level).
- **Timing:** 8 interleaved rounds; paired change vs ctrl with a 95% bootstrap CI (`ab_summary.csv`).
  - ctrl vs stock FUSE5: within ±0.3%.
  - affinity: 0.2–1.7% faster almost everywhere (best: 4 GPUs top-2 E = 128, −1.69% [−1.73, −1.64]).
  - bitmap: up to 4% slower on FUSE5 (top-6 1 GPU E = 128 +3.96%; 4 GPUs top-2 E = 128 +1.64%).
    Faster only at 1 GPU top-2 E = 16 (−0.73%).
  - all: −1.2% to +5.0%. Bitmap's slowdown cancels affinity's gain.
- **Non-task share** (traces, top-2, ctrl → all): changes by at most about 2 points (4 GPUs: 38→40%,
  25→23%, 30→28%; 1 GPU: about the same). Making the scheduler code cheaper does not remove the
  waiting, so most of it is tasks waiting for inputs (earlier steps, data from other GPUs), not
  scheduling work.

## Files
- `*.csv` at the top level: tables behind sections 1–4. `figure_data.csv` holds the numbers behind the poster figures.
- `figures/`: poster Figure 1 (original kernel) and Figure 5 (original vs FUSE5), plus a stand-alone Figure 1 with all values in ms.
- `bisect/`, `twogpu/`: correctness evidence for section 3.
- `fuse5_sched_port/`: section 5 (`ab.csv` has raw rows: round, variant, GPUs, k, E, ms, error %).
- Scripts:
  - `project/analysis/overhead_breakdown/`: `analyze_versions.py`, `coord_split.py`, `analyze_port.py`
  - `project/scripts/overhead_breakdown/`: Perlmutter job scripts. They expect a work dir at `$PSCRATCH/moe_work` with one git worktree per version under `src/`.

## Reproduce
```bash
# breakdown from trace runs (one <version>-k<k>-trace/events.csv per run directory)
python3 project/analysis/overhead_breakdown/coord_split.py RUNS_DIR project/analysis/expert_granularity
python3 project/analysis/overhead_breakdown/analyze_versions.py RUNS_DIR project/analysis/expert_granularity
# FUSE5 scheduler port: build + correctness + traces + A/B on one interactive node
salloc -N 1 -C gpu -q interactive -t 02:30:00 --gpus-per-node=4 -A m4999 bash project/scripts/overhead_breakdown/port_job.sh
python3 project/analysis/overhead_breakdown/analyze_port.py project/results/overhead_breakdown/fuse5_sched_port
```

## Caveats
- "Waiting between tasks" mixes waiting for earlier steps with waiting for remote data. Splitting the
  two needs a per-task ready timestamp (not recorded yet).
- The original-vs-FUSE5 comparison uses the team's Nov 4 code. FUSE5's speedups against the paper's
  code are in `project/results/paper_vs_fuse5/`.
- The bitmap result here uses the default test routing. The bitmap study in
  `project/results/processor_bitmap/` uses replayed routing on main and reports a gain.
