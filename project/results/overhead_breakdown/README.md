# Where FlashMoE's kernel time goes, and what all the optimizations add up to

Research question: how much time does FlashMoE's in-kernel OS (scheduler, subscribers, coordination)
cost, and when does it become the bottleneck?

## Summary (plain language)

1. **In the original kernel the scheduler is cheap.** 85–90% of each worker's time is spent running tasks
   (the experts' matrix multiplies and the combine); 10–15% is spent outside tasks.
2. **The task-side optimizations make tasks about 40% faster, but the time outside tasks does not shrink.**
   It stays about the same on 1 GPU and doubles on 4 GPUs, so it becomes a bigger share (up to 39%). Across
   two nodes, 61–79% of the time is spent outside tasks, mostly waiting for data.
3. **Making the scheduler code cheaper does not shrink that time either.** With bitmap and affinity added to
   the optimized kernel, the time outside tasks changes by −10% to +7%, and latency by −1% to +5%.
4. **Everything combined, one MoE layer runs 1.08–1.51× faster than the original kernel on one node**, almost
   all of it from the task-side changes. Across nodes, faster tasks give about 1.0×, and sending fewer tokens
   between nodes (locality) gives 1.54–1.66× over the paper's FlashMoE.
5. **`main` gives wrong outputs on 2+ GPUs** (96–99% of elements wrong) since commit `40c588f` (EPI12).
6. **All of this is for one MoE layer's forward pass, not a whole model** (see "What this does and does not
   tell you").

## What is measured

Every number is for **one MoE layer**, meaning one launch of the FlashMoE kernel. One launch does all of:
1. route each token to its experts
2. send tokens to the GPUs that hold those experts
3. run the experts' two matrix multiplies (GEMM0 and GEMM1)
4. combine the expert outputs back into each token's result

Test layer: 4,096 tokens per GPU, hidden size H = 2,048, expert width I = 1,408 (2,048 in the cross-node
runs), 16–128 experts, top-2 or top-6 routing, bf16, A100 GPUs on Perlmutter.

How latency is timed: the test driver launches the layer many times after a warmup. The reported number is
the mean time per launch on the slowest GPU, since the layer is not finished until every GPU is.

Why a 1.5× speedup is plausible: at top-2, the useful math in one layer would take 0.45 ms at the A100's
peak (312 TFLOP/s).
- Original kernel: 1.45 ms, about 31% of peak.
- Optimized kernel: 0.97 ms, about 47% of peak.
- At top-6: 32% → 38% of peak.

## Names

| Name in this folder / on the poster | Commit or branch | What it is |
|---|---|---|
| **original** (base) | `2e577e9` | team code on Nov 4, before the optimization work |
| main | `148f1e6` | main as of Dec 5 (wrong outputs on 2+ GPUs, see result 3) |
| **optimized kernel** (FUSE5) | `b4aae87`, `cursor/bt-fusecomb-f5-ce36` | GEMM/epilogue tuning (EPI47F) + adaptive tile height (FUSE1) + expert-major enqueue (FUSE3) + atomic-free top-2 combine |
| port | branch `yawen/fuse5-sched-port` | optimized kernel + bitmap (`FLASHMOE_PROCESSOR_BITMAP`), hotpair (`FLASHMOE_HOTPAIR`) and empty-dispatch (`FLASHMOE_EMPTY_DISPATCH`) behind build flags; all off = optimized kernel |
| paper FlashMoE | see `project/results/paper_vs_fuse5/` | the paper's code, used as the baseline across nodes |

The optimized kernel's tile rule ("64-row tiles iff EC ≤ 64") is the same rule as the padding study's
"use 64-row tiles when 128-row tiles would pad ≥ 50% of rows". In our runs it switches to 64-row tiles only
at top-2, E = 128 (EC = 64), which is the case where 50% of rows would be padding. Expert-major enqueue only
has an effect with 2+ GPUs.

## Method: splitting each worker's time

The team's project tracer (`FLASHMOE_PROJECT_TRACE`, v2 protocol) records one ordinary launch after
warmup and timing; it adds at most about 6% to latency. Latency numbers come from separate untraced builds.

For each processor block (215 per GPU), `coord_split.py` splits its time inside the launch into:
- **task work**: inside a GEMM0 / GEMM1 / combine task
- **start-up**: before its first task
- **waiting between tasks**: gaps between its first and last task
- **tail**: after its last task

Values are averaged over the processor blocks of the slowest GPU, then over runs (5; 3 at 8 GPUs).
"Time outside tasks" = start-up + waiting + tail.

`analyze_versions.py` gives a second measure (span − task-work bound, `coord_pct`). It differs from this
one by up to 3.5 points, and the poster uses this one.

## Results

### 1. Original kernel: 10–15% of the time is outside tasks
`figures/where_time_goes.png` and `figures/where_time_goes_with_ms.png`; data in `coord_split.csv` (base rows).
- At E = 16: top-6 is 90% / 86% task work (1 / 4 GPUs) and top-2 is 90% / 85%.
- Every E from 16 to 128 shows 10–15% outside tasks.
- In the original code, start-up is the largest non-task part.

### 2. After the task-side optimizations, the time outside tasks does not shrink
`figures/task_vs_outside_time.png`, top-2, E = 16, ms per processor block:

| | task work: original → optimized | outside tasks: original → optimized | share outside tasks |
|---|---|---|---|
| 1 GPU | 1.29 → 0.75 (−42%) | 0.15 → 0.17 (+13%) | 10% → 18% |
| 4 GPUs | 1.25 → 0.76 (−40%) | 0.21 → 0.48 (+122%) | 15% → 39% |
| 8 GPUs (2 nodes) | (original cannot launch on 2 nodes) | optimized: 2.59 ms outside vs 0.69 ms task | 79% |

- **Other expert counts:** at E = 64 and 128 the direction is the same.
- **Top-6:** stays at 8–16% in every version.
- **Rerun:** repeating the 4-GPU top-2 runs on a second node agreed within 1.1 points (`rep_*.csv`).
- **Interpretation:** on 1 GPU the share rises mainly because tasks shrank around an unchanged gap. On 4 GPUs
  the gap itself doubles, most likely from waiting for data from other GPUs.

### 3. `main` gives wrong outputs on 2+ GPUs
`latency_correctness.csv`, `twogpu/`, `bisect/`
- **Who is affected:**
  - `main` (`148f1e6`) is 96–99% wrong on 2 and 4 GPUs at top-2 and top-6. 1 GPU is correct.
  - `alyssa-hotpair`'s control is equally wrong on 2 GPUs, since it is built on main.
  - The optimized kernel is correct on 1, 2, 4 and 8 GPUs.
- **Bisect:** over 4-GPU correctness, the first bad commit is **`40c588f` (EPI12)**; its parent `a62cb2f` (EPI11) is
  correct. The automated bisect logged EPI12 as SKIP because its top-6 run crashed (`cudaErrorIllegalAddress`),
  but its top-2 run is 98% wrong on all 4 ranks (`bisect/40c588f.k2.out`).
- **Likely cause:** EPI12 enabled the fused GEMM1→combine path for every `NVLINK_ONLY` topology, including
  multi-GPU (`os.cuh`). The FUSE line fixed this in `de47a89` ("fuse GEMM1->combine only when world<=1"),
  but that fix never reached main.
  **Do not use multi-GPU numbers from main or branches built on it.**

### 4. Scheduler changes on main, 1 GPU (`sched_ab_main_1gpu.csv`)
Variants of `alyssa-hotpair`, 8 interleaved rounds, 1 GPU (main is correct there).
- **Hotpair:** the only clear (small) gain, −1.06% at top-2 E = 128 and −0.51% at top-6 E = 128.
- **Bitmap** (default test routing): neutral to slightly slower. The bitmap study in
  `project/results/processor_bitmap/` uses replayed routing and reports −0.34% / −1.76%.

### 5. Scheduler changes ported onto the optimized kernel (`fuse5_sched_port/`)
Variants:
- ctrl: all flags off
- affinity: hotpair + empty-dispatch
- bitmap
- all: bitmap + hotpair + empty-dispatch
- the stock optimized kernel, as a check

Results:
- **Correctness:** all variants are correct on 1, 2 and 4 GPUs (0% error at top-2, ≤ 0.08% at top-6). The build
  flags were verified in each build's CMake cache and compile flags.
- **Timing:** 8 interleaved rounds; paired change vs ctrl with a 95% bootstrap CI (`ab_summary.csv`).
  - ctrl vs the stock optimized kernel: within ±0.3%.
  - affinity: 0.2–1.7% faster almost everywhere (best: 4 GPUs top-2 E = 128, −1.69% [−1.73, −1.64]).
  - bitmap: up to 4% slower (top-6 1 GPU E = 128 +3.96%; 4 GPUs top-2 E = 128 +1.64%). Faster only at
    1 GPU top-2 E = 16 (−0.73%).
  - all: −1.2% to +5.0%; bitmap's slowdown cancels affinity's gain.
- **Time outside tasks** (traces, top-2, ctrl → all): changes by −10% to +7% in ms, at most about 2 points of share
  (4 GPUs: 38→40%, 25→23%, 30→28%). Cheaper scheduler code does not remove the waiting, so it is most
  likely waiting for inputs (earlier steps, data from other GPUs) rather than scheduling work. That is an
  inference: tasks' ready times are not recorded yet.

### 6. Everything combined (`figures/combined_speedup.png`, `combined_data.csv`)
Speedup of one MoE layer vs a baseline (higher is faster):

| one node, vs original kernel | optimized kernel | everything combined (+ bitmap + affinity) |
|---|---|---|
| 1 GPU top-2 E=16 | 1.50× | 1.51× |
| 1 GPU top-2 E=128 | 1.35× | 1.36× |
| 1 GPU top-6 E=128 | 1.18× | 1.13× |
| 4 GPUs top-2 E=16 | 1.23× | 1.22× |
| 4 GPUs top-2 E=128 | 1.31× | 1.31× |
| 4 GPUs top-6 E=128 | 1.10× | 1.08× |

| across nodes, vs paper FlashMoE (top-2, E=32, I=2,048) | optimized kernel | everything combined (+ locality, λ = 0.2) |
|---|---|---|
| 8 GPUs (2 nodes) | 0.99× | 1.54× |
| 16 GPUs (4 nodes) | 1.04× | 1.66× |

How the numbers were made:
- The original and optimized latencies are from Dec 5 (same node).
- The combined value applies the port's measured all/ctrl ratio (Dec 6, 8 interleaved rounds) to the Dec 5
  optimized latency. The Dec 6 control matched the Dec 5 optimized kernel within about 1%.
- Locality has no effect on one node (all experts are local; 4-GPU check 1.57 vs 1.58 ms), so it is only in
  the across-nodes panel.
- Bitmap and affinity were not tested across nodes.
- Across-node numbers come from `project/results/paper_vs_fuse5/compare.csv` and `locality_vs_paper.csv`
  (branch `cursor/locality-g8-g16-results-2060`).

## What this does and does not tell you

- **Every MoE layer, not just one.** A model stacks many MoE layers that run this same kernel with different
  weights, so each of them gets about the speedup measured here, as long as the sizes match.
- **The whole model speeds up less.** Attention, normalization and the other layers are unchanged. If MoE
  layers are a fraction f of the runtime and get s× faster, the model gets 1 / ((1 − f) + f / s): for example,
  1.5× on half of the runtime gives about 1.2×. We did not run a full model.
- **Not tested:**
  - the backward pass (training)
  - model-scale sizes (e.g. H = 4,096+)
  - real, skewed routing
  - small batches like token-by-token generation, where the time outside tasks would matter even more
  - GPUs other than the A100
- **Locality changes routing.** It changes which experts some tokens use, so its effect on model quality needs to
  be checked on a real model.
- **What does generalize** is the pattern:
  - the in-kernel scheduler is cheap
  - faster math helps until waiting dominates
  - across machines you have to move less data

## Poster text (for the slides)

Top-left section, replacing Initial Findings ("WHERE THE KERNEL'S TIME GOES"; graph `figures/where_time_goes.png`):
- Subheading: TWO PLACES TO SAVE TIME
- Text: We trace every processor block for one launch (≤ 6% tracing overhead) and split its time into task
  work and non-task time: start-up, waiting between tasks, and tail. Non-task time is the cost of in-kernel
  coordination: scheduling, plus waiting for data from other GPUs.
- Caption: Original kernel (team code before optimization). Share of time per processor block on the slowest
  GPU, E = 16, mean of 5 runs; non-task time is 10–15% at every E from 16 to 128. S = 4,096 tokens/GPU,
  H = 2,048, I = 1,408.
- Takeaway: 85–90% of the time is task work, so we first make tasks faster (lever 1), then shrink the time
  between them (lever 2).

"ALL OPTIMIZATIONS COMBINED" section (graph `figures/combined_speedup.png`):
- Intro: We put every optimization into one kernel and timed a single MoE layer: routing tokens to experts,
  the experts' matrix multiplies, and combining the results. The "optimized kernel" stacks the task-side
  changes (adaptive tiling, expert-major enqueue, and the team's GEMM and combine tuning). "Everything
  combined" adds bitmap and affinity on one node; across nodes it adds locality, the only change that helps
  there.
- Caption: Speedup of one MoE layer (one kernel launch), not a whole model. Attention and the other layers are
  unchanged, so a full model speeds up less. Higher is faster; the dashed line is the baseline. A speedup of
  1.5× means the layer takes two-thirds of the baseline's time. Left, one node: compared with the original
  kernel; 4,096 tokens per GPU, hidden size 2,048, expert width 1,408. Right, 2–4 nodes: compared with the
  paper's FlashMoE, because the original kernel can't run across nodes; top-2, 32 experts, expert width 2,048.
- Takeaway: On one node, one MoE layer runs 1.08–1.51× faster, almost all from faster expert math; bitmap and
  affinity add −1% to +5%. Across nodes, faster math alone gives about 1.0× because the layer mostly waits on
  the network; sending fewer tokens between nodes (locality) gives 1.54–1.66×.

Research-question answer (under the summary table):
- FlashMoE's in-kernel scheduler costs 10–15% of the time. Making its code cheaper changes latency by under 2%;
  after optimization the kernel mostly waits for data, so moving less data (locality) helps most.

## Files

- `figures/`, made by `project/analysis/overhead_breakdown/plot_figures.py` from the CSVs here:
  - `where_time_goes.png`: original kernel time split (top-left poster section)
  - `where_time_goes_with_ms.png`: the same split with every segment in ms
  - `task_vs_outside_time.png`: task time vs time outside tasks, original vs optimized vs + scheduler changes
  - `combined_speedup.png`: everything combined, one MoE layer
- `coord_split.csv`, `8gpu_coord_split.csv`, `rep_coord_split.csv`: per-block time split.
- `breakdown_versions.csv`, `8gpu_breakdown.csv`, `rep_breakdown_versions.csv`: span − work-bound measure.
- `latency_correctness.csv`: untraced latency and max error per version and config (Dec 5).
- `figure_data.csv`: E = 16 time split used for the top-left figure.
- `combined_data.csv`, `locality_vs_paper.csv`: numbers behind `combined_speedup.png`.
- `sched_ab_main_1gpu.csv`: scheduler variants on main, 1 GPU.
- `fuse5_sched_port/`: port correctness, raw A/B rows (`ab.csv`), summary with CIs (`ab_summary.csv`), traces' time split.
- `bisect/`, `twogpu/`: correctness evidence for result 3.
- Scripts:
  - `project/analysis/overhead_breakdown/`: `coord_split.py`, `analyze_versions.py`, `analyze_port.py`, `plot_figures.py`
  - `project/scripts/overhead_breakdown/`: Perlmutter job scripts. They expect `$PSCRATCH/moe_work` with one worktree per version under `src/`.

## Reproduce

```bash
# time split / breakdown from trace runs (one <version>-k<k>-trace/events.csv per run directory)
python3 project/analysis/overhead_breakdown/coord_split.py RUNS_DIR project/analysis/expert_granularity
python3 project/analysis/overhead_breakdown/analyze_versions.py RUNS_DIR project/analysis/expert_granularity
# scheduler port: build + correctness (1/2/4 GPUs) + traces + interleaved A/B on one interactive node
salloc -N 1 -C gpu -q interactive -t 02:30:00 --gpus-per-node=4 -A m4999 bash project/scripts/overhead_breakdown/port_job.sh
python3 project/analysis/overhead_breakdown/analyze_port.py project/results/overhead_breakdown/fuse5_sched_port
# figures (graphs only) and combined_data.csv
python3 project/analysis/overhead_breakdown/plot_figures.py
```

## Caveats

- "Waiting between tasks" mixes waiting for earlier steps with waiting for remote data. Splitting the two needs
  a per-task ready timestamp, which is not recorded yet.
- The original-vs-optimized comparison uses the team's Nov 4 code. Speedups against the paper's code are in
  `project/results/paper_vs_fuse5/`.
- The combined one-node numbers combine two days' runs, as described in result 6.
