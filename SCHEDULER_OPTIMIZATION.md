# Team 36 · FlashMoE in-kernel scheduler optimization

Cornell CS 5470 · A100 / SM80 · December 2026

**For the current `alyssa-scheduler` branch, use [AFFINITY_EXPERIMENTS.md](AFFINITY_EXPERIMENTS.md).** The material below records the earlier legacy scheduler study. Its path analysis, build switches and job sequence apply to that historical version.

**Historical recommendation.** On all six primary configurations, the uploaded scheduler calls its assignment loop once per outer sweep after every global queue has already been accounted for. The new scheduler skips that call. This removes one of four calls per sweep at 16 and 64 experts and one of five at 128 experts. These fractions count calls in the source. Their contribution to GPU time remains unmeasured.

The package also implements two independently selectable experiments, `vote` for empty task batches and `poll` for busy processor mailboxes. All switches default off. The release baseline includes a byte-identical copy of the uploaded scheduler. No candidate was promoted to the default. The primary workload, work-set size, queue-state size, tile dimensions, capacity, routing, GEMMs and precision are fixed across an A/B pair.

## Evidence available now

| Evidence | Result |
|---|---|
| Functional host execution of the scheduler header | 11 scenarios × 2 consecutive launches × 8 switch combinations × 2 counter settings = **352 simulated launches passed**. Includes the pristine baseline. |
| Paired workload controls | Host tests passed for rank-specific seeds, exact routing replay, refusing overwrite and rejecting the wrong seed. |
| Experiment tooling | Three new Python tests passed, including collection through plotting with mock rank output. Seven existing experiment tests passed. Shell syntax, a simulated five-job submission and patch checks passed. |
| CUDA build, device unit tests, numerical checks, counters, SASS and A100 latency | **Unmeasured here.** The execution host has a C++20 compiler and Open MPI 5.0.7. It has no NVIDIA device, CUDA compiler/toolkit, NVSHMEM/MathDx installation or Slurm submission endpoint. |
| Multi-node | The supplied benchmark's MPI bootstrap rejects jobs spanning multiple nodes, and the existing experimental launcher supports 1 or 4 GPUs on one node. The older multi-node scripts use a different setup. No 8- or 16-GPU result is available for these changes. |

The following measurements belong to the uploaded five-invocation `study_1vs4_v2/baseline/summary.csv`. Each observation is the slowest rank in an invocation. The SD is across those five observations. The new comparisons use fresh control runs.

| GPUs | Experts | Historical mean ± SD, ms | Fresh baseline, ms | Candidate, ms | Reduction / speedup / paired CI | A100 numerical / profile |
|---:|---:|---:|---|---|---|---|
| 1 | 16 | 4.475053 ± 0.022500 | Unmeasured | Unmeasured | Unmeasured | Pending |
| 1 | 64 | 4.810631 ± 0.007687 | Unmeasured | Unmeasured | Unmeasured | Pending |
| 1 | 128 | 6.390294 ± 0.040518 | Unmeasured | Unmeasured | Unmeasured | Pending |
| 4 | 16 | 4.391979 ± 0.005701 | Unmeasured | Unmeasured | Unmeasured | Pending |
| 4 | 64 | 4.645514 ± 0.003465 | Unmeasured | Unmeasured | Unmeasured | Pending |
| 4 | 128 | 6.632403 ± 0.036811 | Unmeasured | Unmeasured | Unmeasured | Pending |

All six rows use BF16, S/GPU = 4,096, H = 2,048, I = 1,408 and top‑6. The machine-readable results table has one row per candidate, workload and GPU count, including the two additional workloads. See `project/results/scheduler/comparison_status.csv`.

**An existing numerical discrepancy matters for the poster.** The uploaded four-GPU log `flashmoe-4gpu-test-60823864.log` reports 0.075340% of elements outside tolerance on rank 3 at E = 16, top‑6. The separate confirmation sweep also records nonzero top‑6 mismatch rates. The tile-height study's top‑2 rows at S = 4,096, H = I = 2,048 instead report zero for that experiment. These are observations on the old code. The new driver retains exact mismatch counts for the first and final launches of every arm at the original rtol = 0.08 and atol = 0.008. A fresh mismatch on either side prevents a correctness-validated speedup claim for that cell. The root cause of the historical mismatches has not been established.

## Where the scheduler spends work

The last CTA runs the OS. Its first warp owns scheduling. Other warps in that CTA publish primary tasks through strided subscriber queues. Processor CTAs execute work and publish downstream batches through global one-shot queue heads. The scheduler acquires published heads, maintains subscriber tails and tracks visited global queues in a lane-owned bitset. A warp prefix sum gives each lane its share of the ready processor IDs. Dispatch uses release stores of encoded descriptor indices into per-processor mailboxes.

At launch, the OS fills its shared ready ring with all processor IDs. An available slot grants permission to write one mailbox. A processor acquires its doorbell and acknowledges receipt **before** executing the tile. When the ring empties, scheduling lanes sweep processor status words, exchange each with `observed`, and enqueue IDs whose old state was `ready`. A warp barrier makes new ring entries visible before assignment. The final interrupt path first uses outstanding ring credits and then polls the remaining processors. Subscribers can decrease the shared task bound when actual routed work is known.

The warmed v2 traces show average mailbox waiting between 4.27% and 6.16% of processor block time across the six primary cells. They show 8,256 tasks per GPU at E = 16/64 and 11,008 at E = 128 in the supplied captures. They record the OS CTA as one interval. Neither mailbox waiting nor the gap above the work-conserving bound isolates scheduler time. The archive's tile-height experiments already show workload-dependent padding effects. They supply context, and all runs in this experiment keep bM = 128.

### Ranked candidates

The ranking reflects expected benefit, confidence in the invariant and cost of attribution on SM80. Hardware measurements could change it.

| Rank | Candidate | Change and evidence | Likely benefit / regression risk |
|---:|---|---|---|
| 1 | **Skip empty remainder** · `tail` | Skip the final `schedulerLoop` when at least one complete group was drained and the remainder is zero. The group count proves one redundant call per sweep on all primary shapes. | Particularly attractive at one to four complete groups. A uniform test may add overhead for partial groups or compile to little improvement. No policy reorder. |
| 2 | **Vote before the task scan** · `vote` | All 32 lanes vote on their local task counts. An all-zero vote returns before the task prefix sum, scratch cleanup and modulo update. A nonempty batch follows the original path. | Targets thin or delayed arrivals. Dense batches pay for an additional vote. Overlaps with `tail`, so standalone gains need separate measurement. |
| 3 | **Guard processor status exchanges** · `poll` | A relaxed device-scope atomic load filters an observed flag. A positive hint still requires the original `atomicExch` to claim the credit. Used during refill and shutdown. | Busy processors may generate many unsuccessful exchanges. Ready-heavy sweeps may run slower because each hit pays for a load and an exchange. |
| 4 | Ring indexing and work-set size | Reviewed `circularIdx`, the four-item unrolled batch, and the partial-batch loop. A lane's cumulative offset can cross several revolutions during one scheduling call. | A one-subtract wrap at every current call site is unsafe. A bounded incremental cursor or work-set sweep is a next candidate if SASS shows costly index arithmetic or spills. |
| 5 | More visited masks, task-bound throttling, or a new scheduling policy | The current bitset already skips visited global *heads*. Subscribers can lower the termination bound during empty sweeps. A new priority policy also changes the sequence of work. | Longer-lived state, termination and fairness risks make these less attractive before the three small variants have been measured. |

### Why the first change is provable

A group is 32 scheduler lanes × 2 queues per lane. For these topologies the number of global heads is `Q = world × local_experts × ceil(EC/128) = E × ceil(EC/128)`. The first complete group also schedules the subscriber work accumulated in that sweep. Each call drains its local batch, zeros the temporary global tails and leaves the ready-ring cursor normalized. A subsequent call with no new tasks cannot assign work or advance that cursor. The change bypasses only that case. If there are no complete groups, the final call must still service subscribers, even for Q = 0.

| Case | S/GPU · H · I · E · k | EC | Q | Calls per sweep, baseline → tail |
|---|---|---:|---:|---:|
| e16 | 4096 · 2048 · 1408 · 16 · 6 | 1536 | 192 | 4 → 3 |
| e64 | 4096 · 2048 · 1408 · 64 · 6 | 384 | 192 | 4 → 3 |
| e128 | 4096 · 2048 · 1408 · 128 · 6 | 192 | 256 | 5 → 4 |
| small | 1024 · 2048 · 512 · 16 · 2 | 128 | 16 | 1 → 1 |
| top2 | 4096 · 2048 · 2048 · 16 · 2 | 512 | 64 | 2 → 1 |

The small case exercises the fallback and a lower-token, smaller-FFN workload. The top2 case offers a short path to a numerical control and the largest structural difference in this set. An outer sweep can occur a different number of times in each run.

**Before and after, in scheduler pseudocode**

| Step | Baseline | Tail variant |
|---|---|---|
| 1 | `read_subscriber_heads()` | `read_subscriber_heads()` |
| 2 | `drain_complete_groups()` | `drain_complete_groups()` |
| 3 | `read_remaining_heads()` | `read_remaining_heads()` |
| 4 | `assign_snapshot()` | `if full_groups == 0 or remainder > 0: assign_snapshot()` |
| 5 | `reload_task_bound()` | `reload_task_bound()` |

### Concurrency and test coverage

- **Publication and dispatch.** Subscriber release increments, device release publication by processors, corresponding acquire loads, mailbox release/acquire and descriptor encoding follow the original protocol. Each nonempty pass retains the ready-ring publication barrier and batching logic. All scheduler lanes enter the vote at a converged warp-wide call site. The vote carries a Boolean decision and supplies no memory-ordering guarantee used by this code.
- **Copies of work and ring wrap.** Empty exits occur before any queue consumer state changes. At such an exit the previous pass has already consumed every captured descriptor and cleared global checkpoints. Subscriber tails persist. All nonempty assignments still use the original modulo and lane prefix offsets, including on non-power-of-two grids. Concurrent work published after the snapshot is eligible for a later sweep.
- **Mailbox credits and shutdown.** A negative polling hint leaves the credit available for a later poll. An exchange performs every successful claim, so a stale positive hint cannot manufacture a credit. The ready flag carries availability only. Descriptor and data visibility come from the publication and mailbox operations. The scheduler can queue an interrupt while arithmetic is in flight; the processor finishes its captured task before reading its next message. The interrupt and task-bound paths remain live on every outer sweep.
- **Repeated launches.** Each launch initializes its OS shared state. The benchmark reuses the existing mailbox, global-head and status resets. The new scheduler variants add no per-processor storage. In the dedicated profiling build, one designated OS warp per rank overwrites a bounded 32-record result at launch exit. The test benchmark runs a single stream. Each rank copies its records only after its capture launch.
- **Unit test repairs.** The uploaded mock producers waited on `interrupts[q]` while the real scheduler writes one interrupt per subscriber *warp*. The harness now uses `q / 32` and has a consumer CTA barrier before the next iteration reuses shared state. Independent per-descriptor counters catch duplicate and lost execution. Tests check payload lineage, untouched holes, cleared status/heads/doorbells and every repeated launch. Test violations return failure. Shell timeouts bound a deadlocked GPU test.
- **Limits of local execution.** The host harness compiles the actual scheduler control flow with 32 C++ threads, substitute CUB/warp collectives and host atomics. It exercises delayed credit/completion, asynchronous arrivals, uneven fan-out, dynamic bound correction, 0/1/31/63/64/65/128/129/192/256 heads and single/non-power-of-two processor counts. It cannot reproduce SM80 memory behavior, CUDA compilation, occupancy, tensor arithmetic, graph replay or NVSHMEM progress. The GPU tests and paired runs cover those paths.

## Run on Perlmutter

Use the root of the extracted repository or apply the accompanying patch to a clean copy of the uploaded revision with `git apply --check FlashMoE_scheduler.patch` followed by `git apply FlashMoE_scheduler.patch`. The ZIP already contains the changes. The patch is an alternative installation method.

The team's existing environment script supplies CUDA 12.9, NVSHMEM 3.2.5-1, Cray MPI bootstrap and MathDx. If MathDx is outside its per-user default, export `MATHDX_ROOT` to the installed 25.12 directory. The GPU build uses the repo's pinned CPM dependencies and requires their cached sources or download access. To reuse an existing dependency cache from another checkout, export `CPM_SOURCE_CACHE` to its absolute path. The latency collector requires Python 3. The analysis uses NumPy and Matplotlib as in the existing project.

### Fastest path for the poster

Set the account to your authorized Perlmutter GPU project. This command queues a release build, scheduler unit tests, a numerical check, then screening on one and four GPUs. The screen stages check both arms themselves. A top‑6 numerical mismatch in the separate check job is retained for diagnosis and does not prevent collection on the other shapes. Job IDs are written to `$RUN/jobs.txt`.

```bash
export GPU_ACCOUNT=YOUR_NERSC_GPU_ACCOUNT
export RUN="$SCRATCH/moe/scheduler/team36-$(date -u +%Y%m%dT%H%M%S)"
bash project/scripts/scheduler/submit.sh "$GPU_ACCOUNT" "$RUN" tail
```

To screen all three standalone variants, use a fresh study directory and replace the final `tail` with `tail vote poll`. The default study requests one four-A100 40 GB node. Screening starts with one allocated GPU and uses the existing four-rank peer-visible launcher for the four-GPU stage.

### Individual jobs and confirmation

The following commands are independent entry points. The submission helper above handles the first four stages automatically. When submitting individual build, test and measurement jobs yourself, use `--dependency=afterok:JOBID` as below. Use fresh output paths for each measurement job.

```bash
job=project/scripts/scheduler/study.sbatch
build=$(sbatch --parsable -A "$GPU_ACCOUNT" "$job" build release baseline tail vote poll)
units=$(sbatch --parsable -A "$GPU_ACCOUNT" --dependency=afterok:"$build" "$job" test baseline tail vote poll)
sbatch -A "$GPU_ACCOUNT" --dependency=afterok:"$units" "$job" check \
  --variants tail vote poll --gpus 1 4 --cases top2 e16 e64 e128 small --output "$RUN/manual-check"
sbatch -A "$GPU_ACCOUNT" --dependency=afterok:"$units" "$job" screen \
  --variants tail vote poll --gpus 1 --cases top2 e16 e64 e128 small --output "$RUN/manual-screen"
```

After screening, fix a candidate, workload and sample count before confirmation. For example, these jobs evaluate `tail` on one primary workload and the top‑2 control, on each GPU count. Use the variant actually selected for your comparison. To test a combination, build its own binary with a name such as `tail+poll` and run its unit tests first. Use a fresh allocation and an independent seed to replicate a promising result.

```bash
job=project/scripts/scheduler/study.sbatch
sbatch -A "$GPU_ACCOUNT" -t 04:00:00 "$job" confirm --variants tail --gpus 1 4 \
  --cases e64 top2 --pairs 32 --seed 3620 --output "$RUN/confirm"
sbatch -A "$GPU_ACCOUNT" -t 04:00:00 "$job" confirm --variants tail --gpus 1 4 \
  --cases e64 top2 --pairs 32 --seed 73620 --output "$RUN/replicate"
```

To collect scheduler-specific evidence for the same candidate, use a separate counter build. Only the counter stage accepts these binaries.

```bash
job=project/scripts/scheduler/study.sbatch
pb=$(sbatch --parsable -A "$GPU_ACCOUNT" "$job" build profile baseline tail)
sbatch -A "$GPU_ACCOUNT" --dependency=afterok:"$pb" "$job" profile --variants tail \
  --gpus 1 4 --cases e64 top2 --pairs 4 --output "$RUN/counters"
```

After the named jobs finish, generate the tables and figures. The first command can be run as soon as the one-GPU screen finishes. Supply a new output directory. Omit the optional `--profile` argument until counters exist.

```bash
analysis=project/analysis/scheduler/summarize.py
python3 "$analysis" "$RUN/screen1" --output "$RUN/screen1-tables"
python3 "$analysis" "$RUN/confirm" --profile "$RUN/counters" --output "$RUN/confirm-tables"
python3 "$analysis" "$RUN/replicate" --output "$RUN/replicate-tables"
```

`summary.csv` reports means, medians, SDs, intervals, mismatch counts, effects by execution order and optional counter deltas. `pairs.csv` retains each paired observation. Screen and confirmation runs also produce PNG, SVG and PDF latency/effect plots. Counter and reference-check jobs produce tables. A missing arm, rank, changed paired control or interrupted study cannot silently enter the summary. Each measurement directory retains the schedule, effective binary flags, source/binary hashes, CMake caches, compile commands, version and GPU clock snapshots, routing fixtures, per-arm commands, logs and raw per-rank records.

### Measurement and attribution

- **Controls.** Both arms run the original gate with the same per-rank token/gate seeds and broadcast expert-weight seeds. The first process records the gate-produced expert counts and full token-index/probability rows. The second process restores the exact bytes after its gate, outside timing. This matters because gate CTAs atomically reserve capacity and can admit different tokens at identical seeds. The collector first compares the benchmark compile commands and key CMake settings after normalizing private build-directory paths and the three variant defines. It then checks per-rank routing hashes, physical GPU UUIDs, model, capacity, tiles, processor grid, tolerances, timing mode and workspace across arms. The profile run independently checks the number of assignments against tile counts reconstructed from the routes.
- **Experimental unit.** Each pair launches two fresh MPI programs in the same allocation. The sequence is balanced AB/BA per comparison cell, then whole adjacent pairs are shuffled. Each pair uses a fresh seed. Each arm takes the maximum rank's CUDA-event mean latency per forward. Rank samples and individual CUDA graph nodes never become independent rows in the inference. The timed forward covers the output reset for plural combine and dispatch/expert/combine. Gate, reference, file I/O and rank barrier lie outside the events.
- **Protocol.** Screening uses four independent pairs per cell and 2 × 32 graph nodes for each warmup and timing phase. Confirmation defaults to 32 pairs and 8 × 128 nodes per phase. The inherited graph implementation warms by replaying the same graph count; its CLI warmup parameter is used directly in eager mode. The standalone check uses four eager warmups and four timed iterations. The paired driver checks the initial output and final eager/graph output against the existing reference. It preserves nonzero counts and timings; its dedicated check stage exits nonzero for a reference mismatch.
- **Statistics.** Speedup = mean baseline / mean candidate. Reduction (%) = 100 × (1 − mean candidate / mean baseline). The summary resamples complete pairs within each order stratum 20,000 times. It reports percentile intervals using a Bonferroni adjustment across the cells of that study for nominal 95% family coverage of the effect estimates. Small samples and time-correlated runs still limit coverage. Screening is exploratory. Inspect both order estimates, paired SD, GPU snapshots and the independent allocation. A lower reduction bound above zero supports a positive effect for that run. Claiming **at least 0.1%** requires the lower bound to clear 0.1% as well. A CI crossing zero is inconclusive. Report a negative estimate or regression at its observed precision. Choose any larger sample size from pilot variability before repeating.
- **Counters.** A separate warm eager launch after timing exports outer sweeps, assignment-loop calls, task prefix scans, ready sweeps, assigned tasks, status probes, exchanges and successful credit claims. The last three include shutdown polling. Warp-wide counts use lane zero; lane-local counts sum across the warp. Aggregate reports average per-rank counts within each invocation. Differences in arrival order can change sweeps. Compare `passes/sweeps` for `tail`, `task_scans/passes` for `vote` and `exchanges/probes` for `poll`, together with exact task totals. Counter builds can perturb register pressure, occupancy and readiness. They provide operation counts, with no direct scheduler-time or SM-utilization estimate.

For generated instructions, use the same toolkit as the build. Compare the matching `moe::forward` instantiation between release variants. The build logs contain ptxas diagnostics, and the final linked images include resource and SASS information. Check register counts, spills, warp votes/shuffles, atomics, loads and branches. The pre-existing project trace can still be used for processor timelines.

```bash
for v in baseline tail; do
  b="${BUILD_ROOT:-$PWD/csrc/cmake-build-scheduler}/release/$v"
  cuobjdump --dump-resource-usage "$b/testFlashMoE" > "$RUN/$v.resources"
  cuobjdump --dump-sass "$b/testFlashMoE" | c++filt > "$RUN/$v.sass"
done
```

To reproduce the checks available on a CPU, run these from the repository root. The existing granularity tests use their build directory as the parent of temporary test fixtures.

```bash
python3 project/tests/scheduler/cpu_check.py
python3 -m unittest discover -s project/tests/scheduler -v
mkdir -p csrc/cmake-build-release
python3 -m unittest discover -s project/tests/expert_granularity -v
```

## Poster copy before GPU confirmation

> FlashMoE's scheduler checks global queues in groups of 64. On the six primary configurations, the queue count was exactly divisible by 64, yet the scheduler entered the assignment loop once more on every sweep. We changed the scheduler to skip that empty pass. This reduces assignment-loop calls per sweep from four to three at 16 and 64 experts, and from five to four at 128 experts. Host tests preserved task counts and shutdown behavior. The effect on A100 layer latency and numerical correctness awaits paired GPU measurements.

When device data are available, use the matched baseline and candidate means, reduction interval, independent pair count, reference status and measured calls per sweep from the **same workload**. Reserve quantitative latency conclusions for the uninstrumented comparison.

## Files changed or added

| Path | Purpose |
|---|---|
| `csrc/include/flashmoe/scheduler.cuh` | Dispatches the uninstrumented baseline to its pristine header and implements the three alternatives in the real scheduling path. |
| `csrc/include/flashmoe/scheduler_baseline.cuh` | Exact copy of the input archive's scheduler. SHA‑256 `7185a74e4d6e9af1429abd27a00a252275e7ed1176ef5192df9a9a74e8333401`. |
| `csrc/include/flashmoe/infra/scheduler_options.cuh` | Default-off switches, optional counter layout and one result slot per scheduler lane. |
| `CMakeLists.txt`, `csrc/CMakeLists.txt`, `csrc/cmake/SchedulerOptions.cmake` | Apply the same compile-time options to the local C++ interface target and both CUDA test binaries. The device counter option applies only to the numerical benchmark. |
| `csrc/tests/scheduler.cu` | Corrected mock interrupt indexing, exact descriptor execution, reset and repeated-launch verification. |
| `csrc/tests/flashmoe.cu`, `csrc/tests/scheduler_bench.cuh` | Optional deterministic inputs, routing replay, second numerical check, timed-region boundary control and separate counter export. |
| `project/scripts/scheduler/submit.sh`, `study.sbatch`, `paired.py` | Submission helper, build/test stages, controlled A/B collection using the existing environment, parser and launcher. |
| `project/analysis/scheduler/summarize.py` | Paired maximum-rank inference, retained diagnostics and poster figures using the project's figure exporter. |
| `project/tests/scheduler/cpu_check.py`, `host_warp.hpp`, `host_scheduler.cpp`, `host_routing.cpp`, `test_pipeline.py` | Functional scheduler and fixture checks, plus regression tests for collection, attribution and statistics. |
| `project/results/scheduler/comparison_status.csv`, `project/results/scheduler/host_verification.txt`, `SCHEDULER_OPTIMIZATION.md` | Per-cell measurement status, host test output, historical context, poster text and reproduction steps. |

The uploaded repository is authoritative here. The Python package's default JIT configuration fetches an upstream release. Use the local C++ test targets above to measure these edits. Background and synchronization references are the [FlashMoE paper](https://arxiv.org/html/2506.04667v3), [upstream FlashMoE](https://github.com/osayamenja/FlashMoE), [Mirage](https://github.com/mirage-project/mirage) and the [CUDA 12.9 Programming Guide](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html).
