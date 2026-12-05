# Evidence-driven scheduler profiling

All changes are in sysml-MoE-proj. The original scheduler operations and v2 results are retained. No jobs have been submitted by this implementation.

## Existing data and graphs

The source is `/pscratch/sd/k/kc994/moe/expert_granularity/study-20261104T230343/trace/events.csv` (v2, k=6, bM=128). Analysis validates contiguous processor windows and zero recorded drops. It produced 16,125 processor windows across 75 rank captures, preserving all invocations in CSV. Figures show the first invocation per GPU-count/expert-count configuration, with every rank and processor; this selection does not depend on measured performance.

Results: `project/results/scheduler_profiling/v2_imbalance/`:

- `task_count_per_processor.{png,svg,pdf}`
- `task_time_per_processor.{png,svg,pdf}`
- `waiting_per_processor.{png,svg,pdf}`
- `last_task_completion.{png,svg,pdf}`
- `per_processor.csv`, `imbalance_summary.csv`
- `imbalance_comparison.{png,svg,pdf}`: rank-mean task-time CV and worst within-rank completion spread per invocation; mean ± sample SD across independent invocations. Reproduce using `plot_imbalance_summary.py imbalance_summary.csv`.

Logical processor IDs are block IDs, not physical SM IDs; two blocks may share an SM. Completion offsets are relative to each rank's earliest processor window; spreads within a rank are comparable. Never interpret different GPU clocks as synchronized. Mailbox polling includes multiple causes and shutdown. Task durations include signaling/transfers/epilogues and the v2 completion barrier.

Reproduce with the sysml environment Python:

```bash
python project/analysis/scheduler_profiling/reuse_imbalance.py /pscratch/sd/k/kc994/moe/expert_granularity/study-20261104T230343/trace/events.csv --output project/results/scheduler_profiling/v2_imbalance_new
```

## Implementation and provenance

Read-only references: Mirage `include/mirage/persistent_kernel/profiler.h`, `python/mirage/mpk/profiler_persistent.py`, and [SM Profiler](https://github.com/leepoly/sm-profiler). Techniques adapted: designated writers, disjoint writer-local buffers, timestamped semantic events, SM IDs and Chrome Trace/Perfetto export. This is a fresh recorder, not integration of their runtime. Unlike the inspected Mirage profiler's 32-bit timer, this recorder retains full 64-bit globaltimer values.

- `csrc/include/flashmoe/infra/scheduler_trace.cuh`: compile-time optional event buffer. Each processor block has a thread-0 writer; each OS thread has its own writer to capture concurrent scheduler/subscriber publication without atomics in the recorder. Actor lifetimes distinguish scheduler and subscriber warp lanes. They do **not** measure subscriber busy utilization.
- `scheduler.cuh`: brackets existing assignment stores, records discovery of task batches, and instruments existing task-queue loads and destructive processor-availability reads. No extra readiness polling is introduced.
- `subscriber.cuh`: brackets publication of GEMM0/Combine tasks, recording peer/off-node metadata; selected successful data-dependency observations are also recorded.
- `processor.cuh`: brackets secondary task publication, records assignment observation, mailbox-poll entry/exit and execution start/end. The trace build has a completion barrier at task end to make block completion meaningful, including when recording is OFF.
- `os.cuh`: scheduler/subscriber warp-phase begin/end.
- `csrc/tests/scheduler_trace_host.cuh`, `flashmoe.cu`: inactive allocation before warmup, then three matched ordinary kernel launches OFF/ON/OFF after timing; correctness of the ON output is checked before another launch overwrites it. CSV exports happen after all probes.
- `project/scripts/expert_granularity/run.py`: optional `--causal-trace` and `--top-k 2/6`, separate files per invocation/rank, hashes/commands/build metadata. Defaults remain k=6, causal OFF.
- `project/analysis/scheduler_profiling/analyze_causal.py`: conservation validation, queue reconstruction, uncertainty bounds, CSV, static figures and rank-local Perfetto JSON.

Stable task identity is `(capture, rank, task-pool slot)`. Slot addresses are converted to offsets in the 64-byte Task pool. Within a captured launch each slot must have exactly one publication/discovery/assignment/observation/start/end. Repeated slot generations are deliberately rejected. Batch events expand by count/stride.

Successful checks count nonzero results of existing loads; failed checks count zero results. Visited bitmap skips do not count as failed loads; timed scan regions still include loops that perform no loads because every entry is visited. Processor scans measure the availability mechanism (which includes eager readiness), not processor idleness. Scan ranges include local tracing/discovery cost. Exact cumulative per-lane timing/check counters are retained; failed-poll timeline ranges are sampled at most once per 10 µs per lane/category. Summed lane time divided by 32 is **mean lane time**, not unique wall time or an additive fraction of layer latency. Termination housekeeping scans are not covered.

## Conservative queue/wait interpretation

Publication and assignment events bracket their atomic operation:

- Definitely ready/unassigned: publication-end through assignment-begin.
- Possibly ready/unassigned: publication-begin through assignment-end.
- Actually idle: observed mailbox polling, excluding any outstanding assignment reservation (assignment-begin to observation-end).

This explicitly handles eager readiness: processors mark themselves ready before completing their current task, so a ready flag never establishes idleness. All processors are interchangeable for assignment in this original scheduler; future affinity constraints would need eligibility modeling.

Waiting categories: definitely ready work exists; no published ready work; timestamp ambiguity; assignment/handoff. The no-work category can contain dependency waiting, delayed publication, startup or shutdown. It is **not** automatically dependency-only waiting. Ready+idle block-time is an opportunity indicator, not automatically avoidable scheduler overhead. It can include synchronization, polling latency, batching and measurement perturbation. Dependency-observation events describe consumer observation, not physical network arrival. This implementation does not timestamp every producer signal or establish cross-GPU transfer latency. `off_node=0` does not imply same GPU; peer rank is also retained.

## Pilot: commands to review before submitting

From the repo root, after selecting your usual account and accessible MATHDX_ROOT:

```bash
build_job=$(sbatch --parsable -A YOUR_ACCOUNT project/scripts/scheduler_profiling/build.sbatch)
sbatch -A YOUR_ACCOUNT --dependency=afterok:$build_job project/scripts/scheduler_profiling/pilot.sbatch
```

These are manual commands; the implementation has not executed them. Build: one node, one GPU, 16 CPU cores, 30-minute ceiling; pilot: same resources, 15-minute ceiling (45 GPU-minutes reserved maximum combined). Estimates before measurements: build several to tens of minutes, pilot roughly 2–10 minutes; queue time excluded. Allocation billing may use node fractions/site policy. CUDA/CMake compilation remains on a GPU allocation because configuration queries the GPU.

Pilot fixes bM=128; S=4096, H=2048, I=1408, k=6, E=64/128, 1 GPU, two invocations/configuration in each binary. Four baseline + four trace process launches; each uses graph_launches=8, warmup=128, runs=128, i.e. 1,024 warmup and 1,024 timed kernel executions. Trace processes add three ordinary OFF/ON/OFF probes. Runtime recording is disabled during graph timing. The trace buffer defaults to 4,096 events/writer, about 86 MiB for 216 blocks and 128 threads (plus states); raise `FLASHMOE_CAUSAL_CAPACITY` only on documented overflow. Trace buffer memory/resource footprint and extra barrier can affect OFF measurements, so compare separate baseline and trace-build timings too.

Expected outputs under `$SCRATCH/moe/scheduler_profiling/pilot-JOBID/`:

- `baseline/measurements.csv`, `trace/measurements.csv`, metadata/commands/logs.
- `trace/causal-NNN.rank0.{events,counters,probe}.csv`.
- `analysis/summary.csv`: lifecycle count, numerical correctness gate, active overhead ratio, conservative waiting categories, ready+idle block-ns and elapsed-ns.
- Per-capture queue CSV/PNG/SVG/PDF, task timeline PNG/SVG/PDF and `.perfetto.json` (open in https://ui.perfetto.dev/).
- `scans.csv`, `processors.csv`, `scan_comparison.*`, `waiting_causes.*`.

No new causal figures can be generated from v2 data: it lacks publication/discovery/assignment events. New figures require this pilot. Never substitute synthetic test fixtures for experimental results.

## Validation and optimization decision

Reject captures with drops, missing processors, duplicate/incomplete lifecycle, impossible ordering or overlapping execution. Eight CPU tests (including end-to-end figure/Perfetto export) cover interval bounds, reservations, lifecycle failures and large timestamp offsets. A compile-only CUDA check passes; GPU execution/linking is still pending. Existing v2 numerical mismatch is nonzero in some configurations (up to ~0.157%); this must be investigated before calling the workload numerically validated. The analyzer marks nonzero mismatch as correctness failure, while retaining diagnostics for investigation.

Do not expand to k=2/E16/4GPU until pilot conservation, correctness and overhead are reviewed. OFF/ON/OFF is a noisy single-probe estimate per invocation, not a definitive confidence interval. Check ON versus both OFF probes, large drift, rank variability and separate baseline times; reduce event detail/repeat measurements if recording changes behavior materially.

Existing visited bitmaps suppress revisiting completed secondary queues; they do not supply a ready bitmap for remaining unpublished queues or an availability summary. A task bitmap is justified only if repeated remaining task-queue scans consume material time during genuine ready+idle overlap. An availability bitmap needs evidence that processor scans dominate under those conditions. Work stealing needs substantial task-time imbalance/tail spread together with runnable work; imbalance alone is insufficient. Hierarchical scheduling requires multi-GPU evidence after the single-GPU pilot. Dynamic SM allocation needs evidence of a sustained OS capacity bottleneck and compute headroom, not OS lifetime alone. No scheduler optimization has been selected or implemented yet.
