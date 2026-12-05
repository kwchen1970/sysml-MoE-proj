# Valid-token occupancy audit

This experiment tests the expert-granularity padding hypothesis using actual
gate counters, while preserving the existing baseline and old results.
No GPU jobs were submitted to produce the files in reused_v1.

## What the source actually does

- tests/flashmoe.cu: EC = ceil(S/E)*k; roundEC = ceil(EC/bM)*bM.
- dispatch.cuh: routedTokens = min(expertCounts[e], EC).
- subscriber.cuh, initial Decoder: makes floor(routedTokens/bM) full row
  tiles plus one residual row tile only if the remainder is nonzero.
  Ingredients.tileSize preserves the valid row count; Ingredients.M is padded.
- processor.cuh: the last GEMM0 column task publishes GEMM1 column tasks for
  that row tile; Combine is published on completion signals.
- os.cuh: masks row tiles beyond actual counts and initializes/self-corrects
  an upper termination bound. A large bound is not a count of executed tasks.

Thus extra allocated capacity is not proof of empty executed tasks.
Partial row tiles can still execute fixed-shape GEMMs. Valid-row occupancy
is not tensor-core utilization, memory-bandwidth utilization or pure scheduler
overhead. We do not change any scheduler, subscriber, GEMM or task layout here.

For each SOURCE rank / GLOBAL expert, measure raw gate assignments R.
Accepted A=min(R,EC), dropped=max(R-EC,0), active tiles=ceil(A/bM).
Allocated tiles=ceil(EC/bM). Each active tile has min(bM,A-tile*bM) valid rows.
Count each row tile once, not once per column task.
Predicted tasks: row_tiles*(I/bN0) GEMM0, row_tiles*(H/bN1) GEMM1,
and row_tiles*(H/bN1) Combine. For multiple GPUs, sum over source/expert
pairs and compare total executed counts across all ranks. Destination-specific
counts need the expert ownership map; this audit does not infer that map.

## Already generated from OLD measurements

project/results/tile_occupancy/reused_v1/capacity_and_tasks.png/pdf/svg
project/results/tile_occupancy/reused_v1/capacity_model_vs_tasks.csv

Left panel: configuration-derived capacity and nominal assignments.
Right panel: recorded tasks/GPU and capacity-only task ceiling.
It is NOT a plot of actual valid-token occupancy. Old traces have no valid-row
or expert-count fields, so measured occupancy cannot be recovered from them.
Reproduce in a NEW output directory:

```bash
conda activate /global/homes/k/kc994/.conda/envs/sysml
python project/analysis/tile_occupancy/reuse_results.py \
  --measurements /pscratch/sd/k/kc994/moe/expert_granularity/study-20261104T230343/trace/measurements.csv \
  --task-metrics project/results/expert_granularity/study_1vs4_v2/trace/task_metrics.csv \
  --output project/results/tile_occupancy/reused_v2
```

## New opt-in measurement (manual submission only)

tests/tile_occupancy_host.cuh copies expertCounts after all timed work and
the post-warmup trace capture. Export is enabled only by
FLASHMOE_OCCUPANCY_PREFIX; ordinary runs do no extra CUDA copies.
No new device atomics, polling events, task layouts or synchronization changes.
The existing trace recorder and its perturbation remain when trace mode is used.

The existing run.py gains --tile-occupancy. It preserves full metadata and
logs, validates source/expert coverage and merges expert_counts.csv.
The new job uses its own build directory; it never overwrites the old
release or trace executable. It starts with one 40GB A100, E=64/128, top-6,
3 independent invocations each. It also captures post-warmup traces for
count validation. Maximum allocation: 20 minutes (one GPU); expect roughly
5-10 minutes including compilation, based on earlier builds, not yet timed
for this new job. Queue time is separate. Test before spending more GPU hours.

```bash
cd ~/cs5470/final_proj/sysml-MoE-proj
sbatch -A m4999_g -C 'gpu&hbm40g' project/scripts/tile_occupancy/occupancy.sbatch
```

Use only your authorized account. The script does not submit any other job.
After validation, collect E=16 too and use five repetitions:

```bash
sbatch -A m4999_g -C 'gpu&hbm40g' project/scripts/tile_occupancy/occupancy.sbatch --experts 16 64 128 --repetitions 5
```

Default results: $SCRATCH/moe/tile_occupancy/JOBID (fresh directory required).
BM=64 can select the other tile height using --export=ALL,BM=64 at submission.
Do not claim paired routing across tile heights: random data seeds remain
uncontrolled. Confirm correctness, clipping, expected task counts and workload
metadata. Existing top-6 runs have nonzero tolerance mismatches; capacity audit
does not fix or explain numerical correctness.

## Analyze NEW data

```bash
RUN="$SCRATCH/moe/tile_occupancy/JOBID"
FIG="project/results/tile_occupancy/audit_JOBID"

python project/analysis/expert_granularity/compare_traces.py \
  "$RUN/events.csv" --output "$RUN/task_analysis"

python project/analysis/tile_occupancy/analyze.py \
  --counts "$RUN/expert_counts.csv" \
  --trace-tasks "$RUN/task_analysis/task_metrics.csv" \
  --output "$FIG"
```

Only analyze exact matching invocations. Raw counts must conserve S*k per
source rank. Missing/duplicate experts/ranks, inconsistent shapes and task
count mismatches are rejected. Analysis refuses an existing output directory.

Outputs:
- expert_occupancy.csv: measured raw counts; derived accepted/dropped counts,
  scheduled slots, full/partial tiles and unused allocated tiles.
- derived_row_tiles.csv: expert/source identity, row tile, valid rows and
  predicted task columns. These are derived from measured gate counts and
  source rules, not direct samples of each task.
- invocation_summary.csv: independent-invocation statistics over all ranks.
- task_count_validation.csv: predicted versus executed counts by task type.
- valid_row_occupancy.png/pdf/svg.
- capacity_clipping.png/pdf/svg.
- partial_tiles.png/pdf/svg.
- valid_rows_histogram.png/pdf/svg (pooled descriptive row-tile distribution,
  not an independent-repetition confidence interval).

Unused allocated row tiles do not imply empty executed GEMM tasks.
The model does not measure individual tensor-core instructions or how many
padded FLOPs hardware actually performed.

## Mirage review (read only)

Reference revision: 4d09bbadc465b50e9bc014095305c76d804da421.
Consulted persistent_kernel/profiler.h, mpk/profiler_persistent.py and
mpk/static_schedule.py. Useful patterns: designated writers, per-writer
buffers, begin/end validation, GPU timestamps, optional profiling builds.
The persistent profiler packs 32-bit timestamps (wrap ~4.3 seconds); the
static scheduler also demonstrates 64-bit timing. Our existing recorder
already uses 64-bit timestamps and explicit overflow checks.

No Mirage source is copied or runtime integrated. For occupancy, exporting
existing gate counters on the host is simpler and perturbs the GPU less than
adding per-token tracing. For later scheduling-delay work, retain the current
recorder but add stable task identity and publication/assignment events.
Current tile_id alone is not globally unique, Combine uses a different tile
field, and eager processor readiness is not proof of actual idle capacity.

## How this builds on Jo's tile-height work

The current repository already has project/results/tile_height comparisons.
For top-6, smaller 64-row tiles were slower in the tested configurations,
including E=128 despite reduced capacity rounding. Top-2 E=128 improved in
the saved table, but those top-2 results have only one invocation/config.
The adaptive choice is evaluated retrospectively in Python; that is not
evidence of an implemented dynamic in-kernel scheduler.
Use the new occupancy data to explain this tradeoff; do not assume lower
padding always means lower latency.

## CPU validation

```bash
python project/tests/tile_occupancy/test_occupancy.py
```

Test fixtures are temporary and never exported as experimental results.
The host exporter is compile-checked in isolation. Full benchmark compilation
and all actual occupancy values remain GPU-validation pending.
