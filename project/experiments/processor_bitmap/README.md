# Optional processor-availability bitmap experiment

Status: local implementation and CPU/compile checks only. **No new GPU jobs submitted.** No scheduler performance claim or new GPU figures exist yet. All changes are confined to `sysml-MoE-proj`, within `cs5470/final_proj`; reference FlashMoE/Mirage repositories are untouched. Prior experimental results and binaries are preserved.

## What the original code actually does

`csrc/include/flashmoe/scheduler.cuh`:

- `start`: 32 scheduler lanes cooperatively load subscriber queue heads and secondary global queue heads. A visited bitmap avoids revisiting already consumed secondary queues. This is task-queue state, not a processor-availability bitmap.
- `schedulerLoop`: if its cached ready queue is empty, each lane uses `atomicExch(status[pid], observed)` for its disjoint processor IDs. It sums/compacts successes with CUB `WarpScan::InclusiveSum`, writes all credits into the OS shared-memory circular rQ, then assigns the ready task batch. The original is a parallel sweep, not a sequential scan.
- `schedule`: different lanes consume disjoint rQ ranges determined by the task prefix scan, and publish encoded task-pool indices with release stores to processor mailboxes. Initial credits and unconsumed credits already in rQ avoid unnecessary sweeps.
- `sPI`: drains cached acceptance credits and waits to claim outstanding credits before publishing per-processor interrupts. This permits an interrupt to be queued behind a currently running task.

`processor.cuh`, `start`: thread 0 observes its mailbox with an acquire load. After copying the assignment identity, it eagerly publishes acceptance for the NEXT assignment, then its block executes the current GEMM0/GEMM1/Combine. A processor can execute a task while the scheduler queues the next assignment. Availability is not idleness. Task completion/dependency signaling and GEMM code are unchanged.

`os.cuh`, `start`: initializes the shared rQ with every processor once (dispatch-free processors first), starts the scheduler warp and subscriber warps. `bootstrap.cuh` allocates zeroed status storage. The bitmap reuses that allocation, using only its first ceil(processors/32) words; no Context/layout change or extra allocation is needed.

The one scheduler warp's original per-lane processor index sets do not overlap; multiple lanes should not claim the same original status slot. Duplicate mailbox assignments would indicate a broken credit/rQ invariant, not intentional concurrent ownership.

Why E128 can cost more: tasks/capture grew from 8,256 to 11,008. More acceptance-credit recycling can require more refill passes, even with very few unsuccessful reads. The causal timing includes compaction and tracing overhead; it is not isolated hardware atomic latency. Both facts prevent inferring speedup from failure counts alone.

## Bitmap mechanism and invariants

Build flag `FLASHMOE_PROCESSOR_BITMAP=ON`; default OFF preserves the original path.

`infra/processor_availability.cuh` publishes a credit via device-scoped release `fetch_or`. On refill, different scheduler lanes acquire-exchange different packed words to zero. The same CUB scan compacts per-word popcounts; `__ffs` enumerates the set bits into rQ. Word and bit enumeration rotates with the circular rQ cursor, and every claimed credit is retained until consumed. No low-ID-only subset is discarded. Multiple rounds handle more than 32 words in the helper's enumeration, though the original FlashMoE processor-count limits are unchanged.

The shutdown path uses acquire `fetch_and(~bit)` to claim only its target processor's credit. Concurrent updates to other bits are retained.

Invariants:

1. Each processor has at most one acceptance credit, in the device status/bitmap OR the shared rQ, not both. Startup credits live only in rQ, so device storage must start zero.
2. Publication happens once after observing a non-interrupt assignment, before computation, preserving eager pipelining. There is no new publication at task end.
3. Atomic OR and exchange/AND are in one modification order. OR-before-claim is consumed; OR-after-claim remains available for the next refill. Non-atomic read/clear is forbidden.
4. At most one future assignment per processor can be pending. Scheduler claims ownership before mailbox release, and retains unused claims in rQ.
5. No new task-order, expert-routing, tile-size, readiness or GEMM algorithm change is introduced. Processor enumeration/assignment order can differ; this can change BF16 atomic accumulation order.

Potential cost: a relaxed per-processor store becomes an atomic OR shared with up to 31 neighbors. The bitmap reduces consumer atomics (215 status words to 7 bitmap words on the pilot layout), but introduces publisher contention, sparse-lane work and bit enumeration. Faster execution is a hypothesis, not guaranteed. Rotation is a service-order heuristic; fairness is validated by retained credits and measured per-processor counts, not a formal bound on CUDA warp scheduling.

## Deterministic validation and unresolved numerical differences

`FLASHMOE_SEED` enables `mt19937_64` tensor seeds, including tokens and gate weights (previously uncontrolled), all expert weights, biases and SiLU scalars. Default runs retain uncontrolled seeds. Rank-local token/gate seeds are separated by rank; common expert seeds retain the original MPI broadcast behavior.

`FLASHMOE_VALIDATION_PREFIX` enables artifacts outside timed work:

- Metadata, FNV-1a fingerprints of initialized tensor data, and initialized token/probability routing values (no uninitialized padding).
- Initial/post-timing BF16 output and original reference snapshots; aggregate-profile OFF/ON/OFF output snapshots too.
- An additional reference with identical BF16 expert outputs but FP32 combine accumulation, plus sum of absolute weighted contributions to characterize cancellation.

The original reference already uses BF16 expert outputs and repeated BF16 combine rounding; it accumulates experts in deterministic order, unlike concurrent production combine. This is a plausible explanation to investigate, NOT proof that mismatches are harmless. The FP32-combine diagnostic isolates reduction effects; it is not a full high-precision model and does not waive the tolerance.

`numerics.py` reports absolute/relative error mean and p50/p90/p99/p99.9/max, nonfinite counts, near-zero failures, bitwise equality and cancellation ratios. Its diagnostic tolerance uses FP32-converted values with the original rtol=0.08 and atol=0.008. The benchmark's MatX BF16 `isclose` can round its intermediate arithmetic/tolerances differently; retain its original reported mismatch separately. No tolerance is loosened.

The runner compares inputs/routing and deterministic reference outputs byte-for-byte/fingerprints across variants. It checks every performance seed again after measurement. Different reduction orders can produce non-bitwise outputs, so bitwise equality is reported separately from tolerance acceptance.

Separate causal validation builds use the existing high-overhead recorder only to verify unique pool-slot lifecycle conservation, publication-to-observation/execution ordering and zero drops. On one GPU, expected tasks derive from initialized accepted routes: sum over experts of ceil(accepted_rows/128) × (11 GEMM0 + 16 GEMM1 + 16 Combine column tiles). Primary timing builds compile detailed tracing and aggregate instrumentation OUT.

**Numerical validation is unresolved until actual GPU diagnostics are inspected.** If initial validation fails unchanged tolerances, the runner preserves causal/aggregate diagnostics and stops before the primary performance sweep. This is an intentional research gate, not a successful optimization result.

## Lightweight profiling

Independent flag `FLASHMOE_SELECTION_PROFILE=ON`; runtime `FLASHMOE_SELECTION_PREFIX` activates one post-warmup probe. Writer-local counters replace event buffers; no unbounded event log or profiling atomics are used. The experiment measures OFF/ON/OFF ordinary launches in the same binary/input, exports all three outputs, and separately measures production-equivalent binaries.

- Scheduler-lane refill duration, attempted reads, nonempty reads and assignment counts.
- Per-processor thread-0 mailbox polling, task count/time, last thread-0 task end, and assignment-to-observation sum/max.
- Assignment timestamps are written before mailbox release and consumed before the processor republishes readiness, preserving timestamp ownership. Profile-only baseline publication/claims use release/acquire ordering to prevent timestamp reuse racing with the next assignment; production baseline retains its original relaxed store/legacy atomic exchange. This compiled-in ordering cost is separate from active recording overhead.

No extra completion barrier is added. Therefore task time/last end are **thread-0 regions**, not all-thread block completion. Mailbox waiting includes termination/handoff and is not scheduler overhead or a measurement of genuinely idle unassigned blocks. Assignment observation delay may include prior task execution under eager readiness. Selection durations are summed across 32 scheduler lanes then divided by 32: inclusive mean lane time, not an additive fraction of layer latency. Bitmap check units are packed words, baseline check units are processor slots; compare counts with that distinction.

## Tests and GPU stress

CPU tests cover RMW linearizations, multiword enumeration/rotation, eager-credit model ownership/no duplicate tasks, shutdown neighbor retention, nonfinite/near-zero diagnostics, and PNG/PDF/SVG export contracts. They are not a GPU memory-model proof.

`testProcessorAvailability` uses actual helper publication/claim functions, concurrent publishers and 32 deliberately competing consumers, including 33/215/1,025/2,049 processors. It checks exactly 1,000 claims per producer and zero remaining bits. It has a 10-second device timeout per case plus a three-minute Slurm-step limit. This stress program has been prepared/compile-checked, not executed on a GPU yet. It tests bitmap storage beyond the original megakernel processor-count limit without changing that limit.

Local compile-only script: `project/scripts/processor_bitmap/compile_check.py`. It uses an existing include response file and matching CUDA 13.2 compiler, and stores intermediates/logs/temp files under `project/results/processor_bitmap/local_checks`. Actual module CUDA 12.9 builds/linking must still be validated by the approved GPU build job. Local checks do not run CMake's GPU probe.

## Reviewable GPU pilot (not submitted)

Account associations were queried: `m4999_g` is available with GPU shared QOS. No jobs were active at inspection. NERSC recommends shared QOS for 1–2 GPUs: https://docs.nersc.gov/systems/perlmutter/running-jobs/ . Previous regular-QOS jobs should not be assumed to have been billed as one-GPU shared allocations; billing follows actual allocation/QOS policy.

Build requests: one shared A100 40GB (`gpu&hbm40g`), 32 CPU cores, 48 GiB host memory, 45-minute limit. It builds six isolated binaries (baseline/bitmap × perf/profile/causal) plus stress test. Estimate ~25–40 minutes based on the earlier two-binary 9m42s build; queue time excluded.

Pilot requests: same one-GPU shared resources, 25-minute limit, no installation/build/download. Estimate ~5–15 minutes including validation copies/hashing, potentially longer if correctness passes and all timing work runs. The maximum approved request for this proposed pair would be 70 one-GPU allocation-minutes; accounting charges follow NERSC policy. No 4/8-GPU jobs or automatic follow-up sweeps exist.

From repository root, AFTER approval:

```bash
squeue -u "$USER"
sacctmgr -n -P show assoc user="$USER" format=Account,QOS
export MATHDX_ROOT="$HOME/.local/mathdx/nvidia-mathdx-25.12.0-cuda12/nvidia/mathdx/25.12"
build_job=$(sbatch --parsable -A m4999_g project/scripts/processor_bitmap/build.sbatch)
# Inspect bitmap-build-JOBID.log and final COMPLETED/0:0 before proceeding.
sacct -j "$build_job" --format=JobID,State,ExitCode,Elapsed
sbatch -A m4999_g --dependency=afterok:$build_job --kill-on-invalid-dep=yes project/scripts/processor_bitmap/pilot.sbatch
```

Configuration: 1 GPU; E64/128; k6; S4096/H2048/I1408; bM128. Validation uses matching seed 3600. Primary performance, only if validation passes, uses two independent matched seeds 3600/3601 per E with alternating baseline/bitmap order; graph_launches=8, warmup=128, runs=128 in both binaries. Diagnostic probes use short identical warmups, so inspect OFF drift before trusting their estimates. Two repeats are a pilot, not a precision confidence interval.

Outputs: `project/results/processor_bitmap/raw/pilot-JOBID/` (inside the allowed final_proj boundary), commands, hashes/source snapshots, metadata, stdout/stderr, original benchmark rows, input/routing/output artifacts, per-invocation numerical reports, aggregate profiles, causal conservation and `validation.json`. Build/pilot logs stay at repo root. Slurm itself records IDs/model/allocation; the runner also records account/job/config/model.

Figures: PNG/PDF/SVG latency, throughput and speedup only if performance measurements exist; selection, mailbox, balance, assignment observation and instrumentation overhead use separate aggregate captures. Each failed-correctness plot is explicitly labeled. Individual timings are shown; CSVs report medians, SD/range, matched speedup and latency reduction. No real result figures have been generated for this optimization yet. Raw snapshots/traces may use roughly 1–2 GiB; allow additional space for six builds. Defaults keep these files inside final_proj, rather than writing to scratch outside your permitted boundary.

```bash
python project/analysis/processor_bitmap/analyze.py project/results/processor_bitmap/raw/pilot-JOBID --output project/results/processor_bitmap/pilot-JOBID
```

No expansion until numerical acceptance, task conservation, termination, fairness, instrumentation overhead and A/B performance are reviewed. Reduced selection time without lower layer latency is a possible negative result; inspect overlap, publisher contention, register/occupancy differences and critical-path work rather than claiming success.

## Files changed for this implementation

Existing source edits: `csrc/CMakeLists.txt`, `csrc/include/flashmoe/scheduler.cuh`, `csrc/include/flashmoe/processor.cuh`, `csrc/tests/flashmoe.cu`.

New source: `csrc/include/flashmoe/infra/processor_availability.cuh`, `csrc/include/flashmoe/infra/selection_profile.cuh`, `csrc/tests/bitmap_experiment_host.cuh`, `csrc/tests/processor_availability.cu`.

New project files: `project/scripts/processor_bitmap/{build.sbatch,pilot.sbatch,run.py,compile_check.py}`, `project/analysis/processor_bitmap/{numerics.py,analyze.py}`, `project/tests/processor_bitmap/{test_protocol.py,test_analysis.py}`, this README and local-check artifacts under `project/results/processor_bitmap/local_checks/`.

Submission preflight: Slurm gpu_shared_ss11 requires 32 cores per GPU; both scripts were adjusted to 32 before any actual submission, preserving one GPU and the approved wall limits.
