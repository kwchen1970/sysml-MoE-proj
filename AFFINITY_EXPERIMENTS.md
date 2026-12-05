# FlashMoE affinity scheduler experiments

## Decision and evidence

Keep the tested branch tip `9435cd0b5e75bedc02860926dcaa6176fe5fe8bd` as the historical checkpoint. First reproduce the small result and split its two switches. For top2, the first new candidate is `hotpair`. It removes a lane-0 loop on every affinity sweep while preserving exactly the same hot/cold budget. All new GPU effects are unmeasured.

The following numbers come from the team's supplied Perlmutter summary. Each row is 32 pairs, 16 AB and 16 BA, on one allocation with one A100-40GB. Both arms used BF16, H=2048, E=16, k=2, identical routing within each pair and the same GEMM settings. Positive reduction means faster.

| S, I | Historical control mean ± SD (ms) | Historical tail mean ± SD (ms) | Reduction and 95% CI | Speedup | AB / BA | Reference |
|---|---:|---:|---|---:|---|---|
| 1024, 512 | 0.345869969 ± 0.001045213 | 0.345177031 ± 0.001041566 | +0.200346% [+0.161733%, +0.239323%] | 1.002007484× | +0.215417% / +0.185270% | 0 mismatches |
| 4096, 2048 | 1.593983438 ± 0.003916371 | 1.594968563 ± 0.003517617 | −0.061803% [−0.156271%, +0.032623%] | 0.999382355× | −0.021601% / −0.102032% | 0 mismatches |

The small saving was 0.693 microseconds per invocation. Top2 initially screened positive (+0.0819%) and failed to reproduce. The reported top-6 configurations had roughly 0.07–0.12% reference mismatches. Four-GPU checks failed on all 16 rank-invocations, with approximately 97–98% mismatches, and unmodified main also failed the separate control. These cases are excluded from this study. Independent replication, causal counter measurements and raw data reanalysis for the historical results are outstanding.

## Where the scheduler spends work

1. The persistent kernel launches one OS block. Subscriber warps publish primary queue heads and correct the task bound. The scheduler warp in `os.cuh` passes the task array, local expert count and row tiles per expert to `scheduler::start`. Processor CTAs consume mailbox work, publish readiness and can produce dependent work in global queues.
2. `start` selects `runAffinity` when the per-lane queue state fits (at most 24), the task array exists, 1–256 local experts are present and row tiles per expert is positive. Both validated production shapes meet these conditions. The CUDA scheduler unit fixture omits the task array and exercises the fallback. A fallback-only residual optimization cannot directly save a scheduling pass on either production shape.
3. In each affinity sweep the warp discovers subscriber and current-window global work, builds a shared histogram, selects up to two sticky experts, computes lane budgets, chooses queues and dispatches a wave. Lane 0 clears active histogram bins, selects experts, previously rescanned every bin for the hot total, and serially clamps two 32-lane budgets. Shared histogram updates and ordering barriers precede the historical empty-dispatch vote. The vote saves none of that work.
4. Small has 16 global queues and one window. Top2 has 64 queues and two window positions under the existing quotient-plus-one rotation. Its last position still examines subscriber queues. Skipping that window outright could delay ready tasks or alter scheduling order. Both paths continue checking for newly published heads.
5. Dispatch performs a CUB inclusive sum to obtain lane offsets and the warp task total. The historical outer vote asks a related question earlier. On an empty pass it can avoid the scan and cleanup. On a nonempty pass it adds a collective ahead of the scan. Frequency, generated instructions and overlap with processor execution determine the end-to-end tradeoff. No existing timing distinguishes those costs.
6. A refill runs only after cached processor credits reach zero. In the flag implementation it exchanges individual readiness flags. In the team's bitmap implementation it claims entire words, enumerates set bits and retains all surplus credits in the ring. The shutdown path claims individual processors before sending interrupts. A speculative load before every exchange could add traffic and interfere with the readiness protocol. Defer this experiment until refill cycles and unsuccessful probes justify it. The bitmap header defaults off. The uploaded CMake does not wire a bare bitmap cache option into compiler definitions. Inspect the actual compile commands for historical or custom builds.
7. The original affinity bitset load preceded the queue-index check. A 16-queue bitset has 16 allocated words under the striped layout, yet the warp indexed up to word 31. Adjacent shared workspace can mask the overread. Every new arm uses a zero-initialized register word for lanes without a queue in the current window. Valid lanes retain the original bit layout and dirty-only writeback. This guard changes the common control as well as the candidates. Reproduce checkpoint numbers with the original commit if a historical comparison is needed.

## Variants and testing priority

| Variant | Change at compile time | Expected effect, cost and invariant |
|---|---|---|
| baseline | Common bounds fix, original affinity policy | Reference for all fresh studies. No profiling clocks in release. |
| residual | Elide the final fallback dispatch only for a positive number of complete windows and an empty remainder | Negative control on production affinity. A repeatable difference calls for a code generation or experimental-controls check. |
| dispatch | Vote on the post-selection lane task count before entering dispatch | Isolates the active part of the historical optimization. Full-mask vote is uniform. No-work pass leaves credits and queue ownership intact. |
| tail | Both residual and dispatch | Historical policy on the common corrected source. Direct checkpoint recovery uses the commit above. |
| hotpair | Replace a serial scan over all expert bins with reads of the selected zero, one or two bins | First choice for larger shapes. The selection helper returns distinct valid IDs or the sentinel, and narrowing can only drop the partner. Predicated reads can offset gains at low E. No tie-breaking or budget policy changes. |
| early | Vote once on all discovered queue counts before histogram construction, including cold/unknown-expert work | Second choice if many windows are empty. Empty path clears sticky choices as the empty histogram would, rotates the window and reloads the bound. A busy window pays a predicate reduction and a vote. Acquire discovery remains mandatory. |
| scanexit | Use the existing warp scan total to exit an empty dispatch before clearing checkpoints and normalizing the ring cursor | Third choice. Avoids a separate vote, retains the scan. Prior nonempty passes drain and clear global checkpoints, the initial cursor is zero and each nonempty pass normalizes it. No subscriber tail is discarded. Savings may compile away. |
| tail-hotpair | Apply hotpair alongside historical tail | Compare directly against tail to measure incremental benefit. Comparing against baseline alone cannot isolate the additional change. |

Before hotpair, lane 0 looped over every expert and added a histogram entry if its ID matched either hot expert. After hotpair it adds the primary and secondary entries only when their IDs are valid. Before early, an empty window still built a histogram, chose experts and computed budgets. After early, it refreshes the task bound and moves to the next window. Both changes act on the scheduler's own work.

Parallelizing histogram clearing or the two budget scans could help at high E, but introduces extra shared accesses or warp collectives. Caching expert choices across sweeps risks stale budgets after queue publication. Reordering claiming, clearing a queue before committing it, or suppressing publisher acquire loads risks duplicate or lost work. Leave these and workload-adaptive thresholds for a separate study with a measured bottleneck. The patch preserves existing affinity ranking, readiness protocol, synchronization on live data, padding, capacity, tile shapes, reference tolerances and model operations.

## Scheduler profiles and controls

The profile executable captures one extra eager invocation after timing and exports per-lane counters after scheduler shutdown. Warp-uniform metrics and clocks use lane 0. Memory operation counts sum lanes. The host validates total assignments against tasks reconstructed from the replayed routing fixture. Release builds omit the counter fields, writes and clocks.

| Fields | Interpretation |
|---|---|
| sweeps, passes, task_scans | Outer sweeps, dispatch entries and CUB task-tally scans. Each dispatch currently executes one such scan. The histogram and processor compaction scans are separate operations. |
| empty_windows, empty_calls | Windows with no work to dispatch and dispatch entries with zero warp tally. Their difference shows how many empty calls were avoided on the affinity path. |
| head_loads, assigned | Subscriber/global queue-head loads on the affinity path and completed scheduler assignments. Compare work and loads per assignment. |
| refills, refill_cycles | Processor-credit scan attempts and cycles spent in the refill body, including unsuccessful attempts and useful compaction. |
| probes, exchanges, claims | Readiness claim operations and credits acquired, including shutdown. A bitmap word claim can acquire up to 32 credits. Exchanges includes the bitmap shutdown bit-clear RMW. Initial cached credits can be assigned without a probe. |
| cycles, hist_cycles, select_cycles | Lane-0 scheduler span through its shutdown path, histogram clear/build and barriers, and expert choice plus lane-budget calculation and barriers. Stages may overlap work on other warps or CTAs. |

Empty-window counts proxy waiting for tasks. Refill cycles proxy availability costs. There is no isolated stall-time or dynamic count of every warp instruction. Profiling adds registers and instructions, including an empty-window vote. Use profiles for mechanism and release binaries for latency. Inspect register count, local spills, static/dynamic shared memory and reported resident block counts before attributing a gain. A change in register thresholds can move occupancy even with identical flags. The new candidates declare no additional shared histograms. Keep the build log and resource dump for the specific fused kernel specialization.

## Apply to a new team branch

From a clean checkout of the team repo, substitute the actual new branch name. Download the patch to your home directory on the machine running Git.

```bash
git fetch origin
git switch YOUR_NEW_BRANCH
git status --short
git branch --contains 9435cd0b5e75bedc02860926dcaa6176fe5fe8bd
```

If your new branch was created from main and does not contain the checkpoint, merge the tested scheduler commit into the branch first. This brings over the prior scheduler work this incremental patch depends on. If Git reports conflicts, resolve them and finish that merge before applying the patch.

```bash
git merge 9435cd0b5e75bedc02860926dcaa6176fe5fe8bd
git apply --check "$HOME/FlashMoE_affinity.patch" &&
git apply --index "$HOME/FlashMoE_affinity.patch" &&
git diff --cached --stat
```

Review the staged diff, then commit and push the branch. The ZIP contains the same changed files. Use either method once.

```bash
git commit -m "Add affinity scheduler ablations, profiling and paired benchmarks"
git push -u origin HEAD
```

## Run on Perlmutter

Use the newer NERSC Python environment used for the working checkpoint. The analysis uses NumPy and Matplotlib. Run these blocks in Bash in the team checkout on your new branch. Submit from the login node. Each job requests one A100-40GB, and each output directory must be new.

```bash
cd "$SCRATCH/sysml-MoE-proj"
export REPO="$PWD"
export MATHDX_ROOT="$SCRATCH/mathdx/nvidia-mathdx-25.12.0-cuda12/nvidia/mathdx/25.12"
export BUILD_ROOT="$REPO/csrc/cmake-build-affinity-v2"
export RUN="$SCRATCH/moe/scheduler/affinity-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN"
python3 -c 'import sys,numpy,matplotlib; assert sys.version_info >= (3,9)'
J=project/scripts/scheduler/study.sbatch
job() { sbatch --parsable -A m4999_g "$@" | cut -d';' -f1; }
arms=(residual dispatch tail hotpair early scanexit tail-hotpair)
build=$(job "$J" build release baseline "${arms[@]}")
units=$(job --dependency="afterok:$build" "$J" test baseline "${arms[@]}")
check=$(job --dependency="afterok:$units" "$J" check --gpus 1 --cases small top2 \
  --variants "${arms[@]}" --output "$RUN/check")
screen=$(job --dependency="afterok:$check" "$J" screen --gpus 1 --cases small top2 \
  --variants residual dispatch tail hotpair early scanexit --pairs 4 --output "$RUN/screen")
echo "$build $units $check $screen"
```

The CUDA scheduler unit binary tests the fallback. Full-kernel `check` covers the production affinity path. It checks the first and final outputs against the BF16 reference (rtol 0.08, atol 0.008) and exits unsuccessfully on any mismatch. If an arm fails, inspect its pair logs and run the passing subset in a fresh output directory. Record the failed cell. Jobs with failed prerequisites require cancellation or a fresh submission. Increase `sbatch -t` or split the variant list if the build exceeds the default two hours.

After screening completes, summarize it and inspect resource usage. Build and collect counters on the two known shapes. Set the profile list to the arms needed for the mechanism under investigation.

```bash
python3 project/analysis/scheduler/summarize.py "$RUN/screen" --output "$RUN/screen-tables"
for v in baseline "${arms[@]}"; do
  cuobjdump --dump-resource-usage "$BUILD_ROOT/release/$v/testFlashMoE" > "$RUN/resources-$v.txt"
done
prof=(dispatch tail hotpair early scanexit)
pb=$(job "$J" build profile baseline "${prof[@]}")
pj=$(job --dependency="afterok:$pb" "$J" profile --gpus 1 --cases small top2 \
  --variants "${prof[@]}" --output "$RUN/profile")
echo "$pj"
# After the profile job finishes
python3 project/analysis/scheduler/summarize.py "$RUN/screen" \
  --profile "$RUN/profile" --output "$RUN/screen-with-profile"
```

Load the CUDA toolkit on the login node for `cuobjdump` if needed (`module load cudatoolkit/12.9`). The resource files contain several kernels. Match the same fused kernel name and SM80 specialization in each. The per-study manifest records source and binary hashes, GPU identity, compile settings and routing fixtures. Review the actual compile definitions for bitmap, teammate tracing and selection profiling. `-D` values passed only to CMake do not establish that the device compiler received them.

**One-factor coverage.** Choose one candidate after the first screen. With H=2048 and k=2 throughout, compare sequence length at fixed I=512/E=16 (`s512, small, s2048, long512`), intermediate width at fixed S=4096/E=16 (`long512, long1024, top2`), then expert count at fixed S=4096/I=2048 (`top2, top2e32, top2e64, top2e128`). Each baseline/candidate pair gets identical inputs, capacity and routing. Capacity and tile utilization can change across shapes as a consequence of varying E. Reuse endpoint results from the first screen.

```bash
v=hotpair  # example; select once and record the screening decision
extra=(s512 s2048 long512 long1024 top2e32 top2e64 top2e128)
wc=$(job "$J" check --gpus 1 --variants "$v" --cases "${extra[@]}" --output "$RUN/sweep-check")
ws=$(job --dependency="afterok:$wc" "$J" screen --gpus 1 --variants "$v" \
  --cases "${extra[@]}" --pairs 4 --output "$RUN/sweep")
echo "$ws"
```

**Confirmation.** Predeclare the comparison, primary shape and seed before looking at confirmation results. For example, to ask whether direct bin reads add anything to the tested tail policy on top2, first screen that exact contrast. Escalate only if reference checks, the profile mechanism and the exploratory timing support it. If a different standalone candidate wins, use `--control baseline --variants "$v"` or compare it head-to-head with tail. To claim improvement over the historical policy, use tail as the control in the same allocation.

```bash
cmp=(--control tail --variants tail-hotpair --gpus 1 --cases top2)
job "$J" screen "${cmp[@]}" --pairs 4 --output "$RUN/increment-screen"
# After reviewing that screen, confirm in a fresh allocation
j1=$(job "$J" confirm "${cmp[@]}" --pairs 32 --seed 3641 --output "$RUN/confirm1")
# Precommit both runs. The dependency below ensures separate allocations.
j2=$(job --dependency="afterok:$j1" "$J" confirm "${cmp[@]}" --pairs 32 \
  --seed 3642 --output "$RUN/confirm2")
echo "$j1 $j2"
# After jobs finish
for d in confirm1 confirm2; do
  python3 project/analysis/scheduler/summarize.py "$RUN/$d" --output "$RUN/$d-tables"
done
```

Separate allocation IDs can reuse a physical GPU. Check the UUIDs and node names before claiming cross-device reproduction. For the small checkpoint replication on the corrected source, use `--control baseline --variants tail --cases small` in the confirmation pair above. An exact historical reproduction requires running the **old commit's** baseline and tail in a separate checkout and build directory.

## How to interpret the data

Four pairs are for screening. For confirmation, the experimental unit is a paired invocation, with 16 pairs in each order. The paired, order-stratified bootstrap estimates the reduction in the ratio of mean latencies. The analysis adjusts intervals for the cells in a single study directory. It cannot account for selections across separately submitted studies. Predeclare one primary endpoint or group the planned cells and adjust across that family. Preserve all screens, negative results and failed checks.

Call a result positive within an allocation only with zero mismatches, matched work and build controls, a positive lower bound and positive AB and BA effects. Report whether the lower bound also exceeds the project's 0.1% target. Seek the same direction and a positive interval in the independent allocation. Claim generality only for shapes where the evidence supports it. A crossing-zero interval is inconclusive. A negative upper bound supports a regression. Use `summary.csv` and the latency plots for estimates, `pairs.csv` for order effects and `ranks.csv` for failures. For a tail control, the schema's baseline columns hold tail measurements, and the summary's control field identifies it.

For dispatch expect fewer task scans per sweep. For hotpair look for lower selection cycles per sweep at comparable task counts. For early look for fewer histogram cycles per sweep when empty windows are frequent. For scanexit the task scan count should persist while empty-path work may fall. Compare refills, claims, visits and assignments for unintended changes in work. Counter changes without a reproducible release-time gain support a mechanism finding only.

## Files and validation

| File | Purpose |
|---|---|
| csrc/include/flashmoe/scheduler.cuh | Active affinity and fallback switches, shared bounds repair, profiler events and stage clocks |
| csrc/include/flashmoe/infra/scheduler_options.cuh | Compile-time switches, counter layout and release elision |
| csrc/cmake/SchedulerOptions.cmake | Validates and forwards the trial ID |
| csrc/tests/flashmoe.cu | Emits actual build-mode metadata with each reference-checked measurement |
| csrc/tests/scheduler_bench.cuh | Aggregates lane-local counters and exports the affinity profile |
| project/scripts/scheduler/study.sbatch | Builds and exercises isolated variants with one GPU by default |
| project/scripts/scheduler/submit.sh | Chains unit, numerical and timing jobs for the two validated workloads |
| project/scripts/scheduler/paired.py | Controlled workload sweep, binary-mode checks, profile validation and tail comparator |
| project/analysis/scheduler/summarize.py | Names the comparator in summaries and figures, joins matching profiles |
| project/tests/scheduler/host_warp.hpp | CPU shims for CUDA operations used by the active scheduler |
| project/tests/scheduler/host_scheduler.cpp | Exercises real affinity queue discovery, delayed consumers, credit conservation and exactly-once execution |
| project/tests/scheduler/cpu_check.py | Compiles all eight variants in release and counter configurations |
| project/tests/scheduler/test_pipeline.py | Tests profile parsing, control flags, pairing, mismatch handling and report generation |
| SCHEDULER_OPTIMIZATION.md | Directs readers of the earlier study to the active-branch instructions |
| AFFINITY_EXPERIMENTS.md | This audit, evidence and Perlmutter runbook |

Local validation exercised 14 scenarios × 2 epochs × 8 variants × 2 counter modes = **448 simulated launches**, with flag-based readiness. Four Python pipeline tests passed. These tests cover mocked CUDA warp behavior and analysis plumbing. CUDA compilation, real warp synchronization, bitmap device execution, register/spill counts, device reference checks and new timings require Perlmutter. Keep the successful checkpoint until the selected variant passes those checks.

**Poster wording.** On one A100 allocation, the tested scheduler reduced the small workload's mean end-to-end latency by 0.693 µs (0.2003%, 95% CI 0.1617–0.2393%) with zero reference mismatches. The larger workload's interval crossed zero. Source inspection places the small workload on the affinity path, where the candidate skips dispatch when a whole warp finds no assignments. Isolated variants and scheduler counters now allow us to test that explanation directly.
