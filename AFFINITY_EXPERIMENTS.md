# FlashMoE affinity scheduler experiments

Cornell CS 5470 · Team 36 · Perlmutter A100 · December 2026

**The combined scheduler changes reduced Small kernel latency by 0.82–0.90% on two A100s tested separately.** Long512 improved by 0.40% on the one device tested. The wider Top2 workload improved on one device and regressed on the other. These results support a workload-specific improvement.

## What changed

The [affinity scheduler](csrc/include/flashmoe/scheduler.cuh) counts ready tasks by expert, selects up to two preferred experts, then budgets available processor slots. We tested two ways to reduce the work in each sweep.

- **Hotpair** reads the histogram bins for the selected experts directly. The previous code scanned the entire histogram a second time to compute the same total. The selection policy, slot budgets and fallback to other ready experts stay the same.
- **Empty dispatch** skips the dispatch call when a warp-wide vote finds no assignments after budgeting. The `tail` switch also skips a redundant call in the fallback scheduler. The workloads below use the affinity path.

The `baseline` and all candidates share a bounds check that prevents lanes without a valid queue from reading beyond the affinity bitset. The comparison excludes the effect of this correction. The combined variant is `tail-hotpair` (`FLASHMOE_SCHED_SKIP_TAIL=ON`, `FLASHMOE_AFFINITY_TRIAL=3`).

## End-to-end kernel latency

Each row compares uninstrumented `tail-hotpair` with the corrected baseline on one GPU. Positive reductions mean lower latency. GPU 1 and GPU 2 identify separate devices, each running independently.

| Workload | Tokens | Intermediate width | GPU | Baseline (µs) | Combined (µs) | Reduction | 95% paired interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small | 1,024 | 512 | 1 | 340.69 | 337.63 | +0.898% | +0.874% to +0.922% |
| Small | 1,024 | 512 | 2 | 346.70 | 343.86 | +0.820% | +0.787% to +0.849% |
| Long512 | 4,096 | 512 | 2 | 736.59 | 733.64 | +0.400% | +0.378% to +0.422% |
| Top2 | 4,096 | 2,048 | 1 | 1,570.95 | 1,567.32 | +0.231% | +0.179% to +0.280% |
| Top2 | 4,096 | 2,048 | 2 | 1,605.18 | 1,608.74 | −0.222% | −0.311% to −0.127% |

Long512 saved 2.95 µs on GPU 2, close to the 2.84 µs saved on Small despite four times as many tokens. Top2 changed direction across allocations. Both used identical release binaries, but the serialized routing fixtures differed across allocations. The experiment cannot isolate the effect of the physical GPU.

### Measurement protocol

- Each run used one Perlmutter A100-SXM4-40GB, BF16 gated MoE, hidden size 2,048, 16 experts and top-2 routing. Each timing covers one MoE kernel invocation.
- Each row contains 32 pairs, with 16 control-first and 16 candidate-first. Each pair replayed identical routes and used the same GEMM settings and numerical tolerances. Both arms recorded zero reference mismatches on the first and last checked launches across all 160 pairs.
- Reduction is `100 × (1 − mean candidate latency / mean control latency)`. The [analysis script](project/analysis/scheduler/summarize.py) resamples whole pairs within each execution order 20,000 times and adjusts the intervals for the number of comparisons in each study.
- These measurements cover the tested single-GPU shapes only. Earlier multi-GPU reference failures and separate results from the FUSE5 port are discussed in the [team analysis](project/results/overhead_breakdown/README.md).

## Isolating hotpair

With empty dispatch enabled in both arms, adding hotpair reduced Small latency by **0.918%** (95% interval +0.893% to +0.943%). The Top2 estimate was **+0.013%** (−0.049% to +0.082%). This separate 32-pair comparison used `tail` as the control. Its percentages cannot be added to the combined results.

In a separate instrumented build, we divided mean selection and budgeting cycles by mean sweeps for each arm. Two profile pairs per workload gave the following descriptive results.

| Workload | Selection and budgeting cycles per sweep | Mean sweeps, tail → combined | Total scheduler cycles |
|---|---:|---:|---:|
| Small | −24.52% | 37 → 45 | +0.93% |
| Top2 | −22.14% | 42 → 46 | −0.96% |

The scheduler completed more sweeps, offsetting some of the savings per sweep. Only the uninstrumented builds supplied the kernel latency measurements.

## Guarded refill follow-up

The separate `alyssa-refill` branch (commit `c9ba9a9`) tested a readiness load before attempting an atomic exchange during processor refill. The exchange still claims the available processor. The control was `tail-hotpair`.

On Top2, four profile pairs showed **91.46% fewer scheduler atomic exchanges** and **5.83% more refill cycles**. An eight-pair release screen found a latency reduction of −0.034% (95% interval −0.125% to +0.062%). We found no latency benefit and kept guarded refill out of the combined variant. The submitted main snapshot does not implement this optional trial.

## Result files

The [affinity results directory](project/results/scheduler/affinity/) contains a `summary.csv` and a `pairs.csv` per study. In the pair tables, `a` is the control and `b` is the candidate. Release times are in milliseconds. The older `project/results/scheduler/comparison_status.csv` tracks a separate legacy study.

| Study directory | Control | Candidate | Purpose |
|---|---|---|---|
| `confirm-cumulative` | baseline | tail-hotpair | GPU 1, Small and Top2 |
| `confirm-reproduction` | baseline | tail-hotpair | GPU 2, Small and Top2 |
| `confirm-long512` | baseline | tail-hotpair | GPU 2, Long512 |
| `confirm1` | tail | tail-hotpair | Incremental effect of hotpair |
| `profile-hotpair-v2` | tail | tail-hotpair | Selection and budgeting counters |
| `refill-profile` | tail-hotpair | refill-guard | Refill counters |
| `refill-screen` | tail-hotpair | refill-guard | Exploratory release timings |

## Reproducing the main comparisons

The recorded hotpair CUDA sources match the `alyssa-hotpair` snapshot at `37e6edd`. The first two confirmation jobs by date (`confirm1` and `confirm-cumulative`) used an earlier revision of the Python driver. For a new run, use the repository root on Perlmutter, set `GPU_ACCOUNT` to an authorized Slurm account, and point `MATHDX_ROOT` to MathDx 25.12. The [environment script](project/scripts/expert_granularity/env.sh) loads CUDA 12.9 and NVSHMEM 3.2.5-1. Use Python with NumPy and Matplotlib for analysis.

```bash
set -euo pipefail
export REPO="$PWD"
export RUN="$(mktemp -d "${SCRATCH:?}/affinity-XXXXXXXX")"
export BUILD_ROOT="$RUN/build"
job=project/scripts/scheduler/study.sbatch
submit_affinity_job() {
  sbatch --wait -A "${GPU_ACCOUNT:?}" "$job" "$@"
}
submit_affinity_job build release baseline tail tail-hotpair
submit_affinity_job test baseline tail tail-hotpair
submit_affinity_job check --gpus 1 --cases small long512 top2 \
  --variants tail tail-hotpair --output "$RUN/check"

for study in confirm-cumulative confirm-reproduction; do
  submit_affinity_job confirm --control baseline --variants tail-hotpair \
    --cases small top2 --gpus 1 --pairs 32 --seed 3642 --output "$RUN/$study"
done
submit_affinity_job confirm --control baseline --variants tail-hotpair \
  --cases long512 --gpus 1 --pairs 32 --seed 3652 --output "$RUN/confirm-long512"
submit_affinity_job confirm --control tail --variants tail-hotpair \
  --cases small top2 --gpus 1 --pairs 32 --seed 3641 --output "$RUN/confirm1"
submit_affinity_job build profile tail tail-hotpair
submit_affinity_job profile --control tail --variants tail-hotpair \
  --cases small top2 --gpus 1 --pairs 2 --seed 3630 --output "$RUN/profile-hotpair-v2"

for study in confirm-cumulative confirm-reproduction confirm-long512 confirm1 profile-hotpair-v2; do
  python3 project/analysis/scheduler/summarize.py "$RUN/$study" \
    --output "$RUN/$study-tables"
done
```

Check the GPU UUIDs in each new study's `ranks.csv` before comparing devices. Slurm can reuse the same GPU across jobs. Check both arms for reference mismatches before interpreting timings.
