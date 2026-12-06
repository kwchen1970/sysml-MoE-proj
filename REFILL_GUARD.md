# Guard processor-credit exchanges during refill

The experiment compares `tail-hotpair` against `refill-guard`. Both use the same affinity expert selection, tail policy, queue discovery, ring and shutdown logic. The candidate uses trial 6 and requires the per-processor flag representation. At each refill probe, a device-scoped relaxed load checks the flag. Only a ready hint triggers the original atomic exchange. The exchange result is the sole authority for adding a processor to the ring. A publication after a negative hint remains available to a later scan. The hot path adds a load on hits and a conditional branch, with no explicit backoff, shared array or additional warp collective. Register allocation, occupancy, and timing on A100 require measurement.

Top2's 44,581 aggregate probes and 2,048 claims include shutdown. A processor publishes a credit upon accepting an assignment, before its computation finishes. The high probe count motivates this experiment; it does not measure wasted time. Profile clocks include compaction and overlap execution elsewhere. The earlier empty-window variants changed the task side of scheduling. This change targets only processor status while dispatch already has work.

## Apply the patch on Perlmutter

From a clean checkout of `alyssa-hotpair` based on `37e6edde37cc46b21a5137c6f6028d3a03d0ef19`, place the patch in your home directory. Start in the team's working NERSC Python environment.

```bash
cd "$SCRATCH/sysml-MoE-proj"
git switch alyssa-hotpair
git status --short
git apply --check "$HOME/FlashMoE_refill_guard.patch" &&
git apply --index "$HOME/FlashMoE_refill_guard.patch"
git diff --cached --stat
python3 -m unittest discover -s project/tests/scheduler -q
```

## Check which operations the saved profile measured

On the existing profile build, inspect the actual device compiler flags, including response files. The header defaults to per-processor flags. A bitmap build uses packed word claims and needs different accounting. The Python calculation below is only for a verified flag build.

```bash
export REPO="$PWD"
export RUN="$SCRATCH/moe/scheduler/hotpair-20261205-141452"
oldbuild="$REPO/csrc/cmake-build-affinity-v2/profile/tail-hotpair"
rg -n 'FLASHMOE_PROCESSOR_BITMAP' "$oldbuild/compile_commands.json" \
  "$oldbuild/CMakeFiles/testFlashMoE.dir" -g '*.json' -g 'flags.make' -g '*.rsp' || true
rg -n 'FLASHMOE_PROCESSOR_BITMAP' csrc/include/flashmoe/infra/processor_availability.cuh
python3 - <<'PY'
import csv, os
from pathlib import Path
path = Path(os.environ["RUN"]) / "profile-hotpair-v2" / "ranks.csv"
with path.open() as f:
    for r in csv.DictReader(f):
        if r["variant"] != "tail-hotpair":
            continue
        refill = int(r["refills"]) * (int(r["blocks"]) - 1)
        total = int(r["exchanges"])
        assert int(r["first_errors"]) == int(r["last_errors"]) == 0
        assert 0 <= refill <= total == int(r["probes"])
        failed_min = max(0, refill - int(r["claims"]))
        print(r["case"], "pair", r["pair"], "refill exchanges", refill,
              "shutdown exchanges", total-refill, "refill failures at least", failed_min)
PY
```

The archive used to prepare this patch did not include the historical ranks CSV. If failed refill exchanges account for little traffic, the case for spending GPU time here is weak. The control and candidate are separately selectable even if the experiment is deferred.

## Build and test

Use a fresh build/output root so the known-good binaries remain available. The following Bash commands submit one-GPU jobs from the login node under `m4999_g`. Keep the shell variables for the subsequent commands.

```bash
export REPO="$PWD"
export MATHDX_ROOT="$SCRATCH/mathdx/nvidia-mathdx-25.12.0-cuda12/nvidia/mathdx/25.12"
export BUILD_ROOT="$REPO/csrc/cmake-build-refill-guard"
OUT="$SCRATCH/moe/scheduler/refill-guard-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
J=project/scripts/scheduler/study.sbatch
job() { sbatch --parsable -A m4999_g "$@" | cut -d';' -f1; }
cmp=(--control tail-hotpair --variants refill-guard --gpus 1)
cases=(--cases small long512 top2)

b=$(job "$J" build release tail-hotpair refill-guard baseline)
u=$(job --dependency="afterok:$b" "$J" test tail-hotpair refill-guard)
c=$(job --dependency="afterok:$u" "$J" check "${cmp[@]}" "${cases[@]}" --output "$OUT/check")
echo "build=$b unit=$u reference=$c"
```

The CUDA scheduler fixture exercises refill through the fallback entry point. The end-to-end checks exercise production affinity and check first and final outputs. The profile protocol separately enforces exact fixture-derived assignments on every rank. The candidate also checks exact claim conservation and `claims <= exchanges <= probes`. All earlier variants retain their own original counter checks.

## Screen and profile

```bash
s=$(job --dependency="afterok:$c" "$J" screen "${cmp[@]}" "${cases[@]}" \
  --pairs 8 --seed 3661 --output "$OUT/screen")
pb=$(job "$J" build profile tail-hotpair refill-guard)
p=$(job --dependency="afterok:$pb:$c" "$J" profile "${cmp[@]}" "${cases[@]}" \
  --pairs 4 --seed 3662 --output "$OUT/profile")
echo "screen=$s profile=$p output=$OUT"
# Run after both jobs finish
python3 project/analysis/scheduler/summarize.py "$OUT/profile" --output "$OUT/profile-tables"
python3 project/analysis/scheduler/summarize.py "$OUT/screen" \
  --profile "$OUT/profile" --output "$OUT/screen-tables"
```

The raw CSV calls the comparator role `baseline`. Its actual binary is `tail-hotpair` for these incremental studies, as recorded in the manifest. Under flag mode, compute the following per rank and capture for either arm:

* Refill probes = refills × (blocks − 1).
* Shutdown exchanges = total probes − refill probes. Each shutdown probe still exchanges.
* Refill exchanges = total exchanges − shutdown exchanges.
* Negative hints that skipped an exchange = total probes − total exchanges. Only guarded refill can produce a nonzero value here.

Compare refill exchanges, refill attempts, assigned tasks and claims alongside release latency. A drop in exchanges with flat or worse release latency is an informative rejection. Keep profile timing out of the speedup estimate. Check matching block counts and ptxas register/spill reports for the fused kernel in both release builds. Check zero first/last reference errors in all studies before interpretation.

## Confirm, reproduce and report

Predeclare top2 as primary. Treat small and long512 as regression checks. Use a practical regression margin (for example 0.1% latency); a confidence interval crossing zero alone cannot establish preservation. Inspect AB and BA effects. The analysis adjusts intervals across cells in a single study. Eight pairs are exploratory. If the screen and counters support confirmation, submit the following. Separate Slurm jobs obtain separate allocations; inspect the recorded GPU UUIDs for cross-device claims.

```bash
j1=$(job "$J" confirm "${cmp[@]}" "${cases[@]}" --pairs 32 \
  --seed 3663 --output "$OUT/confirm1")
j2=$(job --dependency="afterok:$j1" "$J" confirm "${cmp[@]}" "${cases[@]}" \
  --pairs 32 --seed 3664 --output "$OUT/confirm2")
echo "$j1 $j2"
# After completion
for d in confirm1 confirm2; do
  python3 project/analysis/scheduler/summarize.py "$OUT/$d" --output "$OUT/$d-tables"
done
```

Report a reproducible incremental gain only with clean references, conserved tasks/credits, a positive effect in both orders and positive confirmation intervals on independent allocations. If reporting a gain of at least 0.1%, check the lower bound against 0.1%. For a successful candidate, measure the cumulative result directly, with the corrected baseline as comparator:

```bash
job "$J" confirm --control baseline --variants refill-guard --gpus 1 "${cases[@]}" \
  --pairs 32 --seed 3665 --output "$OUT/cumulative"
# After completion
python3 project/analysis/scheduler/summarize.py "$OUT/cumulative" --output "$OUT/cumulative-tables"
```
