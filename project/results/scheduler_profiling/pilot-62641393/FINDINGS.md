# GPU pilot 62641393

Build 62641330 completed (9m42s); pilot 62641393 completed (7m02s). All Slurm exit codes 0:0. No queued/running jobs remained at inspection. GPU: NVIDIA A100-SXM4-40GB, 1 GPU, bM128, k6, S4096/H2048/I1408, E64/128, two process invocations per config per binary.

Four causal captures passed lifecycle conservation and dropped-event checks (8,256 tasks/capture at E64; 11,008 at E128). This is structural validation, not numerical validation.

Baseline output mismatch: E64 0.118–0.123%; E128 0.140–0.151%. Active trace mismatch: E64 0.112–0.127%; E128 0.070–0.134%. These percentages count elements outside rtol=0.08/atol=0.008, not average relative error. Their presence in the baseline shows the issue predates active recording, but does not prove benign BF16 rounding. Error magnitudes, nonfinite values, cancellation near zero and a precision-matched reference need inspection before acceptance.

Active OFF/ON/OFF overhead: E64 26.4–27.6%; E128 42.8–44.3%. OFF drift: within ~2.4%. Trace-build timed repeats with runtime recording OFF are also about 6–7% slower than the separate baseline (different random inputs; descriptive comparison).

Ready+idle overlap occupies 38.6–38.7% of observed processor block-time at E64 and 52.4–53.9% at E128 IN THE INSTRUMENTED CAPTURE. This is not an uninstrumented scheduler-overhead estimate. Trace perturbation can create or amplify overlap.

Mean scheduler-lane task scan time: E64 156.5/160.7 us; E128 154.3/154.6 us. Processor-availability scan time: E64 213.0/219.5 us; E128 253.7/257.0 us. These are inclusive mean lane times, not summed serial wall time or exclusive latency fractions. Task loads are ~87–88% unsuccessful versus ~3–8% for processor checks. A high failure fraction alone does not establish the bottleneck.

No optimization selected. Availability scanning takes more measured lane time than task scanning, while task scan duration is roughly flat with expert count. This does not support choosing a task bitmap from failed-check counts alone. Reduce observer cost and resolve numerical mismatch before selecting or expanding. No additional GPU jobs submitted.

Figures under analysis/ are regenerated from the actual pilot CSVs, separate from v2_imbalance/. Queue and timeline filename collisions were corrected locally. Raw scratch outputs remain intact.
