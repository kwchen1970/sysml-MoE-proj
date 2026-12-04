#!/usr/bin/env python3
"""Markdown tables from trace_phases.py JSON outputs: summarize.py A.json B.json ..."""
import json
import statistics as st
import sys

PH = ["dispatch", "wait_arrival", "gemm0", "gemm1", "combine", "wait_dep", "sched_overhead", "exit_idle"]
CP = ["dispatch", "arrival", "gemm0", "gemm1", "combine", "drain"]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else float("nan")


rows_ph, rows_cp, rows_tile, rows_arr = [], [], [], []
for p in sys.argv[1:]:
    d = json.load(open(p))
    R = d["ranks"].values()
    lab = d["label"].replace("_I2048", "")
    timed = mean(r.get("timed_ms") for r in R)
    span = mean(r["span_ms"] for r in R)
    ends = d.get("kernel_end_rel_us")
    spread = (max(ends.values()) - min(ends.values())) / 1e3 if ends else 0.0
    ph = {k: mean(r["cta_ms"][k] for r in R) for k in PH}
    tot = sum(ph.values()) + mean(r["cta_ms"]["launch_skew"] for r in R)
    named = mean(r["named_pct"] for r in R)
    rows_ph.append(f"| {lab} | {timed:.3f} | {span:.3f} | {timed - span:+.3f} | " +
                   " | ".join(f"{ph[k]:.3f} ({100 * ph[k] / tot:.0f}%)" for k in PH) + f" | {named:.0f}% |")
    cp = {k: mean(r["critical_path_ms"][k] for r in R) for k in CP}
    rows_cp.append(f"| {lab} | " + " | ".join(f"{cp[k]:.3f}" for k in CP) + f" | {spread:.3f} |")
    t = {}
    for k in ("gemm0", "gemm1", "combine"):
        n = mean(r["tiles"].get(k, {}).get("n") for r in R)
        mu = mean(r["tiles"].get(k, {}).get("mean_us") for r in R)
        t[k] = f"{n:.0f} x {mu:.0f}" if n == n else "-"
    rows_tile.append(f"| {lab} | {t['gemm0']} | {t['gemm1']} | {t['combine']} |")
    if any("arrivals_ms" in r for r in R):
        a = lambda k: mean(r.get("arrivals_ms", {}).get(k) for r in R)
        dl = d.get("dispatch_latency") or {}
        rows_arr.append(f"| {lab} | {a('dissue_last'):.3f} | {a('disp_local_last'):.3f} | {a('disp_remote_p50'):.3f} | "
                        f"{a('disp_remote_last'):.3f} | {a('cput_first'):.3f} | {a('cput_last'):.3f} | "
                        f"{a('comb_local_last'):.3f} | {a('comb_remote_p50'):.3f} | {a('comb_remote_last'):.3f} | "
                        f"{dl.get('p50_us', float('nan'))}/{dl.get('max_us', float('nan'))} |")

print("| case | timed ms | kernel span ms | outside kernel | " + " | ".join(PH) + " | named |")
print("|---|" + "---|" * (len(PH) + 4))
print("\n".join(rows_ph))
print("\n| case | " + " | ".join(CP) + " | rank end spread ms |")
print("|---|" + "---|" * (len(CP) + 1))
print("\n".join(rows_cp))
print("\n| case | GEMM0 tiles x mean us | GEMM1 tiles x mean us | combine tiles x mean us |")
print("|---|---|---|---|")
print("\n".join(rows_tile))
if rows_arr:
    print("\n| case | last dispatch issue | last local arrival | remote arrival p50 | last remote arrival | "
          "first combine put | last combine put | last local GEMM1 flag | remote GEMM1 flag p50 | last remote GEMM1 flag | dispatch lat p50/max us |")
    print("|---|" + "---|" * 10)
    print("\n".join(rows_arr))
