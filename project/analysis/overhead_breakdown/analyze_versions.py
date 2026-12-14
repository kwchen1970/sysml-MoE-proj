"""Per-version time breakdown from moe_work runs (run on Perlmutter with the moe env).

For every <version>-k<k>-trace run directory under RUNS it reads events.csv (validated by
the team's intervals.load) and the matching <version>-k<k>-release/measurements.csv, and
writes one row per (version, k, ngpu, E) to breakdown_versions.csv:

  span_ms          traced kernel span (per rank: last block exit - first block entry; max over ranks)
  latency_ms       untraced timed latency (slowest rank per invocation), mean over invocations
  bound_ms         task-work bound = task time / processor blocks (per rank, max over ranks)
  useful_ms        useful gated-FFN FLOPs at A100 BF16 peak (312 TFLOP/s)
  padding_ms       FLOPs on zero-filled tile rows at the same peak
  gemm_slack_ms    GEMM0+GEMM1 task time / processors - useful - padding
  combine_ms       combine task time / processors (0 if the combine is fused into GEMM1)
  wait_ms/other_ms span - bound, split by the processors' mailbox-wait : other block-time ratio
"""
import csv
import math
import os
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

RUNS = Path(os.path.expandvars(sys.argv[1] if len(sys.argv) > 1 else "$PSCRATCH/moe_work/runs"))
sys.path.insert(0, os.path.expandvars(sys.argv[2] if len(sys.argv) > 2 else
                                      "$PSCRATCH/moe_work/src/main/project/analysis/expert_granularity"))
from intervals import load  # noqa: E402  (team's validator: no overflow, full partitions)

S, H, I, BM, PEAK = 4096, 2048, 1408, 128, 312e12


def padding_ratio(E, k):
    ec = math.ceil(S / E) * k
    return math.ceil(ec / BM) * BM / ec


def latency(release_dir):
    path = release_dir / "measurements.csv"
    if not path.is_file():
        return {}
    inv = defaultdict(list)
    for r in csv.DictReader(path.open()):
        inv[int(r["ngpu"]), int(r["E"]), r["invocation"]].append(float(r["time_ms"]))
    out = defaultdict(list)
    for (ng, E, _), ts in inv.items():
        out[ng, E].append(max(ts))
    return {key: st.mean(v) for key, v in out.items()}


def analyze(trace_dir):
    groups = load(trace_dir / "events.csv")
    per_rank = defaultdict(lambda: dict(lo=math.inf, hi=-math.inf, procs=set(),
                                        task=defaultdict(int), state=defaultdict(int)))
    for key, events in groups.items():
        run, inv, ng, E, rank, block, sm, role = key
        d = per_rank[inv, ng, E, rank]
        d["lo"] = min(d["lo"], events[0]["window_start_ns"])
        d["hi"] = max(d["hi"], events[0]["window_end_ns"])
        if role != "processor":
            continue
        d["procs"].add(block)
        for ev in events:
            dur = ev["end_ns"] - ev["start_ns"]
            d["state"][ev["state"]] += dur
            if ev["state"] == "task":
                d["task"][ev.get("task_type", "?")] += dur
    inv_rows = defaultdict(list)
    for (inv, ng, E, rank), d in per_rank.items():
        P = len(d["procs"])
        inv_rows[inv, ng, E].append(dict(
            span=(d["hi"] - d["lo"]) / 1e6,
            bound=sum(d["task"].values()) / P / 1e6,
            gemm=(d["task"].get("0", 0) + d["task"].get("1", 0)) / P / 1e6,
            combine=d["task"].get("2", 0) / P / 1e6,
            other_tasks=sum(v for t, v in d["task"].items() if t not in "012") / P / 1e6,
            wait_frac=d["state"]["wait"] / max(1, d["state"]["wait"] + d["state"]["other"]),
            procs=P))
    by_cfg = defaultdict(list)
    for (inv, ng, E), ranks in inv_rows.items():
        slow = max(ranks, key=lambda r: r["span"])  # the rank that sets the kernel time
        by_cfg[ng, E].append(dict(slow, span=max(r["span"] for r in ranks),
                                  bound=max(r["bound"] for r in ranks)))
    return by_cfg


def main():
    rows = []
    for trace_dir in sorted(RUNS.glob("*-trace")):
        version, kpart, _ = trace_dir.name.rsplit("-", 2)
        k = int(kpart[1:])
        if not (trace_dir / "events.csv").is_file():
            print("skip (no events.csv):", trace_dir.name)
            continue
        lat = latency(RUNS / f"{version}-k{k}-release")
        for (ng, E), invs in sorted(analyze(trace_dir).items()):
            m = {f: st.mean(x[f] for x in invs) for f in invs[0]}
            useful = S * k * 6 * H * I / PEAK * 1e3
            pad = useful * (padding_ratio(E, k) - 1)
            gap = m["span"] - m["bound"]
            row = dict(version=version, k=k, ngpu=ng, E=E, n=len(invs), processors=round(m["procs"]),
                       span_ms=m["span"], latency_ms=lat.get((ng, E), float("nan")),
                       bound_ms=m["bound"], useful_ms=useful, padding_ms=pad,
                       gemm_slack_ms=m["gemm"] - useful - pad, combine_ms=m["combine"],
                       other_task_ms=m["other_tasks"], wait_ms=gap * m["wait_frac"],
                       other_ms=gap * (1 - m["wait_frac"]), coord_pct=100 * gap / m["span"])
            row["trace_inflation_pct"] = 100 * (row["span_ms"] / row["latency_ms"] - 1)
            rows.append(row)
            print(f"{version:6s} k={k} {ng}GPU E={E:3d}: latency {row['latency_ms']:.3f}  span {m['span']:.3f}  "
                  f"bound {m['bound']:.3f}  coord {row['coord_pct']:.1f}%  gemm_slack {row['gemm_slack_ms']:.2f}  "
                  f"combine {row['combine_ms']:.2f}  trace+{row['trace_inflation_pct']:.1f}%")
    out = RUNS / "breakdown_versions.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
