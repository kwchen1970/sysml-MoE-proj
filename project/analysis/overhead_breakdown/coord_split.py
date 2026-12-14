"""Split each processor block's non-task time into phases, from existing v2 traces (no GPU).

For every processor block (one traced launch per invocation):
  startup   = window start -> first task start   (kernel launch, dispatch work, first assignment)
  steady    = non-task time between first task start and last task end (mailbox waits between tasks:
              scheduler latency, dependency / remote-data waits)
  tail      = last task end -> window end        (no work left for this block: end-of-kernel imbalance)
Averaged over processor blocks of the slowest rank, then over invocations. Units: ms per processor block.
Usage: python coord_split.py RUNS_DIR TEAM_ANALYSIS_DIR
"""
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

RUNS = Path(sys.argv[1])
sys.path.insert(0, sys.argv[2])
from intervals import load  # noqa: E402

rows = []
for d in sorted(RUNS.glob("*-trace")):
    if not (d / "events.csv").is_file():
        continue
    version, kp, _ = d.name.rsplit("-", 2)
    k = int(kp[1:])
    per_rank = defaultdict(list)  # (inv, ng, E, rank) -> list of per-block dicts
    for key, evs in load(d / "events.csv").items():
        run, inv, ng, E, rank, block, sm, role = key
        if role != "processor":
            continue
        tasks = [e for e in evs if e["state"] == "task"]
        w0, w1 = evs[0]["window_start_ns"], evs[0]["window_end_ns"]
        if not tasks:
            per_rank[inv, ng, E, rank].append(dict(startup=w1 - w0, steady=0, tail=0, task=0, win=w1 - w0))
            continue
        t0, t1 = tasks[0]["start_ns"], tasks[-1]["end_ns"]
        busy = sum(e["end_ns"] - e["start_ns"] for e in tasks)
        per_rank[inv, ng, E, rank].append(dict(startup=t0 - w0, steady=(t1 - t0) - busy, tail=w1 - t1,
                                               task=busy, win=w1 - w0))
    inv_best = defaultdict(list)
    for (inv, ng, E, rank), blocks in per_rank.items():
        m = {f: st.mean(b[f] for b in blocks) / 1e6 for f in blocks[0]}
        inv_best[inv, ng, E].append(m)
    cfg = defaultdict(list)
    for (inv, ng, E), ranks in inv_best.items():
        cfg[ng, E].append(max(ranks, key=lambda m: m["win"]))  # slowest rank
    for (ng, E), ms in sorted(cfg.items()):
        m = {f: st.mean(x[f] for x in ms) for f in ms[0]}
        non = m["startup"] + m["steady"] + m["tail"]
        rows.append(dict(version=version, k=k, ngpu=ng, E=E, window_ms=round(m["win"], 4),
                         nontask_ms=round(non, 4), nontask_pct=round(100 * non / m["win"], 2),
                         startup_ms=round(m["startup"], 4), steady_ms=round(m["steady"], 4), tail_ms=round(m["tail"], 4),
                         startup_pct=round(100 * m["startup"] / m["win"], 2), steady_pct=round(100 * m["steady"] / m["win"], 2),
                         tail_pct=round(100 * m["tail"] / m["win"], 2)))
        r = rows[-1]
        print(f"{version:6s} k={k} {ng}GPU E={E:3d}: non-task {r['nontask_pct']:5.1f}% = startup {r['startup_pct']:4.1f}% "
              f"+ steady {r['steady_pct']:4.1f}% + tail {r['tail_pct']:4.1f}%   ({r['startup_ms']:.3f}/{r['steady_ms']:.3f}/{r['tail_ms']:.3f} ms)")
with (RUNS / "coord_split.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote", RUNS / "coord_split.csv")
