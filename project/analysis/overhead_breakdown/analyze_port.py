"""Analyze the FUSE5 scheduler-port runs.

Inputs (copied from Perlmutter runs_port/): ab.csv, correctness.csv, coord_split.csv
Prints: correctness summary, paired latency change vs ctrl (mean, 95% bootstrap CI),
ctrl vs stock FUSE5, and the non-task share for ctrl vs all.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "results")
rng = np.random.default_rng(0)


def boot(x, n=10000):
    x = np.asarray(x)
    if len(x) < 2:
        return float(x.mean()), float("nan"), float("nan")
    m = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


print("== correctness (max error % over ranks)")
rows = list(csv.DictReader(open(D / "correctness.csv")))
by_v = defaultdict(list)
for r in rows:
    by_v[r["variant"]].append(r)
for v, rs in by_v.items():
    cells = "  ".join(f"{r['ngpu']}g k{r['k']} E{r['E']}: {float(r['error_pct']):.3f}%" for r in rs)
    print(f"{v:9s} {cells}")

ab = [r for r in csv.DictReader(open(D / "ab.csv")) if r["time_ms"] not in ("", "NA") and float(r["time_ms"]) > 0]
t = defaultdict(dict)   # (ngpu,k,E) -> {(round, variant): ms}
err = defaultdict(float)
for r in ab:
    cfg = (int(r["ngpu"]), int(r["k"]), int(r["E"]))
    t[cfg][int(r["round"]), r["variant"]] = float(r["time_ms"])
    err[r["variant"]] = max(err[r["variant"]], float(r["error_pct"]))
variants = sorted({v for c in t.values() for (_, v) in c}, key=["fuse5", "ctrl", "affinity", "bitmap", "all"].index)
print("\n== max error during A/B:", {v: round(err[v], 3) for v in variants})
print("\n== paired latency change vs ctrl, % (negative = faster), mean [95% CI], n rounds")
out = []
hdr = f"{'config':16s} {'ctrl ms':>8s} " + " ".join(f"{v:>24s}" for v in variants if v != "ctrl")
print(hdr)
for cfg in sorted(t):
    c = t[cfg]
    rounds = sorted({r for (r, v) in c if v == "ctrl"})
    ctrl = [c[r, "ctrl"] for r in rounds]
    line = f"{cfg[0]}GPU top-{cfg[1]} E{cfg[2]:<4d} {np.mean(ctrl):8.3f} "
    for v in variants:
        if v == "ctrl":
            continue
        d = [(c[r, v] - c[r, "ctrl"]) / c[r, "ctrl"] * 100 for r in rounds if (r, v) in c]
        m, lo, hi = boot(d)
        line += f"{m:+7.2f} [{lo:+.2f},{hi:+.2f}] n{len(d):<2d}"
        out.append(dict(ngpu=cfg[0], k=cfg[1], E=cfg[2], variant=v, ctrl_ms=round(float(np.mean(ctrl)), 4),
                        change_pct=round(m, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3), n=len(d)))
    print(line)
with open(D / "ab_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)

cs = D / "coord_split.csv"
if cs.exists():
    print("\n== non-task share (per processor block, slowest GPU): ctrl -> all")
    rs = {(r["version"], r["ngpu"], r["E"]): r for r in csv.DictReader(open(cs))}
    for g in ("1", "4"):
        for E in ("16", "64", "128"):
            a, b = rs.get(("portctrl", g, E)), rs.get(("portall", g, E))
            if a and b:
                print(f"{g}GPU top-2 E{E:>3s}: non-task {float(a['nontask_pct']):5.1f}% -> {float(b['nontask_pct']):5.1f}%"
                      f"   waiting {float(a['steady_pct']):5.1f}% -> {float(b['steady_pct']):5.1f}%"
                      f"   kernel {float(a['window_ms']):.3f} -> {float(b['window_ms']):.3f} ms")
