#!/usr/bin/env python3
"""Paired per-round stats for bt_suite rows: ablate_stats.py rows.csv [ref=PAPER]."""
import collections, random, statistics as st, sys

rows = [l.strip().split(",") for l in open(sys.argv[1]) if l.startswith("ROW")]
ref = sys.argv[2] if len(sys.argv) > 2 else "PAPER"
d = collections.defaultdict(lambda: collections.defaultdict(dict))
for p in rows:
    d[p[3]][p[1]][int(p[2])] = float(p[12])
random.seed(1)
for case, byv in d.items():
    print(f"== {case}")
    for v, m in byv.items():
        x = list(m.values())
        print(f"  {v:7s} mean {st.mean(x):8.3f} median {st.median(x):8.3f} sd {st.pstdev(x):.3f} n={len(x)}")
    for v in byv:
        if v == ref or ref not in byv:
            continue
        rs = sorted(set(byv[v]) & set(byv[ref]))
        df = [byv[v][r] / byv[ref][r] - 1 for r in rs]
        bs = sorted(st.mean(random.choices(df, k=len(df))) for _ in range(5000))
        print(f"  {v:7s} vs {ref}: mean {100*st.mean(df):+.2f}% median {100*st.median(df):+.2f}% CI95 [{100*bs[125]:+.2f},{100*bs[4875]:+.2f}]")
