#!/usr/bin/env python3
"""Plot a bt_gate.py output dir: per-case latency (cand/keep/paper) and speedup vs paper.

  bt_plot.py GATE_DIR --name CAND_LABEL --outdir STORE/media/breakthrough
  -> <outdir>/<name>_vs_paper_latency.png, <outdir>/<name>_vs_paper_speedup.png
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def num(x: str):
    return float(x) if x not in ("", None) else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gate_dir", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader((a.gate_dir / "cases.csv").open()))
    s = json.loads((a.gate_dir / "summary.json").read_text())
    labels = [r["case"].replace("_I2048", "").replace("_E32", "") for r in rows]
    x = range(len(rows))
    a.outdir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(rows) + 3), 4.5))
    w = 0.27
    for i, (key, lab) in enumerate([("paper_ms", s["paper"]), ("keep_ms", s["keep"]), ("cand_ms", a.name)]):
        ax.bar([j + (i - 1) * w for j in x], [num(r[key]) for r in rows], w, label=lab)
    ax.set_xticks(list(x), labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("median latency (ms)")
    ax.set_yscale("log")
    ax.set_title(f"{a.name}: latency per case ({s['tier']}, jobs {s['jobs']})")
    ax.legend()
    fig.tight_layout()
    p1 = a.outdir / f"{a.name}_vs_paper_latency.png"
    fig.savefig(p1, dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(rows) + 3), 4.5))
    w = 0.4
    ax.bar([j - w / 2 for j in x], [num(r["keep_vs_paper"]) for r in rows], w, label=f"{s['keep']} vs {s['paper']}")
    ax.bar([j + w / 2 for j in x], [num(r["speedup_vs_paper"]) for r in rows], w, label=f"{a.name} vs {s['paper']}")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xticks(list(x), labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("speedup vs paper (x)")
    gp, gk = s.get("geo_vs_paper"), s.get("keep_geo_vs_paper")
    ax.set_title(f"{a.name}: geo {gp:.3f}x vs paper ({s['keep']} {gk:.3f}x), verdict {s['verdict']}")
    ax.legend()
    fig.tight_layout()
    p2 = a.outdir / f"{a.name}_vs_paper_speedup.png"
    fig.savefig(p2, dpi=130)
    plt.close(fig)
    print(p1)
    print(p2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
