#!/usr/bin/env python3
"""Bar plot: FUSE5 vs wirecomp1 latency (+ optional byte bars)."""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

WIRE_RE = re.compile(
    r"WIRE,(?P<v>\w+),(?P<c>g\d+:\d+:\d+),r(?P<r>\d+),lat_ms=(?P<lat>[0-9.]+),err=(?P<err>[0-9.]+)"
)


def parse_logs(paths: list[Path]) -> dict[str, dict[str, list[float]]]:
    data: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for p in paths:
        text = p.read_text(errors="replace")
        for m in WIRE_RE.finditer(text):
            data[m.group("c")][m.group("v")].append(float(m.group("lat")))
        # also accept CSV summary lines
        if p.suffix == ".csv":
            with p.open() as f:
                for row in csv.DictReader(f):
                    data[row["case"]][row["variant"]].append(float(row["lat_ms"]))
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--title", default="Wire compression vs FUSE5")
    args = ap.parse_args()
    data = parse_logs(args.inputs)
    if not data:
        raise SystemExit("no WIRE, lines found")

    cases = sorted(data.keys())
    variants = ["fuse5", "wirecomp1"]
    x = np.arange(len(cases))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, v in enumerate(variants):
        means = [float(np.median(data[c].get(v, [np.nan]))) for c in cases]
        ax.bar(x + (i - 0.5) * width, means, width, label=v)
        for xi, m in zip(x, means):
            if np.isfinite(m):
                ax.text(xi + (i - 0.5) * width, m, f"{m:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(cases, rotation=15)
    ax.set_ylabel("latency (ms, median)")
    ax.set_title(args.title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
