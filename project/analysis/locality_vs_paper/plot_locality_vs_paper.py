#!/usr/bin/env python3
"""Paper / FUSE5 / locality-λ=0.2 absolute latency plots (wire cases only).

Locality and paper were not run in the same job; bars use absolute ms from
FUSE5 T2C (paper+fuse5) and locality jobs 62715817/18/19 (λ=0.2).
"""

from __future__ import annotations

import csv
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2] / "results" / "locality_vs_paper"
SRC = ROOT / "compare.csv"
STORE_MEDIA = Path(
    "/Users/ryanfujii/Library/Application Support/Cursor/AgentStores/"
    "cursor_agent_stores/bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files/"
    "media/locality-routing"
)

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
        "axes.linewidth": 0.8,
    }
)

SERIES = {
    "paper": ("Paper", "#F58518", "xx", "#8C4A08"),
    "fuse5": ("FUSE5 (keep)", "#4C78D8", "///", "#1B3A6B"),
    "loc": ("Locality λ=0.2", "#54A24B", "..", "#2B6B2E"),
}

NOTE = (
    "BF16 gated MLP, H=2048, k=2, E=32, capacity 1.0. Absolute ms (not paired): "
    "Paper/FUSE5 from FUSE5 T2C suite; locality λ=0.2 from jobs 62715817/18/19 "
    "(median of 3 rounds). Changes expert choice — systems elasticity, not "
    "quality-matched to unbiased routing. Perlmutter A100-40GB."
)


def load():
    rows = []
    with SRC.open() as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "case": row["case"],
                    "ngpu": int(row["ngpu"]),
                    "S": int(row["S"]),
                    "paper": float(row["paper_ms"]),
                    "fuse5": float(row["fuse5_ms"]),
                    "loc": float(row["loc_lambda02_ms"]),
                    "su_loc": float(row["speedup_loc_vs_paper"]),
                    "su_f5": float(row["speedup_fuse5_vs_paper"]),
                }
            )
    return rows


def style(ax):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--", color="0.75", linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(0.8)


def caption(fig, text, width=100):
    fig.text(0.01, 0.012, textwrap.fill(text, width), fontsize=7.5, va="bottom")


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(path)
    if STORE_MEDIA.exists():
        dest = STORE_MEDIA / path.name
        fig2 = None  # already closed; copy via file
        import shutil

        shutil.copy2(path, dest)
        print(dest)


def grouped_bars(ax, labels, series_vals, order, fmt="{:.2f}", ylabel_is_speedup=False):
    width = 0.8 / max(len(order), 1)
    centers = list(range(len(labels)))
    top = 1.0
    for index, name in enumerate(order):
        label, color, hatch, edge = SERIES[name]
        offset = (index - (len(order) - 1) / 2) * width
        positions = [c + offset for c in centers]
        values = series_vals[name]
        bars = ax.bar(
            positions,
            values,
            width=width * 0.92,
            color=color,
            edgecolor=edge,
            hatch=hatch,
            linewidth=0.4,
            label=label,
        )
        top = max(top, max(values))
        for bar, value in zip(bars, values):
            ax.annotate(
                fmt.format(value),
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom",
                fontsize=6,
                xytext=(0, 1),
                textcoords="offset points",
            )
    ax.set_xticks(centers, labels)
    lo = 0.0 if not ylabel_is_speedup else 0.0
    ax.set_ylim(lo, top * (1.18 if ylabel_is_speedup else 1.28))
    if ylabel_is_speedup:
        ax.axhline(1.0, color="0.4", linewidth=0.7, linestyle=":")
    ax.legend(loc="upper left", frameon=True, edgecolor="0.4")
    style(ax)


def main():
    rows = load()
    by = {(r["ngpu"], r["S"]): r for r in rows}

    # latency vs tokens (8 GPU)
    tokens = [4096, 16384]
    lat_tok = {
        "paper": [by[(8, s)]["paper"] for s in tokens],
        "fuse5": [by[(8, s)]["fuse5"] for s in tokens],
        "loc": [by[(8, s)]["loc"] for s in tokens],
    }
    fig, ax = plt.subplots(figsize=(5.4, 4.7))
    grouped_bars(ax, [str(s) for s in tokens], lat_tok, ["paper", "fuse5", "loc"])
    ax.set_title("8 GPU · latency vs tokens (E=32, I=2048)")
    ax.set_xlabel("Tokens S")
    ax.set_ylabel("Latency (ms)")
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    caption(fig, NOTE, width=78)
    save(fig, ROOT / "latency_vs_tokens.png")

    # latency vs GPUs (S=4096)
    gpus = [8, 16]
    lat_g = {
        "paper": [by[(g, 4096)]["paper"] for g in gpus],
        "fuse5": [by[(g, 4096)]["fuse5"] for g in gpus],
        "loc": [by[(g, 4096)]["loc"] for g in gpus],
    }
    fig, ax = plt.subplots(figsize=(5.4, 4.7))
    grouped_bars(ax, [f"{g}" for g in gpus], lat_g, ["paper", "fuse5", "loc"])
    ax.set_title("Latency vs GPUs (S=4096, E=32, I=2048)")
    ax.set_xlabel("GPUs")
    ax.set_ylabel("Latency (ms)")
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    caption(fig, NOTE, width=78)
    save(fig, ROOT / "latency_vs_gpus.png")

    # speedup vs paper
    labels = ["g8 S4096", "g8 S16384", "g16 S4096"]
    cases = [(8, 4096), (8, 16384), (16, 4096)]
    su = {
        "fuse5": [by[c]["su_f5"] for c in cases],
        "loc": [by[c]["su_loc"] for c in cases],
    }
    # reuse SERIES keys; temporarily only fuse5+loc for speedup chart
    fig, ax = plt.subplots(figsize=(6.2, 4.7))
    grouped_bars(
        ax,
        labels,
        su,
        ["fuse5", "loc"],
        fmt="{:.2f}×",
        ylabel_is_speedup=True,
    )
    ax.set_title("Speedup vs paper (wire cases measured for locality)")
    ax.set_xlabel("Case")
    ax.set_ylabel("Speedup vs paper")
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    caption(fig, NOTE, width=88)
    save(fig, ROOT / "speedup_vs_paper.png")

    # hero: all three cases latency
    fig, ax = plt.subplots(figsize=(6.4, 4.7))
    lat_all = {
        "paper": [by[c]["paper"] for c in cases],
        "fuse5": [by[c]["fuse5"] for c in cases],
        "loc": [by[c]["loc"] for c in cases],
    }
    grouped_bars(ax, labels, lat_all, ["paper", "fuse5", "loc"])
    ax.set_title("Paper vs FUSE5 vs locality λ=0.2 (absolute ms)")
    ax.set_xlabel("Case")
    ax.set_ylabel("Latency (ms)")
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    caption(fig, NOTE, width=90)
    save(fig, ROOT / "latency_wire_cases.png")


if __name__ == "__main__":
    main()
