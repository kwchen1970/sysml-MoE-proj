#!/usr/bin/env python3
"""Paper vs locality λ=0.2 plots (wire cases), same style as paper_vs_fuse5.

Paper ms from FUSE5 T2C suite; locality from jobs 62715817/18/19 (λ=0.2).
Not paired in one job. FUSE5 is kept in compare.csv for provenance but not plotted.
"""

from __future__ import annotations

import csv
import shutil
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
        "axes.titlesize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
        "axes.linewidth": 0.8,
    }
)

SERIES = {
    "paper": ("Paper", "#F58518", "xx", "#8C4A08"),
    "loc": ("Locality λ=0.2", "#54A24B", "\\\\\\", "#1E5C28"),
}

NOTE = (
    "BF16 gated MLP, H=2048, k=2, E=32, capacity 1.0. "
    "Paper from FUSE5 T2C suite; locality λ=0.2 from jobs 62715817/18/19 "
    "(median of 3 rounds; absolute ms, not paired). "
    "Routing-changing — systems elasticity, not quality-matched to unbiased MoE. "
    "Perlmutter A100-40GB."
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
                    "loc": float(row["loc_lambda02_ms"]),
                    "su_loc": float(row["speedup_loc_vs_paper"]),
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
        shutil.copy2(path, dest)
        print(dest)


def grouped_bars(ax, labels, series_vals, fmt="{:.2f}"):
    order = [n for n in ("paper", "loc") if n in series_vals]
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
    ax.set_ylim(0, top * 1.28)
    ax.legend(loc="upper left", frameon=True, edgecolor="0.4")
    style(ax)


def main():
    rows = load()
    by = {(r["ngpu"], r["S"]): r for r in rows}
    cases = [(8, 4096), (8, 16384), (16, 4096)]
    case_labels = ["8 GPU\nS=4K", "8 GPU\nS=16K", "16 GPU\nS=4K"]

    # Latency vs tokens (8 GPU) — matches paper_vs_fuse5 panel naming.
    tokens = [4096, 16384]
    fig, ax = plt.subplots(figsize=(5.15, 4.7))
    grouped_bars(
        ax,
        ["4K", "16K"],
        {
            "paper": [by[(8, s)]["paper"] for s in tokens],
            "loc": [by[(8, s)]["loc"] for s in tokens],
        },
    )
    ax.set_title("Forward Latency | 8 GPU | E=32 | I=2K | ↓ is better", fontsize=9, pad=6)
    ax.set_xlabel("Number of Tokens")
    ax.set_ylabel("Runtime (ms)")
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    caption(fig, NOTE, width=72)
    save(fig, ROOT / "latency_vs_tokens.png")

    # Latency vs GPUs (S=4096).
    gpus = [8, 16]
    fig, ax = plt.subplots(figsize=(5.15, 4.7))
    grouped_bars(
        ax,
        [str(g) for g in gpus],
        {
            "paper": [by[(g, 4096)]["paper"] for g in gpus],
            "loc": [by[(g, 4096)]["loc"] for g in gpus],
        },
    )
    ax.set_title("Forward Latency | S=4K | E=32 | I=2K | ↓ is better", fontsize=9, pad=6)
    ax.set_xlabel("# of A100s")
    ax.set_ylabel("Runtime (ms)")
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    caption(fig, NOTE, width=72)
    save(fig, ROOT / "latency_vs_gpus.png")

    # All measured wire cases (hero latency).
    fig, ax = plt.subplots(figsize=(5.8, 4.7))
    grouped_bars(
        ax,
        case_labels,
        {
            "paper": [by[c]["paper"] for c in cases],
            "loc": [by[c]["loc"] for c in cases],
        },
    )
    ax.set_title("Forward Latency | wire cases | ↓ is better", fontsize=9, pad=6)
    ax.set_xlabel("Case")
    ax.set_ylabel("Runtime (ms)")
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    caption(fig, NOTE, width=80)
    save(fig, ROOT / "latency_wire_cases.png")

    # Speedup vs paper — single series, same style as paper_vs_fuse5/speedup_vs_paper.
    speedups = [by[c]["su_loc"] for c in cases]
    labels = ["8·4K", "8·16K", "16·4K"]
    fig, ax = plt.subplots(figsize=(5.15, 4.7))
    ax.bar(
        labels,
        speedups,
        color="#54A24B",
        edgecolor="#1E5C28",
        hatch="\\\\\\",
        linewidth=0.4,
    )
    ax.axhline(1.0, color="0.4", linestyle="--", linewidth=0.8)
    for x, y in zip(labels, speedups):
        ax.annotate(
            f"{y:.2f}×",
            (x, y),
            ha="center",
            va="bottom",
            fontsize=7,
            xytext=(0, 2),
            textcoords="offset points",
        )
    ax.set_ylim(0, max(speedups) * 1.25)
    ax.set_title("Locality λ=0.2 Speedup vs Paper | wire cases", fontsize=9, pad=6)
    ax.set_ylabel("Speedup (×)")
    ax.set_xlabel("Case (#GPUs · Tokens)")
    style(ax)
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    caption(fig, NOTE, width=72)
    save(fig, ROOT / "speedup_vs_paper.png")


if __name__ == "__main__":
    main()
