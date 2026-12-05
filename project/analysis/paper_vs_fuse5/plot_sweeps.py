#!/usr/bin/env python3
"""Paper vs FUSE5 sweep plots from the breakthrough T2C 20-case suite.

Only draws panels where the suite actually varies that axis with others fixed.
"""

from __future__ import annotations

import csv
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "results" / "paper_vs_fuse5"
SRC = ROOT / "fuse5_t2c_cases.csv"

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
    "fuse5": ("FUSE5 (keep)", "#4C78D8", "///", "#1B3A6B"),
}

NOTE = (
    "BF16 gated MLP, H=2048, k=2, capacity factor 1.0. "
    "FUSE5 T2C confirm (jobs 62587467, 62592525, 62592526), n=8 rounds/case. "
    "Error bars on FUSE5 are ±1σ from cand_cv_pct. "
    "Paper is stock @ Dec 1 (PAPER_MN launcher init on 8/16 GPU). "
    "Perlmutter A100-40GB."
)


def load_cases(path: Path):
    rows = []
    with path.open() as handle:
        for row in csv.DictReader(handle):
            if row["case"].endswith("_util"):
                continue
            rows.append(
                {
                    "case": row["case"],
                    "ngpu": int(row["ngpu"]),
                    "S": int(row["S"]),
                    "E": int(row["E"]),
                    "I": int(row["I"]),
                    "paper_ms": float(row["paper_ms"]),
                    "fuse5_ms": float(row["cand_ms"]),
                    "fuse5_cv": float(row["cand_cv_pct"]),
                    "speedup": float(row["speedup_vs_paper"]),
                }
            )
    return rows


def style(ax):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--", color="0.75", linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(0.8)


def caption(fig, text, width=110):
    fig.text(0.01, 0.012, textwrap.fill(text, width), fontsize=7.5, va="bottom")


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(path)


def pick(rows, ngpu, **fixed):
    hits = [
        row
        for row in rows
        if row["ngpu"] == ngpu and all(row[k] == v for k, v in fixed.items())
    ]
    if len(hits) != 1:
        raise SystemExit(f"expected 1 row ngpu={ngpu} {fixed}, got {len(hits)}")
    return hits[0]


def have_sweep(rows, ngpu, axis, values, fixed):
    for value in values:
        want = {**fixed, axis: value}
        hits = [
            row
            for row in rows
            if row["ngpu"] == ngpu and all(row[k] == v for k, v in want.items())
        ]
        if len(hits) != 1:
            return False
    return True


def grouped_bars(ax, labels, series_vals, series_errs, fmt="{:.2f}"):
    names = [n for n in ("paper", "fuse5") if n in series_vals]
    width = 0.8 / max(len(names), 1)
    centers = list(range(len(labels)))
    top = 1.0
    for index, name in enumerate(names):
        label, color, hatch, edge = SERIES[name]
        offset = (index - (len(names) - 1) / 2) * width
        positions = [c + offset for c in centers]
        values = series_vals[name]
        errs = series_errs.get(name)
        bars = ax.bar(
            positions,
            values,
            width=width * 0.92,
            color=color,
            edgecolor=edge,
            hatch=hatch,
            linewidth=0.4,
            label=label,
            yerr=errs,
            error_kw={"ecolor": edge, "capsize": 2, "linewidth": 0.7},
        )
        top = max(top, max(values) + (max(errs) if errs is not None else 0))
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


def sweep_chart(title, ylabel, xlabel, labels, panels, path, note, fmt="{:.2f}"):
    fig, axes = plt.subplots(1, len(panels), figsize=(5.15 * len(panels), 4.9), squeeze=False)
    for ax, (panel_title, vals, errs) in zip(axes[0], panels):
        grouped_bars(ax, labels, vals, errs, fmt)
        ax.set_title(panel_title, fontsize=9, pad=6)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.14, 1, 0.94))
    caption(fig, note, width=70 * len(panels))
    save(fig, path)


def count_chart(title, ylabel, xlabel, labels, vals, errs, path, note, fmt="{:.2f}"):
    fig, ax = plt.subplots(figsize=(5.15, 4.7))
    grouped_bars(ax, labels, vals, errs, fmt)
    ax.set_title(title, fontsize=9, pad=6)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    fig.tight_layout(rect=(0, 0.22, 1, 1))
    caption(fig, note, width=72)
    save(fig, path)


def panel_for(rows, ngpu, axis, values, fixed):
    paper = []
    fuse5 = []
    fuse5_err = []
    for value in values:
        row = pick(rows, ngpu, **{**fixed, axis: value})
        paper.append(row["paper_ms"])
        fuse5.append(row["fuse5_ms"])
        fuse5_err.append(row["fuse5_ms"] * row["fuse5_cv"] / 100.0)
    return (
        f"{ngpu} GPU" + ("s" if ngpu > 1 else ""),
        {"paper": paper, "fuse5": fuse5},
        {"fuse5": fuse5_err},
    )


def write_plot_csv(rows, path: Path):
    """Flatten suite rows into a plotting-friendly CSV."""
    fields = [
        "case",
        "ngpu",
        "S",
        "E",
        "I",
        "paper_ms",
        "fuse5_ms",
        "fuse5_cv_pct",
        "speedup_vs_paper",
        "tag",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            # Tag the primary sweep membership (anchor counted in multiple).
            tags = []
            if row["S"] == 4096 and row["I"] == 2048 and row["E"] in (8, 16, 32, 128):
                if row["ngpu"] in (4, 8) or (row["ngpu"] in (1, 16) and row["E"] == 32):
                    tags.append("experts" if row["E"] != 32 or row["ngpu"] in (4, 8) else "scale")
            if row["E"] == 32 and row["I"] == 2048 and row["S"] in (1024, 4096, 8192, 16384):
                if row["ngpu"] in (4, 8):
                    tags.append("tokens")
                elif row["ngpu"] in (1, 16) and row["S"] == 4096:
                    tags.append("scale")
            if row["S"] == 4096 and row["E"] == 32 and row["I"] in (1024, 2048, 4096, 8192):
                if row["ngpu"] == 4:
                    tags.append("ffn")
            if row["S"] == 4096 and row["E"] == 32 and row["I"] == 2048:
                tags.append("scale")
            tag = ",".join(sorted(set(tags))) or "other"
            writer.writerow(
                {
                    "case": row["case"],
                    "ngpu": row["ngpu"],
                    "S": row["S"],
                    "E": row["E"],
                    "I": row["I"],
                    "paper_ms": f"{row['paper_ms']:.4f}",
                    "fuse5_ms": f"{row['fuse5_ms']:.4f}",
                    "fuse5_cv_pct": f"{row['fuse5_cv']:.2f}",
                    "speedup_vs_paper": f"{row['speedup']:.4f}",
                    "tag": tag,
                }
            )


def main():
    rows = load_cases(SRC)
    write_plot_csv(rows, ROOT / "compare.csv")

    # Experts: E∈{8,16,32,128} at S=4096,I=2048 — only 4 and 8 GPU vary E.
    expert_values = [8, 16, 32, 128]
    expert_fixed = {"S": 4096, "I": 2048}
    expert_panels = []
    for ngpu in (4, 8):
        if have_sweep(rows, ngpu, "E", expert_values, expert_fixed):
            expert_panels.append(panel_for(rows, ngpu, "E", expert_values, expert_fixed))
    if expert_panels:
        sweep_chart(
            "Forward Latency | S = 4K | I = 2K | k = 2 | ↓ is better",
            "Runtime (ms)",
            "Number of Experts",
            ["8", "16", "32", "128"],
            expert_panels,
            ROOT / "latency_vs_experts.png",
            "Experts sweep with S=4096, I=2048 held fixed. " + NOTE,
        )

    # FFN: I∈{1024,2048,4096,8192} at S=4096,E=32 — only 4 GPU varies I.
    ffn_values = [1024, 2048, 4096, 8192]
    ffn_fixed = {"S": 4096, "E": 32}
    ffn_panels = []
    for ngpu in (4,):
        if have_sweep(rows, ngpu, "I", ffn_values, ffn_fixed):
            ffn_panels.append(panel_for(rows, ngpu, "I", ffn_values, ffn_fixed))
    if ffn_panels:
        sweep_chart(
            "Forward Latency | S = 4K | E = 32 | k = 2 | ↓ is better",
            "Runtime (ms)",
            "FFN Intermediate Size",
            ["1K", "2K", "4K", "8K"],
            ffn_panels,
            ROOT / "latency_vs_ffn.png",
            "FFN sweep with S=4096, E=32 held fixed (4 GPU only; 8/16 GPU suite does not vary I). "
            + NOTE,
        )

    # Tokens: S∈{1024,4096,8192,16384} at E=32,I=2048 — 4 and 8 GPU.
    token_values = [1024, 4096, 8192, 16384]
    token_fixed = {"E": 32, "I": 2048}
    token_panels = []
    for ngpu in (4, 8):
        if have_sweep(rows, ngpu, "S", token_values, token_fixed):
            token_panels.append(panel_for(rows, ngpu, "S", token_values, token_fixed))
    if token_panels:
        sweep_chart(
            "Forward Latency | E = 32 | I = 2K | k = 2 | ↓ is better",
            "Runtime (ms)",
            "Number of Tokens",
            ["1K", "4K", "8K", "16K"],
            token_panels,
            ROOT / "latency_vs_tokens.png",
            "Tokens-per-GPU sweep with E=32, I=2048 held fixed. " + NOTE,
        )

    # GPUs: anchor S=4096,E=32,I=2048 at 1/4/8/16.
    anchor = {"S": 4096, "E": 32, "I": 2048}
    scale_ngpus = [n for n in (1, 4, 8, 16) if have_sweep(rows, n, "S", [4096], {"E": 32, "I": 2048})]
    if scale_ngpus:
        paper = []
        fuse5 = []
        fuse5_err = []
        speedups = []
        for ngpu in scale_ngpus:
            row = pick(rows, ngpu, **anchor)
            paper.append(row["paper_ms"])
            fuse5.append(row["fuse5_ms"])
            fuse5_err.append(row["fuse5_ms"] * row["fuse5_cv"] / 100.0)
            speedups.append(row["speedup"])
        labels = [str(n) for n in scale_ngpus]
        count_chart(
            "Forward Latency | S = 4K | E = 32 | I = 2K | ↓ is better",
            "Runtime (ms)",
            "# of A100s",
            labels,
            {"paper": paper, "fuse5": fuse5},
            {"fuse5": fuse5_err},
            ROOT / "latency_vs_gpus.png",
            "Weak-scaling style latency at fixed tokens per GPU. " + NOTE,
        )

        # Speedup vs paper at the same anchor.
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
                f"{y:.3f}x",
                (x, y),
                ha="center",
                va="bottom",
                fontsize=7,
                xytext=(0, 2),
                textcoords="offset points",
            )
        ax.set_ylim(0, max(speedups) * 1.25)
        ax.set_title("FUSE5 Speedup vs Paper | S = 4K | E = 32 | I = 2K", fontsize=9, pad=6)
        ax.set_ylabel("Speedup (×)")
        ax.set_xlabel("# of A100s")
        style(ax)
        fig.tight_layout(rect=(0, 0.22, 1, 1))
        caption(fig, "Suite geo vs paper on T2C is 1.177x across all 20 cases. " + NOTE, width=72)
        save(fig, ROOT / "speedup_vs_paper.png")

        # Full-suite speedup bar chart (all non-util cases).
        suite = sorted(rows, key=lambda r: (r["ngpu"], r["S"], r["E"], r["I"]))
        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        xs = np.arange(len(suite))
        vals = [r["speedup"] for r in suite]
        colors = ["#54A24B" if v >= 1.0 else "#E45756" for v in vals]
        ax.bar(xs, vals, color=colors, edgecolor="0.2", linewidth=0.3)
        ax.axhline(1.0, color="0.35", linestyle="--", linewidth=0.8)
        ax.set_xticks(xs, [r["case"].replace("_I2048", "") for r in suite], rotation=55, ha="right", fontsize=6.5)
        ax.set_ylabel("Speedup vs paper (×)")
        ax.set_title("FUSE5 vs Paper — full 20-case suite (T2C confirm)", fontsize=10, pad=6)
        ax.set_ylim(0, max(vals) * 1.18)
        style(ax)
        fig.tight_layout(rect=(0, 0.18, 1, 1))
        caption(
            fig,
            f"Suite geo {float(np.exp(np.mean(np.log(vals)))):.4f}x. Red bars are <1.0x. " + NOTE,
            width=120,
        )
        save(fig, ROOT / "speedup_vs_paper_suite.png")


if __name__ == "__main__":
    main()
