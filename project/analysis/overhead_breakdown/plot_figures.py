"""Regenerate the overhead-study graphs (graphs only: no titles, captions or takeaways).

Reads only files in this repository:
  project/results/overhead_breakdown/coord_split.csv            per-block time split (original, main, FUSE5)
  project/results/overhead_breakdown/8gpu_coord_split.csv       FUSE5 at 8 GPUs
  project/results/overhead_breakdown/fuse5_sched_port/coord_split.csv   port control vs all scheduler changes
  project/results/overhead_breakdown/latency_correctness.csv    untraced latency (original, FUSE5), Dec 5
  project/results/overhead_breakdown/fuse5_sched_port/ab.csv    interleaved A/B of the scheduler port, Dec 6
  project/results/paper_vs_fuse5/compare.csv                    paper FlashMoE vs FUSE5 (8/16 GPUs)
  project/results/overhead_breakdown/locality_vs_paper.csv      FUSE5 + locality (8/16 GPUs)
Writes to project/results/overhead_breakdown/figures/:
  where_time_goes.{png,pdf}        original kernel: share of each processor block's time (top-left poster section)
  task_vs_outside_time.{png,pdf}   task time vs time outside tasks: original, optimized, optimized + scheduler changes
  combined_speedup.{png,pdf}       one MoE layer: optimized kernel vs everything combined, vs baselines
and project/results/overhead_breakdown/combined_data.csv (numbers behind combined_speedup).

"Optimized kernel" on the poster = FUSE5 (b4aae87): GEMM/epilogue tuning, adaptive tile height,
expert-major enqueue, atomic-free top-2 combine.
Usage: python project/analysis/overhead_breakdown/plot_figures.py
"""
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "project/results/overhead_breakdown"
FIG = RES / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Calibri", "Carlito", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42})
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3
GRAY = "#a6a6a6"                                         # baseline / original
INK, INK2, GRID = "#191919", "#595959", "#d9d9d9"


def rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def split(path):
    out = {}
    for r in rows(path):
        w, n = float(r["window_ms"]), float(r["nontask_ms"])
        out[r["version"], int(r["k"]), int(r["ngpu"]), int(r["E"])] = dict(
            win=w, task=w - n, non=n, pct=float(r["nontask_pct"]), wait=float(r["steady_ms"]),
            st=float(r["startup_ms"]) + float(r["tail_ms"]))
    return out


CS = split(RES / "coord_split.csv") | split(RES / "8gpu_coord_split.csv") | split(RES / "fuse5_sched_port/coord_split.csv")


def clean(ax, fs, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=fs - 3, colors=INK2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=220)
    plt.close(fig)


# ---- 1. where the time goes (original kernel, E = 16) ------------------------------------------------
def where_time_goes(fs=18):
    cfg = [("Top-6, 1 GPU", 6, 1), ("Top-6, 4 GPUs", 6, 4), ("Top-2, 1 GPU", 2, 1), ("Top-2, 4 GPUs", 2, 4)]
    fig = plt.figure(figsize=(13, 4.4))
    ax = fig.add_axes((0.14, 0.17, 0.78, 0.62))
    tasks = []
    for i, (lab, k, g) in enumerate(cfg):
        d = CS["base", k, g, 16]
        parts = [d["task"] / d["win"] * 100, d["wait"] / d["win"] * 100, d["st"] / d["win"] * 100]
        tasks.append(parts[0])
        x = 0
        for v, c in zip(parts, (BLUE, ORANGE, AQUA)):
            ax.barh(i, max(v - 0.25, 0.05), left=x, height=0.62, color=c, lw=0, zorder=2)
            x += v
        ax.text(1.5, i, f"{parts[0]:.0f}% task work", va="center", fontsize=fs - 2, color="white", fontweight="bold")
        ax.text(101.2, i, f"{100 - parts[0]:.0f}%", va="center", fontsize=fs - 1, color=INK, fontweight="bold")
        ax.text(-1.5, i, lab, va="center", ha="right", fontsize=fs - 1, color=INK, fontweight="bold")
    split_at = min(tasks)
    for x0, x1, t, ha, xt in ((0, split_at - 0.6, "Lever 1: faster tasks", "center", split_at / 2),
                              (split_at + 0.6, 100, "Lever 2: less time between tasks", "right", 100)):
        ax.plot([x0, x0, x1, x1], [-0.58, -0.72, -0.72, -0.58], color=INK, lw=1.5, clip_on=False)
        ax.text(xt, -0.8, t, ha=ha, va="bottom", fontsize=fs - 2, color=INK, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_ylim(len(cfg) - 0.5, -1.4)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of each processor block's time inside one MoE-layer launch", fontsize=fs - 2, color=INK2)
    clean(ax, fs, "x")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in
                        ((BLUE, "Task work"), (ORANGE, "Waiting between tasks"), (AQUA, "Start-up + tail"))],
               loc="upper left", bbox_to_anchor=(0.14, 0.99), ncol=3, frameon=False, fontsize=fs - 2,
               handlelength=1.0, handleheight=1.0, borderaxespad=0)
    save(fig, "where_time_goes")


# ---- 2. task time vs time outside tasks ------------------------------------------------------------------
def task_vs_outside(fs=18):
    fig = plt.figure(figsize=(12, 4.8))
    W = 0.26
    for k, (title, g) in enumerate((("1 GPU", 1), ("4 GPUs", 4))):
        ax = fig.add_axes((0.08 + k * 0.47, 0.13, 0.42, 0.66))
        o, f = CS["base", 2, g, 16], CS["fuse5", 2, g, 16]
        sched = f["non"] * CS["portall", 2, g, 16]["non"] / CS["portctrl", 2, g, 16]["non"]
        for x, v, c in ((-W / 2, o["task"], GRAY), (W / 2, f["task"], BLUE),
                        (1 - W, o["non"], GRAY), (1, f["non"], BLUE), (1 + W, sched, ORANGE)):
            ax.bar(x, v, width=W * 0.92, color=c, lw=0, zorder=2)
            ax.text(x, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=fs - 5, color=INK)
        ax.text(0, max(o["task"], f["task"]) + 0.17, f"{(f['task'] / o['task'] - 1) * 100:+.0f}%", ha="center",
                fontsize=fs - 1, fontweight="bold", color=BLUE)
        ax.text(1, max(o["non"], f["non"], sched) + 0.17, f"{(f['non'] / o['non'] - 1) * 100:+.0f}%",
                ha="center", fontsize=fs - 1, fontweight="bold", color=BLUE)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Task work", "Time outside tasks"], fontsize=fs - 3, color=INK)
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(0, 1.6)
        clean(ax, fs)
        ax.set_title(title, fontsize=fs, fontweight="bold", color=INK, loc="left")
        if k == 0:
            ax.set_ylabel("ms per processor block (one MoE layer)", fontsize=fs - 3, color=INK)
    fig.legend(handles=[Patch(color=GRAY, label="Original kernel"), Patch(color=BLUE, label="Optimized kernel"),
                        Patch(color=ORANGE, label="Optimized + bitmap + affinity")],
               loc="upper left", bbox_to_anchor=(0.07, 0.995), ncol=3, frameon=False, fontsize=fs - 3,
               handlelength=1.0, handleheight=1.0, borderaxespad=0)
    save(fig, "task_vs_outside_time")


# ---- 3. everything combined ---------------------------------------------------------------------------------
def combined(fs=19):
    lat = {(r["version"], int(r["ngpu"]), int(r["k"]), int(r["E"])): float(r["latency_ms"])
           for r in rows(RES / "latency_correctness.csv")}
    ab = defaultdict(list)
    for r in rows(RES / "fuse5_sched_port/ab.csv"):
        ab[r["variant"], int(r["ngpu"]), int(r["k"]), int(r["E"])].append(float(r["time_ms"]))
    LEFT = [(1, 2, 16), (1, 2, 128), (1, 6, 128), (4, 2, 16), (4, 2, 128), (4, 6, 128)]
    left = []
    for g, k, E in LEFT:
        o, f = lat["base", g, k, E], lat["fuse5", g, k, E]
        ratio = st.mean(ab["all", g, k, E]) / st.mean(ab["ctrl", g, k, E])   # measured vs its own control
        left.append((o / f, o / (f * ratio)))
    paper = {int(r["ngpu"]): (float(r["paper_ms"]), float(r["fuse5_ms"]))
             for r in rows(ROOT / "project/results/paper_vs_fuse5/compare.csv") if r["case"] in
             ("g8_S4096_E32_I2048", "g16_S4096_E32_I2048")}
    loc = {int(r["ngpu"]): float(r["optimized_plus_locality_ms"]) for r in rows(RES / "locality_vs_paper.csv")}
    RIGHT = [8, 16]
    right = [(paper[g][0] / paper[g][1], paper[g][0] / loc[g]) for g in RIGHT]
    with open(RES / "combined_data.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["panel", "gpus", "top_k", "E", "I", "baseline", "optimized_speedup", "combined_speedup",
                    "combined_is"])
        for (g, k, E), (a, b) in zip(LEFT, left):
            w.writerow(["one node", g, k, E, 1408, "original kernel 2e577e9", round(a, 3), round(b, 3),
                        "optimized + bitmap + affinity"])
        for g, (a, b) in zip(RIGHT, right):
            w.writerow(["across nodes", g, 2, 32, 2048, "paper FlashMoE", round(a, 3), round(b, 3),
                        "optimized + locality (lambda 0.2)"])

    BW = 0.36
    fig = plt.figure(figsize=(13, 5.3))
    axL = fig.add_axes((0.075, 0.22, 0.60, 0.67))
    axR = fig.add_axes((0.775, 0.22, 0.215, 0.67))
    for ax, data in ((axL, left), (axR, right)):
        n = len(data)
        for i, (a, b) in enumerate(data):
            for dx, v, c in ((-BW / 2, a, BLUE), (BW / 2, b, ORANGE)):
                ax.bar(i + dx, v, width=BW * 0.94, color=c, lw=0, zorder=2)
                ax.text(i + dx, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=fs - 4, color=INK)
        ax.axhline(1.0, color=INK, lw=1.4, ls=(0, (4, 3)), zorder=3)
        ax.set_xlim(-0.6, n - 0.4)
        ax.set_ylim(0, 1.85)
        ax.set_yticks([0, 0.5, 1.0, 1.5])
        ax.set_yticklabels(["0", "0.5×", "1.0×", "1.5×"])
        clean(ax, fs)
        ax.tick_params(axis="x", colors=INK, pad=4)
    axL.set_ylabel("Speedup vs. original kernel", fontsize=fs - 1, color=INK, labelpad=8)
    axR.set_ylabel("Speedup vs. paper's FlashMoE", fontsize=fs - 1, color=INK, labelpad=8)
    axL.set_xticks(range(len(LEFT)))
    axL.set_xticklabels([f"top-{k}\nE={E}" for g, k, E in LEFT], linespacing=0.95)
    axR.set_xticks(range(len(RIGHT)))
    axR.set_xticklabels([f"{g} GPUs" for g in RIGHT])
    for ax, spans in ((axL, ((1, "1 GPU", -0.4, 2.4), (4, "4 GPUs", 2.6, 5.4))), (axR, ((0.5, "2–4 nodes", -0.4, 1.4),))):
        for x, t, x0, x1 in spans:
            ax.text(x, -0.36, t, ha="center", va="top", fontsize=fs - 1, fontweight="bold", color=INK)
            ax.plot([x0, x1], [-0.31, -0.31], color=INK2, lw=1, clip_on=False)
    fig.legend(handles=[Patch(color=BLUE, label="Optimized kernel"), Patch(color=ORANGE, label="Everything combined")],
               loc="upper left", bbox_to_anchor=(0.07, 0.99), ncol=2, frameon=False, fontsize=fs - 1,
               handlelength=1.0, handleheight=1.0, columnspacing=1.6, borderaxespad=0)
    save(fig, "combined_speedup")
    return left, right


if __name__ == "__main__":
    where_time_goes()
    task_vs_outside()
    l, r = combined()
    print("one node (optimized, combined):", [tuple(round(x, 2) for x in v) for v in l])
    print("across nodes (optimized, + locality):", [tuple(round(x, 2) for x in v) for v in r])
    print("wrote", FIG)
