"""Compare tile heights (bM=128 vs bM=64) and evaluate an adaptive tile-height rule.

Inputs: run.py measurements.csv files and/or the top-2 raw file (lines "ngpu=N,<benchmark row>").
Latency = slowest rank per invocation, then mean/std over invocations (same as summarize.py).

Adaptive rule: use 64-row tiles only when 128-row tiles would pad at least --min-padding
percent of rows; otherwise keep 128 (bigger tiles = more efficient GEMMs). The default (50%)
is set from the measured break-even: 25% padding -> 64 rows lost, 50% padding -> 64 rows won.
'oracle' = the faster measured tile height (upper bound for any rule).
"""
import argparse, math
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIELDS = ("rank dtype S H I E k time_ms error_pct EC GPU SM Topology MLPType bM bN0 bK0 bN1 bK1 "
          "threads blocks_per_SM SMs blocks rtol atol graph_launches warmup runs workspace_MiB").split()
KEYS = ["ngpu", "I", "E", "k", "EC", "bM"]

def read(path):
    first = path.open().readline()
    if first.startswith("ngpu="):                      # top-2 raw rows, one invocation per config
        rows = []
        for line in path.open():
            parts = [x.strip() for x in line.split(",")]
            rows.append(dict(ngpu=parts[0].split("=")[1], **dict(zip(FIELDS, parts[1:]))))
        df = pd.DataFrame(rows)
        df["invocation"] = df.groupby(["ngpu", "E", "k", "bM"]).ngroup()
        return df
    return pd.read_csv(path)

def load(path):
    df = read(path)
    for c in KEYS + ["invocation", "time_ms", "error_pct"]:
        df[c] = pd.to_numeric(df[c])
    inv = (df.groupby(KEYS + ["invocation"])
             .agg(time_ms=("time_ms", "max"), err=("error_pct", "max")).reset_index())
    return (inv.groupby(KEYS)
               .agg(mean_ms=("time_ms", "mean"), std_ms=("time_ms", "std"),
                    n=("time_ms", "size"), max_err=("err", "max")).reset_index())

def pad_pct(ec, bm):
    r = math.ceil(ec / bm) * bm
    return 100 * (r - ec) / r

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--min-padding", type=float, default=50.0)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)

    s = pd.concat([load(r) for r in a.runs], ignore_index=True)
    s["padded_rows_pct"] = [pad_pct(e, b) for e, b in zip(s.EC, s.bM)]
    s["row_tiles_per_expert"] = [math.ceil(e / b) for e, b in zip(s.EC, s.bM)]
    s.sort_values(["k", "ngpu", "E", "bM"]).to_csv(a.output / "tile_height_summary.csv", index=False)

    rows = []
    for (ng, i, e, k, ec), g in s.groupby(["ngpu", "I", "E", "k", "EC"]):
        by = g.set_index("bM")
        if not {64, 128} <= set(by.index):
            continue
        choice = 64 if pad_pct(ec, 128) >= a.min_padding else 128
        oracle = 64 if by.loc[64].mean_ms < by.loc[128].mean_ms else 128
        base = by.loc[128].mean_ms
        rows.append(dict(ngpu=ng, I=i, E=e, k=k, EC=ec,
                         pad_pct_bm128=pad_pct(ec, 128),
                         ms_bm128=base, ms_bm64=by.loc[64].mean_ms,
                         bm64_vs_bm128=by.loc[64].mean_ms / base,
                         adaptive_bm=choice, ms_adaptive=by.loc[choice].mean_ms,
                         speedup_adaptive=base / by.loc[choice].mean_ms,
                         oracle_bm=oracle, max_err_pct=g.max_err.max()))
    cmp = pd.DataFrame(rows).sort_values(["k", "ngpu", "E"])
    cmp.to_csv(a.output / "tile_height_comparison.csv", index=False)
    print(cmp.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    agree = (cmp.adaptive_bm == cmp.oracle_bm).mean() * 100
    print(f"\nAdaptive rule (64 rows iff padding at 128 >= {a.min_padding:g}%) matches the faster "
          f"tile height in {agree:.0f}% of configs.")

    panels = sorted(set(zip(cmp.k, cmp.ngpu)))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), squeeze=False)
    for ax, (k, ng) in zip(axes[0], panels):
        g = cmp[(cmp.k == k) & (cmp.ngpu == ng)].reset_index(drop=True)
        sel = s[(s.k == k) & (s.ngpu == ng)].set_index(["E", "bM"])
        x = range(len(g)); w = 0.27
        for off, col, label in [(-w, "ms_bm128", "128-row tiles (baseline)"),
                                (0, "ms_bm64", "64-row tiles"), (w, "ms_adaptive", "adaptive")]:
            bms = [128] * len(g) if col == "ms_bm128" else [64] * len(g) if col == "ms_bm64" else list(g.adaptive_bm)
            err = [sel.loc[(e, b), "std_ms"] for e, b in zip(g.E, bms)]
            ax.bar([i + off for i in x], g[col], w, yerr=[0 if pd.isna(v) else v for v in err],
                   capsize=3, label=label)
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"E={e}\n({pp:.0f}% pad)" for e, pp in zip(g.E, g.pad_pct_bm128)])
        ax.set_ylabel("latency (ms)"); ax.set_title(f"top-{k}, {ng} GPU(s)")
        ax.grid(axis="y", alpha=.3)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.output / f"tile_height_latency.{ext}", dpi=200)
    print(f"Wrote {a.output}/tile_height_summary.csv, tile_height_comparison.csv, tile_height_latency.png/pdf")

if __name__ == "__main__":
    main()
