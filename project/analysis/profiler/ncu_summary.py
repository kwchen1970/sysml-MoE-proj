#!/usr/bin/env python3
"""Compact NCU summaries for the profiler lane: ncu_summary.py NCU_DIR

* g1 `--set full` reports: SOL, occupancy, scheduler, tensor pipe, DRAM bytes, achieved TFLOPS.
* g4 single-pass groups (mem: dram/l2, sm: tensor pipe) per rank.
* g1 SASS source page: aggregate warp-stall reasons and the top stall PCs.
"""
import csv
import glob
import os
import re
import sys
from collections import defaultdict

PEAK_TF, PEAK_BW = 312.0, 1555.0


def raw(path):
    lines = open(path, errors="replace").read().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith('"ID"'))
    rows = list(csv.reader(lines[i:]))
    out = {}
    for h, u, v in zip(rows[0], rows[1], rows[2]):
        out[h] = (u, v)
    return out


def num(d, k):
    try:
        u, v = d[k]
        x = float(v.replace(",", ""))
        return x * {"Gbyte": 1e9, "Mbyte": 1e6, "Kbyte": 1e3, "ms": 1.0, "us": 1e-3, "ns": 1e-6}.get(u, 1.0)
    except (KeyError, ValueError):
        return float("nan")


def flops(S, H, I, E, k, gated=True):
    rows = S * k
    return 2 * rows * H * (2 * I if gated else I) + 2 * rows * I * H


def main():
    d = sys.argv[1]
    print("| report | dur ms (ncu clocks) | DRAM read GB | DRAM write MB | L2 hit % | tensor pipe active % | hmma inst % peak | achieved warps/SM | regs |")
    print("|---|---|---|---|---|---|---|---|---|")
    for f in sorted(glob.glob(os.path.join(d, "*.raw.csv"))):
        r = raw(f)
        name = os.path.basename(f)[:-8]
        g = lambda k: num(r, k)
        print(f"| {name} | {g('gpu__time_duration.sum'):.3f} | {g('dram__bytes_read.sum') / 1e9:.3f} | "
              f"{g('dram__bytes_write.sum') / 1e6:.0f} | {g('lts__t_sector_hit_rate.pct'):.1f} | "
              f"{g('sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed'):.1f} | "
              f"{g('sm__inst_executed_pipe_tensor_op_hmma.sum.pct_of_peak_sustained_elapsed'):.1f} | "
              f"{g('sm__warps_active.avg.per_cycle_active'):.2f} | {g('launch__registers_per_thread'):.0f} |")
    for f in sorted(glob.glob(os.path.join(d, "epi47f_g1_*.sass.csv"))):
        print(f"\n### SASS stall sampling {os.path.basename(f)}")
        lines = open(f, errors="replace").read().splitlines()
        i = next(k for k, l in enumerate(lines) if l.startswith('"Address"'))
        rows = [r for r in csv.DictReader(lines[i:]) if r.get("Address") not in (None, "Address", "Kernel Name")
                and re.match(r"^[0-9a-fx]+$", r["Address"] or "")]
        stall_cols = [c for c in rows[0] if c.startswith("stall_") and "(Not Issued)" not in c]
        tot = defaultdict(float)
        allS = 0.0
        for r in rows:
            try:
                s = float(r["Warp Stall Sampling (All Samples)"] or 0)
            except ValueError:
                continue
            allS += s
            for c in stall_cols:
                try:
                    tot[c] += float(r[c] or 0)
                except ValueError:
                    pass
        print(f"samples={allS:.0f}; stall reasons (% of samples): " +
              ", ".join(f"{c[6:]}={100 * v / allS:.1f}" for c, v in sorted(tot.items(), key=lambda x: -x[1])[:8]))
        top = sorted(rows, key=lambda r: -float(r["Warp Stall Sampling (All Samples)"] or 0))[:12]
        print("| address | % samples | top stall | SASS |")
        print("|---|---|---|---|")
        for r in top:
            s = float(r["Warp Stall Sampling (All Samples)"] or 0)
            sr = sorted(((float(r[c] or 0), c[6:]) for c in stall_cols), reverse=True)[:2]
            print(f"| {r['Address']} | {100 * s / allS:.1f} | " +
                  ", ".join(f"{n}={100 * v / max(s, 1):.0f}%" for v, n in sr) + f" | `{r['Source'][:60]}` |")
        ops = defaultdict(float)
        for r in rows:
            m = re.match(r"\s*(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)", r["Source"])
            if m:
                ops[m.group(1)] += float(r["Warp Stall Sampling (All Samples)"] or 0)
        print("by opcode (% samples): " + ", ".join(f"{k}={100 * v / allS:.1f}" for k, v in
                                                     sorted(ops.items(), key=lambda x: -x[1])[:10]))


if __name__ == "__main__":
    main()
