#!/usr/bin/env python3
"""Phase attribution for FLASHMOE_PROJECT_TRACE captures (BT-PROF-1).

Input: a directory of `<prefix>.rank<R>.iter<I>.csv` + `.marks.csv` files written by
csrc/tests/project_trace_host.cuh, optionally a benchmark log (timed latency per rank).

Per rank, the median-latency traced iteration is analysed:
  * CTA-time breakdown: every processor CTA's kernel window is partitioned into named
    phases; averaged over CTAs this partitions the rank's kernel span exactly.
  * Milestones: dispatch end, last packet arrival, last GEMM0/GEMM1/combine end,
    scheduler drain start, kernel end (ms from the rank's first CTA start).
  * Sequential critical-path segments derived from those milestones.
Times use %globaltimer (ns). Cross-rank numbers use the host CLOCK_REALTIME bracket
in the marks file and are only as good as node clock sync.

Usage: trace_phases.py DIR [--log BENCH_LOG] [--json OUT.json] [--label NAME]
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict

TASK_NAMES = {0: "gemm0", 1: "gemm1", 2: "combine"}
BIN_NS = 250_000
CTA_PHASES = ["launch_skew", "dispatch", "wait_arrival", "gemm0", "gemm1", "combine",
              "wait_dep", "wait_tail", "sched_overhead", "exit_idle"]


def load_events(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append((int(r["block_id"]), r["role"], r["state"], int(r["start_ns"]), int(r["end_ns"]),
                         int(r["window_start_ns"]), int(r["window_end_ns"]), int(r["task_type"]),
                         int(r["tile_id"])))
    return rows


def load_marks(path):
    marks = defaultdict(dict)
    iter_ms, calib = None, None
    with open(path) as f:
        next(f)
        for line in f:
            p = line.strip().split(",")
            if p[0] == "iter_ms":
                iter_ms = float(p[2])
            elif p[0] == "calib":
                h0, gt, h1 = int(p[2]), int(p[3]), int(p[4])
                calib = ((h0 + h1) // 2 - gt, (h1 - h0) / 2)
            else:
                marks[p[0]][int(p[1])] = int(p[2])
    return marks, iter_ms, calib


def split_interval(a, b, cuts):
    """Split [a,b) at sorted cut points; return list of (lo, hi, region_idx)."""
    out, lo = [], a
    for i, c in enumerate(cuts):
        if c <= lo:
            continue
        hi = min(b, c)
        if hi > lo:
            out.append((lo, hi, i))
        lo = hi
        if lo >= b:
            return out
    if b > lo:
        out.append((lo, b, len(cuts)))
    return out


def analyse_rank(events, marks):
    proc = [e for e in events if e[1] == "processor"]
    os_ev = [e for e in events if e[1] == "os"]
    wins = {}
    for e in events:
        wins[e[0]] = (e[5], e[6])
    k0 = min(w[0] for w in wins.values())
    k1 = max(w[1] for w in wins.values())
    span = k1 - k0
    ms = lambda ns: ns / 1e6

    def last_end(pred):
        v = [e[4] for e in proc if pred(e)]
        return max(v) if v else None

    def first_start(pred):
        v = [e[3] for e in proc if pred(e)]
        return min(v) if v else None

    is_task = lambda t: (lambda e: e[2] == "task" and e[7] == t)
    disp_end = last_end(lambda e: e[2] == "dispatch")
    a1 = list(marks.get("arrival1", {}).values())
    a2 = list(marks.get("arrival2", {}).values())
    arr1_last = max(a1) if a1 else None
    arr2_last = max(a2) if a2 else None
    g0_end, g1_end, cb_end = last_end(is_task(0)), last_end(is_task(1)), last_end(is_task(2))
    drain = [e[3] for e in os_ev if e[2] == "os_drain"]
    drain_start = min(drain) if drain else None
    compute_end = max(x for x in (g0_end, g1_end, cb_end) if x is not None)

    # Region cuts for wait classification: before last arrival1 -> arrival; until last
    # compute task end -> dependency (GEMM0->GEMM1, combine flags); after -> tail.
    cuts = [arr1_last or k0, compute_end]
    acc = defaultdict(float)
    tiles = defaultdict(list)
    nproc = 0
    for b, (w0, w1) in wins.items():
        if b == max(wins):
            continue
        nproc += 1
        acc["launch_skew"] += w0 - k0
        acc["exit_idle"] += k1 - w1
    for (b, role, state, s, e, w0, w1, tt, tile) in proc:
        d = e - s
        if state == "task":
            name = TASK_NAMES.get(tt, f"task{tt}")
            acc[name] += d
            tiles[name].append(d)
        elif state == "dispatch":
            acc["dispatch"] += d
        elif state == "wait":
            for lo, hi, reg in split_interval(s, e, cuts):
                acc[("wait_arrival", "wait_dep", "wait_tail")[reg]] += hi - lo
        else:
            acc["sched_overhead"] += d
    cta = {k: ms(acc[k] / max(nproc, 1)) for k in CTA_PHASES}
    cta_sum = sum(cta.values())

    rel = lambda t: None if t is None else round(ms(t - k0), 4)
    milestones = {
        "dispatch_end": rel(disp_end), "arrival1_first": rel(min(a1) if a1 else None),
        "arrival1_last": rel(arr1_last), "gemm0_first": rel(first_start(is_task(0))),
        "gemm0_last_end": rel(g0_end), "gemm1_first": rel(first_start(is_task(1))),
        "gemm1_last_end": rel(g1_end), "arrival2_last": rel(arr2_last),
        "combine_last_end": rel(cb_end), "sched_drain_start": rel(drain_start), "kernel_end": rel(k1),
    }
    seq, prev = {}, 0.0
    for name, key in [("dispatch", "dispatch_end"), ("arrival", "arrival1_last"),
                      ("gemm0", "gemm0_last_end"), ("gemm1", "gemm1_last_end"),
                      ("combine", "combine_last_end"), ("drain", "kernel_end")]:
        v = milestones[key]
        if v is None:
            seq[name] = 0.0
            continue
        seq[name] = round(max(v, prev) - prev, 4)
        prev = max(v, prev)
    nb = int(span // BIN_NS) + 1
    tl = [defaultdict(float) for _ in range(nb)]
    for (b, role, state, s_, e_, w0, w1, tt, tile) in proc:
        cls = TASK_NAMES.get(tt, "task") if state == "task" else state
        lo = s_ - k0
        while lo < e_ - k0:
            bi = int(lo // BIN_NS)
            hi = min(e_ - k0, (bi + 1) * BIN_NS)
            tl[bi][cls] += hi - lo
            lo = hi
    ncta = max(nproc, 1)
    timeline = [{c: round(v / (BIN_NS * ncta), 3) for c, v in t.items() if c != "other"} for t in tl]
    tile_stats = {k: {"n": len(v), "mean_us": round(st.mean(v) / 1e3, 2),
                      "p50_us": round(st.median(v) / 1e3, 2), "max_us": round(max(v) / 1e3, 2)}
                  for k, v in tiles.items()}
    named = cta_sum - cta["sched_overhead"]
    return {
        "span_ms": round(ms(span), 4), "processors": nproc,
        "cta_ms": {k: round(v, 4) for k, v in cta.items()},
        "cta_pct": {k: round(100 * v / cta_sum, 1) for k, v in cta.items()},
        "named_pct": round(100 * named / cta_sum, 1),
        "milestones_ms": milestones, "critical_path_ms": seq, "tiles": tile_stats,
        "k0_ns": k0, "k1_ns": k1, "timeline": timeline,
        "g0_end_ns": g0_end, "g1_end_ns": g1_end, "cb_end_ns": cb_end,
    }


def comm_latency(per_rank, nlx):
    """Dispatch issue on sender -> arrival on receiver, using host-clock alignment."""
    lat = []
    for r, d in per_rank.items():
        if d["calib"] is None:
            continue
        for idx, t in d["marks"].get("arrival1", {}).items():
            p, j = divmod(idx, nlx)
            if p == r or p not in per_rank or per_rank[p]["calib"] is None:
                continue
            issue = per_rank[p]["marks"].get("dispatch_issue", {}).get(r * nlx + j)
            if issue is None:
                continue
            lat.append((t + d["calib"][0]) - (issue + per_rank[p]["calib"][0]))
    if not lat:
        return None
    lat.sort()
    return {"n": len(lat), "p50_us": round(lat[len(lat) // 2] / 1e3, 1),
            "p90_us": round(lat[int(len(lat) * 0.9)] / 1e3, 1), "max_us": round(lat[-1] / 1e3, 1)}


def arrival_split(marks, k0, rank, world, nlx, gpn, E, ectiles):
    """Last/median arrival (ms from rank kernel start) split by same-node vs other-node source."""
    node = lambda peer: peer // gpn
    out = {}
    a1 = marks.get("arrival1", {})
    for tag, pred in (("disp_local", lambda p: node(p) == node(rank)), ("disp_remote", lambda p: node(p) != node(rank))):
        v = sorted(t for idx, t in a1.items() if pred(idx // nlx))
        if v:
            out[tag + "_p50"] = round((v[len(v) // 2] - k0) / 1e6, 4)
            out[tag + "_last"] = round((v[-1] - k0) / 1e6, 4)
    a2 = marks.get("arrival2", {})
    if ectiles:
        nrows = ectiles * E
        for tag, pred in (("comb_local", lambda p: node(p) == node(rank)), ("comb_remote", lambda p: node(p) != node(rank))):
            v = sorted(t for idx, t in a2.items() if pred(((idx % nrows) // ectiles) // nlx))
            if v:
                out[tag + "_p50"] = round((v[len(v) // 2] - k0) / 1e6, 4)
                out[tag + "_last"] = round((v[-1] - k0) / 1e6, 4)
    cp = marks.get("combine_put", {})
    if cp:
        v = sorted(cp.values())
        out["cput_first"] = round((v[0] - k0) / 1e6, 4)
        out["cput_p50"] = round((v[len(v) // 2] - k0) / 1e6, 4)
        out["cput_last"] = round((v[-1] - k0) / 1e6, 4)
    di = marks.get("dispatch_issue", {})
    if di:
        v = sorted(di.values())
        out["dissue_last"] = round((v[-1] - k0) / 1e6, 4)
    return out


def parse_log(path):
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            if re.match(r"^\d+, ", line):
                p = [x.strip() for x in line.split(",")]
                out[int(p[0])] = {"latency_ms": float(p[7]), "error_pct": float(p[8]),
                                  "bM": int(p[14]), "bN0": int(p[15]), "bN1": int(p[17]),
                                  "blocks": int(p[22])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--log")
    ap.add_argument("--json")
    ap.add_argument("--label", default="")
    ap.add_argument("--E", type=int, default=0)
    ap.add_argument("--gpn", type=int, default=4, help="GPUs per node")
    ap.add_argument("--ectiles", type=int, default=0, help="ceil(EC/bM); 0 = derive from S")
    ap.add_argument("--S", type=int, default=0)
    a = ap.parse_args()
    if not a.ectiles and a.S and a.E:
        a.ectiles = -(-(-(-a.S // a.E) * 2) // 128)
    if not a.S:
        m = re.search(r"_S(\d+)_", a.label or a.dir)
        if m and a.E:
            a.S = int(m.group(1))
            a.ectiles = a.ectiles or -(-(-(-a.S // a.E) * 2) // 128)
    files = sorted(glob.glob(os.path.join(a.dir, "*.rank*.iter*.csv")))
    files = [f for f in files if not f.endswith(".marks.csv")]
    by_rank = defaultdict(list)
    for f in files:
        m = re.search(r"\.rank(\d+)\.iter(\d+)\.csv$", f)
        by_rank[int(m.group(1))].append((int(m.group(2)), f))
    world = len(by_rank)
    timed = parse_log(a.log)
    per_rank, res = {}, {}
    loaded = {}
    for r, its in by_rank.items():
        loaded[r] = {}
        for it, f in its:
            marks, iter_ms, calib = load_marks(f[:-4] + ".marks.csv")
            loaded[r][it] = (iter_ms or 0.0, it, f, marks, calib)
    # One common iteration for every rank (cross-rank milestones must come from the same
    # launch): the iteration whose slowest-rank latency is the median.
    iters = sorted(set.intersection(*(set(v) for v in loaded.values())))
    worst = sorted((max(loaded[r][i][0] for r in loaded), i) for i in iters)
    common = worst[len(worst) // 2][1]
    for r in sorted(loaded):
        cands = list(loaded[r].values())
        # The first calibration launch pays lazy module load; keep the tightest bracket.
        calibs = [c[4] for c in cands if c[4]]
        calib = min(calibs, key=lambda c: c[1]) if calibs else None
        iter_ms, it, f, marks, _ = loaded[r][common]
        d = analyse_rank(load_events(f), marks)
        if a.E and world > 1:
            d["arrivals_ms"] = arrival_split(marks, d["k0_ns"], r, world, a.E // world, a.gpn,
                                             a.E, a.ectiles)
        d["iter_ms"] = round(iter_ms, 4)
        d["iter_ms_all"] = [round(c[0], 4) for c in sorted(cands, key=lambda c: c[1])]
        d["iter"] = it
        if r in timed:
            d["timed_ms"] = timed[r]["latency_ms"]
            d["error_pct"] = timed[r]["error_pct"]
            d["outside_kernel_ms"] = round(timed[r]["latency_ms"] - d["span_ms"], 4)
        res[r] = d
        per_rank[r] = {"marks": marks, "calib": calib}
    out = {"label": a.label, "world": world, "ranks": res}
    if a.E and world > 1:
        out["dispatch_latency"] = comm_latency(per_rank, a.E // world)
        offs = {r: res[r]["k0_ns"] + per_rank[r]["calib"][0] for r in res if per_rank[r]["calib"]}
        if offs:
            base = min(offs.values())
            out["kernel_start_skew_us"] = {r: round((v - base) / 1e3, 1) for r, v in offs.items()}
            ends = {r: res[r]["k1_ns"] + per_rank[r]["calib"][0] for r in res if per_rank[r]["calib"]}
            out["kernel_end_rel_us"] = {r: round((v - base) / 1e3, 1) for r, v in ends.items()}
            if world > 1:
                al = lambda key: {r: res[r][key] + per_rank[r]["calib"][0] for r in res
                                  if per_rank[r]["calib"] and res[r][key] is not None}
                g1, cb, g0 = al("g1_end_ns"), al("cb_end_ns"), al("g0_end_ns")
                if g1 and cb:
                    out["global_us"] = {"last_gemm0_end": round((max(g0.values()) - base) / 1e3, 1),
                                        "last_gemm1_end": round((max(g1.values()) - base) / 1e3, 1),
                                        "last_combine_end": round((max(cb.values()) - base) / 1e3, 1),
                                        "combine_tail": round((max(cb.values()) - max(g1.values())) / 1e3, 1),
                                        "combine_busy_per_cta": round(st.mean(
                                            res[r]["cta_ms"]["combine"] for r in res) * 1e3, 1)}
            out["calib_halfwidth_us"] = max(round(per_rank[r]["calib"][1] / 1e3, 1) for r in res
                                            if per_rank[r]["calib"])
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    # compact summary: mean over ranks
    keys = CTA_PHASES
    print(f"== {a.label} world={world}")
    for r, d in sorted(res.items()):
        print(f" r{r} span={d['span_ms']:.3f} iter={d['iter_ms']:.3f} timed={d.get('timed_ms', float('nan')):.3f} "
              f"named={d['named_pct']}% cp={d['critical_path_ms']}")
        if "arrivals_ms" in d:
            print(f"    arrivals {d['arrivals_ms']}")
    mean = {k: st.mean(d["cta_ms"][k] for d in res.values()) for k in keys}
    tot = sum(mean.values())
    print(" CTA mean ms: " + " ".join(f"{k}={mean[k]:.3f}({100 * mean[k] / tot:.0f}%)" for k in keys))
    if "global_us" in out:
        print(" global us:", out["global_us"])
    if res:
        bins = [d["timeline"] for d in res.values()]
        n = min(len(b) for b in bins)
        print(" timeline (mean over ranks, fraction of CTAs per 0.25 ms bin): bin: " + "; ".join(
            f"{i * 0.25:.2f}: " + ",".join(f"{c[:2]}{st.mean(b[i].get(c, 0) for b in bins):.2f}"
                                           for c in ("dispatch", "gemm0", "gemm1", "combine", "wait"))
            for i in range(n)))
    if "dispatch_latency" in out:
        print(" dispatch latency:", out["dispatch_latency"], "start skew us:", out.get("kernel_start_skew_us"))


if __name__ == "__main__":
    main()
