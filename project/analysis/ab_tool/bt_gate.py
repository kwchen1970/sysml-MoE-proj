#!/usr/bin/env python3
"""Suite gate for the breakthrough hunt (rows from project/scripts/breakthrough/bt_suite.sh).

Reads ROW/FAIL lines from one or more job .out or rows.csv files (a T2 suite spans the 1, 2
and 4 node jobs), aggregates per (variant, case) with the median over rounds, and reports per
case: median latency, speedup vs PAPER and vs the keep (EPI47F), CV, max error_pct; plus suite
geo, leave-one-out range and a verdict.

Verdicts
  FAIL_CORRECTNESS  any cand invocation failed or had error_pct > --error-max on any rank
  INCOMPLETE        cand/keep missing a case the other has
  PASS              T0: correctness only
  KEEP              geo vs keep >= 1 + margin, LOO low end still > 1.0, and no case slower than
                    keep by more than 2% + that case's noise band
  MARGINAL          correct and geo vs keep > 1.0 but fails one of the KEEP conditions
  NO_KEEP           otherwise
  NOISE             --tier AA: cand and keep are the same binary; reports the per-case band
  BASELINE          --tier BASE: keep (or EPI47F) vs PAPER re-measurement, no keep decision

Noise band per case: --noise CSV (case,band_pct from the A/A runs) when present, else
2*sqrt(se_c^2 + se_k^2) with se = 1.2533*CV/sqrt(n) (standard error of a median).

  bt_gate.py run1.out run2.out run4.out --cand CAND --tier T2 --reg BT-GEMM-3 --lane gemm \
      --jobs 1,2,3 --out /tmp/g --results STORE/internal/breakthrough/results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parse_keep_gate import geo_mean  # noqa: E402

RESULTS_HEADER = [
    "date_et", "reg_id", "lane", "cand", "tier", "job_ids", "case", "ngpu", "S", "E", "I",
    "cand_ms", "keep_ms", "paper_ms", "speedup_vs_paper", "speedup_vs_keep", "keep_vs_paper",
    "cand_cv_pct", "keep_cv_pct", "band_pct", "cand_err_max", "n_rounds",
    "suite_geo_vs_paper", "suite_geo_vs_keep", "loo_lo_vs_keep", "loo_hi_vs_keep", "verdict",
]
CASE_RE = re.compile(r"^g(\d+)_S(\d+)_E(\d+)_I(\d+)(_util)?$")


def case_sort_key(c: str):
    m = CASE_RE.match(c)
    if not m:
        return (999, c)
    g, S, E, I, u = m.groups()
    return (int(g), 1 if u else 0, int(E) != 32, int(I) != 2048, int(E), int(I), int(S))


def parse(paths: list[Path]):
    rows, fails = [], []
    for p in paths:
        for line in p.read_text(errors="replace").splitlines():
            parts = line.strip().split(",")
            if parts[0] == "ROW" and len(parts) >= 16:
                try:
                    rows.append({
                        "variant": parts[1], "round": int(parts[2]), "case": parts[3],
                        "ngpu": int(parts[4]), "S": int(parts[5]), "I": int(parts[7]),
                        "E": int(parts[8]), "lat": float(parts[12]), "err": float(parts[14]),
                        "nranks": int(parts[15]),
                    })
                except ValueError:
                    continue
            elif parts[0] == "FAIL" and len(parts) >= 4:
                fails.append({"variant": parts[1], "case": parts[3], "line": line.strip()})
    return rows, fails


def summarize(rows):
    b = defaultdict(list)
    for r in rows:
        b[(r["variant"], r["case"])].append(r)
    out = {}
    for k, v in b.items():
        lats = [x["lat"] for x in v]
        mean = statistics.mean(lats)
        cv = 100.0 * statistics.stdev(lats) / mean if len(lats) > 1 and mean else 0.0
        out[k] = {"median": statistics.median(lats), "mean": mean, "cv": cv, "n": len(lats),
                  "err": max(x["err"] for x in v), "ngpu": v[0]["ngpu"], "S": v[0]["S"],
                  "E": v[0]["E"], "I": v[0]["I"]}
    return out


def load_noise(path: Path | None) -> dict[str, float]:
    if not path or not path.exists():
        return {}
    with path.open() as f:
        return {r["case"]: float(r["band_pct"]) for r in csv.DictReader(f) if r.get("band_pct")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--keep", default="EPI47F")
    ap.add_argument("--paper", default="PAPER")
    ap.add_argument("--tier", default="T1", choices=["T0", "T1", "T2", "T2C", "AA", "PROF", "BASE"])
    ap.add_argument("--reg", default="")
    ap.add_argument("--lane", default="")
    ap.add_argument("--jobs", default="")
    ap.add_argument("--label", default="", help="cand label for results.csv (default --cand)")
    ap.add_argument("--error-max", type=float, default=0.25)
    ap.add_argument("--margin", type=float, default=1.0, help="required suite geo gain vs keep, %%")
    ap.add_argument("--regress-pct", type=float, default=2.0)
    ap.add_argument("--noise", type=Path, default=None)
    ap.add_argument("--results", type=Path, default=None, help="append rows to this results.csv")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    rows, fails = parse(a.inputs)
    if not rows and not fails:
        print("no ROW/FAIL lines found", file=sys.stderr)
        return 2
    st = summarize(rows)
    noise = load_noise(a.noise)
    variants = sorted({v for v, _ in st})
    cases = sorted({c for _, c in st}, key=case_sort_key)

    reasons = []
    cand_fail = [f for f in fails if f["variant"] == a.cand]
    other_fail = [f for f in fails if f["variant"] != a.cand]
    err_viol = sorted({c for (v, c), s in st.items() if v == a.cand and s["err"] > a.error_max})
    base_err = sorted({f"{v}:{c}" for (v, c), s in st.items() if v != a.cand and s["err"] > a.error_max})
    if cand_fail:
        reasons.append(f"{len(cand_fail)} failed {a.cand} invocation(s)")
    if err_viol:
        reasons.append(f"{a.cand} error_pct > {a.error_max} in {','.join(err_viol)}")
    if other_fail or base_err:
        reasons.append(f"baseline problems: {len(other_fail)} FAIL, err {','.join(base_err)}")

    per = []
    for c in cases:
        cs, ks, ps = st.get((a.cand, c)), st.get((a.keep, c)), st.get((a.paper, c))
        ref = cs or ks or ps
        d = {"case": c, "ngpu": ref["ngpu"], "S": ref["S"], "E": ref["E"], "I": ref["I"],
             "cand_ms": cs["median"] if cs else None, "keep_ms": ks["median"] if ks else None,
             "paper_ms": ps["median"] if ps else None, "cand_cv": cs["cv"] if cs else None,
             "keep_cv": ks["cv"] if ks else None, "cand_err": cs["err"] if cs else None,
             "n": cs["n"] if cs else 0}
        d["sp_paper"] = d["paper_ms"] / d["cand_ms"] if cs and ps else None
        d["sp_keep"] = d["keep_ms"] / d["cand_ms"] if cs and ks else None
        d["keep_vs_paper"] = d["paper_ms"] / d["keep_ms"] if ks and ps else None
        if cs and ks:
            se = lambda s: 1.2533 * s["cv"] / math.sqrt(max(s["n"], 1))
            d["band"] = noise.get(c, 2.0 * math.sqrt(se(cs) ** 2 + se(ks) ** 2))
            d["regress"] = (d["cand_ms"] / d["keep_ms"] - 1.0) * 100.0 > a.regress_pct + d["band"]
        else:
            d["band"], d["regress"] = None, False
        per.append(d)

    sk = [d["sp_keep"] for d in per if d["sp_keep"]]
    spp = [d["sp_paper"] for d in per if d["sp_paper"]]
    kvp = [d["keep_vs_paper"] for d in per if d["keep_vs_paper"]]
    geo_keep = geo_mean(sk) if sk else float("nan")
    geo_paper = geo_mean(spp) if spp else float("nan")
    geo_kvp = geo_mean(kvp) if kvp else float("nan")
    loo = [geo_mean(sk[:i] + sk[i + 1:]) for i in range(len(sk))] if len(sk) >= 3 else []
    loo_lo, loo_hi = (min(loo), max(loo)) if loo else (float("nan"), float("nan"))
    missing = [d["case"] for d in per if (d["cand_ms"] is None) != (d["keep_ms"] is None)]
    regress = [d["case"] for d in per if d["regress"]]

    correct = not cand_fail and not err_viol and any(v == a.cand for v, _ in st)
    if a.tier == "AA":
        verdict = "NOISE"
    elif a.tier == "BASE":
        verdict = "BASELINE" if correct else "FAIL_CORRECTNESS"
    elif not correct:
        verdict = "FAIL_CORRECTNESS"
    elif a.tier in ("T0", "PROF"):
        verdict = "PASS"
    elif missing or not sk:
        verdict = "INCOMPLETE"
        reasons.append(f"missing cases {missing}")
    else:
        ok_geo = geo_keep >= 1.0 + a.margin / 100.0
        ok_loo = not loo or loo_lo > 1.0
        if not ok_geo:
            reasons.append(f"geo vs {a.keep} {100 * (geo_keep - 1):+.2f}% < margin {a.margin:g}%")
        if not ok_loo:
            reasons.append(f"LOO low {100 * (loo_lo - 1):+.2f}% <= 0")
        if regress:
            reasons.append(f"regressions beyond {a.regress_pct:g}%+noise: {','.join(regress)}")
        if ok_geo and ok_loo and not regress:
            verdict = "KEEP"
        elif geo_keep > 1.0:
            verdict = "MARGINAL"
        else:
            verdict = "NO_KEEP"

    a.out.mkdir(parents=True, exist_ok=True)
    fmt = lambda x, p=4: "" if x is None or x != x else f"{x:.{p}f}"
    with (a.out / "cases.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "ngpu", "S", "E", "I", "cand_ms", "keep_ms", "paper_ms", "speedup_vs_paper",
                    "speedup_vs_keep", "keep_vs_paper", "cand_cv_pct", "keep_cv_pct", "band_pct",
                    "cand_err_max", "n", "regress"])
        for d in per:
            w.writerow([d["case"], d["ngpu"], d["S"], d["E"], d["I"], fmt(d["cand_ms"]), fmt(d["keep_ms"]),
                        fmt(d["paper_ms"]), fmt(d["sp_paper"]), fmt(d["sp_keep"]), fmt(d["keep_vs_paper"]),
                        fmt(d["cand_cv"], 2), fmt(d["keep_cv"], 2), fmt(d["band"], 2), fmt(d["cand_err"], 3),
                        d["n"], int(d["regress"])])
    with (a.out / "variant_stats.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "case", "median_ms", "mean_ms", "cv_pct", "n", "err_max"])
        for (v, c), s in sorted(st.items(), key=lambda kv: (kv[0][0], case_sort_key(kv[0][1]))):
            w.writerow([v, c, fmt(s["median"]), fmt(s["mean"]), fmt(s["cv"], 2), s["n"], fmt(s["err"], 3)])

    err_all = max((s["err"] for s in st.values()), default=float("nan"))
    summary = {
        "verdict": verdict, "tier": a.tier, "cand": a.cand, "keep": a.keep, "paper": a.paper,
        "reg": a.reg, "jobs": a.jobs, "variants": variants, "n_cases": len(per),
        "geo_vs_paper": geo_paper, "geo_vs_keep": geo_keep, "keep_geo_vs_paper": geo_kvp,
        "loo_lo_vs_keep": loo_lo, "loo_hi_vs_keep": loo_hi, "min_sp_paper": min(spp) if spp else None,
        "regressions": regress, "err_max_all": err_all, "fails": [f["line"] for f in fails],
        "reasons": reasons, "margin_pct": a.margin,
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")

    lines = [f"VERDICT {verdict}  tier={a.tier} cand={a.cand} keep={a.keep} reg={a.reg} jobs={a.jobs}",
             f"suite geo: vs {a.paper} {fmt(geo_paper)}x | vs {a.keep} {fmt(geo_keep)}x "
             f"(LOO {fmt(loo_lo)}..{fmt(loo_hi)}) | {a.keep} vs {a.paper} {fmt(geo_kvp)}x | "
             f"max error_pct {fmt(err_all, 3)}",
             "",
             f"| case | {a.cand} ms | {a.keep} ms | {a.paper} ms | vs {a.paper} | vs {a.keep} | CV% | band% | err |",
             "|---|---|---|---|---|---|---|---|---|"]
    for d in per:
        lines.append(f"| {d['case']} | {fmt(d['cand_ms'])} | {fmt(d['keep_ms'])} | {fmt(d['paper_ms'])} | "
                     f"{fmt(d['sp_paper'], 3)} | {fmt(d['sp_keep'], 3)}{' REGRESS' if d['regress'] else ''} | "
                     f"{fmt(d['cand_cv'], 2)} | {fmt(d['band'], 2)} | {fmt(d['cand_err'], 3)} |")
    if reasons:
        lines += ["", "reasons: " + "; ".join(reasons)]
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    if a.results:
        new = not a.results.exists() or a.results.stat().st_size == 0
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        label = a.label or a.cand
        with a.results.open("a", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            if new:
                w.writerow(RESULTS_HEADER)
            common = [now, a.reg, a.lane, label, a.tier, a.jobs]
            suite = [fmt(geo_paper), fmt(geo_keep), fmt(loo_lo), fmt(loo_hi), verdict]
            for d in per:
                w.writerow(common + [d["case"], d["ngpu"], d["S"], d["E"], d["I"], fmt(d["cand_ms"]),
                                     fmt(d["keep_ms"]), fmt(d["paper_ms"]), fmt(d["sp_paper"]),
                                     fmt(d["sp_keep"]), fmt(d["keep_vs_paper"]), fmt(d["cand_cv"], 2),
                                     fmt(d["keep_cv"], 2), fmt(d["band"], 2), fmt(d["cand_err"], 3),
                                     d["n"]] + suite)
            w.writerow(common + ["SUITE", "", "", "", "", "", "", "", fmt(geo_paper), fmt(geo_keep),
                                 fmt(geo_kvp), "", "", "", fmt(err_all, 3), ""] + suite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
