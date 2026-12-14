"""Summarize complete A/B pairs; ranks and graph iterations are never replicates."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"project/scripts/scheduler"))
import paired


def read_study(path):
    meta = json.loads((path/"manifest.json").read_text())
    plan = {p["pair"]: p for p in meta["plan"]}
    if len(plan) != len(meta["plan"]) or json.loads((path/"complete.json").read_text()) != {"pairs": len(plan)}:
        raise ValueError("Manifest or completion record is inconsistent")
    records = defaultdict(lambda: defaultdict(list))
    with (path/"ranks.csv").open() as f:
        for r in csv.DictReader(f):
            key, v = int(r["pair"]), r["variant"]
            if key not in plan or v not in plan[key]["order"]:
                raise ValueError("Unknown pair or variant")
            p = plan[key]
            if r["position"] not in ("0", "1"):
                raise ValueError("Invalid order position")
            if (r["case"], r["candidate"], int(r["seed"]), int(r["ngpu"]), v) != (
                p["case"], p["candidate"], p["seed"], p["ngpu"], p["order"][int(r["position"])]):
                raise ValueError("Rank row disagrees with design")
            records[key][v].append(r)
    groups = defaultdict(list)
    for key, p in plan.items():
        v, ng = p["candidate"], p["ngpu"]
        arms = records[key]
        for arm in ("baseline", v):
            if sorted(int(r["rank"]) for r in arms[arm]) != list(range(ng)):
                raise ValueError("Missing or duplicate rank or arm")
        paired.compare_controls(arms["baseline"], arms[v])
        item = dict(pair=key, seed=p["seed"], order="AB" if p["order"][0]=="baseline" else "BA")
        for side, name in (("a","baseline"), ("b",v)):
            ranks = arms[name]
            times = [float(r["time_ms"]) for r in ranks]
            if not all(np.isfinite(x) and x > 0 for x in times):
                raise ValueError("Invalid time")
            item[side] = max(times)
            for when in ("first_errors", "last_errors"):
                item[side+"_"+when] = max(int(r[when]) for r in ranks)
            item[side+"_max_mismatch_pct"] = max(100*max(int(r["first_errors"]), int(r["last_errors"]))/
                                                      int(r["elements"]) for r in ranks)
            if meta["mode"] == "profile":
                for c in paired.COUNTERS:
                    if c in ranks[0]:  # Older counter studies recorded fewer stages.
                        item[side+"_"+c] = float(np.mean([int(r[c]) for r in ranks]))
        groups[ng, p["case"], v].append(item)
    return meta, groups


def interval(values, q):
    return tuple(float(x) for x in np.quantile(values, [q, 1-q]))


def summarize_cell(key, items, mode, cells, rng):
    ng, case, v = key
    S, H, I, E, k = paired.CASES[case]
    data = np.array([[x["a"], x["b"]] for x in items])
    mean = data.mean(axis=0)
    ab = np.array([x["order"]=="AB" for x in items])
    clean_a = all(x["a_max_mismatch_pct"] == 0 for x in items)
    clean_b = all(x["b_max_mismatch_pct"] == 0 for x in items)
    status = "pass" if clean_a and clean_b else (
        "baseline and candidate mismatch" if not clean_a and not clean_b else
        "baseline mismatch" if not clean_a else "candidate mismatch")
    s = dict(ngpu=ng, case=case, S=S, H=H, I=I, E=E, k=k, variant=v, pairs=len(data),
             AB=int(ab.sum()), BA=int((~ab).sum()), correctness=status)
    for side, col in (("baseline",0), ("candidate",1)):
        s[side+"_mean_ms"] = float(mean[col])
        s[side+"_median_ms"] = float(np.median(data[:,col]))
        s[side+"_sd_ms"] = float(np.std(data[:,col], ddof=1)) if len(data)>1 else None
        prefix = "a" if col==0 else "b"
        for metric in ("first_errors", "last_errors", "max_mismatch_pct"):
            s[side+"_"+metric] = max(x[prefix+"_"+metric] for x in items)
    s["reduction_pct"] = 100*(1-mean[1]/mean[0])
    s["speedup"] = mean[0]/mean[1]
    diff = data[:,0] - data[:,1]
    s["paired_delta_mean_ms"] = float(diff.mean())
    s["paired_delta_sd_ms"] = float(np.std(diff, ddof=1)) if len(diff)>1 else None
    for label, mask in (("AB",ab), ("BA",~ab)):
        block = data[mask]
        s[label+"_reduction_pct"] = 100*(1-block[:,1].mean()/block[:,0].mean()) if len(block) else None
    infer = mode in ("screen","confirm")
    if infer and (s["AB"] != s["BA"] or min(s["AB"],s["BA"]) < 2):
        raise ValueError("Incomplete balanced timing design")
    for col in ("baseline_ms", "candidate_ms", "reduction_pct", "speedup"):
        s[col+"_low"] = s[col+"_high"] = None
    s["ci_family_cells"] = cells if infer else None
    if infer:
        # Resample entire paired max-rank invocations inside the two order strata.
        # Each stratum contributes its original number of pairs to the mean.
        boot = np.zeros((20000, 2))
        for mask in (ab, ~ab):
            subset = data[mask]
            for begin in range(0, len(boot), 500):
                idx = rng.integers(len(subset), size=(500, len(subset)))
                boot[begin:begin+500] += subset[idx].sum(axis=1)/len(data)
        metrics = (boot[:,0], boot[:,1], 100*(1-boot[:,1]/boot[:,0]), boot[:,0]/boot[:,1])
        for col,values in zip(("baseline_ms","candidate_ms","reduction_pct","speedup"), metrics):
            s[col+"_low"], s[col+"_high"] = interval(values, 0.025/cells)
    if mode == "profile":
        # The dedicated counter binary can change occupancy and timing. Expose
        # only correctness and counters in its summary; raw rank logs remain.
        fields = ("ngpu","case","S","H","I","E","k","variant","pairs","AB","BA","correctness",
                  "baseline_first_errors","baseline_last_errors","baseline_max_mismatch_pct",
                  "candidate_first_errors","candidate_last_errors","candidate_max_mismatch_pct")
        return {**{k: s[k] for k in fields}, "interpretation": "counter run"}
    if mode != "confirm":
        s["interpretation"] = {"profile":"counter run", "check":"correctness run", "screen":"exploratory"}[mode]
    elif status != "pass":
        s["interpretation"] = "numerical check unresolved"
    elif min(s["AB"],s["BA"]) < 8:
        s["interpretation"] = "small confirmation sample; exploratory"
    elif s["reduction_pct_low"] > 0 and min(s["AB_reduction_pct"],s["BA_reduction_pct"]) <= 0:
        s["interpretation"] = "order-sensitive; replicate"
    elif s["reduction_pct_low"] > 0:
        s["interpretation"] = "positive within allocation"
    elif s["reduction_pct_high"] < 0:
        s["interpretation"] = "regression within allocation"
    else:
        s["interpretation"] = "inconclusive"
    return s


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def profile_metrics(items):
    out = {}
    for c in paired.COUNTERS:
        if "a_"+c not in items[0]:
            continue
        for side, field in (("a","baseline"),("b","candidate")):
            out[f"{field}_{c}"] = float(np.mean([x[f"{side}_{c}"] for x in items]))
        out[c+"_delta"] = out["candidate_"+c] - out["baseline_"+c]
    return out


def plot(out, rows):
    sys.path.insert(0, str(ROOT/"project/analysis/expert_granularity"))
    from plotting import plt, save_figure
    labels = [f"{r['ngpu']} GPU · {r['case']} · {r['variant']}"+
              (" *" if r["correctness"]!="pass" else "") for r in rows]
    pos = np.arange(len(rows))
    fig, (ax, effect) = plt.subplots(1, 2, sharey=True,
        figsize=(11, max(3.5, 1.8 + .46*len(rows))), layout="constrained")
    for arm, offset, color in (("baseline",-.15,"#36495e"),("candidate",.15,"#008478")):
        ax.barh(pos+offset, [r[arm+"_mean_ms"] for r in rows], .26, label=(rows[0].get("control","baseline") if arm=="baseline" else arm), color=color)
    for y,r in enumerate(rows):
        effect.hlines(y, r["reduction_pct_low"], r["reduction_pct_high"], color="#286c81")
        effect.plot(r["reduction_pct"], y, "o", color="#286c81")
    effect.axvline(0, color="#808080", linewidth=1)
    ax.set_yticks(pos, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean max-rank latency (ms)")
    effect.set_xlabel("Latency reduction (%) with paired interval")
    ax.legend()
    for a in (ax, effect):
        a.spines[["top","right"]].set_visible(False)
    fig.suptitle("FlashMoE scheduler comparison" +
                 ("   |   * reference mismatch" if any(r["correctness"]!="pass" for r in rows) else ""))
    save_figure(fig, out/"latency_comparison")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--profile", type=Path, help="Optional separate counter study")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    meta, groups = read_study(a.study)
    if not groups:
        raise ValueError("Empty study")
    mode = meta["mode"]
    profiles = groups if mode=="profile" else {}
    if a.profile:
        pm, profiles = read_study(a.profile)
        if pm["mode"] != "profile" or pm["sources"] != meta["sources"] or pm.get("control","baseline") != meta.get("control","baseline"):
            raise ValueError("Profile must be a counter build of the same source")
    a.output.mkdir(parents=True, exist_ok=False)
    summaries, raw = [], []
    rng = np.random.default_rng(3617)
    for key, items in sorted(groups.items()):
        s = summarize_cell(key, items, mode, len(groups), rng)
        for c in paired.COUNTERS:
            for name in ("baseline_"+c, "candidate_"+c, c+"_delta"):
                s[name] = None
        if key in profiles:
            s.update(profile_metrics(profiles[key]))
        s["control"] = meta.get("control","baseline")
        summaries.append(s)
        raw.extend(dict(ngpu=key[0], case=key[1], variant=key[2], **x) for x in items)
    write_csv(a.output/"summary.csv", summaries)
    write_csv(a.output/"pairs.csv", raw)
    if mode in ("screen","confirm"):
        plot(a.output, summaries)
    for s in summaries:
        if mode == "profile":
            print(f"{s['ngpu']} GPU {s['case']} {s['variant']}  "
                  f"{s['candidate_assigned']:g} mean tasks/rank  {s['correctness']}  counter run")
            continue
        print(f"{s['ngpu']} GPU {s['case']} {s['variant']}  {s['reduction_pct']:+.4f}%  "
              f"{s['speedup']:.6f}x  {s['correctness']}  {s['interpretation']}")


if __name__ == "__main__":
    main()
