#!/usr/bin/env python3
"""One gatekeeper pass (Mac side): gate every finished broker request that has a TIER.

Pulls $BT/queue/done/*.req via pm, fetches each job's rows.csv, runs bt_gate.py, appends
STORE/internal/breakthrough/results.csv, writes STORE/internal/breakthrough/broker/gate/<key>/,
and plots T2/T2C suites to STORE/media/breakthrough/. T2 requests are grouped by
<lane>/<tag minus -n1|-n2|-n4> + REG_ID and gated once all node counts are done.
Prints one line per newly gated item; state in STORE/internal/breakthrough/broker/gated.json.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PM = "/Users/ryanfujii/CS5470/worktrees/bt-base/project/scripts/breakthrough/pm"
BT = "/pscratch/sd/r/rmf253/moe-exp/bt"
STORE = Path("/Users/ryanfujii/Library/Application Support/Cursor/AgentStores/cursor_agent_stores/"
             "bc-baec365b-d8ce-4c77-a6b1-1e4544aac8b8/files")
BROKER_DIR = STORE / "internal/breakthrough/broker"
RESULTS = STORE / "internal/breakthrough/results.csv"
MEDIA = STORE / "media/breakthrough"
NOISE = BROKER_DIR / "noise_bands.csv"
RUNS = Path.home() / ".cache/bt-runs"
VENV_PY = Path.home() / ".cache/bt-venv/bin/python"
GATED = BROKER_DIR / "gated.json"


def pm(cmd: str) -> str:
    r = subprocess.run([PM, cmd], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"pm failed rc={r.returncode}: {r.stderr[-500:]}")
    return r.stdout


def parse_reqs(text: str) -> dict[str, dict[str, str]]:
    reqs, cur = {}, None
    for line in text.splitlines():
        if line.startswith("### "):
            cur = reqs.setdefault(line[4:].strip(), {})
        elif cur is not None and "=" in line:
            k, v = line.split("=", 1)
            cur[k] = v.replace("\\ ", " ").replace("\\'", "'").replace('\\"', '"').replace("\\,", ",").strip("'\"")
    return reqs


def fetch_rows(req: dict[str, str]) -> Path | None:
    jid = req.get("JOBID", "")
    dst = RUNS / f"{jid}.rows.csv"
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    exp = req.get("EXPORTS", "")
    m = re.search(r"BT_RUN_DIR=(\S+)", exp)
    run_dir = m.group(1).strip("'\"") if m else f"{BT}/broker/runs/{jid}"
    out = req.get("OUTFILE", "")
    txt = pm(f"cat {run_dir}/rows.csv 2>/dev/null || grep -E '^(ROW|FAIL),' {out} 2>/dev/null; true")
    if "ROW," not in txt and "FAIL," not in txt:
        return None
    RUNS.mkdir(parents=True, exist_ok=True)
    dst.write_text(txt)
    return dst


def variants_of(rows: Path) -> set[str]:
    return {ln.split(",")[1] for ln in rows.read_text().splitlines() if ln.startswith(("ROW,", "FAIL,"))}


def gate(inputs, key, cand, tier, req, jobs, keep=None, paper="PAPER", label=None, results=True):
    vs = set().union(*(variants_of(p) for p in inputs))
    keep = keep or ("KEEP" if "KEEP" in vs else "EPI47F")
    out = BROKER_DIR / "gate" / key
    cmd = [sys.executable, str(HERE / "bt_gate.py"), *map(str, inputs), "--cand", cand, "--keep", keep,
           "--paper", paper, "--tier", tier, "--reg", req.get("REG_ID", ""), "--lane", req.get("LANE", ""),
           "--jobs", jobs, "--label", label or req.get("CAND", cand), "--out", str(out)]
    if NOISE.exists():
        cmd += ["--noise", str(NOISE)]
    if results:
        cmd += ["--results", str(RESULTS)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return out, f"gate error: {r.stderr.strip()[-300:]}"
    s = json.loads((out / "summary.json").read_text())
    if tier in ("T2", "T2C", "BASE") and VENV_PY.exists():
        subprocess.run([str(VENV_PY), str(HERE / "bt_plot.py"), str(out), "--name", key.replace("/", "_"),
                        "--outdir", str(MEDIA)], capture_output=True, text=True)
    g = lambda x: f"{x:.4f}" if isinstance(x, float) and x == x else str(x)
    return out, (f"{s['verdict']} geo_vs_paper={g(s['geo_vs_paper'])} geo_vs_keep={g(s['geo_vs_keep'])} "
                 f"loo=[{g(s['loo_lo_vs_keep'])},{g(s['loo_hi_vs_keep'])}] err_max={g(s['err_max_all'])} "
                 f"reasons={'; '.join(s['reasons'])}")


def main() -> int:
    BROKER_DIR.mkdir(parents=True, exist_ok=True)
    gated = json.loads(GATED.read_text()) if GATED.exists() else {}
    reqs = parse_reqs(pm(f"cd {BT}/queue/done && for f in *.req; do echo \"### $f\"; cat \"$f\"; done 2>/dev/null; true"))
    t2_groups: dict[str, list[tuple[str, dict]]] = {}
    for name, req in sorted(reqs.items()):
        tier = req.get("TIER", "")
        if name in gated or tier not in ("T0", "T1", "T2", "T2C", "AA"):
            continue
        tag = req.get("TAG", name)
        if tier in ("T2", "T2C") and re.search(r"-n[124]$", tag):
            base = re.sub(r"-n[124]$", "", tag)
            t2_groups.setdefault(f"{req.get('LANE')}/{base}|{req.get('REG_ID')}|{tier}", []).append((name, req))
            continue
        rows = fetch_rows(req)
        jid = req.get("JOBID", "")
        if rows is None:
            gated[name] = f"no rows (state {req.get('STATE')})"
            print(f"{name} job={jid} {req.get('REG_ID')} {tier}: NO ROWS state={req.get('STATE')}")
            continue
        key = f"{req.get('LANE')}_{tag}"
        if tier == "AA":
            msgs = []
            vs = variants_of(rows)
            for a, b in (("EPI47F_B", "EPI47F"), ("PAPER_B", "PAPER")):
                if a in vs and b in vs:
                    _, m = gate([rows], f"{key}_{a}", a, "AA", req, jid, keep=b, results=False)
                    msgs.append(f"{a}vs{b}: {m}")
            if "EPI47F" in vs and "PAPER" in vs:
                _, m = gate([rows], f"{key}_base", "EPI47F", "BASE", req, jid, keep="EPI47F", label="EPI47F-base")
                msgs.append(f"base: {m}")
            msg = " || ".join(msgs)
        else:
            _, msg = gate([rows], key, "CAND" if "CAND" in variants_of(rows) else req.get("CAND", "CAND"),
                          tier, req, jid)
        gated[name] = msg
        print(f"{name} job={jid} {req.get('REG_ID')} {tier}: {msg}")

    for gkey, items in t2_groups.items():
        nodes = {re.search(r"-n([124])$", r.get("TAG", "")).group(1) for _, r in items}
        if nodes != {"1", "2", "4"}:
            continue
        rows = [fetch_rows(r) for _, r in items]
        jobs = ",".join(r.get("JOBID", "") for _, r in items)
        req = items[0][1]
        if any(p is None for p in rows):
            msg = "missing rows for some node count"
        else:
            vs = set().union(*(variants_of(p) for p in rows))
            cand = "CAND" if "CAND" in vs else ("EPI47F" if req.get("CAND") == "EPI47F" else req.get("CAND", "CAND"))
            tier = gkey.rsplit("|", 1)[1]
            key = gkey.split("|")[0].replace("/", "_") + ("_confirm" if tier == "T2C" else "")
            if cand == "EPI47F":
                _, msg = gate(rows, key, cand, "BASE", req, jobs, keep="EPI47F")
            else:
                _, msg = gate(rows, key, cand, tier, req, jobs)
        for name, _ in items:
            gated[name] = msg
        print(f"{gkey} jobs={jobs}: {msg}")
    GATED.write_text(json.dumps(gated, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
