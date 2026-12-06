"""Paired Slurm measurements using the existing FlashMoE benchmark and launcher."""
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
EXISTING = ROOT / "project/scripts/expert_granularity"
sys.path.insert(0, str(EXISTING))
from run import FIELDS, parse_output

CASES = {
    "e16": (4096, 2048, 1408, 16, 6), "e64": (4096, 2048, 1408, 64, 6),
    "e128": (4096, 2048, 1408, 128, 6), "small": (1024, 2048, 512, 16, 2),
    "s512": (512,2048,512,16,2), "s2048": (2048,2048,512,16,2),
    "long512": (4096,2048,512,16,2), "long1024": (4096,2048,1024,16,2),
    **{f"top2e{e}": (4096,2048,2048,e,2) for e in (32,64,128)},
    "top2": (4096, 2048, 2048, 16, 2),
}
TRIAL = {"baseline":0, "tail":0, "residual":1, "dispatch":2, "hotpair":3, "tail-hotpair":3, "scanexit":4, "early":5, "refill-guard":6}
VARIANTS = tuple(v for v in TRIAL if v != "baseline")
COUNTERS = "sweeps passes task_scans refills assigned probes exchanges claims head_loads cycles refill_cycles hist_cycles select_cycles empty_calls empty_windows".split()
PROTOCOL = {  # pairs, graph replays, nodes per graph (or eager iterations)
    "check": (1, 0, 4), "screen": (4, 2, 32), "confirm": (32, 8, 128), "profile": (2, 1, 8)
}
RAW = ("pair case ngpu candidate variant position seed gpu_uuid "
       "first_errors last_errors elements expected_tasks route_sha256").split() + FIELDS + COUNTERS


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_plan(cases, gpus, variants, pairs, seed):
    # Balance AB/BA within each cell, then shuffle whole adjacent pairs.
    rng = random.Random(seed)
    plan = []
    for case in cases:
        for ng in gpus:
            for v in variants:
                first = [bool(i % 2) for i in range(pairs)]
                rng.shuffle(first)
                for baseline_first in first:
                    order = ["baseline", v] if baseline_first else [v, "baseline"]
                    plan.append(dict(case=case, ngpu=ng, candidate=v, order=order,
                                     seed=rng.getrandbits(32)))
    rng.shuffle(plan)
    return [dict(pair=i, **entry) for i, entry in enumerate(plan)]


def tagged(stdout, tag, ranks, width):
    result = {}
    for line in stdout.splitlines():
        if not line.startswith(tag + ","):
            continue
        fields = [int(x) for x in line.split(",")[1:]]
        rank, values = fields[0], fields[1:]
        if rank in result or len(values) != width:
            raise ValueError("Malformed or duplicate " + tag)
        result[rank] = values
    if set(result) != set(range(ranks)):
        raise ValueError("Missing or unexpected ranks in " + tag)
    return result


def route_info(directory, cfg, ng, seed):
    S, H, I, E, k = cfg
    ec = ((S + E - 1) // E) * k
    rounded = ((ec + 127) // 128) * 128
    tiles, hashes = [], []
    for rank in range(ng):
        path = directory / f"rank-{rank}.bin"
        h = struct.Struct("=11Q")
        with path.open("rb") as f:
            if h.unpack(f.read(h.size)) != (1, rank, ng, S, H, I, E, k, ec, rounded, seed):
                raise ValueError("Unexpected routing fixture header")
            counts = struct.unpack(f"={E}i", f.read(4 * E))
        if path.stat().st_size != h.size + E * 4 + E * rounded * 8:
            raise ValueError("Incomplete routing fixture")
        if any(c < 0 or c > S for c in counts):
            raise ValueError("Impossible per-expert token count")
        tiles.append([(min(ec, c) + 127) // 128 for c in counts])
        hashes.append(digest(path))
    # Single-node expert ownership is contiguous. Each inbound row tile creates
    # I/bN0 GEMM0 and H/bN1 GEMM1 tasks. NVLINK_ONLY fuses combine into GEMM1.
    nlocal = E // ng
    expected = []
    for rank in range(ng):
        incoming = sum(sum(row[rank*nlocal:(rank+1)*nlocal]) for row in tiles)
        expected.append(incoming * (I // 128 + H // 128))
    return hashes, expected


def read_arm(stdout, stderr, pair, variant, position, mode, graph, runs, directory, control="baseline"):
    cfg, ng = CASES[pair["case"]], pair["ngpu"]
    rows = parse_output(stdout, ng, cfg)
    settings = tagged(stdout, "SCHED_CONFIG", ng, 6)
    checks = tagged(stdout, "SCHED_CHECK", ng, 3)
    profile = mode == "profile"
    counters = tagged(stdout, "SCHED_COUNTERS", ng, len(COUNTERS)) if profile else {}
    if not profile and "SCHED_COUNTERS," in stdout:
        raise ValueError("Counter build used in latency study")
    ids = re.findall(r"\[FlashMoE rank=(\d+)\] selected_ordinal=\d+ GPU=.*? UUID=([\da-fA-F]{32}) PCI=", stderr)
    ids = {int(rank): uuid for rank, uuid in ids}
    if set(ids) != set(range(ng)) or len(set(ids.values())) != ng:
        raise ValueError("Missing distinct GPU UUIDs")
    hashes, expected = route_info(directory, cfg, ng, pair["seed"])
    actual = control if variant == "baseline" else variant
    bits = [int(actual in ("tail","tail-hotpair","refill-guard")), 0, 0, int(profile), 0, TRIAL[actual]]
    results = []
    for r in rows:
        rank = int(r["rank"])
        first, last, elements = checks[rank]
        if settings[rank] != bits or min(first, last) < 0 or max(first, last) > elements or elements != cfg[0]*cfg[1]:
            raise ValueError("Binary flags or correctness metadata do not match the protocol")
        if (int(r["bM"]), int(r["bN0"]), int(r["bN1"]), int(r["graph_launches"]),
            int(r["runs"]), int(r["warmup"])) != (128, 128, 128, graph, runs, runs):
            raise ValueError("Timing or tile configuration differs from protocol")
        if (r["dtype"] != "bf16" or r["SM"] != "sm_80" or "A100" not in r["GPU"] or
                r["Topology"] != "SingleNode" or r["MLPType"] != "Gated" or
                int(r["EC"]) != ((cfg[0] + cfg[3] - 1) // cfg[3]) * cfg[4] or
                (float(r["rtol"]), float(r["atol"])) != (0.08, 0.008) or
                not math.isfinite(float(r["time_ms"])) or
                abs(float(r["error_pct"]) - 100*first/elements) > 0.00000051):
            raise ValueError("Workload, tolerances or reported error changed")
        c = dict(zip(COUNTERS, counters[rank])) if profile else {}
        if profile:
            if actual == "refill-guard":
                # Each task publishes one flag credit, including the final
                # credits collected by shutdown. Each exchange claims at most one.
                valid_claims = (c["claims"] == expected[rank] and
                                0 <= c["claims"] <= c["exchanges"] <= c["probes"])
            else:
                valid_claims = (c["exchanges"] == c["probes"] and
                                0 <= c["claims"] <= 32*c["exchanges"])
            if not valid_claims or c["assigned"] != expected[rank] or c["task_scans"] > c["passes"]:
                raise ValueError(f"Invalid scheduler counters or task count on rank {rank}: {c}, expected {expected[rank]}")
        results.append(dict(pair=pair["pair"], case=pair["case"], ngpu=ng, candidate=pair["candidate"],
                            variant=variant, position=position, seed=pair["seed"], gpu_uuid=ids[rank],
                            first_errors=first, last_errors=last, elements=elements,
                            route_sha256=hashes[rank], expected_tasks=expected[rank], **r, **c))
    return results


def compare_controls(first, second):
    by_rank = {r["rank"]: r for r in first}
    fixed = [k for k in FIELDS if k not in ("time_ms", "error_pct")]
    fixed += ["gpu_uuid", "route_sha256", "expected_tasks", "seed"]
    for r in second:
        unequal = [k for k in fixed if by_rank[r["rank"]][k] != r[k]]
        if unequal:
            raise ValueError(f"Pair {r['pair']} changed controls on rank {r['rank']}: {unequal}")


def diagnostic(command, path):
    p = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    path.write_text(p.stdout)
    return p.returncode


def build_controls(binary):
    build = binary.parent
    aliases = {str(build)}
    def normalize(value):
        for spelling in sorted(aliases, key=len, reverse=True):
            value = value.replace(spelling, "{BUILD}")
        return value
    cache = {}
    for line in (build/"CMakeCache.txt").read_text().splitlines():
        m = re.fullmatch(r"([A-Za-z0-9_]+):[^=]+=(.*)", line)
        if m and (m[1].startswith(("CMAKE_CUDA_FLAGS", "CMAKE_CXX_FLAGS", "CMAKE_EXE_LINKER_FLAGS")) or
                  m[1] in ("CMAKE_BUILD_TYPE","CMAKE_CUDA_COMPILER","CMAKE_CXX_COMPILER","CUDA_NUM_SMS",
                           "mathdx_DIR","NVSHMEM_DIR","FLASHMOE_PROJECT_TRACE","FLASHMOE_TEST_BM")):
            cache[m[1]] = normalize(m[2])
    if cache.get("CMAKE_BUILD_TYPE") != "Release":
        raise ValueError(f"Expected a Release build in {build}")
    db = json.loads((build/"compile_commands.json").read_text())
    commands = [c for c in db if Path(c["file"]).resolve() == (ROOT/"csrc/tests/flashmoe.cu").resolve()
                or Path(c["file"]).parts[-2:] == ("tests","flashmoe.cu")]
    if len(commands) != 1:
        raise ValueError(f"Expected one testFlashMoE compilation command in {build}")
    c = commands[0]
    aliases.add(c["directory"])
    tokens = c["arguments"] if "arguments" in c else shlex.split(c["command"])
    variants = {"-DFLASHMOE_SCHED_"+name+"=1" for name in ("SKIP_TAIL","EMPTY_VOTE","GUARDED_POLL")}
    def clean(tokens):
        return [normalize(t) for t in tokens if t not in variants and not t.startswith("-DFLASHMOE_AFFINITY_TRIAL=")]
    response_files = {}
    paths = []
    for i,token in enumerate(tokens):
        if token.startswith("@"):
            paths.append(token[1:])
        elif token in ("--options-file","-optf"):
            paths.extend(tokens[i+1].split(","))
        elif token.startswith(("--options-file=","-optf=")):
            paths.extend(token.split("=",1)[1].split(","))
    for name in paths:
        rsp = Path(c["directory"])/name
        response_files[normalize(name)] = clean(shlex.split(rsp.read_text())) if rsp.is_file() else "not retained by generator"
    # GNU Make retains these values even when NVCC reads a response file.
    make_flags = {}
    makefile = build/"CMakeFiles/testFlashMoE.dir/flags.make"
    if makefile.is_file():
        for line in makefile.read_text().splitlines():
            if line.startswith(("CUDA_DEFINES =","CUDA_INCLUDES =","CUDA_FLAGS =")):
                key, value = line.split("=", 1)
                make_flags[key.strip()] = clean(shlex.split(value))
    return dict(cache={k: normalize(v) for k,v in cache.items()}, command=clean(tokens),
                response_files=response_files, make_flags=make_flags)


def execute(a, out, plan, graph, runs):
    flavor = "profile" if a.mode == "profile" else "release"
    bins = {v: a.build_root.resolve()/flavor/(a.control if v == "baseline" else v)/"testFlashMoE" for v in ["baseline", *a.variants]}
    sources = [ROOT/"csrc/CMakeLists.txt", ROOT/"csrc/cmake/SchedulerOptions.cmake", *sorted((ROOT/"csrc/include").rglob("*.cuh")),
               *sorted((ROOT/"csrc/tests").glob("*.cuh")), ROOT/"csrc/tests/flashmoe.cu",
               ROOT/"csrc/tests/scheduler.cu", Path(__file__), EXISTING/"run.py",
               EXISTING/"launch_single_node.sh", Path(__file__).with_name("study.sbatch")]
    manifest = dict(mode=a.mode, control=a.control, order_seed=a.seed, graph_replays=graph, runs=runs,
                    gpu_time_unit="ms per forwardHost, including output reset for plural combine",
                    effective_warm_launches=(graph or 1)*runs, plan=plan,
                    sources={str(p.relative_to(ROOT)): digest(p) for p in sources},
                    binaries={v: dict(path=str(b), sha256=digest(b)) for v, b in bins.items()},
                    env={k: os.getenv(k) for k in ("SLURM_JOB_ID", "SLURM_JOB_NODELIST","LOADEDMODULES",
                         "NVSHMEM_HOME","NVSHMEM_REMOTE_TRANSPORT","MATHDX_ROOT","CUDA_HOME","SLURM_MPI_TYPE")})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    for v,b in bins.items():
        for name in ("CMakeCache.txt", "compile_commands.json"):
            (out/(v+"-"+name)).write_bytes((b.parent/name).read_bytes())
    controls = {v: build_controls(b) for v,b in bins.items()}
    (out/"build-controls.json").write_text(json.dumps(controls, indent=2))
    for v,c in controls.items():
        if c != controls["baseline"]:
            raise ValueError(f"{v} and baseline differ in CUDA build controls; see build-controls.json")
    diagnostic(["nvcc", "--version"], out/"nvcc.txt")
    failing_ranks = 0
    with (out/"ranks.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RAW)
        w.writeheader()
        for pair in plan:
            work = out / f"pair-{pair['pair']:04d}"
            route = work/"routing"
            route.mkdir(parents=True)
            cfg = CASES[pair["case"]]
            first = None
            for pos, v in enumerate(pair["order"]):
                name = str(pos) + "-" + v
                cmd = ["bash", str(EXISTING/"launch_single_node.sh"), str(pair["ngpu"]), str(bins[v]),
                       *map(str, (*cfg, graph, runs, runs))]
                env = os.environ.copy()
                for k in ("FLASHMOE_AB_ROUTE_WRITE", "FLASHMOE_AB_ROUTE_READ", "FLASHMOE_TRACE_PREFIX"):
                    env.pop(k, None)
                options = {"FLASHMOE_AB_SEED": str(pair["seed"]),
                           ("FLASHMOE_AB_ROUTE_READ" if pos else "FLASHMOE_AB_ROUTE_WRITE"): str(route)}
                (work/(name+"-command.json")).write_text(json.dumps(dict(argv=cmd, env=options), indent=2))
                diagnostic(["nvidia-smi", "--query-gpu=uuid,name,memory.total,pstate,clocks.sm,clocks.mem,temperature.gpu,driver_version",
                            "--format=csv"], work/(name+"-gpu.csv"))
                print(f"pair {pair['pair']+1}/{len(plan)} {pair['case']} {pair['ngpu']} GPU {v}", flush=True)
                stdout, stderr = work/(name+".out"), work/(name+".err")
                with stdout.open("x") as log, stderr.open("x") as err:
                    subprocess.run(cmd, env={**env, **options}, stdout=log, stderr=err, check=True, timeout=a.timeout)
                data = read_arm(stdout.read_text(), stderr.read_text(), pair, v, pos, a.mode, graph, runs, route, a.control)
                failing_ranks += sum(bool(r["first_errors"] or r["last_errors"]) for r in data)
                w.writerows(data)
                f.flush()
                if first is not None:
                    compare_controls(first, data)
                first = data
    (out/"complete.json").write_text(json.dumps(dict(pairs=len(plan))))
    if failing_ranks:
        print(f"Reference mismatch in {failing_ranks} rank-invocations. Raw measurements retained.", flush=True)
        if a.mode == "check":
            raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=PROTOCOL)
    p.add_argument("--control", choices=("baseline","tail","tail-hotpair"), default="baseline")
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=["tail"])
    p.add_argument("--cases", nargs="+", choices=CASES, default=["small","top2"])
    p.add_argument("--gpus", nargs="+", type=int, choices=(1, 4), default=[1])
    p.add_argument("--pairs", type=int)
    p.add_argument("--seed", type=int, help="Order/data seed. Defaults differ by stage")
    p.add_argument("--build-root", type=Path, default=Path(os.getenv("BUILD_ROOT", ROOT/"csrc/cmake-build-scheduler")))
    p.add_argument("--output", type=Path)
    p.add_argument("--timeout", type=int, default=300, help="Seconds per srun")
    a = p.parse_args()
    if a.control in a.variants: p.error("Candidate equals control")
    pairs, graph, runs = PROTOCOL[a.mode]
    pairs = pairs if a.pairs is None else a.pairs
    if pairs < 1 or (a.mode in ("screen", "confirm") and (pairs % 2 or pairs < 4)):
        p.error("Screen/confirm require an even number of pairs >=4; other counts must be positive")
    if any(len(set(x)) != len(x) for x in (a.variants, a.cases, a.gpus)):
        p.error("Duplicate variants, cases or device counts")
    if not os.environ.get("SLURM_JOB_ID"):
        p.error("Use inside a single-node Slurm GPU allocation")
    if a.seed is None:
        a.seed = {"check": 3600, "screen": 3610, "confirm": 3620, "profile": 3630}[a.mode]
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S")
    out = a.output or Path(os.environ["SCRATCH"])/"moe/scheduler"/f"{a.mode}-{os.environ['SLURM_JOB_ID']}-{stamp}"
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output {out}", flush=True)
    execute(a, out, make_plan(a.cases, a.gpus, a.variants, pairs, a.seed), graph, runs)


if __name__ == "__main__":
    main()
