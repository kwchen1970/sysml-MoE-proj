"""Diagnostic fixtures for the paired collector and analysis; no GPU data are generated."""
from contextlib import redirect_stdout
import io
import csv
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT/"project/analysis/scheduler"))
import summarize as analysis
import paired
import numpy as np


def make_fixture(directory, cfg, ng, seed):
    S,H,I,E,k = cfg
    ec = ((S+E-1)//E)*k
    rounded = ((ec+127)//128)*128
    for rank in range(ng):
        header = struct.pack("=11Q", 1,rank,ng,S,H,I,E,k,ec,rounded,seed)
        counts = struct.pack(f"={E}i", *([ec]*E))
        (directory/f"rank-{rank}.bin").write_bytes(header + counts + bytes(E*rounded*8))


def output(pair, v, case, graph, runs, profile, expected, first_error=0):
    S,H,I,E,k = paired.CASES[case]
    lines, errors = [], []
    for rank in range(pair["ngpu"]):
        # A and B are deliberately slowest on different ranks.
        ms = 2 + .1*(rank if v=="baseline" else 2.5-rank)
        values = [rank,"bf16",S,H,I,E,k,ms,100*first_error/(S*H),((S+E-1)//E)*k,
                  "NVIDIA A100-SXM4-40GB","sm_80","SingleNode","Gated",128,128,32,128,32,
                  128,2,108,216,0.08,0.008,graph,runs,runs,150.0]
        lines.append(", ".join(map(str, values)))
        bits = [int(v in ("tail", "tail-hotpair", "refill-guard")), 0, 0]
        lines += [",".join(map(str, ["SCHED_CONFIG",rank,*bits,int(profile),0,paired.TRIAL[v]])),
                  f"SCHED_CHECK,{rank},{first_error},0,{S*H}"]
        if profile:
            lines.append(f"SCHED_COUNTERS,{rank},21,42,42,30,{expected[rank]},98,98,39,55,1200,200,100,200,0,0")
        errors.append(f"[FlashMoE rank={rank}] selected_ordinal={rank} GPU=A100 UUID={rank:032x} PCI=0000:03:00.0")
    return "\n".join(lines), "\n".join(errors)


class Pipeline(unittest.TestCase):
    def test_controls_missing_ranks_profile_work_and_seed(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            p = paired.make_plan(["e16"],[4],["tail"],1,36)[0]
            cfg = paired.CASES["e16"]
            make_fixture(dest,cfg,4,p["seed"])
            _, expected = paired.route_info(dest,cfg,4,p["seed"])
            self.assertEqual(expected, [5184]*4)
            txt, err = output(p,"tail","e16",1,8,True,expected)
            data = paired.read_arm(txt,err,p,"tail",0,"profile",1,8,dest)
            changed = [dict(r) for r in data]
            changed[0]["gpu_uuid"] = "different"
            with self.assertRaisesRegex(ValueError,"changed controls"):
                paired.compare_controls(data,changed)
            for broken in (txt.replace("SCHED_CHECK,0,", "NO_CHECK,0,"),
                           txt.replace(",5184,98",",5183,98"),
                           txt.replace("SCHED_CONFIG,0,1","SCHED_CONFIG,0,0")):
                with self.assertRaises(ValueError):
                    paired.read_arm(broken,err,p,"tail",0,"profile",1,8,dest)
            with self.assertRaises(ValueError):
                paired.route_info(dest,cfg,4,p["seed"]+1)

    def test_tail_control_and_incremental_candidate(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            pair = paired.make_plan(["small"], [1], ["tail-hotpair"], 1, 36)[0]
            make_fixture(dest, paired.CASES["small"], 1, pair["seed"])
            for role, actual in (("baseline", "tail"), ("tail-hotpair", "tail-hotpair")):
                txt, err = output(pair, actual, "small", 2, 32, False, None)
                paired.read_arm(txt, err, pair, role, 0, "screen", 2, 32, dest, control="tail")
            txt, err = output(pair, "baseline", "small", 2, 32, False, None)
            with self.assertRaisesRegex(ValueError, "Binary flags"):
                paired.read_arm(txt, err, pair, "baseline", 0, "screen", 2, 32, dest, control="tail")

    def test_guarded_refill_counters_and_control(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            pair = paired.make_plan(["small"], [1], ["refill-guard"], 1, 37)[0]
            make_fixture(dest, paired.CASES["small"], 1, pair["seed"])
            _, expected = paired.route_info(dest, paired.CASES["small"], 1, pair["seed"])
            n = expected[0]
            for role, actual in (("baseline", "tail-hotpair"), ("refill-guard", "refill-guard")):
                txt, err = output(pair, actual, "small", 1, 8, True, expected)
                def read(probes, exchanges, claims):
                    data = txt.replace(",98,98,39,", f",{probes},{exchanges},{claims},")
                    return paired.read_arm(data, err, pair, role, 0, "profile", 1, 8, dest,
                                           control="tail-hotpair")
                read(n + 1, n + 1, n)
                if role == "baseline":
                    with self.assertRaises(ValueError):
                        read(n + 1, n, n)
                else:
                    read(n + 1, n, n)
                    for bad in ((n - 1, n, n), (n, n - 1, n), (n, n, n - 1)):
                        with self.assertRaises(ValueError):
                            read(*bad)

    def test_pairing_and_confirmation(self):
        plan = paired.make_plan(["e16","small"],[1,4],["tail","hotpair"],32,65)
        for c in ("e16","small"):
            for ng in (1,4):
                for v in ("tail","hotpair"):
                    arms = [p["order"][0] for p in plan if (p["case"],p["ngpu"],p["candidate"])==(c,ng,v)]
                    self.assertEqual(arms.count(v),16)
                    self.assertEqual(arms.count("baseline"),16)
        rows = [dict(a=5,b=4.5,order="AB" if i%2 else "BA",
                     a_first_errors=0,a_last_errors=0,b_first_errors=0,b_last_errors=0,
                     a_max_mismatch_pct=0,b_max_mismatch_pct=0) for i in range(32)]
        def analyze():
            return analysis.summarize_cell((1,"e16","tail"),rows,"confirm",1,np.random.default_rng(4))
        result = analyze()
        self.assertAlmostEqual(result["speedup"],5/4.5)
        self.assertAlmostEqual(result["reduction_pct_low"],10)
        self.assertEqual(result["interpretation"],"positive within allocation")
        rows[0].update(b_max_mismatch_pct=.01,b_last_errors=11)
        self.assertEqual(analyze()["interpretation"],"numerical check unresolved")

    def test_collector_through_plot_and_refuse_incomplete(self):
        # Mock only the external srun/GPU binaries. Real fixtures, parsers,
        # raw files, metadata validation, aggregation and plotting run end to end.
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            raw, report = root/"raw",root/"report"
            build = root/"build"
            for v in ("baseline","tail"):
                b = build/"release"/v
                b.mkdir(parents=True)
                (b/"testFlashMoE").write_text("test fixture")
                (b/"CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\n")
                args = ["nvcc","-O3"] + (["-DFLASHMOE_SCHED_SKIP_TAIL=1"] if v=="tail" else [])
                (b/"compile_commands.json").write_text(json.dumps([dict(
                    directory=str(b), file=str(ROOT/"csrc/tests/flashmoe.cu"), arguments=args)]))
            first_error = 0
            def launch(cmd, env, stdout, stderr, **kwargs):
                ng = int(cmd[2])
                variant = Path(cmd[3]).parent.name
                seed = int(env["FLASHMOE_AB_SEED"])
                route = Path(env.get("FLASHMOE_AB_ROUTE_WRITE", env.get("FLASHMOE_AB_ROUTE_READ")))
                if "FLASHMOE_AB_ROUTE_WRITE" in env:
                    make_fixture(route,paired.CASES["small"],ng,seed)
                text, err = output(dict(ngpu=ng),variant,"small",int(cmd[-3]),int(cmd[-1]),False,None,first_error)
                stdout.write(text)
                stderr.write(err)
            with mock.patch.dict(os.environ, {"SLURM_JOB_ID":"UNIT_TEST"}), \
                 mock.patch.object(paired,"diagnostic",return_value=0), \
                 mock.patch.object(paired.subprocess,"run",side_effect=launch), \
                 mock.patch.object(sys,"argv",["paired","screen","--cases","small","--gpus","4",
                                  "--variants","tail","--pairs","4","--output",str(raw),"--build-root",str(build)]), \
                 redirect_stdout(io.StringIO()):
                paired.main()
            with mock.patch.object(sys,"argv",["summary",str(raw),"--output",str(report)]), redirect_stdout(io.StringIO()):
                analysis.main()
            with (report/"summary.csv").open() as f:
                r, = csv.DictReader(f)
            self.assertEqual(int(r["pairs"]),4)
            self.assertAlmostEqual(float(r["baseline_mean_ms"]),2.3)
            self.assertAlmostEqual(float(r["candidate_mean_ms"]),2.25)
            self.assertTrue((report/"latency_comparison.pdf").stat().st_size>0)
            with (raw/"ranks.csv").open() as f:
                rows = list(csv.reader(f))
            with (raw/"ranks.csv").open("w",newline="") as f:
                csv.writer(f).writerows(rows[:-1])
            with self.assertRaisesRegex(ValueError,"Missing or duplicate rank"):
                analysis.read_study(raw)
            (raw/"complete.json").unlink()
            with self.assertRaises(FileNotFoundError):
                analysis.read_study(raw)

            first_error = 1
            bad = root/"mismatch-check"
            with mock.patch.dict(os.environ, {"SLURM_JOB_ID":"UNIT_TEST"}), \
                 mock.patch.object(paired,"diagnostic",return_value=0), \
                 mock.patch.object(paired.subprocess,"run",side_effect=launch), \
                 mock.patch.object(sys,"argv",["paired","check","--cases","small","--gpus","1",
                                  "--variants","tail","--output",str(bad),"--build-root",str(build)]), \
                 redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as failed:
                paired.main()
            self.assertEqual(failed.exception.code,1)
            meta, cells = analysis.read_study(bad)
            self.assertEqual(meta["mode"],"check")
            self.assertEqual(cells[(1,"small","tail")][0]["a_first_errors"],1)
            cache = build/"release/tail/CMakeCache.txt"
            with cache.open("a") as f:
                f.write("CMAKE_CUDA_FLAGS:STRING=--use_fast_math\n")
            self.assertNotEqual(paired.build_controls(build/"release/tail/testFlashMoE"),
                                paired.build_controls(build/"release/baseline/testFlashMoE"))


if __name__ == "__main__":
    unittest.main()
