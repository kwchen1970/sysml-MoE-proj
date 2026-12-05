"""CPU-only occupancy regression tests; fixtures never enter research results."""
import csv
from pathlib import Path
import subprocess,sys,tempfile,unittest
ROOT=Path(__file__).resolve().parents[3]
ANALYSIS=ROOT/"project/analysis/tile_occupancy"
sys.path.insert(0,str(ANALYSIS))
from metrics import tile_metrics
from analyze import audit

def fixture():
    common=dict(run_id="test",invocation="0",ngpu=1,source_rank=0,S=256,H=2048,I=1408,
                E=2,k=1,EC=128,bM=128,bN0=128,bN1=128)
    return [dict(common,expert_id=0,raw_assignments=200),dict(common,expert_id=1,raw_assignments=56)]

class Tests(unittest.TestCase):
    def test_residual_tile(self):
        m=tile_metrics(192,192,128)
        self.assertEqual((m["full_tiles"],m["partial_tiles"],m["active_tile_slots"]),(1,1,256))
        self.assertEqual(m["unused_allocated_tiles"],0)
        m=tile_metrics(192,192,64)
        self.assertEqual((m["full_tiles"],m["partial_tiles"],m["active_tile_slots"]),(3,0,192))
    def test_empty_and_clipped(self):
        m=tile_metrics(0,192,128)
        self.assertEqual((m["row_tiles"],m["unused_allocated_tiles"]),(0,2))
        m=tile_metrics(250,192,128)
        self.assertEqual((m["accepted_assignments"],m["dropped_assignments"]),(192,58))
    def test_conservation_and_prediction(self):
        experts,tiles,summaries=audit(fixture())
        r=summaries[0]
        self.assertEqual((r["accepted_assignments"],r["dropped_assignments"]),(184,72))
        self.assertEqual(r["occupancy_pct"],71.875)
        self.assertEqual([r["predicted_"+k] for k in ("GEMM0","GEMM1","Combine")],[22,32,32])
        self.assertEqual([r["valid_rows"] for r in tiles],[128,56])
    def test_invalid_inputs(self):
        bad=fixture();bad[0]["raw_assignments"]=201
        with self.assertRaises(ValueError):audit(bad)
        with self.assertRaises(ValueError):audit(fixture()+fixture()[:1])
        with self.assertRaises(ValueError):audit(fixture()[:1])
        bad=fixture()
        for r in bad:r["ngpu"]=4
        with self.assertRaises(ValueError):audit(bad)
    def test_full_analysis_and_no_overwrite(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            folder=Path(folder);counts=folder/"counts.csv";rows=fixture()
            with counts.open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            tasks=folder/"tasks.csv"
            with tasks.open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=["run_id","invocation","ngpu","E","task_type","total_count"]);w.writeheader()
                for kind,count in enumerate((22,32,32)):
                    w.writerow(dict(run_id="test",invocation="0",ngpu=1,E=2,task_type=kind,total_count=count))
            out=folder/"out"
            cmd=[sys.executable,str(ANALYSIS/"analyze.py"),"--counts",str(counts),"--trace-tasks",str(tasks),"--output",str(out)]
            subprocess.run(cmd,check=True)
            for stem in ("valid_row_occupancy","capacity_clipping","partial_tiles","valid_rows_histogram"):
                for ext in ("png","pdf","svg"):self.assertTrue((out/(stem+"."+ext)).is_file())
            with (out/"task_count_validation.csv").open() as f:
                self.assertTrue(all(int(r["difference"])==0 for r in csv.DictReader(f)))
            result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            self.assertNotEqual(result.returncode,0)

if __name__=="__main__":unittest.main()
