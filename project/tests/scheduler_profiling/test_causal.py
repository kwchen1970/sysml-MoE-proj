import importlib.util
from pathlib import Path
import unittest
P=Path(__file__).resolve().parents[2]/'analysis/scheduler_profiling/analyze_causal.py'
spec=importlib.util.spec_from_file_location('causal',P);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def event(kind,begin,end=None,key=0,target=0):
    return dict(kind=kind,begin_ns=begin,end_ns=begin if end is None else end,task_key=key,count=1,stride=1,target=target,block=target)

def fixture(offset=0):
    return [event(k,a+offset,b+offset) for k,a,b in [('publish',10,12),('discover',13,13),('assign',20,22),('observe',24,24),('task_start',25,25),('task_end',30,30),('wait_begin',0,0),('wait_end',24,24)]]

class TestCausal(unittest.TestCase):
    def test_conservation(self):self.assertEqual(len(m.validate(fixture())),1)
    def test_missing(self):
        with self.assertRaises(ValueError):m.validate(fixture()[1:])
    def test_duplicate(self):
        with self.assertRaises(ValueError):m.validate(fixture()+[fixture()[0]])
    def test_reserved_not_idle(self):
        es=fixture();s,t=m.reconstruct(es,m.validate(es))
        self.assertEqual(t['reserved_handoff'],4)
        self.assertEqual(t['ready_and_idle_block_ns'],8)
        self.assertEqual(t['timestamp_ambiguous'],2)
        self.assertEqual(t['no_published_work'],10)
        self.assertEqual(t['poll_block_ns'],24)
    def test_uint64_offset(self):
        es=fixture(2**60);_,t=m.reconstruct(es,m.validate(es))
        self.assertEqual(t['ready_and_idle_block_ns'],8)
    def test_target_mismatch(self):
        es=fixture();es[3]['target']=1
        with self.assertRaises(ValueError):m.validate(es)
    def test_unclosed_wait(self):
        es=fixture()[:-1]
        with self.assertRaises(ValueError):m.reconstruct(es,m.validate(es))

if __name__=='__main__':unittest.main()

class TestExport(unittest.TestCase):
    def test_cli_pipeline(self):
        import tempfile,csv,subprocess,sys,json
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);stem=root/'causal-000.rank0'
            es=fixture()
            es.append(event('processor_end',31))
            os=event('actor_begin',0,target=1);os.update(block=1,thread=0,sm=1,writer=1);es.append(os)
            for e in es:
                for k,v in dict(rank=0,ngpu=1,E=64,k=6,writer=0,thread=0,sm=0,task_type=0,peer=0,off_node=0).items():e.setdefault(k,v)
            def write(suffix,rows):
                with Path(str(stem)+suffix).open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            write('.events.csv',es)
            write('.counters.csv',[dict(rank=0,ngpu=1,E=64,k=6,writer=1,block=1,thread=0,category=c,checks=2,successes=1,scan_lane_ns=3,dropped=0) for c in (0,1)])
            write('.probe.csv',[dict(rank=0,ngpu=1,E=64,k=6,off_before_ms=1,on_ms=1.1,off_after_ms=1,mismatch_before_pct=0,mismatch_after_pct=0,mismatch_on_pct=0,dropped=0)])
            subprocess.run([sys.executable,str(P),str(root),'--output',str(root/'out')],check=True,capture_output=True)
            self.assertTrue(json.loads((root/'out/validation.json').read_text())['numerical_correctness_pass'])
            self.assertTrue((root/'out/causal-000.rank0.perfetto.json').exists())
            self.assertTrue((root/'out/waiting_causes.png').exists())
