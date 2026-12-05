import unittest,tempfile,subprocess,sys,csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'project/analysis/processor_bitmap'))
from numerics import inspect,bf16
CHECKS=ROOT/'project/results/processor_bitmap/local_checks'

class Analysis(unittest.TestCase):
    def test_snapshot_diagnostics(self):
        with tempfile.TemporaryDirectory(dir=CHECKS) as tmp:
            prefix=Path(tmp)/'validation.rank0'
            for label,v in [('reference',[1,0]),('initial',[1,.02]),('final',[1,0])]:
                data=np.array(v,dtype=np.float32);(data.view(np.uint32)>>16).astype('<u2').tofile(str(prefix)+f'.{label}.bf16')
            np.array([1,0],dtype='<f4').tofile(str(prefix)+'.combine_fp32.f32')
            np.array([1,3],dtype='<f4').tofile(str(prefix)+'.combine_sum_abs.f32')
            report=inspect(prefix,dict(S=1,H=2,rtol=.08,atol=.008))
            self.assertFalse(report['initial']['tolerance_pass']);self.assertTrue(report['final']['tolerance_pass'])
            self.assertEqual(report['initial']['near_zero_failures'],1)
    def test_plot_real_input_contract(self):
        # Synthetic fixtures live only in automatically deleted test directories.
        with tempfile.TemporaryDirectory(dir=CHECKS) as tmp:
            root=Path(tmp);rows=[]
            for e in (64,128):
                for variant in ('baseline','bitmap'):
                    for seed in (1,2):rows.append(dict(invocation=f'{e}-{variant}-{seed}',variant=variant,mode='perf',E=e,seed=seed,time_ms=(2 if variant=='baseline' else 1.5)+seed*.01))
            with (root/'measurements.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            (root/'validation.json').write_text(json.dumps(dict(reference_tolerance_pass=False,paired_tolerance_pass=True)))
            subprocess.run([sys.executable,str(ROOT/'project/analysis/processor_bitmap/analyze.py'),str(root),'--output',str(root/'figures')],check=True,capture_output=True)
            for name in ('latency','throughput','speedup'):
                for ext in ('png','pdf','svg'):self.assertTrue((root/'figures'/f'{name}.{ext}').exists())
            report=json.loads((root/'figures/validation.json').read_text());self.assertFalse(report['reference_tolerance_pass'])

if __name__=='__main__':unittest.main()
