import unittest,tempfile,struct,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'project/analysis/processor_bitmap'))
from replay import fixture,round_bf16,semantic_tasks,expert_report,MAGIC
CHECKS=ROOT/'project/results/processor_bitmap/local_checks'

def payload(counts=(3,1),mutate=None):
    table=np.zeros((2,128),dtype=[('token','<u4'),('weight','<f4')])
    table[0,0]=(2,.25);table[0,1]=(0,.75);table[1,0]=(3,.5)
    if mutate:mutate(table)
    data=np.array(counts,dtype='<i4').tobytes()+table.tobytes()
    h=14695981039346656037
    for v in data:h=((h^v)*1099511628211)&((1<<64)-1)
    header=struct.pack('<17Q',MAGIC,1,4,128,128,2,1,2,128,128,1,0,3600,8,2,800,h)
    return header+data

class Replay(unittest.TestCase):
    def read(self,data):
        with tempfile.TemporaryDirectory(dir=CHECKS) as tmp:
            path=Path(tmp)/'fixture.bin';path.write_bytes(data);return fixture(path)
    def test_preserves_clipping_and_slot_order(self):
        r=self.read(payload());self.assertEqual(r['counts'].tolist(),[3,1]);self.assertEqual(r['accepted'].tolist(),[2,1]);self.assertEqual(r['slots'][0,:2]['token'].tolist(),[2,0])
        self.assertEqual(r['slots'][0,1]['weight'],.75)
    def test_checksum(self):
        data=bytearray(payload());data[-1]^=1
        with self.assertRaisesRegex(ValueError,'checksum'):self.read(data)
    def test_truncated(self):
        with self.assertRaises(ValueError):self.read(payload()[:-1])
    def test_extra_data(self):
        with self.assertRaises(ValueError):self.read(payload()+b'X')
    def test_duplicate_per_expert(self):
        def mutate(t):t[0,1]['token']=2
        with self.assertRaises(ValueError):self.read(payload(mutate=mutate))
    def test_padding(self):
        def mutate(t):t[0,127]['token']=1
        with self.assertRaises(ValueError):self.read(payload(mutate=mutate))
    def test_raw_count_conservation(self):
        with self.assertRaises(ValueError):self.read(payload(counts=(2,1)))
    def test_topk_admission(self):
        def mutate(t):t[1,0]['token']=2
        with self.assertRaisesRegex(ValueError,'top-k'):self.read(payload(mutate=mutate))
    def test_semantic_task_set(self):
        r=self.read(payload());events=[dict(kind='task_start',task_type=k,expert=e,tile=0,row_start=0) for e in range(2) for k in range(3)]
        self.assertEqual(len(semantic_tasks(events,r)),6)
        with self.assertRaises(ValueError):semantic_tasks(events[:-1],r)
        with self.assertRaises(ValueError):semantic_tasks(events+[events[0]],r)
    def test_bf16_round_to_even(self):
        # Adjacent BF16 values 1 and 1+1/128; exact midpoint rounds to even 1.
        a=np.array([1+1/256,1+3/256],dtype=np.float32)
        np.testing.assert_array_equal(round_bf16(a),np.array([1,1+2/128],dtype=np.float32))
    def test_expert_and_fixed_combine_diagnostics(self):
        r=self.read(payload())
        with tempfile.TemporaryDirectory(dir=CHECKS) as tmp:
            prefix=Path(tmp)/'validation.rank0'
            def write(label,values):
                bits=round_bf16(np.asarray(values,dtype=np.float32)).view(np.uint32)
                (bits>>16).astype('<u2').tofile(str(prefix)+'.'+label+'.bf16')
            for e,n in enumerate(r['accepted']):
                for stage in ('gemm0','gemm1'):
                    for name in ('actual','reference'):write(f'{name}_{stage}.expert{e}',np.full(int(n)*128,2,dtype=np.float32))
            result=np.zeros((4,128),dtype=np.float32);result[2]=.5;result[0]=1.5;result[3]=1
            write('reference',result);write('initial',result)
            d=expert_report(prefix,r);self.assertTrue(d['all_expert_bitwise_equal']);self.assertTrue(d['fixed_order_combine_of_actual_gemm1_vs_reference']['tolerance_pass'])

class PerformanceGate(unittest.TestCase):
    def test_failed_validation_cannot_launch_performance(self):
        import json,subprocess,os
        with tempfile.TemporaryDirectory(dir=CHECKS) as tmp:
            root=Path(tmp);(root/'validation.json').write_text(json.dumps(dict(correctness_pass=False,configurations=[])))
            env=os.environ.copy();env['SLURM_JOB_ID']='CPU_GATE_TEST'
            for name in ('replay_performance.py','normal_performance.py'):
                result=subprocess.run([sys.executable,str(ROOT/'project/scripts/processor_bitmap'/name),'--validation',str(root),'--output',str(root/'forbidden')],env=env,capture_output=True,text=True,timeout=30)
                self.assertNotEqual(result.returncode,0);self.assertFalse((root/'forbidden').exists())
    def test_source_change_invalidates_old_validation(self):
        import json,subprocess,os
        with tempfile.TemporaryDirectory(dir=CHECKS) as tmp:
            root=Path(tmp)
            (root/'validation.json').write_text(json.dumps(dict(correctness_pass=True,configurations=[dict(E=64),dict(E=128)])))
            (root/'metadata.json').write_text(json.dumps(dict(source_sha256={'csrc/tests/flashmoe.cu':'invalid-hash'})))
            env=os.environ.copy();env['SLURM_JOB_ID']='CPU_GATE_TEST'
            result=subprocess.run([sys.executable,str(ROOT/'project/scripts/processor_bitmap/replay_performance.py'),'--validation',str(root),'--output',str(root/'forbidden')],env=env,capture_output=True,text=True,timeout=30)
            self.assertNotEqual(result.returncode,0);self.assertIn('source changed',result.stderr);self.assertFalse((root/'forbidden').exists())

if __name__=='__main__':unittest.main()
