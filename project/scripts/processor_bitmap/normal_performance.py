"""Separate gate-inclusive normal-routing experiment, after replay correctness."""
import argparse,json,os,subprocess,sys,csv,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'project/analysis/processor_bitmap'))
from numerics import bf16,metrics

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path);p.add_argument('--repetitions',type=int,default=2);a=p.parse_args()
 gate=json.loads((a.validation/'validation.json').read_text())
 if gate.get('criterion','original')!='original':p.error('Order-aware performance gate needs separate review; do not reuse the original-tolerance timing runner')
 if not gate['correctness_pass'] or {r['E'] for r in gate['configurations']}!={64,128}:p.error('Passing E64/E128 replay validation required')
 if not os.environ.get('SLURM_JOB_ID'):p.error('Approved one-GPU allocation required')
 if a.repetitions<2:p.error('Two or more repetitions required')
 validation_meta=json.loads((a.validation/'metadata.json').read_text())
 for relative,digest in validation_meta['source_sha256'].items():
  if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=digest:raise ValueError('C++ source changed since correctness validation; revalidate before timing')
 out=(a.output or ROOT/'project/results/processor_bitmap/replay'/('normal-'+os.environ['SLURM_JOB_ID'])).resolve();out.mkdir(parents=True,exist_ok=False)
 flags=[]
 for v in ('baseline','bitmap'):
  binary=ROOT/f'csrc/cmake-build-bitmap-{v}-perf/testFlashMoE';cache=(binary.parent/'CMakeCache.txt').read_text()
  for flag in ('FLASHMOE_PROJECT_TRACE','FLASHMOE_SCHED_TRACE','FLASHMOE_SELECTION_PROFILE'):
   if f'{flag}:BOOL=OFF' not in cache:raise ValueError('Instrumentation must be compiled out')
  if f'FLASHMOE_PROCESSOR_BITMAP:BOOL={"ON" if v=="bitmap" else "OFF"}' not in cache or 'FLASHMOE_TEST_BM:STRING=128' not in cache:raise ValueError('Wrong variant/tiles')
  if binary.stat().st_mtime<(ROOT/'csrc/tests/flashmoe.cu').stat().st_mtime:raise ValueError('Stale normal-routing binary')
  flags.append(next(x for x in (binary.parent/'CMakeFiles/testFlashMoE.dir/flags.make').read_text().splitlines() if x.startswith('CUDA_FLAGS =')))
 if len(set(flags))!=1:raise ValueError('Different compiler optimization settings')
 (out/'metadata.json').write_text(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],validation=str(a.validation.resolve()),S=4096,H=2048,I=1408,E=[64,128],k=6,bM=128,repetitions=a.repetitions,gate_included=True,routing_replay=False,scope='gate+dispatch+expert+combine; independent admission per run',not_a_matched_routing_comparison=True),indent=2))
 rows=[]
 for rep in range(a.repetitions):
  for e in (64,128):
   for v in (('baseline','bitmap') if rep%2==0 else ('bitmap','baseline')):
    folder=out/f'{v}-E{e}-rep{rep}';folder.mkdir();binary=ROOT/f'csrc/cmake-build-bitmap-{v}-perf/testFlashMoE'
    env=os.environ.copy()
    for key in list(env):
     if key.startswith('FLASHMOE_'):env.pop(key)
    env.update(FLASHMOE_SEED=str(3600+rep),FLASHMOE_VALIDATION_PREFIX=str(folder/'validation'),FLASHMOE_NORMAL_E2E_PREFIX=str(folder/'normal'))
    cmd=['bash',str(ROOT/'project/scripts/expert_granularity/launch_single_node.sh'),'1',str(binary),'4096','2048','1408',str(e),'6','0','128','128']
    (folder/'command.json').write_text(json.dumps(dict(command=cmd,binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),seed=3600+rep)))
    r=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=180)
    (folder/'stdout.log').write_text(r.stdout);(folder/'stderr.log').write_text(r.stderr);r.check_returncode()
    result=json.loads((folder/'normal.json').read_text())
    check=metrics(bf16(folder/'validation.rank0.normal_e2e_output.bf16'),bf16(folder/'validation.rank0.normal_e2e_reference.bf16'))
    (folder/'normal-numerics.json').write_text(json.dumps(check,indent=2))
    rows.append(dict(variant=v,E=e,repetition=rep,**result,correctness_pass=check['tolerance_pass']))
    with (out/'normal-measurements.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    if not check['tolerance_pass'] or result['error_pct']!=0:
     print('Normal-routing correctness unresolved; stopping without performance claims.');return 2
 print(f'Normal gate-inclusive outputs: {out}')

if __name__=='__main__':raise SystemExit(main() or 0)
