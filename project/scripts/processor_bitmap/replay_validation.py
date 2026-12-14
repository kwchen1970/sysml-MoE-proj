"""Small exact-routing validation. No Slurm submission or tolerance override."""
import argparse,csv,hashlib,json,math,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'project/scripts/expert_granularity'))
from run import parse_output
sys.path.insert(0,str(ROOT/'project/analysis/processor_bitmap'))
from numerics import inspect,metrics,bf16
from replay import fixture,expert_report,semantic_tasks
from combine_orders import order_gate
sys.path.insert(0,str(ROOT/'project/analysis/scheduler_profiling'))
from analyze_causal import read,validate

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--experts',nargs='+',type=int,choices=[64,128],default=[64,128]);p.add_argument('--output',type=Path);p.add_argument('--criterion',choices=['original','bf16-order'],default='original',help='bf16-order requires explicit approval of the model-based criterion; original failures stay visible');a=p.parse_args()
 if not os.environ.get('SLURM_JOB_ID'):p.error('Requires an approved one-GPU Slurm allocation')
 os.chdir(ROOT);out=(a.output or ROOT/'project/results/processor_bitmap/replay'/('validation-'+os.environ['SLURM_JOB_ID'])).resolve();out.mkdir(parents=True,exist_ok=False)
 metadata=dict(job_id=os.environ['SLURM_JOB_ID'],account=os.environ.get('SLURM_JOB_ACCOUNT'),S=4096,H=2048,I=1408,k=6,bM=128,seed=3600,replay_preparation_timed=False,primary_performance_run=False,criterion=a.criterion)
 metadata['source_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for folder in ('csrc/include','csrc/tests') for path in (ROOT/folder).rglob('*') if path.is_file() and path.suffix in ('.cu','.cuh','.h')}
 (out/'metadata.json').write_text(json.dumps(metadata,indent=2));reports=[]
 for relative in metadata['source_sha256']:
  source=ROOT/relative;dest=out/'source'/relative;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(source.read_bytes())
 def run(variant,e,route,capture=False):
  mode='capture' if capture else variant;folder=out/f'E{e}-{mode}';folder.mkdir()
  binary=ROOT/f'csrc/cmake-build-bitmap-{variant}-causal/testFlashMoE'
  cache=(binary.parent/'CMakeCache.txt').read_text()
  if f'FLASHMOE_PROCESSOR_BITMAP:BOOL={"ON" if variant=="bitmap" else "OFF"}' not in cache or 'FLASHMOE_SCHED_TRACE:BOOL=ON' not in cache or 'FLASHMOE_TEST_BM:STRING=128' not in cache:raise ValueError('Wrong validation build')
  env=os.environ.copy()
  for key in list(env):
   if key.startswith('FLASHMOE_'):env.pop(key)
  env.update(FLASHMOE_SEED='3600',FLASHMOE_VALIDATION_PREFIX=str(folder/'validation'))
  env['FLASHMOE_ROUTING_CAPTURE' if capture else 'FLASHMOE_ROUTING_REPLAY']=str(route)
  if not capture:env.update(FLASHMOE_CAUSAL_PREFIX=str(folder/'causal-000'),FLASHMOE_EXPERT_SNAPSHOTS='1')
  cmd=['bash',str(ROOT/'project/scripts/expert_granularity/launch_single_node.sh'),'1',str(binary),'4096','2048','1408',str(e),'6','0','2','2']
  (folder/'command.json').write_text(json.dumps(dict(command=cmd,routing_mode=mode,route=str(route),binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())))
  print(f'E={e} {mode}',flush=True)
  r=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=180)
  (folder/'stdout.log').write_text(r.stdout);(folder/'stderr.log').write_text(r.stderr);r.check_returncode()
  row=parse_output(r.stdout,1,(4096,2048,1408,e,6))[0]
  if row['GPU']!='NVIDIA A100-SXM4-40GB' or int(row['bM'])!=128:raise ValueError('Wrong GPU/tiling')
  (folder/'measurement.json').write_text(json.dumps(row,indent=2))
  return folder
 for e in a.experts:
  route=out/f'routing-E{e}-seed3600.bin';capture=run('baseline',e,route,True);routing=fixture(route)
  record=dict(E=e,routing_sha256=hashlib.sha256(route.read_bytes()).hexdigest(),variants=[])
  folders=[run(v,e,route) for v in ('baseline','bitmap')]
  identities=[]
  for folder in folders:
   prefix=folder/'validation.rank0';meta=json.loads(Path(str(prefix)+'.metadata.json').read_text())
   numerics=inspect(prefix,meta);expert=expert_report(prefix,routing)
   events=read(folder/'causal-000.rank0.events.csv');counters=read(folder/'causal-000.rank0.counters.csv');tasks=validate(events)
   if any(c['dropped'] for c in counters):raise ValueError('Dropped events')
   semantic=semantic_tasks(events,routing);identities.append(semantic)
   ended=[ev['block'] for ev in events if ev['kind']=='processor_end'];blocks=int(json.loads((folder/'measurement.json').read_text())['blocks'])
   if sorted(ended)!=list(range(blocks-1)):raise ValueError('Missing/duplicate processor termination')
   starts=[dict(task_key=ev['task_key'],expert=ev['expert'],task_type=ev['task_type'],tile=ev['tile'],row_start=ev['row_start']) for ev in events if ev['kind']=='task_start']
   with (folder/'semantic-tasks.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(starts[0]));w.writeheader();w.writerows(starts)
   result=dict(variant=folder.name,task_lifecycles=len(tasks),semantic_tasks=len(semantic),dropped_events=0,termination_pass=True,numerics=numerics,experts=expert)
   (folder/'validation-report.json').write_text(json.dumps(result,indent=2));record['variants'].append(result)
  base,opt=folders
  for suffix in ('digests.csv','routing.csv','reference.bf16','combine_fp32.f32'):
   lhs=(base/f'validation.rank0.{suffix}').read_bytes()
   for other in (capture,opt):
    if lhs!=(other/f'validation.rank0.{suffix}').read_bytes():raise ValueError(f'Matched capture/replay validation differs: {suffix}')
  for folder in [capture,*folders]:
   audit=json.loads((folder/'validation.rank0.replay.json').read_text())
   if audit['payload_fnv1a64']!=routing['checksum']:raise ValueError('Routing payload identity mismatch')
  if identities[0]!=identities[1]:raise ValueError('Semantic task identities differ')
  record['inputs_routing_reference_and_tasks_match']=True
  record['direct_output_comparison']=metrics(bf16(opt/'validation.rank0.final.bf16'),bf16(base/'validation.rank0.final.bf16'))
  record['direct_expert_comparisons']=[]
  for expert,n in enumerate(routing['accepted']):
   for stage in ('gemm0','gemm1'):
    suffix=f'validation.rank0.actual_{stage}.expert{expert}.bf16'
    record['direct_expert_comparisons'].append(dict(expert=expert,stage=stage,**metrics(bf16(opt/suffix),bf16(base/suffix))))
  reference_ok=all(v['numerics'][stage]['tolerance_pass'] for v in record['variants'] for stage in ('initial','final'))
  experts_ok=all(v['experts']['all_expert_tolerance_pass'] for v in record['variants']) and all(x['tolerance_pass'] for x in record['direct_expert_comparisons'])
  record['original_reference_tolerance_pass']=reference_ok
  record['original_direct_tolerance_pass']=record['direct_output_comparison']['tolerance_pass']
  record['criterion']=a.criterion
  if a.criterion=='bf16-order':
   record['order_aware']=[order_gate(folder/'validation.rank0',routing) for folder in folders]
   record['correctness_pass']=experts_ok and all(v['experts']['all_expert_bitwise_equal'] for v in record['variants']) and all(x['bitwise_equal'] for x in record['direct_expert_comparisons']) and all(x['pass_exact_legal_orders'] for x in record['order_aware'])
  else:
   record['correctness_pass']=reference_ok and experts_ok and record['original_direct_tolerance_pass']
  record['interpretation']='Original tolerance results retained; selected order-aware acceptance is model-based and contingent on all structural/expert checks, not a claim of deterministic BF16 reference agreement.'
  reports.append(record)
  (out/'validation.json').write_text(json.dumps(dict(criterion=a.criterion,configurations=reports,correctness_pass=all(x['correctness_pass'] for x in reports),performance_run=False),indent=2))
  if not record['correctness_pass']:
   print(f'Correctness unresolved on identical replay. Diagnostics saved; no performance sweep: {out}',flush=True);return 2
 print(f'Replay validation passed: {out}',flush=True)

if __name__=='__main__':raise SystemExit(main() or 0)
