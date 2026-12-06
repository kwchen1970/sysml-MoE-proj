"""Controlled performance only after a passing exact-routing validation report."""
import argparse,csv,hashlib,json,os,random,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'project/scripts/expert_granularity'))
from run import parse_output
sys.path.insert(0,str(ROOT/'project/analysis/processor_bitmap'))
from numerics import inspect,metrics,bf16
from replay import fixture,expert_report
from combine_orders import order_gate

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path);p.add_argument('--repetitions',type=int,default=2);p.add_argument('--profile',action='store_true');p.add_argument('--criterion',choices=['original','bf16-order'],default='original');a=p.parse_args()
 if not os.environ.get('SLURM_JOB_ID'):p.error('Approved GPU allocation required')
 if a.repetitions<2:p.error('Two or more repetitions required')
 passed=json.loads((a.validation/'validation.json').read_text())
 if passed.get('criterion','original')!=a.criterion:p.error('Explicit criterion must match the approved validation report')
 if not passed['correctness_pass'] or {r['E'] for r in passed['configurations']}!={64,128}:p.error('Both E64/E128 must pass exact-routing expert/output/task validation first')
 validation_meta=json.loads((a.validation/'metadata.json').read_text())
 for relative,digest in validation_meta['source_sha256'].items():
  if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=digest:raise ValueError('C++ source changed since correctness validation; revalidate before timing')
 os.chdir(ROOT);out=(a.output or ROOT/'project/results/processor_bitmap/replay'/('performance-'+os.environ['SLURM_JOB_ID'])).resolve();out.mkdir(parents=True,exist_ok=False)
 bins={}
 for mode in ('perf','profile') if a.profile else ('perf',):
  flags=[]
  for v in ('baseline','bitmap'):
   b=ROOT/f'csrc/cmake-build-bitmap-{v}-{mode}/testFlashMoE';cache=(b.parent/'CMakeCache.txt').read_text()
   for key,val in [('FLASHMOE_PROCESSOR_BITMAP',v=='bitmap'),('FLASHMOE_SELECTION_PROFILE',mode=='profile'),('FLASHMOE_PROJECT_TRACE',False),('FLASHMOE_SCHED_TRACE',False)]:
    if f'{key}:BOOL={"ON" if val else "OFF"}' not in cache:raise ValueError('Wrong primary/profile build flags')
   if 'FLASHMOE_TEST_BM:STRING=128' not in cache:raise ValueError('Wrong tile height')
   if b.stat().st_mtime<max((ROOT/name).stat().st_mtime for name in ('csrc/tests/flashmoe.cu','csrc/tests/routing_replay_host.cuh','csrc/tests/bitmap_experiment_host.cuh')):raise ValueError('Stale binary predates replay implementation')
   f=(b.parent/'CMakeFiles/testFlashMoE.dir/flags.make').read_text();flags.append(next(x for x in f.splitlines() if x.startswith('CUDA_FLAGS =')))
   bins[v,mode]=b
  if len(set(flags))!=1:raise ValueError('Compiler optimization flags differ')
 (out/'metadata.json').write_text(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],S=4096,H=2048,I=1408,E=[64,128],k=6,bM=128,repetitions=a.repetitions,account=os.environ.get('SLURM_JOB_ACCOUNT'),validation=str(a.validation.resolve()),replay_preparation_in_timing=False,gate_in_timing=False,criterion=a.criterion,measurement_scope='dispatch/expert/combine layer only',binary_sha256={f'{v}-{m}':hashlib.sha256(b.read_bytes()).hexdigest() for (v,m),b in bins.items()}),indent=2))
 rows=[];reports=[];pair_reports=[];serial=0;routes={}
 def launch(v,mode,e,seed,rep,capture=False):
  nonlocal serial
  folder=out/f'{serial:03d}-{v}-{mode}-E{e}-seed{seed}';serial+=1;folder.mkdir()
  route=routes[e,seed];env=os.environ.copy()
  for key in list(env):
   if key.startswith('FLASHMOE_'):env.pop(key)
  env.update(FLASHMOE_SEED=str(seed),FLASHMOE_VALIDATION_PREFIX=str(folder/'validation'))
  if a.criterion=='bf16-order':env['FLASHMOE_EXPERT_SNAPSHOTS']='1'
  env['FLASHMOE_ROUTING_CAPTURE' if capture else 'FLASHMOE_ROUTING_REPLAY']=str(route)
  if mode=='profile':env['FLASHMOE_SELECTION_PREFIX']=str(folder/'selection')
  settings=['0','0','1'] if capture else (['8','128','128'] if mode=='perf' else ['0','128','2'])
  cmd=['bash',str(ROOT/'project/scripts/expert_granularity/launch_single_node.sh'),'1',str(bins[v,mode]),'4096','2048','1408',str(e),'6',*settings]
  (folder/'command.json').write_text(json.dumps(dict(command=cmd,seed=seed,routing=str(route),capture=capture)))
  r=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=180)
  (folder/'stdout.log').write_text(r.stdout);(folder/'stderr.log').write_text(r.stderr);r.check_returncode()
  row=parse_output(r.stdout,1,(4096,2048,1408,e,6))[0]
  if row['GPU']!='NVIDIA A100-SXM4-40GB' or int(row['bM'])!=128:raise ValueError('Wrong GPU/tiling')
  prefix=folder/'validation.rank0';meta=json.loads(Path(str(prefix)+'.metadata.json').read_text());num=inspect(prefix,meta)
  (folder/'numerics.json').write_text(json.dumps(num,indent=2))
  okay=all(value['tolerance_pass'] for key,value in num.items() if key!='reference_diagnostics')
  original_ok=okay
  if a.criterion=='bf16-order':
   route_info=fixture(route);expert=expert_report(prefix,route_info);orders=order_gate(prefix,route_info)
   (folder/'order-aware-validation.json').write_text(json.dumps(dict(experts=expert,orders=orders),indent=2))
   okay=expert['all_expert_bitwise_equal'] and expert['all_expert_tolerance_pass'] and orders['pass_exact_legal_orders']
  reports.append(dict(invocation=folder.name,original_tolerance_pass=original_ok,selected_criterion_pass=okay))
  if not capture:
   rows.append(dict(invocation=folder.name,variant=v,mode=mode,seed=seed,repetition=rep,**row))
   with (out/'measurements.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  return folder,okay
 def write_gate(ok,complete=False):
  (out/'validation.json').write_text(json.dumps(dict(criterion=a.criterion,selected_criterion_pass=ok,reference_tolerance_pass=all(r['original_tolerance_pass'] for r in reports),paired_tolerance_pass=(all(x['tolerance_pass'] for x in pair_reports) if pair_reports else None),performance_complete=complete,per_invocation=reports,overhead_requires_review=True),indent=2))
 jobs=[(rep,e) for rep in range(a.repetitions) for e in (64,128)];random.Random(36).shuffle(jobs)
 for rep,e in jobs:
  seed=3600 if a.criterion=='bf16-order' else 3600+rep;routes[e,seed]=out/f'routing-E{e}-seed{seed}.bin'
  if rep==0 or a.criterion=='bf16-order':
   src=a.validation/f'routing-E{e}-seed{seed}.bin';routes[e,seed].write_bytes(src.read_bytes());routing=fixture(routes[e,seed])
  else:
   cap,okay=launch('baseline','perf',e,seed,rep,True)
   if not okay:write_gate(False);print('New seed correctness failed during capture; stopping.');return 2
   routing=fixture(routes[e,seed])
  variants=('baseline','bitmap') if rep%2==0 else ('bitmap','baseline');folders={}
  for v in variants:
   folders[v],okay=launch(v,'perf',e,seed,rep)
   if not okay:write_gate(False);print('Replayed output correctness failed; stopping.');return 2
  for suffix in ('digests.csv','routing.csv','reference.bf16'):
   if (folders['baseline']/f'validation.rank0.{suffix}').read_bytes()!=(folders['bitmap']/f'validation.rank0.{suffix}').read_bytes():write_gate(False);raise ValueError('Matched replay state differs')
  pair=metrics(bf16(folders['bitmap']/'validation.rank0.final.bf16'),bf16(folders['baseline']/'validation.rank0.final.bf16'))
  pair_reports.append(pair)
  (out/f'pair-E{e}-rep{rep}.json').write_text(json.dumps(pair,indent=2))
  if a.criterion=='original' and not pair['tolerance_pass']:write_gate(False);print('Direct scheduler output comparison failed; stopping.');return 2
  write_gate(True)
 if a.profile:
  for e in (64,128):
   for v in ('baseline','bitmap'):
    folder,okay=launch(v,'profile',e,3600,0)
    if not okay:write_gate(False);print('Profile output correctness failed; stopping.');return 2
 write_gate(True,complete=True);print(f'Matched replay performance outputs: {out}',flush=True)

if __name__=='__main__':raise SystemExit(main() or 0)
