"""Controlled performance only after a passing exact-routing validation report."""
import argparse,csv,hashlib,json,os,random,subprocess,sys,time,shutil,errno
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'project/scripts/expert_granularity'))
from run import parse_output
sys.path.insert(0,str(ROOT/'project/analysis/processor_bitmap'))
from numerics import inspect,metrics,bf16
from replay import fixture,expert_report
from combine_orders import order_gate
from quota_preflight import read_report

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prior-profile');p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path);p.add_argument('--repetitions',type=int,default=8);p.add_argument('--phase',choices=['primary','profiling'],required=True);p.add_argument('--raw-root',type=Path);p.add_argument('--budget-seconds',type=int,default=1590);p.add_argument('--criterion',choices=['original','bf16-order'],default='original');a=p.parse_args()
 if not os.environ.get('SLURM_JOB_ID'):p.error('Approved GPU allocation required')
 if a.repetitions<2:p.error('Two or more matched repetitions required')
 if a.prior_profile:
  prior=ROOT/'project/results/processor_bitmap/replay'/('followup-profiling-'+a.prior_profile)
  status=json.loads((prior/'continuation-status.json').read_text())
  gate=prior/'validation.json'
  if gate.exists() and not json.loads(gate.read_text())['selected_criterion_pass']:
   p.error('Profiling detected a correctness failure; primary experiment blocked')
  if status['outcome'] not in ('completed','storage_failure'):
   p.error('Unexplained profiling failure; primary experiment blocked')
 started=time.monotonic()
 passed=json.loads((a.validation/'validation.json').read_text())
 if passed.get('criterion','original')!=a.criterion:p.error('Explicit criterion must match the approved validation report')
 if not passed['correctness_pass'] or {r['E'] for r in passed['configurations']}!={64,128}:p.error('Both E64/E128 must pass exact-routing expert/output/task validation first')
 validation_meta=json.loads((a.validation/'metadata.json').read_text())
 for relative,digest in validation_meta['source_sha256'].items():
  if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=digest:raise ValueError('C++ source changed since correctness validation; revalidate before timing')
 os.chdir(ROOT);out=(a.output or ROOT/'project/results/processor_bitmap/replay'/('followup-'+a.phase+'-'+os.environ['SLURM_JOB_ID'])).resolve();out.mkdir(parents=True,exist_ok=False)
 rawroot=(a.raw_root or Path(os.environ['SCRATCH'])/'moe/processor_bitmap'/out.name).resolve();rawroot.mkdir(parents=True,exist_ok=False)
 if shutil.disk_usage(rawroot).free<30*1024**3:raise ValueError('Need 30 GiB available scratch filesystem space; also verify user quota')
 quota=read_report(os.environ['QUOTA_REPORT']);(out/'storage-preflight.txt').write_text(quota)
 shutil.copy2(os.environ['QUOTA_REPORT'],out/'quota-preflight.json')
 print(quota,flush=True)
 import re
 def gib(text):
  match=re.fullmatch(r'([0-9.]+)([KMGT]iB)',text);return float(match[1])*{'KiB':2**-20,'MiB':2**-10,'GiB':1,'TiB':1024}[match[2]]
 checked=set()
 for line in quota.splitlines():
  parts=[x.strip() for x in line.split('|')]
  if len(parts)>4 and parts[1] in ('home','pscratch'):
   free=gib(parts[3])-gib(parts[2]);needed=.25 if parts[1]=='home' else 30
   if free<needed:raise ValueError(f'Insufficient {parts[1]} quota: need {needed} GiB free')
   checked.add(parts[1])
 if checked!={'home','pscratch'}:raise ValueError('Cannot verify storage quota; stop before GPU launches')
 bins={}
 for mode in (('perf',) if a.phase=='primary' else ('profile',)):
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
 (out/'metadata.json').write_text(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],S=4096,H=2048,I=1408,E=[64,128],k=6,bM=128,repetitions=a.repetitions,phase=a.phase,raw_root=str(rawroot),budget_seconds=a.budget_seconds,account=os.environ.get('SLURM_JOB_ACCOUNT'),validation=str(a.validation.resolve()),replay_preparation_in_timing=False,gate_in_timing=False,criterion=a.criterion,measurement_scope='dispatch/expert/combine layer only',binary_sha256={f'{v}-{m}':hashlib.sha256(b.read_bytes()).hexdigest() for (v,m),b in bins.items()}),indent=2))
 rows=[];reports=[];pair_reports=[];serial=0;routes={}
 def launch(v,mode,e,seed,rep,capture=False):
  nonlocal serial
  folder=out/f'{serial:03d}-{v}-{mode}-E{e}-seed{seed}';serial+=1;folder.mkdir()
  rawfolder=rawroot/folder.name;rawfolder.mkdir()
  route=routes[e,seed];env=os.environ.copy()
  for key in list(env):
   if key.startswith('FLASHMOE_'):env.pop(key)
  env.update(FLASHMOE_SEED=str(seed),FLASHMOE_VALIDATION_PREFIX=str(rawfolder/'validation'))
  if a.criterion=='bf16-order':env['FLASHMOE_EXPERT_SNAPSHOTS']='1'
  env['FLASHMOE_ROUTING_CAPTURE' if capture else 'FLASHMOE_ROUTING_REPLAY']=str(route)
  if mode=='profile':env['FLASHMOE_SELECTION_PREFIX']=str(rawfolder/'selection')
  settings=['0','0','1'] if capture else (['8','128','128'] if mode=='perf' else ['0','128','2'])
  cmd=['bash',str(ROOT/'project/scripts/expert_granularity/launch_single_node.sh'),'1',str(bins[v,mode]),'4096','2048','1408',str(e),'6',*settings]
  (folder/'command.json').write_text(json.dumps(dict(command=cmd,seed=seed,routing=str(route),capture=capture)))
  r=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=180)
  (folder/'stdout.log').write_text(r.stdout);(folder/'stderr.log').write_text(r.stderr)
  # Keep all small reports/CSV metadata in final_proj; raw arrays stay on scratch.
  for artifact in rawfolder.iterdir():
   target=folder/artifact.name
   if artifact.suffix in ('.bf16','.f32'):target.symlink_to(artifact)
   elif artifact.is_file():shutil.copy2(artifact,target)
  if r.returncode and any(message in r.stderr+r.stdout for message in ('Cannot write expert snapshot','No space left on device','Disk quota exceeded')):
   raise OSError(errno.ENOSPC,'GPU snapshot storage failure; see invocation logs')
  r.check_returncode()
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
 completed=[]
 # Balance expert counts each round; alternate E order and variant order.
 for rep in range(a.repetitions):
  for e in ((64,128) if rep%2==0 else (128,64)):
   if time.monotonic()-started>a.budget_seconds-150:
    write_gate(True,complete=False)
    (out/'budget-stop.json').write_text(json.dumps(dict(reason='Predeclared budget stop between complete pairs',completed_pairs=completed,elapsed_seconds=time.monotonic()-started)))
    print('Budget stop; preserving every measurement and complete pair.');return
   seed=3600;routes[e,seed]=out/f'routing-E{e}-seed{seed}.bin'
   src=a.validation/f'routing-E{e}-seed{seed}.bin'
   if not routes[e,seed].exists():routes[e,seed].write_bytes(src.read_bytes())
   mode='perf' if a.phase=='primary' else 'profile'
   variants=('baseline','bitmap') if rep%2==0 else ('bitmap','baseline');folders={}
   for v in variants:
    folders[v],okay=launch(v,mode,e,seed,rep)
    if not okay:write_gate(False);print('Correctness failed; no further invocations.');return 2
   for suffix in ('digests.csv','routing.csv','reference.bf16'):
    if (folders['baseline']/f'validation.rank0.{suffix}').read_bytes()!=(folders['bitmap']/f'validation.rank0.{suffix}').read_bytes():
     write_gate(False);raise ValueError('Matched replay state differs')
   pair=metrics(bf16(folders['bitmap']/'validation.rank0.final.bf16'),bf16(folders['baseline']/'validation.rank0.final.bf16'))
   pair_reports.append(pair);(out/f'pair-E{e}-rep{rep}.json').write_text(json.dumps(pair,indent=2))
   if a.criterion=='original' and not pair['tolerance_pass']:write_gate(False);return 2
   completed.append(dict(E=e,repetition=rep));write_gate(True)
 write_gate(True,complete=True);print(f'Matched follow-up outputs: {out}',flush=True)

if __name__=='__main__':
 phase=sys.argv[sys.argv.index('--phase')+1]
 status_path=ROOT/'project/results/processor_bitmap/replay'/('followup-'+phase+'-'+os.environ.get('SLURM_JOB_ID','unknown'))/'continuation-status.json'
 try:
  code=main() or 0
 except BaseException as error:
  outcome='storage_failure' if isinstance(error,OSError) and error.errno in (errno.ENOSPC,errno.EDQUOT) else 'unexplained_failure'
  if status_path.parent.exists():status_path.write_text(json.dumps(dict(outcome=outcome,error=str(error))))
  raise
 else:
  status_path.write_text(json.dumps(dict(outcome='completed' if code==0 else 'correctness_failure',exit_code=code)))
  raise SystemExit(code)

