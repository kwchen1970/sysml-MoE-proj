"""CPU-only audit of saved replay diagnostics, including known trace-label failures."""
import argparse,hashlib,json,sys,csv
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scheduler_profiling'))
from analyze_causal import read,validate
from replay import fixture,expert_report,semantic_tasks
from numerics import inspect,metrics,bf16

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();root=a.run
 report=dict(E64={},E128='not reached',official_validation_pass=False,primary_performance_run=False)
 routing=fixture(root/'routing-E64-seed3600.bin')
 report['fixture']=dict(sha256=hashlib.sha256((root/'routing-E64-seed3600.bin').read_bytes()).hexdigest(),checksum=routing['checksum'],raw_count=int(routing['counts'].sum()),accepted_count=int(routing['accepted'].sum()))
 folders=[root/f'E64-{v}' for v in ('baseline','bitmap')]
 for v,folder in zip(('baseline','bitmap'),folders):
  prefix=folder/'validation.rank0';meta=json.loads(Path(str(prefix)+'.metadata.json').read_text())
  numerical=inspect(prefix,meta);experts=expert_report(prefix,routing)
  events=read(folder/'causal-000.rank0.events.csv');counters=read(folder/'causal-000.rank0.counters.csv');tasks=validate(events)
  try:semantic_tasks(events,routing);semantic_error=None
  except ValueError as exc:semantic_error=str(exc)
  starts=[e for e in events if e['kind']=='task_start']
  record=dict(complete_task_lifecycles=len(tasks),dropped_events=sum(c['dropped'] for c in counters),recorded_task_types=dict(Counter(e['task_type'] for e in starts)),
    recorded_expert_labels_by_type={str(t):dict(Counter(e['expert'] for e in starts if e['task_type']==t)) for t in (0,1,2)},
    semantic_check_error=semantic_error,numerics=numerical,expert_diagnostics=experts)
  (folder/'postmortem-numerics.json').write_text(json.dumps(record,indent=2)+'\n');report['E64'][v]=record
 base,opt=folders
 checks={}
 for suffix in ('digests.csv','routing.csv','reference.bf16','combine_fp32.f32'):
  checks[suffix]=len({(folder/f'validation.rank0.{suffix}').read_bytes() for folder in [root/'E64-capture',base,opt]})==1
 report['capture_and_replays_equal']=checks
 report['runtime_payloads_match']=all(json.loads((folder/'validation.rank0.replay.json').read_text())['payload_fnv1a64']==routing['checksum'] for folder in [root/'E64-capture',base,opt])
 report['direct_final_outputs']=metrics(bf16(opt/'validation.rank0.final.bf16'),bf16(base/'validation.rank0.final.bf16'))
 report['direct_initial_outputs']=metrics(bf16(opt/'validation.rank0.initial.bf16'),bf16(base/'validation.rank0.initial.bf16'))
 report['direct_expert_outputs']=[]
 for e in range(routing['E']):
  for stage in ('gemm0','gemm1'):
   suffix=f'validation.rank0.actual_{stage}.expert{e}.bf16'
   report['direct_expert_outputs'].append(dict(expert=e,stage=stage,**metrics(bf16(opt/suffix),bf16(base/suffix))))
 (root/'postmortem.json').write_text(json.dumps(report,indent=2)+'\n')
 print('capture/replay equal',checks,'runtime payloads',report['runtime_payloads_match'])
 for v in ('baseline','bitmap'):
  r=report['E64'][v];d=r['expert_diagnostics'];print(v,'tasks',r['complete_task_lifecycles'],'drops',r['dropped_events'],'expert_bitwise_equal_vs_reference',d['all_expert_bitwise_equal'],'expert_tolerance_pass',d['all_expert_tolerance_pass'])
  for stage in ('initial','final'):
   n=r['numerics'][stage];print(stage,'failures',n['tolerance_failures'],'nonfinite',n['actual_nonfinite'],'abs_mean',n['absolute_mean'],'abs_p99/max',n['absolute_percentiles']['99'],n['absolute_percentiles']['100'])
  for key in ('fixed_order_combine_of_actual_gemm1_vs_reference','concurrent_combine_vs_fixed_order','concurrent_combine_vs_fp32'):
   n=d[key];print(key,'pass',n['tolerance_pass'],'bitwise_equal',n['bitwise_equal'],'failures',n['tolerance_failures'])
 print('direct expert output bitwise equality',all(n['bitwise_equal'] for n in report['direct_expert_outputs']))
 print('direct final',report['direct_final_outputs'])

if __name__=='__main__':main()
