"""CPU-only forensic audit; does not rerun kernels or waive correctness gates."""
import argparse,csv,json,sys,math
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scheduler_profiling'))
from analyze_causal import read,validate
from numerics import bf16,metrics

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args()
 folders=sorted(x for x in a.run.iterdir() if x.is_dir() and '-causal-' in x.name)
 report=dict(primary_performance_available=False,aggregate_profiles_available=False,matched_workload_pass=False,variants=[])
 routes=[];references=[]
 for folder in folders:
  es=read(folder/'causal-000.rank0.events.csv');cs=read(folder/'causal-000.rank0.counters.csv')
  tasks=validate(es)
  with (folder/'validation.rank0.routing.csv').open() as f:r=[(int(e),int(t),float(prob)) for e,t,prob in csv.reader(f)]
  routes.append(r);counts=Counter(e for e,t,prob in r)
  expected=sum(math.ceil(n/128)*43 for n in counts.values())
  dropped=max((x['dropped'] for x in cs),default=0)
  ends=[e['block'] for e in es if e['kind']=='processor_end']
  processor_coverage=sorted(ends)==list(range(215))
  m=json.loads((folder/'numerics.json').read_text())
  reference=bf16(folder/'validation.rank0.reference.bf16');references.append(reference)
  initial=bf16(folder/'validation.rank0.initial.bf16');final=bf16(folder/'validation.rank0.final.bf16')
  fp32=np.fromfile(folder/'validation.rank0.combine_fp32.f32',dtype='<f4')
  sums=np.fromfile(folder/'validation.rank0.combine_sum_abs.f32',dtype='<f4')
  ratio=sums.astype(np.float64)/np.maximum(np.abs(fp32),1e-30)
  error=np.abs(initial.astype(np.float64)-reference)
  failures=error>.008+.08*np.abs(reference)
  not_zero=np.abs(reference)>.008
  safe_relative=error[not_zero]/np.abs(reference[not_zero])
  item=dict(invocation=folder.name,accepted_routes=len(r),unique_routes=len(set((e,t) for e,t,v in r)),expected_tasks=expected,complete_task_lifecycles=len(tasks),
   task_conservation_pass=len(tasks)==expected,dropped_events=dropped,processor_coverage_pass=processor_coverage,
   initial=m['initial'],final=m['final'],reference_diagnostics=m['reference_diagnostics'],
   repeated_same_workload_initial_vs_final=metrics(final,initial),
   initial_final_bitwise_changed_elements=int(np.count_nonzero(initial.view(np.uint32)!=final.view(np.uint32))),
   initial_failures_with_cancellation_ratio_gt100=int(np.count_nonzero(failures&(ratio>100))),
   initial_failures_with_cancellation_ratio_gt10=int(np.count_nonzero(failures&(ratio>10))),
   relative_error_excluding_abs_reference_le_atol={str(q):float(np.percentile(safe_relative,q)) for q in (50,90,99,99.9,100)})
  report['variants'].append(item)
 if len(routes)==2:
  a0,b0=map(Counter,routes);pa=Counter((e,t) for e,t,v in routes[0]);pb=Counter((e,t) for e,t,v in routes[1])
  report['routing']=dict(ordered_equal=routes[0]==routes[1],multiset_equal=a0==b0,baseline_only=sum((pa-pb).values()),bitmap_only=sum((pb-pa).values()),
   counts_per_expert_equal=Counter(e for e,t,v in routes[0])==Counter(e for e,t,v in routes[1]),examples_baseline_only=list((pa-pb).keys())[:10],examples_bitmap_only=list((pb-pa).keys())[:10])
  report['tensor_fingerprints_equal']=(folders[0]/'validation.rank0.digests.csv').read_bytes()==(folders[1]/'validation.rank0.digests.csv').read_bytes()
  report['reference_outputs_bitwise_equal']=bool(np.array_equal(references[0].view(np.uint32),references[1].view(np.uint32)))
  report['reference_outputs_changed_elements']=int(np.count_nonzero(references[0].view(np.uint32)!=references[1].view(np.uint32)))
  report['matched_workload_pass']=report['tensor_fingerprints_equal'] and report['routing']['multiset_equal']
 (a.run/'postmortem.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k!='variants'},indent=2))
 for item in report['variants']:
  print(item['invocation'],'tasks',item['complete_task_lifecycles'],'drops',item['dropped_events'],'initial/final changed',item['initial_final_bitwise_changed_elements'],'failures with cancellation >100',item['initial_failures_with_cancellation_ratio_gt100'])

if __name__=='__main__':main()
