"""Follow-up analysis: retain legacy data and pair by run/repetition, never by seed."""
import argparse,csv,json,statistics as st
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def throughput_million(time_ms):
 return 4.096/float(time_ms)

def read(path):
 with path.open() as f:return list(csv.DictReader(f))
def write(path,rows):
 if not rows:return
 with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ci(values):
 if len(values)<2:return (None,None)
 a=np.asarray(values,dtype=float);rng=np.random.default_rng(36)
 means=a[rng.integers(0,len(a),size=(10000,len(a)))].mean(axis=1)
 return tuple(float(x) for x in np.percentile(means,[2.5,97.5]))
def pairs(rows,metric):
 groups=defaultdict(dict)
 for r in rows:
  key=(r['run'],int(r['E']),int(r['repetition']))
  if r['variant'] in groups[key]:raise ValueError('Duplicate pair member')
  groups[key][r['variant']]=float(r[metric])
 result=[]
 for (run,e,rep),g in sorted(groups.items()):
  if set(g)!=set(('baseline','bitmap')):continue
  b,m=g['baseline'],g['bitmap']
  result.append(dict(run=run,E=e,repetition=rep,original=b,bitmap=m,delta=m-b,change_pct=100*(m/b-1),speedup=b/m))
 return result

def save(fig,out,name):
 fig.tight_layout()
 for ext in ('png','pdf','svg'):fig.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight')
 plt.close(fig)
def speedup_figure(paired,out):
 from matplotlib.lines import Line2D
 fig,axes=plt.subplots(1,2,figsize=(9,3.8))
 for ax,key,label,baseline in [(axes[0],'speedup','Original / bitmap latency',1),(axes[1],'change_pct','Bitmap latency change (%)',0)]:
  ax.axhline(baseline,color='gray',linestyle='--')
  for e in (64,128):
   ps=[r for r in paired if int(r['E'])==e];vals=[float(r[key]) for r in ps]
   for r in ps:
    legacy=r['run']=='performance-62711022'
    ax.scatter(e,float(r[key]),s=22,facecolors='none' if legacy else 'C0',edgecolors='C0',alpha=.8)
   lo,hi=ci(vals);m=st.mean(vals)
   if lo is not None:ax.errorbar([e],[m],yerr=[[m-lo],[hi-m]],fmt='ks',capsize=4)
  ax.set_xticks([64,128]);ax.set(xlabel='Total experts',ylabel=label)
 handles=[Line2D([],[],marker='o',linestyle='',markerfacecolor='none',color='C0',label='Legacy pairs'),Line2D([],[],marker='o',linestyle='',color='C0',label='Follow-up pairs'),Line2D([],[],marker='s',linestyle='',color='black',label='Mean; 95% paired-bootstrap CI')]
 axes[0].legend(handles=handles,fontsize=8,loc='upper left')
 fig.suptitle('Scheduler speedup and latency change',fontsize=12)
 save(fig,out,'speedup_uncertainty')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--primary',type=Path,required=True);p.add_argument('--profiling',type=Path,required=True);p.add_argument('--legacy',type=Path,default=Path('project/results/processor_bitmap/replay/performance-62711022'));p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 timing=[];diagnostics=[];processor_rows=[];tolerance_rows=[]
 for run,label in [(a.legacy,'legacy'),(a.primary,'followup'),(a.profiling,'profiling')]:
  rows=read(run/'measurements.csv');gate=json.loads((run/'validation.json').read_text())
  if not gate['selected_criterion_pass']:raise ValueError('Selected criterion failed: '+str(run))
  for row in rows:
   folder=run/row['invocation'];v=json.loads((folder/'order-aware-validation.json').read_text())
   if not v['experts']['all_expert_bitwise_equal'] or not v['orders']['pass_exact_legal_orders']:raise ValueError('Invalid invocation')
   num=json.loads((folder/'numerics.json').read_text())
   for stage,values in num.items():
    if stage=='reference_diagnostics':continue
    tolerance_rows.append(dict(cohort=label,invocation=row['invocation'],E=int(row['E']),variant=row['variant'],repetition=int(row['repetition']),mode=row['mode'],stage=stage,elements=values['elements'],tolerance_failures=values['tolerance_failures'],failure_pct=100*values['tolerance_failures']/values['elements'],actual_nonfinite=values['actual_nonfinite'],reference_nonfinite=values['reference_nonfinite'],original_tolerance_pass=values['tolerance_pass']))
   row=dict(row,run=run.name,cohort=label)
   if row['mode']=='perf':timing.append(row)
   elif label=='profiling':
    cs=read(folder/'selection.rank0.counters.csv');pr=read(folder/'selection.rank0.probe.csv')[0]
    ps=[c for c in cs if c['role']=='processor'];ss=[c for c in cs if c['role']=='os']
    last_origin=min(int(c['last_end']) for c in ps if int(c['tasks']))
    for c in ps:
     processor_rows.append(dict(run=run.name,E=int(row['E']),repetition=int(row['repetition']),variant=row['variant'],processor=int(c['writer']),tasks=int(c['tasks']),task_ms=int(c['task_ns'])/1e6,mailbox_ms=int(c['wait_ns'])/1e6,last_completion_us=(int(c['last_end'])-last_origin)/1000))
    tasks=sum(int(c['tasks']) for c in ps);assigned=sum(int(c['assignments']) for c in ss)
    if tasks!=assigned or tasks!={64:8256,128:11008}[int(row['E'])]:raise ValueError('Aggregate conservation failed')
    check=sum(int(c['checks']) for c in ss);hit=sum(int(c['hits']) for c in ss);work=[int(c['task_ns']) for c in ps];counts=[int(c['tasks']) for c in ps]
    diagnostics.append(dict(run=run.name,E=int(row['E']),repetition=int(row['repetition']),variant=row['variant'],selection_us=sum(int(c['selection_ns']) for c in ss)/32000,checks=check,successful_checks=hit,unsuccessful_checks=check-hit,check_unit='packed bitmap word' if row['variant']=='bitmap' else 'processor slot',mailbox_ms=st.mean(int(c['wait_ns']) for c in ps)/1e6,tasks=tasks,task_count_cv_pct=100*st.pstdev(counts)/st.mean(counts),task_time_cv_pct=100*st.pstdev(work)/st.mean(work),overhead_pct=100*(float(pr['on_ms'])/st.mean([float(pr['off_before_ms']),float(pr['off_after_ms'])])-1),off_drift_pct=100*(float(pr['off_after_ms'])/float(pr['off_before_ms'])-1)))
 write(a.output/'original_tolerance_failures.csv',tolerance_rows);write(a.output/'all_primary.csv',timing);write(a.output/'all_profiles.csv',diagnostics);write(a.output/'all_processors.csv',processor_rows)
 paired=pairs(timing,'time_ms');write(a.output/'paired_primary.csv',paired)
 summary=[]
 for cohort in ('legacy','followup','combined'):
  for e in (64,128):
   for v in ('baseline','bitmap'):
    rs=[r for r in timing if int(r['E'])==e and r['variant']==v and (cohort=='combined' or r['cohort']==cohort)]
    if not rs:continue
    ts=[float(r['time_ms']) for r in rs];tp=[4096000/t for t in ts]
    summary.append(dict(cohort=cohort,E=e,variant=v,n=len(ts),mean_ms=st.mean(ts),median_ms=st.median(ts),sd_ms=st.stdev(ts) if len(ts)>1 else None,min_ms=min(ts),max_ms=max(ts),mean_throughput=st.mean(tp),sd_throughput=st.stdev(tp) if len(tp)>1 else None,median_throughput=st.median(tp)))
 write(a.output/'latency_summary.csv',summary)
 profile_summary=[]
 for e in (64,128):
  for v in ('baseline','bitmap'):
   rs=[r for r in diagnostics if r['E']==e and r['variant']==v]
   if not rs:continue
   item=dict(E=e,variant=v,n=len(rs),check_unit=rs[0]['check_unit'])
   for metric in ('selection_us','checks','successful_checks','unsuccessful_checks','mailbox_ms','tasks','task_count_cv_pct','task_time_cv_pct','overhead_pct','off_drift_pct'):
    vals=[r[metric] for r in rs];item[metric+'_mean']=st.mean(vals);item[metric+'_sd']=st.stdev(vals) if len(vals)>1 else None
   profile_summary.append(item)
 write(a.output/'profile_summary.csv',profile_summary)
 for metric in ('selection_us','mailbox_ms'):
  write(a.output/('paired_'+metric+'.csv'),pairs(diagnostics,metric))
 uncertainty=[]
 for cohort in ('legacy','followup','combined'):
  keys={r['run'] for r in timing if cohort=='combined' or r['cohort']==cohort}
  for e in (64,128):
   ps=[r for r in paired if r['E']==e and r['run'] in keys]
   if not ps:continue
   row=dict(cohort=cohort,E=e,matched_pairs=len(ps))
   for metric in ('delta','change_pct','speedup'):
    vals=[r[metric] for r in ps];lo,hi=ci(vals);row[metric+'_mean']=st.mean(vals);row[metric+'_ci_low']=lo;row[metric+'_ci_high']=hi
   uncertainty.append(row)
 write(a.output/'paired_uncertainty.csv',uncertainty)
 for metric,label,name in [('latency','Latency (ms)','latency'),('throughput','Input throughput (million tokens/s)','throughput')]:
  fig,ax=plt.subplots(figsize=(6.5,4))
  for i,v in enumerate(('baseline','bitmap')):
   for j,e in enumerate((64,128)):
    rs=[r for r in timing if int(r['E'])==e and r['variant']==v];vals=[float(r['time_ms']) if metric=='latency' else throughput_million(r['time_ms']) for r in rs];x=j+(i-.5)*.34
    ax.bar(x,st.mean(vals),.34,yerr=st.stdev(vals) if len(vals)>1 else 0,capsize=3,label=('Original' if v=='baseline' else 'Bitmap') if j==0 else None,color=f'C{i}',alpha=.7)
    for n,r in enumerate(rs):
     y=float(r['time_ms']) if metric=='latency' else throughput_million(r['time_ms']);ax.scatter(x+(n-(len(rs)-1)/2)*.009,y,s=15,facecolors='none' if r['cohort']=='legacy' else 'black',edgecolors='black',zorder=3)
  ax.set_xticks([0,1],[64,128]);ax.set(xlabel='Total experts',ylabel=label,title=('Layer latency' if metric=='latency' else 'Input throughput')+': original vs. bitmap');ax.legend();save(fig,a.output,name)
 speedup_figure(paired,a.output)
 fig,ax=plt.subplots(figsize=(8,4))
 for e in (64,128):
  for v in ('baseline','bitmap'):
   rs=[r for r in timing if int(r['E'])==e and r['variant']==v]
   ax.plot(range(len(rs)),[float(r['time_ms']) for r in rs],marker='o',label=f'E{e} {v}')
 ax.set(xlabel='Invocation index within configuration (legacy first)',ylabel='Latency (ms)',title='All independent process measurements');ax.legend();save(fig,a.output,'variability')
 for metric,ylabel,name in [('selection_us','Mean scheduler-lane selection (µs)','processor_selection'),('mailbox_ms','Mean thread-0 mailbox polling (ms)','mailbox'),('overhead_pct','Active profiling slowdown (%)','profiling_overhead'),('task_count_cv_pct','Per-processor task-count CV (%)','task_count_balance'),('task_time_cv_pct','Per-processor thread-0 task-time CV (%)','task_time_balance')]:
  fig,ax=plt.subplots(figsize=(6.5,4))
  for i,v in enumerate(('baseline','bitmap')):
   for j,e in enumerate((64,128)):
    vals=[r[metric] for r in diagnostics if r['E']==e and r['variant']==v]
    if not vals:continue
    x=j+(i-.5)*.34;ax.bar(x,st.mean(vals),.34,yerr=st.stdev(vals) if len(vals)>1 else 0,capsize=3,label=('Original' if v=='baseline' else 'Bitmap') if j==0 else None,color=f'C{i}',alpha=.7);ax.scatter([x]*len(vals),vals,color='black',s=14)
  ax.set_xticks([0,1],[64,128]);ax.set(xlabel='Total experts',ylabel=ylabel,title={'processor_selection':'Processor-selection time','mailbox':'Mailbox polling time','profiling_overhead':'Active profiling overhead','task_count_balance':'Processor task-count imbalance','task_time_balance':'Processor task-time imbalance'}[name]);ax.legend();save(fig,a.output,name)

 # Explicit cohort panels expose shifts between the earlier job and this follow-up.
 for metric,label,name in [('latency','Layer latency (ms)','latency_by_cohort'),('throughput','Input throughput (million tokens/s)','throughput_by_cohort')]:
  fig,axes=plt.subplots(1,3,figsize=(12,3.7),sharey=True)
  for ax,cohort in zip(axes,('legacy','followup','combined')):
   for i,v in enumerate(('baseline','bitmap')):
    for j,e in enumerate((64,128)):
     rs=[r for r in timing if int(r['E'])==e and r['variant']==v and (cohort=='combined' or r['cohort']==cohort)]
     if not rs:continue
     vals=[float(r['time_ms']) if metric=='latency' else throughput_million(r['time_ms']) for r in rs];x=j+(i-.5)*.34
     ax.bar(x,st.mean(vals),.34,yerr=st.stdev(vals) if len(vals)>1 else 0,capsize=3,label=('Original' if v=='baseline' else 'Bitmap') if j==0 else None,color=f'C{i}',alpha=.7)
     ax.scatter([x]*len(vals),vals,color='black',s=12,zorder=3)
   ax.set_xticks([0,1],[64,128]);ax.set(xlabel='Total experts',title=cohort.title());ax.legend(fontsize=8)
  axes[0].set_ylabel(label);save(fig,a.output,name)
 # Separate check-unit panels: slot checks and word checks are not equivalent work.
 fig,axes=plt.subplots(1,2,figsize=(9,3.6))
 for ax,v in zip(axes,('baseline','bitmap')):
  for j,e in enumerate((64,128)):
   rs=[r for r in diagnostics if r['E']==e and r['variant']==v]
   for i,key in enumerate(('successful_checks','unsuccessful_checks')):
    vals=[r[key] for r in rs]
    if vals:ax.bar(j+(i-.5)*.34,st.mean(vals),.34,yerr=st.stdev(vals) if len(vals)>1 else 0,capsize=3,label=('Nonempty' if i==0 else 'Empty') if j==0 else None,color=f'C{i}')
  ax.set_xticks([0,1],[64,128]);ax.set(xlabel='Total experts',ylabel='Checks per capture',title='Original: processor slots' if v=='baseline' else 'Bitmap: packed words');ax.legend()
 save(fig,a.output,'availability_checks')

 (a.output/'INTERPRETATION.md').write_text('All available validated primary observations are retained; legacy and follow-up cohorts are summarized separately and combined. Pairing uses run/E/repetition, not seed. Error bars on grouped bars are sample SD. Speedup uncertainty uses a fixed-seed 10,000-resample paired percentile bootstrap; it is conditional on independent, stationary process pairs and does not cover DVFS, temporal/job effects or variation across routing fixtures. Do not claim broad statistical significance from a fixed-workload pilot. Inspect new-only versus combined results before pooling. Partial/unmatched observations remain in all_primary.csv but are excluded only from paired statistics.\n\nPrimary data have instrumentation compiled out. Profile data are separate, with OFF/ON/OFF drift/overhead retained. Polling is not idle-time attribution; task timing is thread 0. Baseline checks are slots; bitmap checks are words. No direct hardware contention count is available. Original tolerance failures remain in each invocation report and are not waived or hidden by the explicitly approved BF16-order criterion. Scalar reachability plus coverage is not a proof of no races.\n')

 lines=['# Controlled original-versus-bitmap follow-up', '', 'Primary timings use separate uninstrumented binaries. Routing preparation and replay, gating, snapshots and numerical audits are outside the timed dispatch/expert/Combine region. These are synthetic MoE-layer measurements, not full-model inference.', '', '## Primary measurements', '', '| Cohort | E | Variant | n | Mean ms | Median ms | SD ms | Tokens/s |', '|---|---:|---|---:|---:|---:|---:|---:|']
 for r in summary:
  sd='N/A' if r['sd_ms'] is None else f"{r['sd_ms']:.6f}"
  lines.append(f"| {r['cohort']} | {r['E']} | {r['variant']} | {r['n']} | {r['mean_ms']:.6f} | {r['median_ms']:.6f} | {sd} | {r['mean_throughput']:.1f} |")
 lines+=['', '## Matched differences', '', 'Negative latency change favors bitmap. Intervals are paired percentile bootstrap intervals conditional on these fixed-workload process pairs.', '', '| Cohort | E | Pairs | Bitmap minus original (µs) | Latency change % [95% CI] | Mean paired speedup |', '|---|---:|---:|---:|---|---:|']
 for r in uncertainty:
  interval='N/A' if r['change_pct_ci_low'] is None else f"[{r['change_pct_ci_low']:.3f}, {r['change_pct_ci_high']:.3f}]"
  lines.append(f"| {r['cohort']} | {r['E']} | {r['matched_pairs']} | {1000*r['delta_mean']:.3f} | {r['change_pct_mean']:.3f} {interval} | {r['speedup_mean']:.6f} |")
 lines+=['', '## Separate instrumented profiling', '', '| E | Variant | n | Mean lane selection µs ± SD | Mean processor mailbox ms ± SD | Tasks | Task-count CV % | Task-time CV % | Active overhead % |', '|---:|---|---:|---|---|---:|---:|---:|---:|']
 for r in profile_summary:
  lines.append(f"| {r['E']} | {r['variant']} | {r['n']} | {r['selection_us_mean']:.3f} ± {r['selection_us_sd'] or 0:.3f} | {r['mailbox_ms_mean']:.4f} ± {r['mailbox_ms_sd'] or 0:.4f} | {r['tasks_mean']:.0f} | {r['task_count_cv_pct_mean']:.3f} | {r['task_time_cv_pct_mean']:.3f} | {r['overhead_pct_mean']:.2f} |")
 lines+=['', 'Baseline checks examine individual processor slots; bitmap checks examine packed words. Successful bitmap checks count nonempty words, not individual ready processors. No atomic-contention or hardware-stall measurement is available. Polling time includes eager-ready behavior and is not equivalent to genuinely idle time or avoidable scheduler overhead.', '', '## Validation and limitations', '', 'Every included invocation passed exact expert-output and approved exact legal BF16-order checks. Original tolerance failures are retained in numerics.json and validation.json. Scalar reachability and previous semantic coverage do not formally exclude races. Primary binaries have no detailed task recorder; semantic lifecycle validation is inherited from the preserved validation run, not remeasured in primary timing.', '', 'Repeated processes share seed 3600 and a single routing fixture per E. Legacy and follow-up jobs can use different physical A100 GPUs, clock states and thermal conditions. Bootstrap intervals do not capture these systematic effects, routing diversity or full-model generalization. Inspect follow-up-only paired results before interpreting pooled means. Instrumented counters come from OFF/ON/OFF probes; their scheduling behavior may be perturbed. OFF drift and overhead are reported in all_profiles.csv.', '', '## Figures', '']
 for path in sorted(a.output.glob('*.png')):
  lines.append(f'- [{path.stem}]({path.name}) (also PDF and SVG).')
 (a.output/'REPORT.md').write_text('\n'.join(lines)+'\n')
 print(a.output)
if __name__=='__main__':main()
