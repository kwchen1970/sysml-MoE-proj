"""Plot real matched measurements only; diagnostic failures remain visible."""
import argparse,csv,json,statistics,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def save(fig,out,name):
    fig.tight_layout()
    for ext in ('png','pdf','svg'):fig.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    with (a.run/'measurements.csv').open() as f:rows=list(csv.DictReader(f))
    gate=json.loads((a.run/'validation.json').read_text());(a.output/'validation.json').write_text(json.dumps(gate,indent=2))
    good=gate.get('selected_criterion_pass',gate['reference_tolerance_pass'] and gate['paired_tolerance_pass'])
    suffix=(' — BF16-order criterion' if gate.get('criterion')=='bf16-order' and good else '') if good else ' — correctness unresolved'
    profile=[]
    for row in rows:
        if row['mode']!='profile':continue
        path=a.run/row['invocation']
        with (path/'selection.rank0.counters.csv').open() as f:cs=list(csv.DictReader(f))
        with (path/'selection.rank0.probe.csv').open() as f:probe=next(csv.DictReader(f))
        procs=[c for c in cs if c['role']=='processor'];os=[c for c in cs if c['role']=='os']
        tasks=sum(int(c['tasks']) for c in procs);assignments=sum(int(c['assignments']) for c in os)
        if tasks!=assignments:raise ValueError('Aggregate assignment/task mismatch')
        selection=sum(int(c['selection_ns']) for c in os)/32/1000
        checks=sum(int(c['checks']) for c in os);hits=sum(int(c['hits']) for c in os)
        work=[int(c['task_ns']) for c in procs];counts=[int(c['tasks']) for c in procs]
        off=(float(probe['off_before_ms'])+float(probe['off_after_ms']))/2
        profile.append(dict(variant=row['variant'],E=int(row['E']),selection_us=selection,checks=checks,nonempty_checks=hits,
            mailbox_ms=sum(int(c['wait_ns']) for c in procs)/len(procs)/1e6,
            work_cv_pct=100*statistics.pstdev(work)/statistics.mean(work),
            tasks=tasks,assignments=assignments,task_count_cv_pct=100*statistics.pstdev(counts)/statistics.mean(counts),
            mean_assignment_observation_us=sum(int(c['assignment_sum_ns']) for c in procs)/max(1,tasks)/1000,
            overhead_pct=100*(float(probe['on_ms'])/off-1),off_drift_pct=100*(float(probe['off_after_ms'])/float(probe['off_before_ms'])-1)))
    if profile:
        with (a.output/'profiles.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(profile[0]));w.writeheader();w.writerows(profile)
        for metric,title,ylabel,name in [('selection_us','Processor-selection time','Mean scheduler-lane time (µs)','selection'),('mailbox_ms','Mailbox polling','Mean thread-0 polling time (ms)','mailbox'),('work_cv_pct','Processor workload balance','Thread-0 task-time CV (%)','balance'),('overhead_pct','Aggregate recording overhead','ON / mean OFF slowdown (%)','instrumentation_overhead'),('mean_assignment_observation_us','Assignment observation delay','Mean assignment-to-observation (µs)','assignment_delay')]:
            fig,ax=plt.subplots(figsize=(6,3.6));es=sorted({r['E'] for r in profile})
            for i,v in enumerate(('baseline','bitmap')):
                vals=[next(r[metric] for r in profile if r['variant']==v and r['E']==e) for e in es]
                ax.bar([j+(i-.5)*.32 for j in range(len(es))],vals,.32,label=v)
            ax.set_xticks(range(len(es)),es);ax.set(xlabel='Total experts',ylabel=ylabel,title=title+suffix);ax.legend();save(fig,a.output,name)
    perf=[r for r in rows if r['mode']=='perf']
    if not perf:
        (a.output/'NO_PERFORMANCE_RESULT.txt').write_text('No primary performance sweep: correctness gate did not pass. Diagnostic figures are instrumented observations only.\n')
        return
    groups=defaultdict(list);pairs=defaultdict(dict)
    for r in perf:groups[r['variant'],int(r['E'])].append(float(r['time_ms']));pairs[int(r['E']),int(r['seed'])][r['variant']]=float(r['time_ms'])
    summary=[]
    for (v,e),vals in sorted(groups.items()):
        summary.append(dict(variant=v,E=e,n=len(vals),median_ms=statistics.median(vals),mean_ms=statistics.mean(vals),sd_ms=statistics.stdev(vals),min_ms=min(vals),max_ms=max(vals),median_input_tokens_per_s=4096/(statistics.median(vals)/1000)))
    speeds=[]
    for (e,seed),pair in sorted(pairs.items()):
        if set(pair)!=set(('baseline','bitmap')):raise ValueError('Unmatched performance pair')
        speeds.append(dict(E=e,seed=seed,speedup=pair['baseline']/pair['bitmap'],latency_reduction_pct=100*(1-pair['bitmap']/pair['baseline'])))
    for name,data in [('latency_summary',summary),('matched_speedup',speeds)]:
        with (a.output/(name+'.csv')).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    es=sorted({int(r['E']) for r in perf})
    for metric,title,label,name in [('time_ms','Layer latency','Layer latency (ms)','latency'),('throughput','Input token throughput','Input tokens / second','throughput')]:
        fig,ax=plt.subplots(figsize=(6,3.6))
        for i,v in enumerate(('baseline','bitmap')):
            values=[groups[v,e] if metric=='time_ms' else [4096/(t/1000) for t in groups[v,e]] for e in es]
            positions=[j+(i-.5)*.32 for j in range(len(es))]
            ax.bar(positions,[statistics.median(x) for x in values],.32,label=v,alpha=.65)
            for x,vs in zip(positions,values):ax.scatter([x]*len(vs),vs,s=18,color='black',zorder=3)
        ax.set_xticks(range(len(es)),es);ax.set(xlabel='Total experts',ylabel=label,title=title+suffix);ax.legend();save(fig,a.output,name)
    fig,ax=plt.subplots(figsize=(6,3.6));ax.axhline(1,color='gray',linestyle='--')
    ax.scatter([r['E'] for r in speeds],[r['speedup'] for r in speeds]);ax.set(xlabel='Total experts',ylabel='Baseline / bitmap latency',title='Matched scheduler speedup'+suffix);ax.set_xticks(es);save(fig,a.output,'speedup')

if __name__=='__main__':main()
