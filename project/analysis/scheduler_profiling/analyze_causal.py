"""Validate rank-local causal captures and export conservative diagnostics/Perfetto.
No cross-rank clock alignment. All interval arithmetic uses integer nanoseconds.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

LIFECYCLE = ('publish', 'discover', 'assign', 'observe', 'task_start', 'task_end')

def read(path):
    with path.open() as f:
        return [{k: (int(v) if k != 'kind' else v) for k, v in r.items()} for r in csv.DictReader(f)]

def validate(events):
    tasks = defaultdict(dict)
    for e in events:
        if e['begin_ns'] > e['end_ns']: raise ValueError('Reversed timestamp')
        if e['kind'] not in LIFECYCLE: continue
        for i in range(e['count']):
            key=e['task_key']+i*e['stride']
            if e['kind'] in tasks[key]: raise ValueError(f'Duplicate {e["kind"]} for slot {key}; slot reuse unsupported')
            tasks[key][e['kind']]=e
    if not tasks: raise ValueError('No complete tasks')
    for key,t in tasks.items():
        if set(t)!=set(LIFECYCLE): raise ValueError(f'Incomplete lifecycle for slot {key}: {list(t)}')
        # Publication/assignment are brackets around atomics, so adjacent observations
        # may precede their bracket end. Reject only causally impossible ordering.
        if t['publish']['begin_ns']>t['discover']['end_ns'] or t['discover']['begin_ns']>t['assign']['end_ns'] or t['assign']['begin_ns']>t['observe']['end_ns']:
            raise ValueError(f'Impossible causal order: {key}')
        for a,b in (('observe','task_start'),('task_start','task_end')):
            if t[a]['end_ns']>t[b]['begin_ns']: raise ValueError(f'Execution order: {key}')
        if len({t[x]['target'] for x in ('assign','observe','task_start','task_end')})!=1: raise ValueError('Assignment target mismatch')
    byproc=defaultdict(list)
    for t in tasks.values(): byproc[t['task_start']['target']].append(t)
    for proc,ts in byproc.items():
        ts.sort(key=lambda t:t['task_start']['begin_ns'])
        if any(a['task_end']['end_ns']>b['task_start']['begin_ns'] for a,b in zip(ts,ts[1:])): raise ValueError(f'Overlapping execution on processor {proc}')
    return tasks

def reconstruct(events,tasks):
    """Sweep bracketed readiness, polling and outstanding assignments.
    Idle = observed mailbox-poll interval, excluding outstanding reservations.
    No use of FlashMoE's eager-ready flag as an idle indicator.
    """
    changes=defaultdict(lambda: defaultdict(int))
    def interval(a,b,name,n=1):
        if b>a: changes[a][name]+=n;changes[b][name]-=n
    for t in tasks.values():
        p,a,o=t['publish'],t['assign'],t['observe'];proc=a['target']
        interval(p['end_ns'],a['begin_ns'],'ready_lower')
        interval(p['begin_ns'],a['end_ns'],'ready_upper')
        # Conservative reservation begins at earliest assignment, lasts through observation.
        interval(a['begin_ns'],o['end_ns'],f'reserved:{proc}')
    waits=defaultdict(list)
    for e in events:
        if e['kind'] in ('wait_begin','wait_end'): waits[e['block']].append(e)
    for proc,es in waits.items():
        es.sort(key=lambda e:e['begin_ns'])
        pending=None
        for e in es:
            if e['kind']=='wait_begin':
                if pending is not None: raise ValueError('Unclosed mailbox wait')
                pending=e
            else:
                if pending is None: raise ValueError('Mailbox end without begin')
                interval(pending['end_ns'],e['begin_ns'],f'poll:{proc}')
                pending=None
        if pending is not None: raise ValueError('Unclosed final mailbox wait')
    state=defaultdict(int);series=[];totals=defaultdict(int)
    times=sorted(changes)
    for i,x in enumerate(times[:-1]):
        for k,v in changes[x].items(): state[k]+=v
        dt=times[i+1]-x
        polling=[p for p in waits if state[f'poll:{p}']>0]
        idle=sum(state[f'reserved:{p}']==0 for p in polling)
        reserved=len(polling)-idle
        low,high=state['ready_lower'],state['ready_upper']
        if min(low,high,idle,reserved)<0 or low>high: raise ValueError('Invalid reconstructed state')
        category='ready_work' if low else ('no_published_work' if not high else 'timestamp_ambiguous')
        totals[category]+=idle*dt
        totals['reserved_handoff']+=reserved*dt
        totals['poll_block_ns']+=len(polling)*dt
        totals['ready_and_idle_block_ns']+=idle*dt if low else 0
        totals['ready_and_idle_elapsed_ns']+=dt if low and idle else 0
        series.append(dict(time_ns=x,end_ns=times[i+1],ready_lower=low,ready_upper=high,idle_unassigned=idle))
    return series,dict(totals)

def perfetto(events,tasks,origin,path):
    out=[]
    def span(name,a,b,sm,tid):
        if b>=a: out.append(dict(name=name,ph='X',pid=sm,tid=tid,ts=(a-origin)/1000,dur=(b-a)/1000))
    names={0:'GEMM0',1:'GEMM1',2:'Combine'}
    actors={}
    for e in events:
        kind=e['kind'];tid=f"block {e['block']} warp {e['thread']//32}"
        if kind=='actor_begin': actors[e['writer']]=e
        if kind=='actor_end' and e['writer'] in actors:
            a=actors.pop(e['writer']);span('scheduler lifetime' if e['thread']==0 else 'subscriber phase',a['begin_ns'],e['end_ns'],e['sm'],tid)
        if kind in ('task_scan','processor_scan'):
            # Separate thread lanes avoid presenting concurrent warp lanes as serial spans.
            span(kind+' (sampled intervals)',e['begin_ns'],e['end_ns'],e['sm'],tid+f" lane {e['thread']%32}")
        if kind in ('publish','discover','assign','observe','dependency_observed'):
            out.append(dict(name=kind,ph='i',s='t',pid=e['sm'],tid=tid,ts=(e['begin_ns']-origin)/1000,args={k:e[k] for k in ('task_key','count','stride','target','peer','off_node')}))
    pending={}
    for e in sorted(events,key=lambda e:e['begin_ns']):
        if e['kind']=='wait_begin': pending[e['block']]=e
        if e['kind']=='wait_end' and e['block'] in pending:
            a=pending.pop(e['block']);span('mailbox polling',a['end_ns'],e['begin_ns'],e['sm'],f"processor {e['block']}")
    for key,t in tasks.items():
        a,b=t['task_start'],t['task_end']
        span(names.get(a['task_type'],'task')+f' slot {key}',a['end_ns'],b['begin_ns'],a['sm'],f"processor {a['block']}")
    path.write_text(json.dumps(dict(traceEvents=out,displayTimeUnit='us')))

def save(fig,path):
    for ext in ('png','pdf','svg'):fig.savefig(Path(str(path)+'.'+ext),dpi=300,bbox_inches='tight')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a.output.mkdir(parents=True,exist_ok=True);summary=[];procrows=[];scanrows=[]
    files=sorted(a.input.glob('causal-*.events.csv'))
    if not files: p.error('No causal captures; existing v2 traces cannot supply readiness/assignment events')
    for path in files:
        stem=path.name.removesuffix('.events.csv');es=read(path);cs=read(path.with_name(stem+'.counters.csv'))
        with path.with_name(stem+'.probe.csv').open() as f: probe=list(csv.DictReader(f))[0]
        if int(probe['dropped']) or any(c['dropped'] for c in cs): raise ValueError('Dropped events')
        if not es or len({(e['rank'],e['ngpu'],e['E'],e['k']) for e in es})!=1: raise ValueError('Mixed capture metadata')
        identity={(e['rank'],e['ngpu'],e['E'],e['k']) for e in es}
        if not cs or {(c['rank'],c['ngpu'],c['E'],c['k']) for c in cs}!=identity:
            raise ValueError('Counter metadata mismatch')
        if any(c['successes']>c['checks'] or c['category'] not in (0,1) for c in cs):
            raise ValueError('Invalid aggregated scan counters')
        if len({(c['writer'],c['category']) for c in cs})!=len(cs): raise ValueError('Duplicate scan counters')
        if tuple(int(probe[k]) for k in ('rank','ngpu','E','k')) not in identity: raise ValueError('Probe metadata mismatch')
        # Every processor has a final shutdown record and at least one observed wait.
        ends=[e['block'] for e in es if e['kind']=='processor_end']
        expected=list(range(max(e['block'] for e in es)))
        if sorted(ends)!=expected: raise ValueError('Incomplete/duplicate processor coverage')
        tasks=validate(es);series,totals=reconstruct(es,tasks);origin=min(e['begin_ns'] for e in es)
        off=(float(probe['off_before_ms'])+float(probe['off_after_ms']))/2
        row=dict(capture=stem,E=es[0]['E'],ngpu=es[0]['ngpu'],rank=es[0]['rank'],k=es[0]['k'],tasks=len(tasks),
                 overhead_ratio=float(probe['on_ms'])/off,correctness_pass=float(probe['mismatch_before_pct'])==0 and float(probe['mismatch_after_pct'])==0 and float(probe['mismatch_on_pct'])==0,**totals)
        row.update(off_before_ms=float(probe['off_before_ms']),on_ms=float(probe['on_ms']),off_after_ms=float(probe['off_after_ms']),
                   off_drift_ratio=float(probe['off_after_ms'])/float(probe['off_before_ms']),
                   mismatch_on_pct=float(probe['mismatch_on_pct']))
        starts={p:min(e['begin_ns'] for e in es if e['kind']=='wait_begin' and e['block']==p) for p in expected}
        row['observed_processor_block_ns']=sum(e['end_ns']-starts[e['block']] for e in es if e['kind']=='processor_end')
        row['ready_idle_fraction']=row['ready_and_idle_block_ns']/max(1,row['observed_processor_block_ns'])
        summary.append(row);perfetto(es,tasks,origin,a.output/(stem+'.perfetto.json'))
        with (a.output/(stem+'.queue.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(series[0]));w.writeheader();w.writerows(series)
        fig,axs=plt.subplots(2,1,figsize=(8,4),sharex=True)
        x=[(s['time_ns']-origin)/1000 for s in series]
        axs[0].step(x,[s['ready_lower'] for s in series],where='post',label='Definitely ready, unassigned')
        axs[0].step(x,[s['ready_upper'] for s in series],where='post',alpha=.5,label='Possible upper bound');axs[0].set_ylabel('Tasks');axs[0].legend(fontsize=8)
        axs[1].step(x,[s['idle_unassigned'] for s in series],where='post');axs[1].set_ylabel('Idle processors');axs[1].set_xlabel('Rank-local time (µs)')
        fig.suptitle(f"Ready work and idle processors: E={row['E']}, rank {row['rank']}");fig.tight_layout();save(fig,a.output/(stem+'.queue'));plt.close(fig)
        # Per-processor execution and conservative mailbox accounting.
        for proc in expected:
            ts=[t for t in tasks.values() if t['task_start']['target']==proc]
            procrows.append(dict(capture=stem,E=row['E'],rank=row['rank'],ngpu=row['ngpu'],processor=proc,tasks=len(ts),
                task_ns=sum(t['task_end']['begin_ns']-t['task_start']['end_ns'] for t in ts),
                last_completion_ns=max((t['task_end']['end_ns']-origin for t in ts),default=0)))
        for cat in (0,1):
            subset=[c for c in cs if c['category']==cat]
            checks=sum(c['checks'] for c in subset);hits=sum(c['successes'] for c in subset)
            scanrows.append(dict(capture=stem,E=row['E'],category=cat,checks=checks,successes=hits,unsuccessful=checks-hits,
                mean_scheduler_lane_ns=sum(c['scan_lane_ns'] for c in subset)/32))
        # Compact static detailed timeline of all processor tasks and OS scan samples.
        fig,ax=plt.subplots(figsize=(10,5));colors={0:'tab:blue',1:'tab:orange',2:'tab:green'}
        for t in tasks.values():
            s,e=t['task_start'],t['task_end'];ax.broken_barh([((s['end_ns']-origin)/1000,(e['begin_ns']-s['end_ns'])/1000)],(s['target']-.4,.8),facecolors=colors.get(s['task_type'],'gray'))
        osblock=max(e['block'] for e in es)
        for e in es:
            if e['kind'] in ('task_scan','processor_scan') and e['thread']==0:
                ax.broken_barh([((e['begin_ns']-origin)/1000,(e['end_ns']-e['begin_ns'])/1000)],(osblock,.8),facecolors='tab:red')
        ax.set(xlabel='Rank-local time (µs)',ylabel='Logical processor block; OS at top',title=f"Execution and scheduler scan samples: E={row['E']}");fig.tight_layout();save(fig,a.output/(stem+'.timeline'));plt.close(fig)
    for name,rows in [('summary',summary),('processors',procrows),('scans',scanrows)]:
        with (a.output/(name+'.csv')).open('w',newline='') as f:
            fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from plot_scans import plot_scans
    plot_scans(scanrows,a.output/'scan_comparison')
    fig,ax=plt.subplots(figsize=(8,3));bottom=[0.]*len(summary)
    for key,label in [('ready_work','Ready work exists'),('no_published_work','No published ready work'),('timestamp_ambiguous','Timestamp ambiguous'),('reserved_handoff','Assigned / handoff')]:
        values=[100*r.get(key,0)/max(1,r['poll_block_ns']) for r in summary]
        ax.bar(range(len(summary)),values,bottom=bottom,label=label);bottom=[x+y for x,y in zip(bottom,values)]
    ax.set_xticks(range(len(summary)),[f"E={r['E']}\n{r['capture']}" for r in summary],fontsize=7);ax.set_ylabel('Observed mailbox block-time (%)');ax.legend(fontsize=7);fig.tight_layout();save(fig,a.output/'waiting_causes');plt.close(fig)
    (a.output/'validation.json').write_text(json.dumps(dict(captures=len(files),event_conservation_pass=True,dropped_events=0,
        numerical_correctness_pass=all(r['correctness_pass'] for r in summary),
        overhead_requires_review=True,expansion_authorized=False,
        note='Inspect OFF/ON/OFF drift, separate baseline timings, and numerical mismatches before optimization or expansion.'),indent=2))
    print(f"Validated {len(files)} captures. Correctness passed: {all(r['correctness_pass'] for r in summary)}")
    print('Ready+idle overlap is an opportunity indicator, not automatically avoidable overhead.')

if __name__=='__main__':main()
