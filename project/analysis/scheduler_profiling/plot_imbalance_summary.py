"""Summarize v2 imbalance across independent invocations, preserving rank grouping."""
import argparse,csv,statistics as st
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('summary',type=Path);a=p.parse_args()
    groups=defaultdict(list)
    with a.summary.open() as f:
        for r in csv.DictReader(f):groups[r['run_id'],int(r['invocation']),int(r['ngpu']),int(r['E'])].append(r)
    configs=defaultdict(list)
    for (run,inv,ng,e),rs in groups.items():
        configs[ng,e].append((100*st.mean(float(r['task_time_cv']) for r in rs),max(float(r['last_task_spread_us']) for r in rs)))
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for ng in sorted({k[0] for k in configs}):
        es=sorted(e for n,e in configs if n==ng)
        for idx,ax in enumerate(axes):
            samples=[[r[idx] for r in configs[ng,e]] for e in es]
            ax.errorbar(es,[st.mean(v) for v in samples],yerr=[st.stdev(v) if len(v)>1 else 0 for v in samples],marker='o',capsize=3,label=f'{ng} GPU(s)')
    axes[0].set_ylabel('Processor task-time CV (%)\nMean across ranks per invocation')
    axes[1].set_ylabel('Last-task completion spread (µs)\nMaximum within-rank spread per invocation')
    for ax in axes:ax.set_xlabel('Total experts');ax.set_xticks([16,64,128]);ax.set_ylim(bottom=0);ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Processor workload balance and completion spread')
    fig.tight_layout()
    for ext in ('png','pdf','svg'):fig.savefig(a.summary.parent/f'imbalance_comparison.{ext}',dpi=300,bbox_inches='tight')
    print('Error bars: sample SD across invocations; ranks are grouped, not independent repeats.')
if __name__=='__main__':main()
