"""Replot measured scan CSV without GPU execution or regenerating timelines."""
import argparse
import csv
import statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot_scans(rows, output):
    experts=sorted({int(r['E']) for r in rows})
    fig,axs=plt.subplots(1,2,figsize=(10,3.8))
    width=.34
    for category,label,color in [(0,'Task queues','tab:blue'),(1,'Processor availability','tab:orange')]:
        selected=[r for r in rows if int(r['category'])==category]
        means=[statistics.mean(float(r['mean_scheduler_lane_ns'])/1000 for r in selected if int(r['E'])==e) for e in experts]
        positions=[i+(category-.5)*width for i in range(len(experts))]
        bars=axs[0].bar(positions,means,width,label=label,color=color)
        axs[0].bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
        # Right panel retains individual capture measurements.
        axs[1].scatter([int(r['E']) for r in selected],
                       [100*int(r['unsuccessful'])/max(1,int(r['checks'])) for r in selected],label=label,color=color)
    axs[0].set_title('Mean scheduler-lane scanning time',fontsize=11)
    axs[0].set_xticks(range(len(experts)),experts)
    axs[0].set_ylabel('Scanning time (µs)')
    axs[0].set_ylim(0, max(p.get_height() for p in axs[0].patches)*1.25)
    axs[1].set_ylabel('Unsuccessful checks (%)')
    axs[1].set_xticks(experts)
    for ax in axs:
        ax.set_xlabel('Total experts');ax.legend(fontsize=8)
    fig.tight_layout(rect=(0,.09,1,1))
    fig.text(.5,.02,'Left: mean of GPU captures per configuration (pilot: n=2). Right: individual captures.',ha='center',fontsize=9)
    for ext in ('png','pdf','svg'):fig.savefig(Path(str(output)+'.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('csv',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    with a.csv.open() as f:rows=list(csv.DictReader(f))
    plot_scans(rows,a.output or a.csv.parent/'scan_comparison')

if __name__=='__main__':main()
