"""Plot existing measurements against a capacity-only model, NOT measured occupancy."""
import argparse,csv,statistics
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"expert_granularity"))
from plotting import plt,save_figure
from metrics import tile_metrics

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurements",type=Path,required=True)
    p.add_argument("--task-metrics",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    shapes={}
    with a.measurements.open() as f:
        for r in csv.DictReader(f):
            if int(r["S"])!=4096 or int(r["k"])!=6:continue
            key=int(r["ngpu"]),int(r["E"])
            shape=tuple(int(r[x]) for x in ("S","k","EC","bM","I","H","bN0","bN1"))
            if key in shapes and shapes[key]!=shape:raise ValueError("Mixed shapes")
            shapes[key]=shape
    measured=defaultdict(lambda:defaultdict(float))
    with a.task_metrics.open() as f:
        for r in csv.DictReader(f):
            key=(int(r["ngpu"]),int(r["E"]),r["run_id"],r["invocation"])
            measured[key][r["task_type"]]+=float(r["count_per_gpu"])
    counts=defaultdict(list)
    for key,v in measured.items():
        if set(v)!={"0","1","2"}:raise ValueError("Missing task types")
        counts[key[:2]].append(sum(v.values()))
    rows=[]
    for (ng,e),values in sorted(counts.items()):
        S,k,ec,bm,I,H,n0,n1=shapes[ng,e]
        model=tile_metrics(ec,ec,bm)
        predicted=e*model["row_tiles"]*(I//n0+2*(H//n1))
        rows.append(dict(ngpu=ng,E=e,S=S,k=k,EC=ec,bM=bm,
                         nominal_assignments=S*k,allocated_slots=e*model["allocated_slots"],
                         capacity_only_task_ceiling=predicted,recorded_tasks_per_gpu=statistics.mean(values),
                         task_count_sd=statistics.stdev(values) if len(values)>1 else 0,
                         invocations=len(values)))
    if not rows:p.error("No matching records")
    a.output.mkdir(parents=True,exist_ok=False)
    with (a.output/"capacity_model_vs_tasks.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    # Shapes are identical across GPU-count conditions; show one capacity model.
    reference=min(r["ngpu"] for r in rows)
    subset=sorted([r for r in rows if r["ngpu"]==reference],key=lambda r:r["E"])
    axes[0].plot([r["E"] for r in subset],[r["allocated_slots"] for r in subset],"o-",label="Allocated row slots")
    axes[0].plot([r["E"] for r in subset],[r["nominal_assignments"] for r in subset],"s--",label="Nominal token-expert assignments")
    axes[0].set_title("Capacity model (not measured occupancy)")
    axes[0].set_ylabel("Rows / assignments per source GPU")
    for ng in sorted({r["ngpu"] for r in rows}):
        sub=sorted([r for r in rows if r["ngpu"]==ng],key=lambda r:r["E"])
        axes[1].errorbar([r["E"] for r in sub],[r["recorded_tasks_per_gpu"] for r in sub],
                         yerr=[r["task_count_sd"] for r in sub],marker="o" if ng==1 else "s",
                         linestyle="-" if ng==1 else "--",label=f"Recorded: {ng} GPU")
    axes[1].plot([r["E"] for r in subset],[r["capacity_only_task_ceiling"] for r in subset],":",color="black",label="Capacity-only task ceiling")
    axes[1].set_title("Executed task counts from existing traces")
    axes[1].set_ylabel("Tasks per GPU per captured layer")
    for ax in axes:
        ax.set_xlabel("Total experts");ax.set_xticks([r["E"] for r in subset])
        ax.set_ylim(bottom=0);ax.grid(axis="y",alpha=.2);ax.legend(fontsize=8)
    save_figure(fig,a.output/"capacity_and_tasks.png")
    print("Generated model-vs-measurement figures; actual valid-token occupancy is NOT available in the old traces.")
if __name__=="__main__":main()
