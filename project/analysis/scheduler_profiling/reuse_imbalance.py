"""Stream existing v2 events; no synthetic measurements or GPU execution."""
import argparse,csv,statistics as st
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"expert_granularity"))
from plotting import plt,save_figure

def write(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("events",type=Path);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();records={};origins={}
    with a.events.open() as f:
        for e in csv.DictReader(f):
            if int(e["dropped_events"]):raise ValueError("Dropped events")
            if e["role"]!="processor":continue
            key=(e["run_id"],int(e["invocation"]),int(e["ngpu"]),int(e["E"]),int(e["rank"]),int(e["block_id"]))
            begin,end=int(e["start_ns"]),int(e["end_ns"])
            window=(int(e["window_start_ns"]),int(e["window_end_ns"]))
            if not window[0]<=begin<end<=window[1]:raise ValueError("Bad event bounds")
            if key not in records:
                records[key]=dict(task_count=0,task_ns=0,wait_ns=0,other_ns=0,last_task_end=None,
                                  window=window,next=window[0],sm_id=int(e["sm_id"]))
            r=records[key]
            if r["window"]!=window or r["next"]!=begin:raise ValueError("Incomplete/noncontiguous processor intervals")
            r["next"]=end
            if e["state"] not in ("task","wait","other"):raise ValueError("Unknown processor state")
            r[e["state"]+"_ns"]+=end-begin
            if e["state"]=="task":r["task_count"]+=1;r["last_task_end"]=end
            origins[key[:5]]=min(origins.get(key[:5],window[0]),window[0])
    if not records:raise ValueError("No processor events")
    rows=[]
    for key,r in sorted(records.items()):
        if r["next"]!=r["window"][1]:raise ValueError("Truncated processor window")
        row=dict(zip(("run_id","invocation","ngpu","E","rank","processor"),key))
        row.update(sm_id=r["sm_id"],task_count=r["task_count"],task_ms=r["task_ns"]/1e6,
                   wait_ms=r["wait_ns"]/1e6,other_ms=r["other_ns"]/1e6,
                   last_task_us=(r["last_task_end"]-origins[key[:5]])/1000 if r["last_task_end"] is not None else "",
                   block_exit_us=(r["window"][1]-origins[key[:5]])/1000)
        rows.append(row)
    a.output.mkdir(parents=True,exist_ok=False)
    write(a.output/"per_processor.csv",rows)
    rankgroups=defaultdict(list)
    for r in rows:rankgroups[r["run_id"],r["invocation"],r["ngpu"],r["E"],r["rank"]].append(r)
    summaries=[]
    for key,group in sorted(rankgroups.items()):
        counts=[r["task_count"] for r in group];work=[r["task_ms"] for r in group]
        finishes=[r["last_task_us"] for r in group if r["last_task_us"]!=""]
        row=dict(zip(("run_id","invocation","ngpu","E","rank"),key))
        row.update(processors=len(group),zero_task_processors=sum(c==0 for c in counts),
                   task_count_cv=st.pstdev(counts)/st.mean(counts) if st.mean(counts) else 0,
                   task_time_cv=st.pstdev(work)/st.mean(work) if st.mean(work) else 0,
                   last_task_spread_us=max(finishes)-min(finishes) if finishes else 0)
        summaries.append(row)
    write(a.output/"imbalance_summary.csv",summaries)
    ngs=sorted({r["ngpu"] for r in rows});experts=sorted({r["E"] for r in rows})
    first={}
    for r in rows:
        cfg=r["ngpu"],r["E"];identity=r["run_id"],r["invocation"]
        first[cfg]=min(first.get(cfg,identity),identity)
    for metric,label,stem in [
        ("task_count","Executed tasks","task_count_per_processor"),
        ("task_ms","Recorded task execution (ms)","task_time_per_processor"),
        ("wait_ms","Mailbox polling (ms)","waiting_per_processor"),
        ("last_task_us","Last task end since rank-local window start (µs)","last_task_completion")]:
        fig,axes=plt.subplots(len(experts),len(ngs),figsize=(5*len(ngs),2.8*len(experts)),squeeze=False,layout="constrained")
        for i,e in enumerate(experts):
            for j,ng in enumerate(ngs):
                ax=axes[i,j]
                group=[r for r in rows if (r["ngpu"],r["E"])==(ng,e) and (r["run_id"],r["invocation"])==first[ng,e]]
                for rank in sorted({r["rank"] for r in group}):
                    sub=[r for r in group if r["rank"]==rank and r[metric]!=""]
                    ax.scatter([r["processor"] for r in sub],[r[metric] for r in sub],s=8,alpha=.65,label=f"rank {rank}")
                ax.set_title(f"E={e}, {ng} GPU(s); invocation {first[ng,e][1]}")
                ax.set_xlabel("Logical processor block ID");ax.set_ylabel(label);ax.set_ylim(bottom=0)
                ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.suptitle("Representative first invocation per configuration; rank-local clocks",fontsize=11)
        save_figure(fig,a.output/(stem+".png"))
    print(f"Validated {len(rows)} processor windows across {len(summaries)} rank captures; wrote {a.output}")
    print("Graphs use the first invocation per configuration; CSVs retain all invocations. No GPU clocks aligned.")
if __name__=="__main__":main()
