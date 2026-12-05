"""Audit measured expert counts; derive row tiles using the actual kernel rules."""
import argparse,csv,statistics
from collections import defaultdict
from pathlib import Path
from metrics import tile_metrics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"expert_granularity"))
from plotting import lineplot,plt,save_figure

def write(path,rows):
    if not rows:return
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def audit(rows):
    experts=[];tiles=[];ranks=defaultdict(list);seen=set()
    keys=("run_id","invocation","ngpu","E","source_rank")
    for original in rows:
        row=dict(original)
        for k in ("ngpu","E","source_rank","S","H","I","k","EC","bM","bN0","bN1","expert_id","raw_assignments"):
            row[k]=int(row[k])
        identity=tuple(row[k] for k in keys)+(row["expert_id"],)
        if identity in seen:raise ValueError("Duplicate source/expert counts")
        seen.add(identity)
        if not 0<=row["expert_id"]<row["E"] or not 0<=row["source_rank"]<row["ngpu"]:
            raise ValueError("Invalid source/expert identity")
        if row["I"]%row["bN0"] or row["H"]%row["bN1"]:
            raise ValueError("Unsupported non-divisible column tile dimensions")
        m=tile_metrics(row["raw_assignments"],row["EC"],row["bM"])
        record=dict(row,**{k:v for k,v in m.items() if k!="raw_assignments"})
        n0=row["I"]//row["bN0"];n1=row["H"]//row["bN1"]
        record.update(predicted_GEMM0=m["row_tiles"]*n0,predicted_GEMM1=m["row_tiles"]*n1,
                      predicted_Combine=m["row_tiles"]*n1)
        experts.append(record);ranks[tuple(row[k] for k in keys)].append(record)
        for tile in range(m["row_tiles"]):
            valid=min(row["bM"],m["accepted_assignments"]-tile*row["bM"])
            tiles.append(dict(run_id=row["run_id"],invocation=row["invocation"],ngpu=row["ngpu"],
                              E=row["E"],source_rank=row["source_rank"],expert_id=row["expert_id"],
                              row_tile=tile,valid_rows=valid,tile_rows=row["bM"],
                              GEMM0_columns=n0,GEMM1_columns=n1,Combine_columns=n1,
                              provenance="derived_from_measured_counts_and_kernel_rules"))
    inv=defaultdict(list)
    for key,records in ranks.items():
        first=records[0]
        if len(records)!=first["E"]:raise ValueError("Missing expert-count rows")
        if any(any(r[k]!=first[k] for k in ("S","H","I","k","EC","bM","bN0","bN1")) for r in records):
            raise ValueError("Inconsistent workload metadata")
        if sum(r["raw_assignments"] for r in records)!=first["S"]*first["k"]:
            raise ValueError("Raw counts do not conserve S*k assignments; inspect gate/count semantics")
        inv[key[:4]].append(records)
    summaries=[]
    fields=("raw_assignments","accepted_assignments","dropped_assignments","allocated_slots",
            "active_tile_slots","row_tiles","full_tiles","partial_tiles","unused_allocated_tiles",
            "predicted_GEMM0","predicted_GEMM1","predicted_Combine")
    for key,rank_groups in sorted(inv.items()):
        if {g[0]["source_rank"] for g in rank_groups}!=set(range(key[2])):
            raise ValueError("Missing source ranks")
        flat=[r for g in rank_groups for r in g];first=flat[0]
        if any(any(r[k]!=first[k] for k in ("S","H","I","k","EC","bM","bN0","bN1")) for r in flat):
            raise ValueError("Mismatched workloads across source ranks")
        out=dict(zip(keys[:4],key))
        out["bM"]=first["bM"]
        for field in fields:out[field]=sum(r[field] for r in flat)
        out["occupancy_pct"]=100*out["accepted_assignments"]/out["active_tile_slots"] if out["active_tile_slots"] else 0
        out["dropped_pct"]=100*out["dropped_assignments"]/out["raw_assignments"]
        out["partial_tiles_pct"]=100*out["partial_tiles"]/out["row_tiles"] if out["row_tiles"] else 0
        summaries.append(out)
    return experts,tiles,summaries

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--counts",type=Path,required=True)
    p.add_argument("--trace-tasks",type=Path,help="task_metrics.csv from the SAME captured invocations")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    with a.counts.open() as f:raw=list(csv.DictReader(f))
    if not raw:p.error("Empty expert-count file")
    experts,tiles,summaries=audit(raw)
    # Refuse to overwrite prior analyses.
    a.output.mkdir(parents=True,exist_ok=False)
    write(a.output/"expert_occupancy.csv",experts)
    write(a.output/"derived_row_tiles.csv",tiles)
    write(a.output/"invocation_summary.csv",summaries)
    if a.trace_tasks:
        measured={}
        with a.trace_tasks.open() as f:
            for r in csv.DictReader(f):
                key=(r["run_id"],r["invocation"],int(r["ngpu"]),int(r["E"]),r["task_type"])
                if key in measured:raise ValueError("Duplicate trace task summary")
                measured[key]=int(r["total_count"])
        checks=[]
        for r in summaries:
            key=(r["run_id"],r["invocation"],r["ngpu"],r["E"])
            for kind,name in [("0","GEMM0"),("1","GEMM1"),("2","Combine")]:
                if key+(kind,) not in measured:raise ValueError("Trace tasks must match the exact audited invocation")
                predicted=r["predicted_"+name];actual=measured[key+(kind,)]
                checks.append(dict(zip(("run_id","invocation","ngpu","E"),key),task_type=name,
                                   predicted=predicted,recorded=actual,difference=actual-predicted))
        write(a.output/"task_count_validation.csv",checks)
        if any(c["difference"] for c in checks):
            raise ValueError("Predicted and executed task counts differ: inspect task_count_validation.csv")
    for field,name,title,ylabel in [
        ("occupancy_pct","valid_row_occupancy","Valid rows in scheduled tiles","Accepted token rows / scheduled row slots (%)"),
        ("dropped_pct","capacity_clipping","Assignments excluded by expert capacity","Dropped token-expert assignments (%)"),
        ("partial_tiles_pct","partial_tiles","Partially filled scheduled row tiles","Partial row tiles (%)")]:
        values=defaultdict(list)
        for r in summaries:values[r["ngpu"],r["E"],r["bM"]].append(r[field])
        curves=defaultdict(list)
        for (ng,e,bm),v in sorted(values.items()):
            curves[f"{ng} GPU, {bm}-row tiles"].append((e,statistics.mean(v),statistics.stdev(v) if len(v)>1 else 0))
        lineplot(a.output/(name+".png"),curves,title,ylabel)
    # Histogram describes row tiles, not column-task-weighted occupancy.
    fig,ax=plt.subplots(figsize=(8,4.8),layout="constrained")
    hist=defaultdict(list)
    for r in tiles:hist[r["ngpu"],r["E"],r["tile_rows"]].append(r["valid_rows"])
    for (ng,e,bm),v in sorted(hist.items()):
        bins=list(range(0,bm+1,8))
        if bins[-1]!=bm:bins.append(bm)
        ax.hist(v,bins=bins,histtype="step",density=True,label=f"{ng} GPU, E={e}, bM={bm}")
    ax.set_xlabel("Valid token rows per scheduled row tile")
    ax.set_ylabel("Density across recorded row tiles")
    ax.set_title("Row-tile occupancy derived from measured routing counts")
    ax.legend(fontsize=8)
    save_figure(fig,a.output/"valid_rows_histogram.png")
    print(f"Wrote measured-count audit and derived-tile figures: {a.output}")
    print("Unused allocated tiles are not empty executed tasks. This is not tensor-core utilization.")

if __name__=="__main__":main()
