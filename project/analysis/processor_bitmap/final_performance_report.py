"""Audit and plot complete primary data separately from a failed profiling phase."""
import argparse,csv,json,hashlib,statistics as st
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,rows):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(fig,out,name):
 fig.tight_layout()
 for ext in ('png','pdf','svg'):fig.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight')
 plt.close(fig)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=Path(__file__).resolve().parents[3];run=a.run.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
 rows=read(run/'measurements.csv');primary=[r for r in rows if r['mode']=='perf'];assert len(primary)==8
 meta=json.loads((run/'metadata.json').read_text());validation=Path(meta['validation']);gate=json.loads((run/'validation.json').read_text());vg=json.loads((validation/'validation.json').read_text())
 assert vg['correctness_pass'] and vg['criterion']=='bf16-order'
 audit=dict(primary_invocations=8,whole_job_completed=False,profiling_phase_complete=False,primary_bf16_order_pass=True,original_tolerance_failures_preserved=True,criterion='bf16-order',per_invocation=[])
 for r in primary:
  folder=run/r['invocation'];g=json.loads((folder/'order-aware-validation.json').read_text());assert g['experts']['all_expert_bitwise_equal'] and g['experts']['all_expert_tolerance_pass'] and g['orders']['pass_exact_legal_orders']
  audit['per_invocation'].append(dict(invocation=r['invocation'],E=int(r['E']),variant=r['variant'],all_output_values_order_reachable=True,original_tolerance_failures={k:v['tolerance_failures'] for k,v in json.loads((folder/'numerics.json').read_text()).items() if k!='reference_diagnostics'}))
 for e in (64,128):
  folders=[run/r['invocation'] for r in primary if int(r['E'])==e]
  for suffix in ('digests.csv','routing.csv','reference.bf16'):assert len({digest(folder/('validation.rank0.'+suffix)) for folder in folders})==1
  assert digest(run/f'routing-E{e}-seed3600.bin')==digest(validation/f'routing-E{e}-seed3600.bin')
 flags=[]
 for v in ('baseline','bitmap'):
  b=root/f'csrc/cmake-build-bitmap-{v}-perf';cache=(b/'CMakeCache.txt').read_text()
  for flag in ('FLASHMOE_PROJECT_TRACE','FLASHMOE_SCHED_TRACE','FLASHMOE_SELECTION_PROFILE'):assert flag+':BOOL=OFF' in cache
  assert 'FLASHMOE_TEST_BM:STRING=128' in cache and 'CMAKE_BUILD_TYPE:STRING=Release' in cache
  assert digest(b/'testFlashMoE')==meta['binary_sha256'][v+'-perf']
  flags.append(next(x for x in (b/'CMakeFiles/testFlashMoE.dir/flags.make').read_text().splitlines() if x.startswith('CUDA_FLAGS =')))
 assert flags[0]==flags[1]
 vm=json.loads((validation/'metadata.json').read_text());assert all(digest(root/p)==h for p,h in vm['source_sha256'].items())
 audit.update(matching_routing_inputs_weights_reference=True,equivalent_compiler_flags=True,primary_instrumentation_compiled_out=True,source_hashes_match_validation=True,warning='Scalar order acceptance plus coverage is not a formal proof of no races. Original deterministic reference tolerances fail.')
 (out/'primary-audit.json').write_text(json.dumps(audit,indent=2)+'\n');write(out/'all_measurements.csv',rows)
 summaries=[];comparisons=[];pairs=[]
 for e in (64,128):
  group={v:[float(r['time_ms']) for r in primary if int(r['E'])==e and r['variant']==v] for v in ('baseline','bitmap')}
  for v,values in group.items():
   tp=[4096000/t for t in values];summaries.append(dict(E=e,variant=v,n=len(values),mean_ms=st.mean(values),median_ms=st.median(values),sd_ms=st.stdev(values),min_ms=min(values),max_ms=max(values),throughput_mean_tokens_s=st.mean(tp),throughput_sd_tokens_s=st.stdev(tp)))
  b,m=st.mean(group['baseline']),st.mean(group['bitmap']);comparisons.append(dict(E=e,bitmap_minus_original_ms=m-b,latency_reduction_us=(b-m)*1000,latency_change_pct=100*(m/b-1),speedup=b/m,throughput_gain_pct=100*(st.mean(4096000/t for t in group['bitmap'])/st.mean(4096000/t for t in group['baseline'])-1)))
  for rep in (0,1):
   pair={r['variant']:float(r['time_ms']) for r in primary if int(r['E'])==e and int(r['repetition'])==rep};pairs.append(dict(E=e,repetition=rep,original_ms=pair['baseline'],bitmap_ms=pair['bitmap'],speedup=pair['baseline']/pair['bitmap'],latency_change_pct=100*(pair['bitmap']/pair['baseline']-1)))
 write(out/'latency_throughput_summary.csv',summaries);write(out/'comparisons.csv',comparisons);write(out/'paired_results.csv',pairs)
 for metric,ylabel,name,title,scale in [('time_ms','Layer latency (ms)','latency_comparison','Layer Latency: Original vs. Bitmap',1),('throughput','Input throughput (million tokens/s)','throughput_comparison','Input Throughput: Original vs. Bitmap',1e6)]:
  fig,ax=plt.subplots(figsize=(6.5,4))
  for i,(v,label) in enumerate([('baseline','Original'),('bitmap','Bitmap')]):
   values=[]
   for e in (64,128):
    a0=[float(r['time_ms']) for r in primary if int(r['E'])==e and r['variant']==v];values.append(a0 if metric=='time_ms' else [4096000/t/scale for t in a0])
   positions=[j+(i-.5)*.34 for j in range(2)];ax.bar(positions,[st.mean(x) for x in values],.34,yerr=[st.stdev(x) for x in values],capsize=4,label=label,alpha=.8)
   for x,vals in zip(positions,values):ax.scatter([x-.025,x+.025],vals,color='black',s=16,zorder=3)
  ax.set_xticks([0,1],[64,128]);ax.set(xlabel='Total experts',ylabel=ylabel,title=title);ax.legend();ax.set_ylim(bottom=0)
  fig.text(.5,.01,'BF16-order criterion; mean ± sample SD; dots = 2 process measurements',ha='center',fontsize=8);fig.subplots_adjust(bottom=.2);save(fig,out,name)
 fig,axs=plt.subplots(1,2,figsize=(9,3.8))
 for e in (64,128):
  ps=[r for r in pairs if r['E']==e]
  for ax,key in zip(axs,('speedup','latency_change_pct')):ax.scatter([e-2,e+2],[r[key] for r in ps],s=30)
 axs[0].axhline(1,color='gray',linestyle='--');axs[1].axhline(0,color='gray',linestyle='--')
 axs[0].set(ylabel='Original / bitmap latency',title='Scheduler Speedup');axs[1].set(ylabel='Bitmap latency change (%)',title='Latency Change vs. Original')
 for ax in axs:ax.set_xlabel('Total experts');ax.set_xticks([64,128])
 fig.text(.5,.01,'Two matched pairs; negative latency change means lower latency. No significance claim.',ha='center',fontsize=8);save(fig,out,'speedup_latency_change')
 prof=run/'008-baseline-profile-E64-seed3600';cs=read(prof/'selection.rank0.counters.csv');ps=[r for r in cs if r['role']=='processor'];ss=[r for r in cs if r['role']=='os'];probe=read(prof/'selection.rank0.probe.csv')[0];work=[int(r['task_ns']) for r in ps];counts=[int(r['tasks']) for r in ps]
 diag=dict(E=64,variant='baseline',captures=1,selection_mean_lane_us=sum(int(r['selection_ns']) for r in ss)/32000,checks=sum(int(r['checks']) for r in ss),nonempty_checks=sum(int(r['hits']) for r in ss),tasks=sum(counts),assignments=sum(int(r['assignments']) for r in ss),mailbox_mean_ms=st.mean(int(r['wait_ns']) for r in ps)/1e6,task_time_cv_pct=100*st.pstdev(work)/st.mean(work),task_count_cv_pct=100*st.pstdev(counts)/st.mean(counts),task_count_min=min(counts),task_count_max=max(counts),active_overhead_pct=100*(float(probe['on_ms'])/st.mean([float(probe['off_before_ms']),float(probe['off_after_ms'])])-1),**probe)
 write(out/'available_profile.csv',[diag])
 table=[['Selection (mean lane µs)',f"{diag['selection_mean_lane_us']:.3f}",'Unavailable','Not run','Not run'],['Mailbox (mean ms/processor)',f"{diag['mailbox_mean_ms']:.3f}",'Unavailable','Not run','Not run'],['Active recorder slowdown',f"{diag['active_overhead_pct']:.2f}%",'Unavailable','Not run','Not run'],['Executed tasks',str(diag['tasks']),'Unavailable','Not run','Not run']]
 fig,ax=plt.subplots(figsize=(10,2.5));ax.axis('off');t=ax.table(cellText=table,colLabels=['Instrumented metric','E64 original','E64 bitmap','E128 original','E128 bitmap'],loc='center',cellLoc='center',colWidths=[.34,.17,.17,.16,.16]);t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,1.6);ax.set_title('Profiling Coverage — Incomplete Due to Storage Quota',fontsize=12);save(fig,out,'profiling_coverage')
 report=f'''# Original vs. bitmap: performance job 62711022

Build 62711021 completed 0:0 in 12m49s. Experiment 62711022 failed 1:0 after 7m26s DURING profiling, after all eight planned primary invocations completed and passed the approved BF16-order checks. Primary data are complete; profiling data are incomplete. Original job validation.json remains untouched (performance_complete=false refers to the whole workflow). This report's primary-audit.json independently verifies all eight primary results; no failed invocation was used as a timing sample.

## Uninstrumented primary results

| E | Variant | n | Mean / median ms | Sample SD ms | Min–max ms | Mean input tokens/s ± SD |
|---|---|---:|---:|---:|---:|---:|
'''
 for r in summaries:report+=f"| {r['E']} | {r['variant']} | {r['n']} | {r['mean_ms']:.6f} / {r['median_ms']:.6f} | {r['sd_ms']:.6f} | {r['min_ms']:.6f}–{r['max_ms']:.6f} | {r['throughput_mean_tokens_s']:.1f} ± {r['throughput_sd_tokens_s']:.1f} |\n"
 report+='\n| E | Bitmap − original ms | Latency reduction µs | Latency change | Speedup | Throughput gain |\n|---|---:|---:|---:|---:|---:|\n'
 for r in comparisons:report+=f"| {r['E']} | {r['bitmap_minus_original_ms']:.6f} | {r['latency_reduction_us']:.3f} | {r['latency_change_pct']:.3f}% | {r['speedup']:.5f}× | {r['throughput_gain_pct']:.3f}% |\n"
 report+='''
All measurements are included. n=2 independent process invocations per variant/configuration, same seed/fixture, alternating baseline/bitmap order. Each process averages 1,024 timed kernel executions after the configured warmup. These executions are NOT independent process repeats. With two samples, mean and median coincide. Both paired comparisons show lower bitmap latency, but no reliable significance/generalization claim follows from n=2. No confidence intervals or cherry-picked exclusions are used.

## Comparability and numerical acceptance

Identical per-E route fixture hashes, ordered routing records, input/weight fingerprints and deterministic references across every primary invocation; one physical A100-SXM4-40GB GPU, 108 SMs, 216 blocks, 128 threads/block, BF16, S4096/H2048/I1408, top-k6, bM128. Equivalent Release CUDA optimization flags and matching recorded binary hashes were checked; C++ source hashes match successful validation 62708578. Primary PROJECT_TRACE/SCHED_TRACE/SELECTION_PROFILE are all OFF. Gate/replay/file IO/reference/error checks are outside timed layer execution. Throughput is nominal 4,096 input tokens divided by latency, not accepted assignments or full-model inference; gate is excluded.

All eight primary invocations have exact expert/reference agreement and exact order-reachable validated outputs. Original reference and direct-output tolerance failures remain in numerics.json, pair JSONs and the untouched validation.json; acceptance is explicitly under the approved BF16-order model, not the old deterministic oracle. Scalar reachability plus coverage is not a formal proof of no races.

## Instrumented diagnostics — not primary timings

Only the original E64 profile finished: selection mean lane time 396.288 µs, 8,600 slot checks, 8,097 nonempty checks; mean thread-0 mailbox polling 2.16734 ms/processor; 8,256 assignments/tasks, task counts 35–39/processor, count CV 1.942%, task-time CV 5.690%. One capture, no across-invocation variability estimate. Mean-lane inclusive duration is not additive wall time. Mailbox polling includes handoff/shutdown and is not automatically scheduler overhead; task time is a thread-0 region.

OFF/ON/OFF kernel times: 5.16755 / 6.06682 / 5.25590 ms. Active recording slowdown 16.407%; OFF drift 1.710%. This is distinct from primary-versus-profile-build footprint and launch-mode differences.

Bitmap E64 profiling aborted while writing expert snapshots (exit 134, Cannot write expert snapshot); home quota was 40.81/40.00 GiB. E128 profiles were never reached. Partial failed files are retained, not accepted as validated measurements. No bitmap selection/polling/balance/overhead numbers are available; do not fill them with zero or substitute earlier high-overhead causal traces. Consequently, we CANNOT establish that selection overhead decreased or attribute the small layer gains to selection savings. Reduced consumer atomics and increased publisher contention are hypotheses, not measured causal findings.

## Storage preservation

Only .bf16/.f32 raw snapshots from this run were relocated after user approval. All 3,412 source/destination files had counts, byte sizes and SHA256 checksums verified before removing home copies; original paths were replaced with file symlinks and verified. Reports, CSVs, logs, code and figures remain in final_proj. See relocation-manifest.json in the run root for every file/hash, original/scratch path and 3.846 GiB logical bytes freed. Scratch is purgeable; preserve these artifacts in durable storage before long-term publication.

## Poster recommendation and next experiment

Use latency_comparison plus speedup_latency_change; throughput_comparison is optional because it is derived from latency. Caption: one A100, fixed replay/tiling, BF16-order criterion, n=2; preliminary observed reductions. profiling_coverage is an honest completeness table, not evidence of scheduler efficiency. Do not show a fabricated selection/mailbox comparison.

Given the deadline, a four-GPU follow-up is lower priority: finish the missing lightweight diagnostics and obtain more one-GPU process repeats before spending on multi-GPU scaling. If time remains and separately approved, a small four-GPU pilot could test whether these modest gains persist, but needs appropriate replay support (currently one GPU only) and cannot be obtained simply by changing --gpus. No new jobs were submitted.
'''
 (out/'REPORT.md').write_text(report)
 print(json.dumps(dict(primary_audit_pass=True,summary=summaries,comparisons=comparisons,profile=diag,output=str(out)),indent=2))
if __name__=='__main__':main()
