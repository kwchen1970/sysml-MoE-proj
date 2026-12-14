"""Audit fixed workloads/binaries and explain completed follow-up measurements."""
import argparse
import csv
import hashlib
import json
import re
import statistics as st
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()
def rows(path):
    with path.open() as handle:return list(csv.DictReader(handle))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    base=ROOT/'project/results/processor_bitmap/replay'
    runs={'legacy':base/'performance-62711022','followup':base/'followup-primary-62726574','profiling':base/'followup-profiling-62726573'}
    validation=base/'validation-62708578'
    audit=dict(workloads={},binaries={},gpus={},original_tolerances_unchanged=dict(rtol=.08,atol=.008))
    old=json.loads((runs['legacy']/'metadata.json').read_text())
    for name,run in runs.items():
        gate=json.loads((run/'validation.json').read_text())
        assert gate['selected_criterion_pass'] and gate['criterion']=='bf16-order'
        if name!='legacy':assert gate['performance_complete']
        metadata=json.loads((run/'metadata.json').read_text())
        assert all(metadata[k]==v for k,v in dict(S=4096,H=2048,I=1408,k=6,bM=128).items())
        for key,digest in metadata['binary_sha256'].items():assert old['binary_sha256'][key]==digest
        fingerprints={64:set(),128:set()};routes={64:set(),128:set()};references={64:set(),128:set()};uuids=set();counts={}
        for row in rows(run/'measurements.csv'):
            if name=='legacy' and row['mode']!='perf':continue
            e=int(row['E']);folder=run/row['invocation']
            assert all(int(row[k])==v for k,v in dict(S=4096,H=2048,I=1408,k=6,bM=128).items())
            assert (int(row['graph_launches']),int(row['warmup']),int(row['runs']))==((0,128,2) if name=='profiling' else (8,128,128))
            assert float(row['rtol'])==.08 and float(row['atol'])==.008
            assert row['GPU']=='NVIDIA A100-SXM4-40GB'
            orders=json.loads((folder/'order-aware-validation.json').read_text())
            assert orders['experts']['all_expert_bitwise_equal'] and orders['experts']['all_expert_tolerance_pass'] and orders['orders']['pass_exact_legal_orders']
            for stage,values in json.loads((folder/'numerics.json').read_text()).items():
                if stage=='reference_diagnostics':continue
                assert values['actual_nonfinite']==values['reference_nonfinite']==0
            fingerprints[e].add(sha(folder/'validation.rank0.digests.csv'))
            routes[e].add(sha(folder/'validation.rank0.routing.csv'))
            references[e].add(sha(folder/'validation.rank0.reference.bf16'))
            uuids.update(re.findall(r'UUID=([0-9a-f]+)',(folder/'stderr.log').read_text()))
            key=f"E{e}-{row['variant']}";counts[key]=counts.get(key,0)+1
        expected={'legacy':2,'followup':8,'profiling':3}[name]
        assert len(counts)==4 and all(n==expected for n in counts.values())
        audit['gpus'][name]=sorted(uuids)
        audit['workloads'][name]=dict(counts=counts,input_weight_digest_sha256={e:list(x) for e,x in fingerprints.items()},ordered_routing_sha256={e:list(x) for e,x in routes.items()},reference_output_sha256={e:list(x) for e,x in references.items()})
    for e in (64,128):
        fixture=sha(validation/f'routing-E{e}-seed3600.bin')
        for run in runs.values():assert sha(run/f'routing-E{e}-seed3600.bin')==fixture
        for field in ('input_weight_digest_sha256','ordered_routing_sha256','reference_output_sha256'):
            unique=set(x for value in audit['workloads'].values() for x in value[field][e]);assert len(unique)==1,(e,field)
    sources=json.loads((validation/'metadata.json').read_text())['source_sha256']
    for relative,digest in sources.items():assert sha(ROOT/relative)==digest
    for mode in ('perf','profile'):
        flags=[]
        for variant in ('baseline','bitmap'):
            binary=ROOT/f'csrc/cmake-build-bitmap-{variant}-{mode}/testFlashMoE'
            key=f'{variant}-{mode}';assert sha(binary)==old['binary_sha256'][key]
            cache=(binary.parent/'CMakeCache.txt').read_text()
            for option,on in [('FLASHMOE_PROCESSOR_BITMAP',variant=='bitmap'),('FLASHMOE_SELECTION_PROFILE',mode=='profile'),('FLASHMOE_PROJECT_TRACE',False),('FLASHMOE_SCHED_TRACE',False)]:
                assert f'{option}:BOOL={"ON" if on else "OFF"}' in cache
            flag=next(x for x in (binary.parent/'CMakeFiles/testFlashMoE.dir/flags.make').read_text().splitlines() if x.startswith('CUDA_FLAGS ='))
            flags.append(flag);audit['binaries'][key]=dict(sha256=sha(binary),compiler_flags=flag)
        assert len(set(flags))==1
    audit['pass']=True
    (args.report/'workload-binary-audit.json').write_text(json.dumps(audit,indent=2))
    profile=rows(args.report/'profile_summary.csv');pairs=rows(args.report/'paired_primary.csv')
    lines=['# Findings and poster guidance','','All targets were collected: three matched profiling pairs and eight new primary pairs per E, plus the preserved two legacy pairs. No measurements were discarded. Primary has detailed and aggregate profiling compiled out. Both new jobs completed successfully: 62726573 in 9m37s, 62726574 in 24m42s. No replacement beyond these approved jobs was submitted.','','## Measured outcome','']
    for e in (64,128):
        ps={r['variant']:r for r in profile if int(r['E'])==e}
        selection=100*(1-float(ps['bitmap']['selection_us_mean'])/float(ps['baseline']['selection_us_mean']))
        polling=100*(1-float(ps['bitmap']['mailbox_ms_mean'])/float(ps['baseline']['mailbox_ms_mean']))
        new=[r for r in pairs if int(r['E'])==e and r['run']==runs['followup'].name]
        gains=[-float(r['change_pct']) for r in new]
        lines.append(f"- E{e}: new-only mean paired latency reduction {st.mean(gains):.3f}%; {sum(x>0 for x in gains)}/{len(gains)} matched pairs favor bitmap. Instrumented mean lane-selection time is {selection:.2f}% lower; mean processor polling is {polling:.2f}% lower.")
    lines+=['','The bitmap hypothesis is supported for reducing the observed selection cost, and a small uninstrumented latency gain reproduces in this fixed-workload experiment. The optimization is useful but does not produce a large layer speedup. We cannot attribute the entire primary gain specifically to the measured selection savings, and cannot infer reduced atomic contention from check counts.','','E64 mailbox differences are small compared with capture variability. E128 polling falls more clearly in these captures, but both are perturbed diagnostic measurements, not idle-cause measurements. Workload balance does not uniformly improve: task-count CV rises at E64 and falls at E128, while task-time CV is similar at E64 and rises at E128.','','## Controls and limits','','The workload-binary audit confirms exact routing fixture bytes, identical ordered routing CSVs, identical input/weight digest files and identical reference outputs across all included invocations at each E. All new outputs pass exact expert agreement and approved BF16-order reachability, with no nonfinite values. Source and binary hashes match the previous validation/performance artifacts; compiler optimization flags are equivalent for each comparison. No rebuild or production change was made. The preserved semantic trace validation is not a new per-invocation trace proof in uninstrumented timing.','','Original tolerance failures remain in original_tolerance_failures.csv and the per-invocation reports. They were not relaxed. Legal scalar BF16-order reachability and prior task coverage are not a formal proof against races.','','Active profiling slowdown is 13.65%/16.05% at E64 (original/bitmap), and 35.68%/23.21% at E128. Absolute diagnostic times must therefore be interpreted conservatively. OFF/ON/OFF comparisons use the same profile binary and launch settings; raw profile-build timing is not compared to graph-launched primary timing as an overhead estimate.','','Legacy and follow-up timings shift between jobs. Their physical GPU UUIDs are recorded in workload-binary-audit.json. Prefer the eight-pair new-only estimate for the reproduction claim, while reporting legacy and pooled statistics transparently. Bootstrap intervals are conditional on the observed process pairs; they do not capture clock drift, systematic device/job effects, or generalization across routing fixtures and models.','','## Recommended poster figures','','1. `speedup_uncertainty` for paired gains and variability. Pair it with the new-only numbers in the caption; plotted points include both cohorts.','2. `processor_selection` for the profiling hypothesis, labeled as instrumented n=3 with sample-SD error bars.','3. `latency_by_cohort` to show the preserved legacy results, reproduction, and pooled results without hiding the job-to-job shift.','','`throughput` is valid but largely restates fixed-token latency. Use `profiling_overhead`, `mailbox`, `availability_checks` and the two imbalance figures as supporting evidence. All 12 figure stems have PNG, PDF and SVG versions.','','Baseline checks are processor slots; bitmap checks are packed words. Different units preclude interpreting count ratios as equivalent operations or contention reduction.','','## Storage and reproducibility','','Large arrays remain in scratch, with repository-local symlinks. Final tables, source, audit, logs and figures remain under final_proj. The failed jobs 62725298/62725299 and previous eight successful timings are preserved. Regenerate into a new output directory using the command in project/experiments/processor_bitmap/FOLLOWUP.md.']
    (args.report/'FINDINGS.md').write_text('\n'.join(lines)+'\n')
    print('Workload/binary audit passed:',args.report/'workload-binary-audit.json')
if __name__=='__main__':main()
