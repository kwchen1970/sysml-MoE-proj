"""Small matched one-GPU pilot; intended only for an explicitly submitted Slurm job."""
import argparse,csv,hashlib,json,os,random,subprocess,sys,math
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'project/scripts/expert_granularity'))
from run import parse_output,FIELDS
sys.path.insert(0,str(ROOT/'project/analysis/processor_bitmap'))
from numerics import inspect,metrics,bf16
sys.path.insert(0,str(ROOT/'project/analysis/scheduler_profiling'))
from analyze_causal import read,validate


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path);p.add_argument('--repetitions',type=int,default=2);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):p.error('Requires an approved Slurm GPU allocation')
    if a.repetitions<2:p.error('At least two matched repetitions')
    os.chdir(ROOT);job=os.environ['SLURM_JOB_ID'];out=a.output or ROOT/'project/results/processor_bitmap/raw'/f'pilot-{job}'
    out=out.resolve();out.mkdir(parents=True,exist_ok=False)
    binary={}
    for mode in ('perf','profile','causal'):
        for variant in ('baseline','bitmap'):
            binary[variant,mode]=ROOT/f'csrc/cmake-build-bitmap-{variant}-{mode}/testFlashMoE'
            if not binary[variant,mode].is_file():p.error(f'Missing binary {binary[variant,mode]}')
            cache=binary[variant,mode].parent/'CMakeCache.txt';settings=cache.read_text()
            expected={'FLASHMOE_PROCESSOR_BITMAP':variant=='bitmap','FLASHMOE_SELECTION_PROFILE':mode=='profile','FLASHMOE_SCHED_TRACE':mode=='causal','FLASHMOE_PROJECT_TRACE':False}
            if any(f'{key}:BOOL={"ON" if val else "OFF"}' not in settings for key,val in expected.items()) or 'FLASHMOE_TEST_BM:STRING=128' not in settings:
                p.error(f'Build settings mismatch: {cache}')
    meta=dict(job_id=job,account=os.environ.get('SLURM_JOB_ACCOUNT'),gpu_count=1,S=4096,H=2048,I=1408,k=6,tile_rows=128,
              binary_sha256={f'{v}-{m}':hashlib.sha256(path.read_bytes()).hexdigest() for (v,m),path in binary.items()},
              git_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              working_diff=subprocess.check_output(['git','diff','--','csrc','project/scripts/processor_bitmap','project/analysis/processor_bitmap'],text=True),
              seed_note='Matched uint64 master seeds; mt19937_64 generates all tensor seeds; verify input/routing artifacts before acceptance.')
    source_paths=sorted(p for directory in ('csrc/include','csrc/tests') for p in (ROOT/directory).rglob('*') if p.is_file() and p.suffix in ('.cuh','.cu','.h'))
    meta['source_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2));(out/'source').mkdir()
    for path in source_paths:
        dest=out/'source'/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes())
    for path in [ROOT/'csrc/tests/flashmoe.cu',*ROOT.glob('csrc/tests/*bitmap*'),*ROOT.glob('csrc/include/flashmoe/infra/*availability*'),*ROOT.glob('csrc/include/flashmoe/infra/selection*'),ROOT/'csrc/include/flashmoe/scheduler.cuh',ROOT/'csrc/include/flashmoe/processor.cuh',Path(__file__)]:
        (out/'source'/path.name).write_bytes(path.read_bytes())
    reports=[];measurements=[];inv=0
    def launch(variant,mode,e,seed,rep,validation=False):
        nonlocal inv
        ident=f'{inv:03d}-{variant}-{mode}-E{e}-seed{seed}';inv+=1;folder=out/ident;folder.mkdir()
        env=os.environ.copy()
        for key in ('FLASHMOE_TRACE_PREFIX','FLASHMOE_CAUSAL_PREFIX','FLASHMOE_OCCUPANCY_PREFIX','FLASHMOE_SELECTION_PREFIX','FLASHMOE_VALIDATION_PREFIX'):env.pop(key,None)
        env['FLASHMOE_SEED']=str(seed)
        if validation:env['FLASHMOE_VALIDATION_PREFIX']=str(folder/'validation')
        if mode=='profile':env['FLASHMOE_SELECTION_PREFIX']=str(folder/'selection')
        if mode=='causal':env['FLASHMOE_CAUSAL_PREFIX']=str(folder/'causal-000')
        timing=['8','128','128'] if mode=='perf' else ['1','2','2']
        cmd=['bash',str(ROOT/'project/scripts/expert_granularity/launch_single_node.sh'),'1',str(binary[variant,mode]),'4096','2048','1408',str(e),'6',*timing]
        (folder/'command.json').write_text(json.dumps(dict(command=cmd,seed=seed,variant=variant,mode=mode)))
        print(f'{ident}',flush=True)
        # Bounded step: no deadlock can consume the whole allocation indefinitely.
        try:r=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=150)
        except subprocess.TimeoutExpired as exc:
            (folder/'timeout.txt').write_text(str(exc));raise
        (folder/'stdout.log').write_text(r.stdout);(folder/'stderr.log').write_text(r.stderr);r.check_returncode()
        rows=parse_output(r.stdout,1,(4096,2048,1408,e,6))
        if len(rows)!=1 or rows[0]['GPU']!='NVIDIA A100-SXM4-40GB' or int(rows[0]['bM'])!=128:raise ValueError('Unexpected GPU/tiling')
        measurements.append(dict(invocation=ident,variant=variant,mode=mode,seed=seed,repetition=rep,**rows[0]))
        with (out/'measurements.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(measurements[0]));w.writeheader();w.writerows(measurements)
        if validation:
            prefix=folder/'validation.rank0';metadata=json.loads(Path(str(prefix)+'.metadata.json').read_text())
            report=inspect(prefix,metadata)
            (folder/'numerics.json').write_text(json.dumps(report,indent=2));reports.append((ident,report))
        return folder
    def compare_inputs(base,opt):
        for suffix in ('digests.csv','routing.csv'):
            if (base/f'validation.rank0.{suffix}').read_bytes()!=(opt/f'validation.rank0.{suffix}').read_bytes():raise ValueError('Matched inputs/routing differ')
        if (base/'validation.rank0.reference.bf16').read_bytes()!=(opt/'validation.rank0.reference.bf16').read_bytes():raise ValueError('Matched reference outputs differ')
    structural=[];matched=[]
    # Validation mode uses causal builds, never primary performance measurements.
    for e in (64,128):
        folders=[launch(v,'causal',e,3600,0,True) for v in ('baseline','bitmap')]
        for folder in folders:
            events=read(folder/'causal-000.rank0.events.csv');counters=read(folder/'causal-000.rank0.counters.csv')
            if any(c['dropped'] for c in counters):raise ValueError('Dropped causal events')
            tasks=validate(events)
            route_counts=Counter()
            with (folder/'validation.rank0.routing.csv').open() as f:
                for row in csv.reader(f):route_counts[int(row[0])]+=1
            expected=sum(math.ceil(n/128)*(11+16+16) for n in route_counts.values())
            if len(tasks)!=expected:raise ValueError(f'Expected {expected} tasks, captured {len(tasks)}')
            structural.append(dict(invocation=folder.name,expected_tasks=expected,executed_tasks=len(tasks),dropped=0))
        base,opt=folders
        compare_inputs(base,opt)
        pair=metrics(bf16(opt/'validation.rank0.final.bf16'),bf16(base/'validation.rank0.final.bf16'))
        matched.append(dict(E=e,seed=3600,pair_metrics=pair))
    # Aggregate diagnostic probes remain separate from primary timings.
    for e in (64,128):
        profile_folders=[launch(variant,'profile',e,3600,0,True) for variant in ('baseline','bitmap')]
        compare_inputs(*profile_folders)
        for folder in profile_folders:
            with (folder/'selection.rank0.counters.csv').open() as f:cs=list(csv.DictReader(f))
            observed=sum(int(c['tasks']) for c in cs if c['role']=='processor')
            assigned=sum(int(c['assignments']) for c in cs if c['role']=='os')
            if observed!=assigned or observed!=next(x['expected_tasks'] for x in structural if f'-E{e}-' in x['invocation']):
                raise ValueError('Aggregate task conservation failure')
    reference_pass=all(all(value['tolerance_pass'] for key,value in report.items() if key!='reference_diagnostics') for _,report in reports)
    pair_pass=all(m['pair_metrics']['tolerance_pass'] for m in matched)
    gate=dict(structural=structural,matched=matched,reference_tolerance_pass=reference_pass,paired_tolerance_pass=pair_pass,
              performance_authorized_by_correctness=reference_pass and pair_pass,overhead_requires_review=True)
    (out/'validation.json').write_text(json.dumps(gate,indent=2))
    if not(reference_pass and pair_pass):
        print(f'Correctness unresolved. Stopping before primary performance sweep: {out}',flush=True)
        return
    jobs=[(rep,e) for rep in range(a.repetitions) for e in (64,128)];random.Random(36).shuffle(jobs)
    for rep,e in jobs:
        variants=('baseline','bitmap') if rep%2==0 else ('bitmap','baseline')
        perf_folders={variant:launch(variant,'perf',e,3600+rep,rep,True) for variant in variants}
        compare_inputs(perf_folders['baseline'],perf_folders['bitmap'])
        paired=metrics(bf16(perf_folders['bitmap']/'validation.rank0.final.bf16'),bf16(perf_folders['baseline']/'validation.rank0.final.bf16'))
        matched.append(dict(E=e,seed=3600+rep,pair_metrics=paired))
    gate['matched']=matched
    gate['paired_tolerance_pass']=all(m['pair_metrics']['tolerance_pass'] for m in matched)
    gate['reference_tolerance_pass']=all(all(value['tolerance_pass'] for key,value in report.items() if key!='reference_diagnostics') for _,report in reports)
    gate['performance_authorized_by_correctness']=gate['paired_tolerance_pass'] and gate['reference_tolerance_pass']
    (out/'validation.json').write_text(json.dumps(gate,indent=2))
    print(f'Pilot complete: {out}',flush=True)

if __name__=='__main__':main()
