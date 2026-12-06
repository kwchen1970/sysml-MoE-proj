"""Exhaustive per-element BF16 order reachability on saved contributions; CPU only.
This is additional evidence, NOT an automatic replacement of the original gate.
"""
import argparse,itertools,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from replay import fixture,round_bf16
from numerics import bf16,metrics
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scheduler_profiling'))
from analyze_causal import read,validate

def reachable(contributions,actual):
    if not np.isfinite(contributions).all() or not np.isfinite(actual).all():raise ValueError('Nonfinite values invalidate order test')
    remaining=np.arange(actual.size);counts=[]
    for order in itertools.permutations(range(contributions.shape[0])):
        if not remaining.size:break
        acc=np.zeros(remaining.size,dtype=np.float32)
        for j in order:acc=round_bf16(acc+contributions[j,remaining])
        match=acc==actual[remaining];counts.append(int(match.sum()));remaining=remaining[~match]
    return dict(elements=int(actual.size),unreachable=int(remaining.size),all_reachable=not remaining.size,orders_tested=len(counts),new_matches_per_order=counts,unreachable_examples=remaining[:20].tolist())

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();root=a.run;r=fixture(root/'routing-E64-seed3600.bin')
 S,H,k=r['S'],r['H'],r['k'];contrib=np.zeros((k,S,H),dtype=np.float32);used=np.zeros(S,dtype=int)
 ideal=np.zeros((S,H),dtype=np.float64);absolute=np.zeros_like(ideal)
 base=root/'E64-baseline';opt=root/'E64-bitmap';expert_match=True
 for e,n0 in enumerate(r['accepted']):
  n=int(n0);suffix=f'validation.rank0.actual_gemm1.expert{e}.bf16';values=bf16(base/suffix).reshape(n,H)
  expert_match &= (base/suffix).read_bytes()==(opt/suffix).read_bytes()
  ids=r['slots'][e,:n]['token'];w=r['slots'][e,:n]['weight']
  contrib[used[ids],ids]=round_bf16(values*w[:,None]);used[ids]+=1
  scaled=values.astype(np.float64)*w.astype(np.float64)[:,None];ideal[ids]+=scaled;absolute[ids]+=np.abs(scaled)
 if not expert_match:raise ValueError('Variant GEMM1 values differ; common basis invalid')
 expected=Counter((e,tile,row*128) for e,n in enumerate(r['accepted']) for row in range((int(n)+127)//128) for tile in range(H//128))
 report=dict(original_tolerances_unchanged=True,automatic_gate_replacement=False,scalar_reachability_not_proof_of_no_races=True,variants={},contributions_per_token=dict(Counter(map(int,used))),routing_checksum=r['checksum'])
 flat=contrib.reshape(k,-1);reference=bf16(base/'validation.rank0.reference.bf16')
 for variant,folder in [('baseline',base),('bitmap',opt)]:
  es=read(folder/'causal-000.rank0.events.csv');tasks=validate(es)
  observed=Counter((e['expert'],e['tile'],e['row_start']) for e in es if e['kind']=='task_start' and e['task_type']==2)
  result=dict(combine_tiles_exactly_once=observed==expected,complete_task_lifecycles=len(tasks),stages={})
  for stage in ('initial','final'):
   output=bf16(folder/f'validation.rank0.{stage}.bf16')
   reach=reachable(flat,output)
   reach['original_reference']=metrics(output,reference)
   reach['fp64_weighted_reference']=metrics(output,ideal.ravel())
   failures=np.abs(output-reference)>.008+.08*np.abs(reference)
   ratio=absolute.ravel()/np.maximum(np.abs(ideal.ravel()),1e-300)
   reach['original_failures_cancellation_gt10']=int(np.count_nonzero(failures&(ratio>10)))
   reach['original_failures_cancellation_gt100']=int(np.count_nonzero(failures&(ratio>100)))
   result['stages'][stage]=reach
   print(variant,stage,'unreachable',reach['unreachable'],'orders',reach['orders_tested'],'original failures',reach['original_reference']['tolerance_failures'],flush=True)
  report['variants'][variant]=result
  (root/'combine-order-audit.json').write_text(json.dumps(report,indent=2)+'\n')
 print('Saved exhaustive order audit; original numerical gate remains unchanged.')

if __name__=='__main__':main()

def order_gate(prefix,routing):
    """Exact scalar legal-order gate; caller must ALSO enforce structural/expert checks."""
    S,H,k=routing['S'],routing['H'],routing['k'];basis=np.zeros((k,S,H),dtype=np.float32);used=np.zeros(S,dtype=int)
    for e,n0 in enumerate(routing['accepted']):
        n=int(n0);values=bf16(Path(str(prefix)+f'.actual_gemm1.expert{e}.bf16')).reshape(n,H)
        ids=routing['slots'][e,:n]['token'];weights=routing['slots'][e,:n]['weight']
        basis[used[ids],ids]=round_bf16(values*weights[:,None]);used[ids]+=1
    flat=basis.reshape(k,-1)
    stages={stage:reachable(flat,bf16(Path(str(prefix)+f'.{stage}.bf16'))) for stage in ('initial','final','off_before','on','off_after') if Path(str(prefix)+f'.{stage}.bf16').exists()}
    return dict(pass_exact_legal_orders=all(x['all_reachable'] for x in stages.values()),stages=stages,criterion='exact scalar BF16 order reachability; no epsilon increase')
