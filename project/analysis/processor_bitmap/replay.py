"""Read/validate exact one-GPU routing fixtures and inspect expert arithmetic."""
from pathlib import Path
import struct
import numpy as np
from numerics import bf16,metrics
MAGIC=0x315254454f4d4646

def fixture(path):
    raw=Path(path).read_bytes()
    if len(raw)<136:raise ValueError('Truncated routing header')
    h=struct.unpack('<17Q',raw[:136])
    magic,version,S,H,I,E,k,EC,roundEC,bM,world,rank,seed,tps_bytes,element_bytes,arch,checksum=h
    if (magic,version,world,rank,tps_bytes,element_bytes,arch)!=(MAGIC,1,1,0,8,2,800):raise ValueError('Invalid routing format/configuration')
    if not (S and H and I and E and 0<k<=E and 0<EC<=S and bM==128 and roundEC==((EC+bM-1)//bM)*bM):raise ValueError('Invalid routing dimensions')
    expected=136+E*4+E*roundEC*8
    if len(raw)!=expected:raise ValueError('Incorrect routing payload size')
    hashed=14695981039346656037
    for v in raw[136:]:hashed=((hashed^v)*1099511628211)&((1<<64)-1)
    if hashed!=checksum:raise ValueError('Routing checksum mismatch')
    counts=np.frombuffer(raw,dtype='<i4',count=E,offset=136).copy()
    slots=np.frombuffer(raw,dtype=[('token','<u4'),('weight','<f4')],count=E*roundEC,offset=136+4*E).reshape(E,roundEC).copy()
    if np.any(counts<0) or np.any(counts>S) or int(counts.sum())!=S*k:raise ValueError('Raw top-k count mismatch')
    accepted=np.minimum(counts,EC)
    token_admissions=np.zeros(S,dtype=np.int64)
    for e,n in enumerate(accepted):
        used=slots[e,:n];padding=slots[e,n:]
        if len(np.unique(used['token']))!=n or np.any(used['token']>=S) or not np.isfinite(used['weight']).all() or np.any(used['weight']<0) or np.any(used['weight']>1):raise ValueError('Invalid accepted routing')
        if np.any(padding['token']) or np.any(padding['weight']):raise ValueError('Noncanonical routing padding')
        np.add.at(token_admissions,used['token'],1)
    if np.any(token_admissions>k):raise ValueError('Accepted token exceeds top-k')
    return dict(S=S,H=H,I=I,E=E,k=k,EC=EC,roundEC=roundEC,bM=bM,seed=seed,checksum=checksum,counts=counts,accepted=accepted,slots=slots)

def round_bf16(values):
    # Round-to-nearest-even conversion for finite float32 intermediates.
    values=np.asarray(values,dtype=np.float32)
    bits=values.view(np.uint32)
    rounded=(bits+np.uint32(0x7fff)+((bits>>16)&np.uint32(1)))&np.uint32(0xffff0000)
    return rounded.view(np.float32)

def expert_report(prefix,routing):
    rows=[];fixed=np.zeros((routing['S'],routing['H']),dtype=np.float32)
    fp32=np.zeros_like(fixed);absolute=np.zeros_like(fixed)
    for e,n0 in enumerate(routing['accepted']):
        n=int(n0)
        for stage,width in [('gemm0',routing['I']),('gemm1',routing['H'])]:
            actual=bf16(Path(str(prefix)+f'.actual_{stage}.expert{e}.bf16'))
            reference=bf16(Path(str(prefix)+f'.reference_{stage}.expert{e}.bf16'))
            if actual.size!=n*width or reference.size!=n*width:raise ValueError('Truncated expert snapshot')
            rows.append(dict(expert=e,stage=stage,**metrics(actual,reference)))
            if stage=='gemm1':
                ids=routing['slots'][e,:n]['token'];weights=routing['slots'][e,:n]['weight']
                contributions=actual.reshape(n,width)*weights[:,None]
                fixed[ids]=round_bf16(fixed[ids]+round_bf16(contributions))
                fp32[ids]+=contributions;absolute[ids]+=np.abs(contributions)
    reference=bf16(Path(str(prefix)+'.reference.bf16')).reshape(fixed.shape)
    actual=bf16(Path(str(prefix)+'.initial.bf16')).reshape(fixed.shape)
    return dict(per_expert=rows,
        all_expert_tolerance_pass=all(r['tolerance_pass'] for r in rows),
        all_expert_bitwise_equal=all(r['bitwise_equal'] for r in rows),
        fixed_order_combine_of_actual_gemm1_vs_reference=metrics(fixed.ravel(),reference.ravel()),
        concurrent_combine_vs_fixed_order=metrics(actual.ravel(),fixed.ravel()),
        concurrent_combine_vs_fp32=metrics(actual.ravel(),fp32.ravel()),
        cancellation_ratio_percentiles={str(q):float(np.percentile(absolute.astype(np.float64)/np.maximum(np.abs(fp32),1e-30),q)) for q in [50,90,99,99.9,100]},
        note='Fixed-order diagnostic emulates BF16 scale/add rounding on actual expert outputs; it does not replace the correctness gate or prove a full high-precision model.')

def semantic_tasks(events,routing):
    from collections import Counter
    actual=Counter((e['task_type'],e['expert'],e['tile'],e['row_start']) for e in events if e['kind']=='task_start')
    expected=Counter()
    for expert,n0 in enumerate(routing['accepted']):
        rows=(int(n0)+127)//128
        for kind,cols in [(0,routing['I']//128),(1,routing['H']//128)]:
            for tile in range(rows*cols):expected[kind,expert,tile,0]+=1
        for row in range(rows):
            for tile in range(routing['H']//128):expected[2,expert,tile,row*128]+=1
    if actual!=expected:raise ValueError(f'Semantic task identity mismatch: {sum((expected-actual).values())} missing, {sum((actual-expected).values())} unexpected')
    if any(count!=1 for count in actual.values()):raise ValueError('Duplicate semantic task')
    return actual
