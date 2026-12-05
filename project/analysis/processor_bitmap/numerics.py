"""BF16 diagnostic comparisons. Tolerances remain unchanged; no automatic waiver."""
import numpy as np

def bf16(path):
    bits=np.fromfile(path,dtype='<u2').astype(np.uint32)
    return (bits<<16).view(np.float32)

def metrics(actual,reference,rtol=.08,atol=.008):
    if actual.shape!=reference.shape:raise ValueError('Output shape mismatch')
    finite=np.isfinite(actual)&np.isfinite(reference)
    a=actual[finite].astype(np.float64);b=reference[finite].astype(np.float64)
    error=np.abs(a-b);relative=error/np.maximum(np.abs(b),1e-30)
    fail=error>atol+rtol*np.abs(b);near=np.abs(b)<=atol
    result=dict(elements=int(actual.size),actual_nonfinite=int(np.count_nonzero(~np.isfinite(actual))),reference_nonfinite=int(np.count_nonzero(~np.isfinite(reference))),
                bitwise_equal=bool(np.array_equal(actual.view(np.uint32),reference.view(np.uint32))),
                tolerance_failures=int(fail.sum()),near_zero_elements=int(near.sum()),near_zero_failures=int((near&fail).sum()))
    result['tolerance_pass']=not result['actual_nonfinite'] and not result['reference_nonfinite'] and not result['tolerance_failures']
    for name,v in [('absolute',error),('relative',relative)]:
        result[name+'_mean']=float(v.mean()) if v.size else None
        result[name+'_percentiles']={str(p):float(np.percentile(v,p)) if v.size else None for p in [50,90,99,99.9,100]}
    return result

def inspect(prefix,metadata):
    from pathlib import Path
    reference=bf16(Path(str(prefix)+'.reference.bf16'));report={}
    if reference.size!=metadata['S']*metadata['H']:raise ValueError('Truncated reference snapshot')
    fp32_path=Path(str(prefix)+'.combine_fp32.f32')
    fp32=np.fromfile(fp32_path,dtype='<f4') if fp32_path.exists() else None
    for stage in ('initial','final','off_before','on','off_after'):
        path=Path(str(prefix)+f'.{stage}.bf16')
        if not path.exists():continue
        output=bf16(path)
        report[stage]=metrics(output,reference,metadata['rtol'],metadata['atol'])
        if fp32 is not None:report[stage]['vs_fp32_combine']=metrics(output,fp32,metadata['rtol'],metadata['atol'])
    if fp32 is not None:
        sums=np.fromfile(Path(str(prefix)+'.combine_sum_abs.f32'),dtype='<f4')
        if sums.shape!=fp32.shape:raise ValueError('Truncated combine diagnostic')
        ratio=sums.astype(np.float64)/np.maximum(np.abs(fp32),1e-30)
        report['reference_diagnostics']=dict(bf16_vs_fp32=metrics(reference,fp32,metadata['rtol'],metadata['atol']),
            combine_cancellation_ratio_percentiles={str(p):float(np.percentile(ratio,p)) for p in [50,90,99,99.9,100]},
            interpretation='FP32 combine of identical BF16 reference expert outputs; not a full FP32/FP64 model or a correctness waiver.')
    return report
