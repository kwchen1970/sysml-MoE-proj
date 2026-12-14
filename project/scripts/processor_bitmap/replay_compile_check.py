"""Replay validation CUDA compile checks only, never runs GPU code or CMake GPU probes."""
from pathlib import Path
import os,subprocess,sys
root=Path(__file__).resolve().parents[3];os.chdir(root)
primary='--primary' in sys.argv
out=root/('project/results/processor_bitmap/local_checks/replay-primary' if primary else 'project/results/processor_bitmap/local_checks/replay');out.mkdir(parents=True,exist_ok=True)
env=os.environ.copy();env['TMPDIR']=str(out/'tmp');Path(env['TMPDIR']).mkdir(exist_ok=True)
b=root/'csrc/cmake-build-scheduler-baseline'
flags=(b/'CMakeFiles/testFlashMoE.dir/flags.make').read_text()
defs=next(x.split(' = ',1)[1] for x in flags.splitlines() if x.startswith('CUDA_DEFINES =')).split()
compiler='/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/cuda/13.2/bin/nvcc'
for variant,profile in ([(0,0)] if primary else [(0,0),(1,0)]):
    # --cuda performs source-to-source/device compilation; no executable linking or GPU execution.
    cmd=[compiler,'-std=c++20','-arch=sm_80','--expt-relaxed-constexpr','-t1','-rdc=true','--cuda','-I/global/common/software/nersc9/nvshmem/3.2.5-1-25.03/include',
         f'-DFLASHMOE_SCHED_TRACE={0 if primary else 1}',f'-DFLASHMOE_PROCESSOR_BITMAP={variant}',f'-DFLASHMOE_SELECTION_PROFILE={profile}',
         *defs,'--options-file',str(b/'CMakeFiles/testFlashMoE.dir/includes_CUDA.rsp'),
         '-o',str(out/f'v{variant}-p{profile}.cpp.ii'),'csrc/tests/flashmoe.cu']
    r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env)
    (out/f'v{variant}-p{profile}.log').write_text(r.stdout)
    print(f'bitmap={variant} profile={profile} compile_exit={r.returncode}',flush=True)
    if r.returncode:print(r.stdout[-10000:]);sys.exit(r.returncode)
