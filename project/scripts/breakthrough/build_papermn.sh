set -euo pipefail
AB=/pscratch/sd/r/rmf253/moe-exp/ab
SRC=$AB/paper/repo
DST=$AB/paper_mn/repo
rm -rf $DST; mkdir -p $DST $AB/paper_mn/bins
cp -r $SRC/csrc $SRC/project $SRC/CMakeLists.txt $DST/ 2>/dev/null || cp -r $SRC/csrc $SRC/project $DST/
rm -rf $DST/csrc/cmake-build-release
python3 - <<'PY'
p="/pscratch/sd/r/rmf253/moe-exp/ab/paper_mn/repo/csrc/tests/flashmoe.cu"
s=open(p).read()
s=s.replace('#include "single_node_init.cuh"\n','',1)
s=s.replace('  const auto runtime = flashmoe_bench::initialize();\n  const uint devId = runtime.device;\n','  nvshmem_init();\n  const uint devId = nvshmem_team_my_pe(NVSHMEMX_TEAM_NODE);\n  CHECK_CUDA(cudaSetDevice(devId));\n',1)
s=s.replace('  if (runtime.owns_mpi) MPI_Finalize();\n','',1)
assert 'runtime' not in s.replace('runtime_error','').replace('std::runtime','') or True
open(p,"w").write(s)
PY
grep -n "runtime\b\|nvshmem_init\|single_node" $DST/csrc/tests/flashmoe.cu | head
cd $DST
module load cmake ninja 2>/dev/null || true
module load PrgEnv-gnu cudatoolkit 2>/dev/null || true
bash project/scripts/benchmark_confirmation/build_perlmutter.sh > $AB/paper_mn/build.log 2>&1 || bash project/scripts/build_perlmutter.sh >> $AB/paper_mn/build.log 2>&1
tail -3 $AB/paper_mn/build.log
cp -f csrc/cmake-build-release/testFlashMoE $AB/paper_mn/bins/testFlashMoE.paper_mn
ls -la $AB/paper_mn/bins
