set -e
cd /pscratch/sd/r/rmf253/sysml-MoE-proj/project/scripts/benchmark_confirmation
export PAPER_BIN=/pscratch/sd/r/rmf253/moe-exp/ab/paper_mn/bins/testFlashMoE.paper_mn
export VARIANTS=paper
for q in debug regular; do
  export OUT_ROOT=/pscratch/sd/r/rmf253/sysml-MoE-proj/project/results/full_ab_mn_$q
  sbatch --parsable -q $q -t 00:30:00 -N 2 -G 8  -J fmn2-$q sbatch_full_ab.sh
  sbatch --parsable -q $q -t 00:30:00 -N 4 -G 16 -J fmn4-$q sbatch_full_ab.sh
done
