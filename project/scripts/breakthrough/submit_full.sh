set -e
cd /pscratch/sd/r/rmf253/sysml-MoE-proj
mkdir -p project/results/raw
cd project/scripts/benchmark_confirmation
AB=/pscratch/sd/r/rmf253/moe-exp/ab
export EPI47_BIN=$AB/epi/bins/testFlashMoE.epi47.fixed
for q in debug regular; do
  root=/pscratch/sd/r/rmf253/sysml-MoE-proj/project/results/full_ab_$q
  export OUT_ROOT=$root
  sbatch --parsable -q $q -t 00:30:00 -N 1 -G 4  -J fab1-$q sbatch_full_ab.sh
  sbatch --parsable -q $q -t 00:30:00 -N 2 -G 8  -J fab2-$q sbatch_full_ab.sh
  sbatch --parsable -q $q -t 00:30:00 -N 4 -G 16 -J fab4-$q sbatch_full_ab.sh
done
