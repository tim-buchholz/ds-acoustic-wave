#!/bin/bash

module load compiler/gnu/14.2
module load mpi/openmpi/5.0-gnu-14.2
module load devel/miniforge # ersetzt miniconda auf BwUniCluster 3.0

conda activate dscg-env

procs=8        # num procs, should match sbatch
ell=1          # overlap parameter
h=0.0005        # target mesh size for outer mesh
refinement=0.5 # mesh refinement factor
degree=1       # polynomial degree
tau=0.001      # time step size
T=1.0          # end time T
cd;
rm -r ~/meshes/${procs}/ell${ell}
mkdir ~/meshes/${procs}/ell${ell}

mpirun --bind-to core --map-by core python3 ~/domainsplittingCG/parallel/submeshing.py ${h} ${degree} ${ell} --mesh_dir ~/meshes/${procs}/CN --mesh-refinement ${refinement}
cp log/submeshing.log log/submeshing_${procs}_CN.log

mpirun --bind-to core --map-by core python3 ~/domainsplittingCG/parallel/CrankNicolson.py ${tau} ${T} --mesh_dir ~/meshes/${procs}/CN --rhs mms --ic mms
cp log/CrankNicolson.log log/CrankNicolson_${procs}_${ell}.log
# === start on hpc via ======================================================
# sbatch -p cpu_il -N 1 -n 8 --time=00:30:00 --output=../sbatch_CN8.log ./crank_nicolson.sh
# sbatch -p dev_cpu_il -N 1 -n 8 --time=30 --output=../sbatch_CN8.log ./crank_nicolson.sh
#=====================================================