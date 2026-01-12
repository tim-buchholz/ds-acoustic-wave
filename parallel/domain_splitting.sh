#!/bin/bash

module load compiler/gnu/14.2
module load mpi/openmpi/5.0-gnu-14.2
module load devel/miniforge # ersetzt miniconda auf BwUniCluster 3.0

conda activate dscg-env

procs=8        # num procs, should match sbatch
ell=4          # overlap parameter
h=0.0005       # target mesh size for outer mesh
refinement=0.5 # mesh refinement factor
degree=1       # polynomial degree
tau=0.001      # time step size
T=3.0          # end time T
cd;
rm -r ~/meshes/${procs}/ell${ell}
mkdir ~/meshes/${procs}/ell${ell}

mpirun --bind-to core --map-by core python3 ~/domainsplittingCG/parallel/submeshing.py ${h} ${degree} ${ell} --mesh_dir ~/meshes/${procs}/ell${ell} --mesh-refinement ${refinement}
cp log/submeshing.log log/submeshing_${procs}_${ell}.log

mpirun --bind-to core --map-by core python3 ~/domainsplittingCG/parallel/DomainSplitting.py ${tau} ${T} --mesh_dir ~/meshes/${procs}/ell${ell} --rhs mms --ic mms
cp log/DomainSplitting.log log/DomainSplitting_${procs}_${ell}.log
# === start on hpc via ======================================================
# sbatch -p highmem -N 1 -n 32 --time=00:30:00 --output=../sbatch_32_highmem.log ./domain_splitting.sh
# sbatch -p dev_cpu_il -N 1 -n 8 --time=30 --output=../sbatch_8.log ./domain_splitting.sh
#=====================================================