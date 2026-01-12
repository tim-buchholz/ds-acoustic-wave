# A non-iterative domain decomposition time integrator for linear wave equations

This code was used for the numerical experiments in the paper

> A non-iterative domain decomposition time integrator for linear wave equations
>
> By T. Buchholz, M. Hochbruck

This software is published in accordance with the guidelines for safeguarding good research practice and thus serves to reproduce the experiments in the above-mentioned publication. 

## Description

Within this project we constructed, analyzed and implemented a non-iterative domain decomposition time-integrator for the linear wave equation in first order formulation on a polygonal bounded domain.

[![Pipeline](https://gitlab.kit.edu/tim.buchholz/ds-acoustic-wave/badges/main/pipeline.svg)](https://gitlab.kit.edu/tim.buchholz/ds-acoustic-wave.gitlab-ci.yml)

![coverage](https://gitlab.kit.edu/tim.buchholz/ds-acoustic-wave/badges/main/coverage.svg?job=test-coverage-v0.10)


The pipeline is testing with dolfinx=0.10.0.post1 (current latest stable).

## Requirements

The code is written in python3 and uses the software packages
    
*   [FEniCSx](https://fenicsproject.org/), Version 0.10.0r1
*   [petsc4py](petsc=3.22.2), Version 3.24.1
*   [gmsh](https://gmsh.info/), Version 4.13.1
*   [h5py](https://www.h5py.org/), Version 3.15.1
*   [pyvista](https://pyvista.org/), Version 0.46.4
*   [pandas](https://pandas.pydata.org/), Version 2.3.3


and the usual scientific software stack (numpy, scipy, matplotlib ...). Any reasonable new distribution works. 

For convenience, we provide a reproduction environment via [conda-forge](https://conda-forge.org/). For that, please consider the installation instructions in:

*  Install.md

For alternative installation paths see https://github.com/FEniCS/dolfinx

- e.g. binary installation for Ubuntu
- or building from source (not recommended)

To render plots of two-dimensional solutions (see, e.g. Figure A2) with `pyvista`, make sure to also satisfy it's dependencies. For example for running in an [headless mode](https://docs.pyvista.org/getting-started/installation#running-on-ci-services) you will need `libgl1-mesa-dev` and `xvfb` to be installed. For the installation of these packages we refer to [pyvista](https://docs.pyvista.org/getting-started/installation).


#### Optional dependencies
For the creation of `.tex` files make sure to have a working latex installation and the package 
*   [tikzplotlib](https://pypi.org/project/tikzplotlib/), Version 0.10.1
 installed in your environment. As [tikzplotlib](https://pypi.org/project/tikzplotlib/) is currently not compatible with matplotlib version >= 3.6.0, we decided to make it an optional dependency.

## Reproduction

**Note that some of the experiments are computationally rather costly and we recommend to run the calculations on a server/cluster node.**

### Figure 1:
The images are purely produced with tikz. The files can be found in `results/Figure1`.
<details><summary>Click to expand</summary>
    <img src="./results/Figure1/figure1a.svg">
    <img src="./results/Figure1/figure1b.svg">
</details>
 
### Figure 2: 
The script is executed with the commands
```bash
    python3 scripts/figure2.py
```
The script produces a plot in `results/Figure2/test_ell` depicting the maximal stable $\\tau$ depending on the overlap parameter $\\ell$. Moreover, the corresponding `.csv` and (if possible) `.tex` files are also provided within the same folder. 

<details><summary>Click to expand</summary>
    <img src="./results/Figure2/test_ell/TimeIntegrator=DomainSplitting::problem=125::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0::TAU_MAX.svg">
</details>


### Figure 3:

The script is executed with the commands
```bash
    python3 scripts/figure3.py
```
The script produces a plot for each $\ell \in \{1,8,16,40\}$.
Moreover, the corresponding `.csv` and (if possible) `.tex` files are also provided. 

<details><summary>Click to expand</summary>
    <img src="./results/Figure3/series::problem=125::c=c_0::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::ell=1::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
    <img src="./results/Figure3/series::problem=125::c=c_2085::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::ell=8::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
    <img src="./results/Figure3/series::problem=125::c=c_4170::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::ell=16::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
    <img src="./results/Figure3/series::problem=125::c=c_6255::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::ell=40::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
</details>


### Figure 4:
The script is executed with the commands
```bash
    python3 scripts/figure4.py
```
The script produces many plots in `results/Figure4/` each giving a single convergence line.
Moreover, the corresponding `.csv` and (if possible) `.tex` files are also provided. 

<details><summary>Click to expand</summary>
    <img src="./results/Figure4/series::TimeIntegrator=leapfrog::problem=223::c=c_0::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=8::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0.svg">
    <img src="./results/Figure4/series::TimeIntegrator=CrankNicolson::problem=223::c=c_52::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=8::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0.svg">
    <img src="./results/Figure4/series::TimeIntegrator=DomainSplitting::problem=223::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=4::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0.svg">
    <img src="./results/Figure4/series::TimeIntegrator=DomainSplitting::problem=223::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=4::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0::vsRef=CN.svg">
    <img src="./results/Figure4/series::TimeIntegrator=DomainSplitting::problem=223::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=8::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0.svg">
    <img src="./results/Figure4/series::TimeIntegrator=DomainSplitting::problem=223::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=8::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0::vsRef=CN.svg">
    <img src="./results/Figure4/series::TimeIntegrator=DomainSplitting::problem=223::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=16::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0.svg">
    <img src="./results/Figure4/series::TimeIntegrator=DomainSplitting::problem=223::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=16::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0::vsRef=CN.svg">
</details>

### Figure 5:
The script is executed with the commands
```bash
    python3 scripts/figure5.py
```
The script produces many plots in `results/Figure5/` each giving a single convergence line.
Moreover, the corresponding `.csv` and (if possible) `.tex` files are also provided. Note, that for better visibility, not all produced lines were used for the final plot.

<details><summary>Click to expand</summary>
    <img src="./results/Figure5/series::TimeIntegrator=leapfrog::problem=223::c=c_0::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=8::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0.svg">
    <img src="./results/Figure5/series::TimeIntegrator=CrankNicolson::problem=223::c=c_52::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=8::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0.svg">
    <img src="./results/Figure5/series::TimeIntegrator=DomainSplitting::problem=223::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=8::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0.svg">
    <img src="./results/Figure5/series::TimeIntegrator=DomainSplitting::problem=223::c=c_104::domain=DS_2D_2SD_strip_SQUARE::a=0.0::b=1.0::h=0.001::ell=8::N=2::sd=FEM_ml::fem=Lagrange-deg1::T=1.0::vsRef=CN.svg">
    <img src="./results/Figure5/series::TimeIntegrator=DomainSplitting::problem=223::c=c_104::domain=DS_2D_2x2SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=8::N=2::M=2::sd=FEM_ml::fem=Lagrange-deg1::T=1.0::vsRef=CN.svg">
    <img src="./results/Figure5/series::TimeIntegrator=DomainSplitting::problem=223::c=c_104::domain=DS_2D_4SD_strip_SQUARE::a=0.0::b=1.0::h=0.001::ell=8::N=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0::vsRef=CN.svg">
    <img src="./results/Figure5/series::TimeIntegrator=DomainSplitting::problem=223::domain=DS_2D_3x3SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=8::N=3::M=3::sd=FEM_ml::fem=Lagrange-deg1::T=1.0::vsRef=CN.svg">
    <img src="./results/Figure5/series::TimeIntegrator=DomainSplitting::problem=223::domain=DS_2D_4x2SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=8::N=4::M=2::sd=FEM_ml::fem=Lagrange-deg1::T=1.0::vsRef=CN.svg">
    <img src="./results/Figure5/series::TimeIntegrator=DomainSplitting::problem=223::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=8::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0::vsRef=CN.svg">
    <img src="./results/Figure5/series::TimeIntegrator=DomainSplitting::problem=223::domain=DS_2D_8SD_strip_SQUARE::a=0.0::b=1.0::h=0.001::ell=8::N=8::sd=FEM_ml::fem=Lagrange-deg1::T=1.0::vsRef=CN.svg">
    <img src="./results/Figure5/series::TimeIntegrator=DomainSplitting::problem=223::domain=DS_2D_10SD_strip_SQUARE::a=0.0::b=1.0::h=0.001::ell=8::N=10::sd=FEM_ml::fem=Lagrange-deg1::T=1.0::vsRef=CN.svg">
    <img src="./results/Figure5/series::TimeIntegrator=DomainSplitting::problem=223::domain=DS_2D_16SD_strip_SQUARE::a=0.0::b=1.0::h=0.001::ell=8::N=16::sd=FEM_ml::fem=Lagrange-deg1::T=1.0::vsRef=CN.svg">
    <img src="./results/Figure5/series::TimeIntegrator=DomainSplitting::problem=223::domain=DS_2D_20SD_strip_SQUARE::a=0.0::b=1.0::h=0.001::ell=8::N=20::sd=FEM_ml::fem=Lagrange-deg1::T=1.0::vsRef=CN.svg">
</details>

### Figure 6:
The images are purely produced with tikz. The files can be found in `results/Figure6`.
<details><summary>Click to expand</summary>
    <img src="./results/Figure6/figure6a.svg">
    <img src="./results/Figure6/figure6b.svg">
</details>

### Figure 7:
The image is created using pyvista, by running the following script:
```bash
    mpirun -np 4 python3 parallel/parallel/plot_partition.py
```
<details><summary>Click to expand</summary>
    <img src="./results/Figure7/partition.svg">
</details>

### Figure 8 & Table 2:
Every data point in the plot and each timing in the table correspond to a single parallel simulation. To perform any of the parallel scripts, first the preprocessing script `submeshing.py` has to be called 
```bash
    mpirun -np 8 python3 parallel/parallel/submeshing.py 0.0005 1 4
```
We refer to the CLI definition of `submeshing.py` or to one of the `.sh` files within the folder `parallel` for a parameter description. After that one can perform a simulation by simply running one or the following scripts
```bash
mpirun -np 8 python3 parallel/parallel/DomainSplitting.py $TAU $T --rhs mms --ic mms
mpirun -np 8 python3 parallel/parallel/CrankNicolson.py $TAU $T --rhs mms --ic mms
mpirun -np 8 python3 parallel/parallel/Leapfrog.py $TAU $T --rhs mms --ic mms
```
The experiment is automatically logged into the `log` folder, including timing and error calculation. Moreover, the solution is stored to the `solution` folder.
Setting all experiments together should provide the following convergenc eplot

<details><summary>Click to expand</summary>
    <img src="./results/Figure8/convergencePlot1.svg">
</details>


## Additional figures (not contained in the current version of the paper)

### Figure A1:
The script visualizes the initial condition of the one-dimensional example considered in Section 9.1.

The script is executed with the commands
```bash
    python3 scripts/figureA1.py
```
The script produces a plot in `results/FigureA1/figureA1.pdf` with initial values.
Moreover, if allowed by the installed modules (see section optional dependencies), the `.tex` file `results/FigureA1/figureA1.tex` is produced.


<details><summary>Click to expand</summary>
    <img src="./results/FigureA1/figureA1.svg">
</details>

### Figure A2:
This script generates solution snapshots of the two-dimensional example considered in Section 9.2.

The script is executed with the commands
```bash
    python3 scripts/figureA2.py
```
The script produces some plots in `results/FigureA2/` showing the exact solution.

If you want to run `pyvista` in an [headless mode](https://docs.pyvista.org/getting-started/installation#running-on-ci-services) you will need `libgl1-mesa-dev` and `xvfb` to be installed. For the installation of these packages we refer to [pyvista](https://docs.pyvista.org/getting-started/installation).

<details><summary>Click to expand</summary>
    <img src="./results/FigureA2/u000.png">
    <img src="./results/FigureA2/u001.png">
    <img src="./results/FigureA2/u002.png">
    <img src="./results/FigureA2/u003.png">
    <img src="./results/FigureA2/u004.png">
    <img src="./results/FigureA2/u005.png">
    <img src="./results/FigureA2/u006.png">
    <img src="./results/FigureA2/u007.png">
    <img src="./results/FigureA2/u008.png">
    <img src="./results/FigureA2/u000_cbar.svg">
</details>

### Figure A3: 
The script is executed with the commands
```bash
    python3 scripts/figureA3.py
```
The script produces plots for the one-dimensional example from Section 9.1 for more choices of $\ell$.
Therefore, plots are generated in `results/Figure2` each giving a single convergence line. Next to the pictures the data is also provided in form of `.csv` files.
Moreover, if allowed by the installed modules, the corresponding `.tex` files are also provided.

<details><summary>Click to expand</summary>
    <img src="./results/Figure2/series::TimeIntegrator=leapfrog::problem=125::c=c_0::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::ell=8::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
    <img src="./results/Figure2/series::TimeIntegrator=CrankNicolson::problem=125::c=c_205::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::ell=8::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
    <img src="./results/Figure2/series::TimeIntegrator=DomainSplitting::problem=125::c=c_410::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::ell=1::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
    <img src="./results/Figure2/series::TimeIntegrator=DomainSplitting::problem=125::c=c_1255::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::ell=4::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
    <img src="./results/Figure2/series::TimeIntegrator=DomainSplitting::problem=125::c=c_2100::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::ell=8::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
    <img src="./results/Figure2/series::TimeIntegrator=DomainSplitting::problem=125::c=c_2945::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::ell=12::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
    <img src="./results/Figure2/series::TimeIntegrator=DomainSplitting::problem=125::c=c_3790::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::ell=16::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
    <img src="./results/Figure2/series::TimeIntegrator=DomainSplitting::problem=125::c=c_4635::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::ell=20::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
    <img src="./results/Figure2/series::TimeIntegrator=DomainSplitting::problem=125::c=c_5480::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::ell=24::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
    <img src="./results/Figure2/series::TimeIntegrator=DomainSplitting::problem=125::c=c_6325::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::ell=32::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
    <img src="./results/Figure2/series::TimeIntegrator=DomainSplitting::problem=125::c=c_7170::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::ell=40::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
    <img src="./results/Figure2/TimeIntegrator=DomainSplitting::problem=125::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
</details>

### Figure A4: 
The script depicts a comparison of the error against the exact solution and the error against the Crank-Nicolson approximation for the one-dimensional example from Section 9.1 and fixed overlap parameter $\ell = 8$.
The script is executed with the commands
```bash
    python3 scripts/figure3b.py
```
The script produces a plot in `results/Figure2`.
Moreover, the corresponding `.csv` and (if possible) `.tex` files are also provided. 

<details><summary>Click to expand</summary>
    <img src="./results/Figure2/series::problem=125::c=c_0::domain=DS_1D_2SD_distorted::a=0.0::b=1.0::h=0.0005::ell=8::distortion=0.0001::sd=FEM_ml::fem=Lagrange-deg1::T=5.0.svg">
</details>

## Acknowledgments
This work was funded by the Deutsche Forschungsgemeinschaft (DFG, German Research
Foundation) — Project-ID 258734477 — CRC 1173. The authors acknowledge
support by the state of Baden-Württemberg through bwHPC.

<!-- ### .pdf to .svg conversion
is possible via inkscape: 
`for d in *.pdf ; do inkscape --without-gui --file=$d --export-plain-svg=${d%.*}.svg ; done` -->


