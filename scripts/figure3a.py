"""\
This file can be used to reproduce Figure 3a in the preprint
'A domain splitting method for the acoustic wave equation'
Tim Buchholz, Marlis Hochbruck

Usage: python3 scripts/figure3a.py
"""

__author__ = "Tim Buchholz"
__email__ = "tim.buchholz@kit.edu"

import sys

sys.path.append(".")
sys.path.append("..")
sys.path.append("../src")
sys.path.append("src")

from mpi4py import MPI
import dolfinx as dfx
from ProblemDataUFL import ProblemData
import matplotlib.pyplot as plt

USE_TIKZ = True
try:
    import tikzplotlib
    import scienceplots

    plt.style.use(["science", "high-vis", "muted"])
except ImportError:
    USE_TIKZ = False

from Experiments import *
from Plotting import *

# KITcolors
RGBscale = lambda *args: tuple(1.0 / 255 * x for x in (args))

KITred = RGBscale(160, 30, 40)
KITblue = RGBscale(70, 100, 170)
KITgreen = RGBscale(0, 150, 130)
KITyellow75 = RGBscale(250 * 0.75, 230 * 0.75, 20 * 0.75)
KITpalegreen = RGBscale(130, 190, 60)
KITdarkgreen = RGBscale(65, 120, 30)
KITorange = RGBscale(220, 160, 30)
KITbrown = RGBscale(160, 130, 50)
KITlilac = RGBscale(160, 0, 120)
KITcyanblue = RGBscale(80, 170, 230)
KITseablue = RGBscale(50, 80, 140)
KITblack = RGBscale(0, 0, 0)
KITblack50 = RGBscale(128, 128, 128)
KITdarkblue = RGBscale(35, 50, 120)

dir_path = "Figure3"
check_folder(ERROR_FILE_PATH + "/" + dir_path)

###
# Be aware, that in the following we will reproduce the lines one-by-one
###

### leapfrog
print(r"=== Running leapfrog time convergence experiment ===")
csvfile_lf = time_convergence(
    problem_no=125,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=TimeIntegration.leapfrog,
    SGclass=SplittedGrids1D.DS_1D_2SD_distorted,
    h=0.0005,
    tau_max=0.01,
    tau_min=0.0001,
    num_taus=40,
    T=5.0,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_lf,
    predicted_prefactor=2e4,
    ylim=(0.9e-2, 1.1e1),
    figsize=(8, 3),
    marker="^",
    color=KITdarkgreen,
    label="lf",
    plotting_folder=dir_path,
)

### CrankNicolson
print(f"=== Crank Nicolson time convergence experiment ===")
csvfile_CN = time_convergence(
    problem_no=125,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=TimeIntegration.CrankNicolson,
    SGclass=SplittedGrids1D.DS_1D_2SD_distorted,
    h=0.0005,
    tau_max=0.01,
    tau_min=0.0001,
    num_taus=40,
    T=5.0,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_CN,
    predicted_prefactor=2e4,
    ylim=(0.9e-2, 1.1e1),
    figsize=(8, 3),
    marker="x",
    color=KITred,
    label="CN",
    plotting_folder=dir_path,
)

# ### DomainSplitting with ell = 1
print(r"=== Running DomainSplitting with ell = 1 time convergence exp. ===")
csvfile_DS1 = time_convergence(
    problem_no=125,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids1D.DS_1D_2SD_distorted,
    h=0.0005,
    tau_max=0.01,
    tau_min=0.0001,
    num_taus=40,
    ell=1,
    T=5.0,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS1,
    predicted_prefactor=2e4,
    ylim=(0.9e-2, 1.1e1),
    figsize=(8, 3),
    marker=".",
    color=KITseablue,
    label="$\\text{DS}_1$",
    plotting_folder=dir_path,
)

### DomainSplitting with ell = 4
print(r"=== Running DomainSplitting with ell = 4 time convergence exp. ===")
csvfile_DS4 = time_convergence(
    problem_no=125,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids1D.DS_1D_2SD_distorted,
    h=0.0005,
    tau_max=0.01,
    tau_min=0.0001,
    num_taus=40,
    ell=4,
    T=5.0,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS4,
    predicted_prefactor=2e4,
    ylim=(0.9e-2, 1.1e1),
    figsize=(8, 3),
    marker="s",
    linestyle="dashdot",
    color=KITpalegreen,
    label="$\\text{DS}_4$",
    plotting_folder=dir_path,
)

### DomainSplitting with ell = 8
print(r"=== Running DomainSplitting with ell = 8 time convergence exp. ===")
csvfile_DS8 = time_convergence(
    problem_no=125,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids1D.DS_1D_2SD_distorted,
    h=0.0005,
    tau_max=0.01,
    tau_min=0.0001,
    num_taus=40,
    ell=8,
    T=5.0,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS8,
    predicted_prefactor=2e4,
    ylim=(0.9e-2, 1.1e1),
    figsize=(8, 3),
    marker="d",
    color=KITdarkblue,
    linestyle="dashed",
    label="$\\text{DS}_8$",
    plotting_folder=dir_path,
)

### DomainSplitting with ell = 12
print(r"=== Running DomainSplitting with ell = 12 time convergence exp. ===")
csvfile_DS12 = time_convergence(
    problem_no=125,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids1D.DS_1D_2SD_distorted,
    h=0.0005,
    tau_max=0.01,
    tau_min=0.0001,
    num_taus=40,
    ell=12,
    T=5.0,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS12,
    predicted_prefactor=2e4,
    ylim=(0.9e-2, 1.1e1),
    figsize=(8, 3),
    marker="v",
    color=KITlilac,
    linestyle="dotted",
    label="$\\text{DS}_{12}$",
    plotting_folder=dir_path,
)

### DomainSplitting with ell = 16
print(r"=== Running DomainSplitting with ell = 16 time convergence exp. ===")
csvfile_DS16 = time_convergence(
    problem_no=125,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids1D.DS_1D_2SD_distorted,
    h=0.0005,
    tau_max=0.01,
    tau_min=0.0001,
    num_taus=40,
    ell=16,
    T=5.0,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS16,
    predicted_prefactor=2e4,
    ylim=(0.9e-2, 1.1e1),
    figsize=(8, 3),
    marker="o",
    color=KITyellow75,
    label="$\\text{DS}_{16}$",
    plotting_folder=dir_path,
)

### DomainSplitting with ell = 20
print(r"=== Running DomainSplitting with ell = 20 time convergence exp. ===")
csvfile_DS20 = time_convergence(
    problem_no=125,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids1D.DS_1D_2SD_distorted,
    h=0.0005,
    tau_max=0.01,
    tau_min=0.0001,
    num_taus=40,
    ell=20,
    T=5.0,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS20,
    predicted_prefactor=2e4,
    ylim=(0.9e-2, 1.1e1),
    figsize=(8, 3),
    marker="<",
    linestyle="dashed",
    color=KITcyanblue,
    label="$\\text{DS}_{20}$",
    plotting_folder=dir_path,
)

### DomainSplitting with ell = 24
print(r"=== Running DomainSplitting with ell = 24 time convergence exp. ===")
csvfile_DS24 = time_convergence(
    problem_no=125,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids1D.DS_1D_2SD_distorted,
    h=0.0005,
    tau_max=0.01,
    tau_min=0.0001,
    num_taus=40,
    ell=24,
    T=5.0,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS24,
    predicted_prefactor=2e4,
    ylim=(0.9e-2, 1.1e1),
    figsize=(8, 3),
    marker="*",
    color=KITbrown,
    label="$\\text{DS}_{24}$",
    plotting_folder=dir_path,
)

### DomainSplitting with ell = 32
print(r"=== Running DomainSplitting with ell = 32 time convergence exp. ===")
csvfile_DS32 = time_convergence(
    problem_no=125,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids1D.DS_1D_2SD_distorted,
    h=0.0005,
    tau_max=0.01,
    tau_min=0.0001,
    num_taus=40,
    ell=32,
    T=5.0,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS32,
    predicted_prefactor=2e4,
    ylim=(0.9e-2, 1.1e1),
    figsize=(8, 3),
    marker=">",
    color=KITgreen,
    linestyle="dashdot",
    label="$\\text{DS}_{32}$",
    plotting_folder=dir_path,
)

### DomainSplitting with ell = 40
print(r"=== Running DomainSplitting with ell = 40 time convergence exp. ===")
csvfile_DS40 = time_convergence(
    problem_no=125,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids1D.DS_1D_2SD_distorted,
    h=0.0005,
    tau_max=0.01,
    tau_min=0.0001,
    num_taus=40,
    ell=40,
    T=5.0,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS40,
    predicted_prefactor=2e4,
    ylim=(0.9e-2, 1.1e1),
    figsize=(8, 3),
    marker="1",
    color=KITorange,
    linestyle="dotted",
    label="$\\text{DS}_{40}$",
    plotting_folder=dir_path,
)


files = [
    csvfile_DS40,
    csvfile_DS32,
    csvfile_DS24,
    csvfile_DS20,
    csvfile_DS16,
    csvfile_DS12,
    csvfile_DS8,
    csvfile_DS4,
    csvfile_DS1,
]
csvfiles = [
    rreplace(path, f"{ERROR_FILE_PATH}/", f"{ERROR_FILE_PATH}/{dir_path}/")
    for path in files
]

CN_file = rreplace(csvfile_CN, f"{ERROR_FILE_PATH}/", f"{ERROR_FILE_PATH}/{dir_path}/")

combined_convergence_from_csvlist(
    csv_files=csvfiles,
    norm="H1L2",
    ylim=(0.9e-2, 1.1e1),
    ref_csv_file=CN_file,
    fileformat=".svg",
    plotting_dir=dir_path,
)
