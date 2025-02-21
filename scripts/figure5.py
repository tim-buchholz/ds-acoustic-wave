"""\
This file can be used to reproduce Figure 5 in the preprint
'A domain splitting method for the acoustic wave equation'
Tim Buchholz, Marlis Hochbruck

Usage: python3 scripts/figure5.py
"""

__author__ = "Tim Buchholz"
__email__ = "tim.buchholz@kit.edu"

import sys

sys.path.append(".")
sys.path.append("..")
sys.path.append("../src")
sys.path.append("src")

#####
import Config

Config.DEFAULT_SOLVING_TYP = Config.DIRECT
##
## while solving the systems with iterative solvers is perfectly possible,
## the difference between CN and DS will get in an area where one sees effects
## from the tolerances (even with tolerances dialed down to 10e-12).
#####

from Plotting import *
from Experiments import *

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

dir_path = "Figure5"
check_folder(ERROR_FILE_PATH + "/" + dir_path)

###
# Be aware, that in the following we will reproduce the lines one-by-one
###

### leapfrog
print(f"=== Running leapfrog time convergence experiment ===")
csvfile_lf = time_convergence(
    problem_no=223,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=TimeIntegration.leapfrog,
    SGclass=SplittedGrids2D.DS_2D_16SD_cross_SQUARE,
    h=0.001,
    tau_max=0.05,
    tau_min=0.0005,
    num_taus=16,
    parallelize_series=True,
    T=1.0,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_lf,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="^",
    color=KITblack,
    label="lf error",
    plotting_folder=dir_path,
)

### CrankNicolson
print(f"=== Running CrankNicolson time convergence experiment ===")
csvfile_CN, CN_identifiers = time_convergence(
    problem_no=223,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=TimeIntegration.CrankNicolson,
    SGclass=SplittedGrids2D.DS_2D_16SD_cross_SQUARE,
    h=0.001,
    tau_max=0.05,
    tau_min=0.0005,
    num_taus=16,
    parallelize_series=True,
    T=1.0,
    save_approximations=True,
    return_identifiers=True,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_CN,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="x",
    color=KITred,
    label="CN error",
    plotting_folder=dir_path,
)

###
# Domain Splitting with ell = 4
###
print(f"=== Running DomainSplitting time convergence experiment (ell=4) ===")
csvfile_DS4 = time_convergence_batchwise(
    problem_no=223,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_16SD_cross_SQUARE,
    h=0.001,
    ell=4,
    tau_max=0.05,
    tau_min=0.0005,
    num_taus=16,
    batchsize=4,
    save_approximations=False,
    T=1.0,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS4,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="s",
    color=KITorange,
    label="$\\text{DS}_4$",
    plotting_folder=dir_path,
)

csvfile_DS4CN = time_convergence_batchwise(
    problem_no=223,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_16SD_cross_SQUARE,
    h=0.001,
    ell=4,
    tau_max=0.05,
    tau_min=0.0005,
    num_taus=16,
    batchsize=4,
    T=1.0,
    reference_identifiers=CN_identifiers,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS4CN,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="s",
    color=KITorange,
    fillstyle="full",
    label="$\\text{DS}_4 - CN$",
    plotting_folder=dir_path,
)

###
# Domain Splitting with ell = 8
###
print(f"=== Running DomainSplitting time convergence experiment (ell=8) ===")
csvfile_DS8 = time_convergence_batchwise(
    problem_no=223,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_16SD_cross_SQUARE,
    h=0.001,
    ell=8,
    tau_max=0.05,
    tau_min=0.0005,
    num_taus=16,
    batchsize=4,
    save_approximations=False,
    T=1.0,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS8,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="s",
    color=KITpalegreen,
    label="$\\text{DS}_8$",
    plotting_folder=dir_path,
)

csvfile_DS8CN = time_convergence_batchwise(
    problem_no=223,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_16SD_cross_SQUARE,
    h=0.001,
    ell=8,
    tau_max=0.05,
    tau_min=0.0005,
    num_taus=16,
    batchsize=4,
    T=1.0,
    reference_identifiers=CN_identifiers,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS8CN,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="s",
    color=KITpalegreen,
    fillstyle="full",
    label="$\\text{DS}_8 - CN$",
    plotting_folder=dir_path,
)


###
# Domain Splitting with ell = 16
###
print(f"=== Running DomainSplitting time convergence experiment (ell=16) ===")
csvfile_DS16 = time_convergence_batchwise(
    problem_no=223,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_16SD_cross_SQUARE,
    h=0.001,
    ell=16,
    tau_max=0.05,
    tau_min=0.0005,
    num_taus=16,
    batchsize=4,
    save_approximations=False,
    T=1.0,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS16,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="s",
    color=KITseablue,
    label="$\\text{DS}_{16}$",
    plotting_folder=dir_path,
)

csvfile_DS16CN = time_convergence_batchwise(
    problem_no=223,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_16SD_cross_SQUARE,
    h=0.001,
    ell=16,
    tau_max=0.05,
    tau_min=0.0005,
    num_taus=16,
    batchsize=4,
    T=1.0,
    reference_identifiers=CN_identifiers,
)

single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS16CN,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="s",
    color=KITseablue,
    fillstyle="full",
    label="$\\text{DS}_{16} - CN$",
    plotting_folder=dir_path,
)


print("=== Plot done ===")
print(f"=== Continue with next ell ===")
print(f"=== Script finished ===")
