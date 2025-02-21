"""\
This file can be used to reproduce Figure 6 in the preprint
'A domain splitting method for the acoustic wave equation'
Tim Buchholz, Marlis Hochbruck

Usage: python3 scripts/figure6.py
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
KITblack25 = RGBscale(255 * 0.75, 255 * 0.75, 255 * 0.75)
KITdarkblue = RGBscale(35, 50, 120)

dir_path = "Figure6"
check_folder(ERROR_FILE_PATH + "/" + dir_path)


###
# Be aware, that in the following we will reproduce the lines one-by-one
###


### parameters
problem_no = 223
h = 0.001
tau_max = 0.05
tau_min = 0.0005
num_taus = 16
T = 1.0
ell = 8
###

### leapfrog
print(f"=== Running leapfrog time convergence experiment ===")
csvfile_lf = time_convergence(
    problem_no=problem_no,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=TimeIntegration.leapfrog,
    SGclass=SplittedGrids2D.DS_2D_16SD_cross_SQUARE,
    h=h,
    tau_max=tau_max,
    tau_min=tau_min,
    num_taus=num_taus,
    parallelize_series=True,
    T=T,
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
    problem_no=problem_no,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=TimeIntegration.CrankNicolson,
    SGclass=SplittedGrids2D.DS_2D_16SD_cross_SQUARE,
    h=h,
    tau_max=tau_max,
    tau_min=tau_min,
    num_taus=num_taus,
    parallelize_series=True,
    T=T,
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
# Domain Splitting 4x4 error
###
print(f"=== Running DomainSplitting time convergence experiment (4x4 subdomains) ===")
csvfile_DS4x4 = time_convergence_batchwise(
    problem_no=problem_no,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_16SD_cross_SQUARE,
    h=h,
    ell=ell,
    tau_max=tau_max,
    tau_min=tau_min,
    num_taus=num_taus,
    batchsize=4,
    save_approximations=False,
    T=T,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS4x4,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="d",
    color=KITseablue,
    label="$\\text{DS}_{\\ell = 8,4 \\times 4}$ error",
    plotting_folder=dir_path,
)


###
# Domain Splitting 2x1 - CN
###
print(f"=== Running DomainSplitting against Crank Nicolson (2x1 subdomains) ===")
csvfile_DS2x1CN = time_convergence_batchwise(
    problem_no=problem_no,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_2SD_strip_SQUARE,
    h=h,
    ell=ell,
    tau_max=tau_max,
    tau_min=tau_min,
    num_taus=num_taus,
    batchsize=16,
    T=T,
    reference_identifiers=CN_identifiers,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS2x1CN,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="o",
    color=KITlilac,
    label="$\\text{DS}_{\\ell = 8,2 \\times 1} - CN$",
    plotting_folder=dir_path,
)

###
# Domain Splitting 4x1 - CN
###
print(f"=== Running DomainSplitting against Crank Nicolson (4x1 subdomains) ===")
csvfile_DS4x1CN = time_convergence_batchwise(
    problem_no=problem_no,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_4SD_strip_SQUARE,
    h=h,
    ell=ell,
    tau_max=tau_max,
    tau_min=tau_min,
    num_taus=num_taus,
    batchsize=16,
    T=T,
    reference_identifiers=CN_identifiers,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS4x1CN,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="D",
    color=KITblack25,
    label="$\\text{DS}_{\\ell = 8,4 \\times 1} - CN$",
    plotting_folder=dir_path,
)

###
# Domain Splitting 8x1 - CN
###
print(f"=== Running DomainSplitting against Crank Nicolson (8x1 subdomains) ===")
csvfile_DS8x1CN = time_convergence_batchwise(
    problem_no=problem_no,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_8SD_strip_SQUARE,
    h=h,
    ell=ell,
    tau_max=tau_max,
    tau_min=tau_min,
    num_taus=num_taus,
    batchsize=8,
    T=T,
    reference_identifiers=CN_identifiers,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS8x1CN,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="v",
    color=KITyellow75,
    label="$\\text{DS}_{\\ell = 8,8 \\times 1} - CN$",
    plotting_folder=dir_path,
)


###
# Domain Splitting 10x1 - CN
###
print(f"=== Running DomainSplitting against Crank Nicolson (10x1 subdomains) ===")
csvfile_DS10x1CN = time_convergence_batchwise(
    problem_no=problem_no,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_10SD_strip_SQUARE,
    h=h,
    ell=ell,
    tau_max=tau_max,
    tau_min=tau_min,
    num_taus=num_taus,
    batchsize=8,
    T=T,
    reference_identifiers=CN_identifiers,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS10x1CN,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="s",
    color=KITred,
    label="$\\text{DS}_{\\ell = 8,10 \\times 1} - CN$",
    plotting_folder=dir_path,
)

###
# Domain Splitting 16x1 - CN
###
print(f"=== Running DomainSplitting against Crank Nicolson (16x1 subdomains) ===")
csvfile_DS16x1CN = time_convergence_batchwise(
    problem_no=problem_no,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_16SD_strip_SQUARE,
    h=h,
    ell=ell,
    tau_max=tau_max,
    tau_min=tau_min,
    num_taus=num_taus,
    batchsize=4,
    T=T,
    reference_identifiers=CN_identifiers,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS16x1CN,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="^",
    color=KITcyanblue,
    label="$\\text{DS}_{\\ell = 8,16 \\times 1} - CN$",
    plotting_folder=dir_path,
)

###
# Domain Splitting 20x1 - CN
###
print(f"=== Running DomainSplitting against Crank Nicolson (20x1 subdomains) ===")
csvfile_DS20x1CN = time_convergence_batchwise(
    problem_no=problem_no,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_20SD_strip_SQUARE,
    h=h,
    ell=ell,
    tau_max=tau_max,
    tau_min=tau_min,
    num_taus=num_taus,
    batchsize=4,
    T=T,
    reference_identifiers=CN_identifiers,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS20x1CN,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="o",
    color=KITdarkblue,
    label="$\\text{DS}_{\\ell = 8,20 \\times 1} - CN$",
    plotting_folder=dir_path,
)

###
# Domain Splitting 2x2 - CN
###
print(f"=== Running DomainSplitting against Crank Nicolson (2x2 subdomains) ===")
csvfile_DS2x2CN = time_convergence_batchwise(
    problem_no=problem_no,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_4SD_cross_SQUARE,
    h=h,
    ell=ell,
    tau_max=tau_max,
    tau_min=tau_min,
    num_taus=num_taus,
    batchsize=16,
    T=T,
    reference_identifiers=CN_identifiers,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS2x2CN,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="<",
    color=KITpalegreen,
    label="$\\text{DS}_{\\ell = 8,2 \\times 2} - CN$",
    plotting_folder=dir_path,
)


###
# Domain Splitting 3x3 - CN
###
print(f"=== Running DomainSplitting against Crank Nicolson (3x3 subdomains) ===")
csvfile_DS3x3CN = time_convergence_batchwise(
    problem_no=problem_no,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_9SD_cross_SQUARE,
    h=h,
    ell=ell,
    tau_max=tau_max,
    tau_min=tau_min,
    num_taus=num_taus,
    batchsize=8,
    T=T,
    reference_identifiers=CN_identifiers,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS3x3CN,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="P",
    color=KITbrown,
    label="$\\text{DS}_{\\ell = 8,3 \\times 3} - CN$",
    plotting_folder=dir_path,
)

###
# Domain Splitting 4x2 - CN
###
print(f"=== Running DomainSplitting against Crank Nicolson (4x2 subdomains) ===")
csvfile_DS4x2CN = time_convergence_batchwise(
    problem_no=problem_no,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_8SD_cross_SQUARE,
    h=h,
    ell=ell,
    tau_max=tau_max,
    tau_min=tau_min,
    num_taus=num_taus,
    batchsize=8,
    T=T,
    reference_identifiers=CN_identifiers,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS4x2CN,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="*",
    color=KITorange,
    label="$\\text{DS}_{\\ell = 8,4 \\times 2} - CN$",
    plotting_folder=dir_path,
)

###
# Domain Splitting 4x4 - CN
###
print(f"=== Running DomainSplitting against Crank Nicolson (4x4 subdomains) ===")
csvfile_DS4x4CN = time_convergence_batchwise(
    problem_no=problem_no,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids2D.DS_2D_16SD_cross_SQUARE,
    h=h,
    ell=ell,
    tau_max=tau_max,
    tau_min=tau_min,
    num_taus=num_taus,
    batchsize=4,
    T=T,
    reference_identifiers=CN_identifiers,
)
single_line_combined_convergence_from_csv(
    csv_file=csvfile_DS4x4CN,
    predicted_prefactor=1e3,
    ylim=(1e-11, 1e1),
    figsize=(8, 3),
    marker="p",
    color=KITgreen,
    label="$\\text{DS}_{\\ell = 8,4 \\times 4} - CN$",
    plotting_folder=dir_path,
)
