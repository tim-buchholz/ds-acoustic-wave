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

dir_path = "Figure3_new"
check_folder(ERROR_FILE_PATH + "/" + dir_path)

###
# Be aware, that in the following we will reproduce the lines one-by-one
###

# #
# \ell = 1
# #
# csvfile1 = time_convergence_combined(
#     problem_no=125,
#     SDclass=SpaceDiscretization.FEM_ml,
#     SGclass=SplittedGrids1D.DS_1D_2SD_distorted,
#     DSclass=DomainSplitting.DomainSplitting,
#     h=0.0005,
#     tau_max=0.01,
#     tau_min=0.0001,
#     num_taus=40,
#     T=5.0,
#     ell=1,
#     parallelize_series=True,
# )

# output_fileformat = ".svg"

# combined_convergence_from_csv(
#     csv_file=csvfile1,
#     ylim=(1e-11, 1.1e1),
#     predicted_prefactor=1e1,
#     fileformat=output_fileformat,
#     print_errors=True
# )

# # #
# # \ell = 8
# # #
# csvfile8 = time_convergence_combined(
#     problem_no=125,
#     SDclass=SpaceDiscretization.FEM_ml,
#     SGclass=SplittedGrids1D.DS_1D_2SD_distorted,
#     DSclass=DomainSplitting.DomainSplitting,
#     h=0.0005,
#     tau_max=0.01,
#     tau_min=0.0001,
#     num_taus=40,
#     T=5.0,
#     ell=8,
#     parallelize_series=True,
# )
# output_fileformat = ".svg"

# combined_convergence_from_csv(
#     csv_file=csvfile8,
#     ylim=(1e-11, 1.1e1),
#     predicted_prefactor=1e1,
#     fileformat=output_fileformat,
#     print_errors=True
# )
# ##
# # \ell = 16
# ##
# csvfile16 = time_convergence_combined(
#     problem_no=125,
#     SDclass=SpaceDiscretization.FEM_ml,
#     SGclass=SplittedGrids1D.DS_1D_2SD_distorted,
#     DSclass=DomainSplitting.DomainSplitting,
#     h=0.0005,
#     tau_max=0.01,
#     tau_min=0.0001,
#     num_taus=40,
#     T=5.0,
#     ell=16,
#     parallelize_series=True,
# )

# output_fileformat = ".svg"

# combined_convergence_from_csv(
#     csv_file=csvfile16,
#     ylim=(1e-11, 1.1e1),
#     predicted_prefactor=1e1,
#     fileformat=output_fileformat,
#     print_errors=True
# )
# ##
# # \ell = 40
# ##
csvfile40 = time_convergence_combined(
    problem_no=125,
    SDclass=SpaceDiscretization.FEM_ml,
    SGclass=SplittedGrids1D.DS_1D_2SD_distorted,
    DSclass=DomainSplitting.DomainSplitting,
    h=0.0005,
    tau_max=0.01,
    tau_min=0.0001,
    num_taus=40,
    T=5.0,
    ell=40,
    parallelize_series=True,
)
output_fileformat = ".svg"

combined_convergence_from_csv(
    csv_file=csvfile40,
    ylim=(1e-11, 1.1e1),
    predicted_prefactor=1e1,
    fileformat=output_fileformat,
    print_errors=True
)


# # files = [
# #     csvfile1,
# #     rreplace(csvfile1, ".csv", output_fileformat, 1),
# #     csvfile8,
# #     rreplace(csvfile8, ".csv", output_fileformat, 1),
# #     csvfile16,
# #     rreplace(csvfile16, ".csv", output_fileformat, 1),
# #     csvfile40,
# #     rreplace(csvfile40, ".csv", output_fileformat, 1),
# # ]

# # move_files_to_directory(files, dir_path)

# # if USE_TIKZ:
# #     move_files_to_directory([rreplace(csvfile, ".csv", ".tex", 1)], dir_path)
