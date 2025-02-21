"""\
This file can be used to reproduce Figure 3c in the preprint
'A domain splitting method for the acoustic wave equation'
Tim Buchholz, Marlis Hochbruck

Usage: python3 scripts/figure3c.py
"""

__author__ = "Tim Buchholz"
__email__ = "tim.buchholz@kit.edu"


import sys
import re

sys.path.append(".")
sys.path.append("..")
sys.path.append("../src")
sys.path.append("src")


from Experiments import *
from Plotting import *

USE_TIKZ = True
try:
    import tikzplotlib
    import scienceplots

    plt.style.use(["science", "high-vis", "muted"])
except ImportError:
    USE_TIKZ = False

dir_path = "Figure3/test_ell"
check_folder(ERROR_FILE_PATH + "/Figure3")
check_folder(ERROR_FILE_PATH + "/" + dir_path)


ell_min = 1
ell_max = 40


csvfiles = ell_param_study(
    problem_no=125,
    SDclass=SpaceDiscretization.FEM_ml,
    TIclass=DomainSplitting.DomainSplitting,
    SGclass=SplittedGrids1D.DS_1D_2SD_distorted,
    ell_min=ell_min,
    ell_max=ell_max,
    h=0.0005,
    tau_max=0.01,
    tau_min=0.0001,
    num_taus=100,
    T=5.0,
)

move_files_to_directory(csvfiles, dir_path)
newfiles = [
    rreplace(path, ERROR_FILE_PATH, ERROR_FILE_PATH + "/" + dir_path)
    for path in csvfiles
]

a = 0.0
b = 1.0
h = 0.0005
Omega = SplittedGrids1D.DS_1D_2SD_distorted(a, b, h, 1)
np_mesh_Omega = Omega.V.mesh.geometry.x[:, 0]
hmin = np.min(np.abs(np.diff(np_mesh_Omega)))
hmax = np.max(np.abs(np.diff(np_mesh_Omega)))
print(f"hmin = {hmin}, hmax = {hmax}")


plot_tau_max_from_csv_files(
    newfiles,
    ylim=(0.8e-4, 1e-2),
    hmin=hmin,
    prefactor=0.62,
    threshold=1e1,
    fileformat=".svg",
    target_dir=dir_path,
)
