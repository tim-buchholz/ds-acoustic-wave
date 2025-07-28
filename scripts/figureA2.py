"""\
This file can be used to reproduce Figure 4 in the preprint
'A domain splitting method for the acoustic wave equation'
Tim Buchholz, Marlis Hochbruck

Usage: python3 scripts/figure4.py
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
from Plotting import *
from ProblemDataUFL import ProblemData
import matplotlib as mpl
import matplotlib.pyplot as plt
from Experiments import *

pyvista.OFF_SCREEN = True

dir_path = "FigureA2"
full_path = ERROR_FILE_PATH + "/" + dir_path
check_folder(full_path)
fileformat = ".svg"
# The following function already generates the dessired snapshots
Omega = SplittedGrids2D.DS_2D_4SD_cross_SQUARE(0, 1, 0.01, 8)
time_points = np.array([0.0, 0.25, 0.475, 0.75, 1.0, 1.25, 1.475, 1.75])
plot_exakt_sol(223, Omega.V, time_points, mode="2D_flat", dir_path=full_path)
##
##
# for more control we can also use pyvista directly
problem = ProblemData(223, Omega.V, wave_propagation_speed=1.0)
u_exakt = problem.u_exakt
v_exakt = problem.v_exakt
sol = dfx.fem.Function(Omega.V)
sol.interpolate(problem.dfExpression(u_exakt(2.0), Omega.V))
try:
    import pyvista

    name = "u"
    cells, types, x = dfx.plot.vtk_mesh(Omega.V)
    grid = pyvista.UnstructuredGrid(cells, types, x)
    grid.point_data[name] = sol.x.array.real
    grid.set_active_scalars(name)
    plotter = pyvista.Plotter()
    plotter.camera_position = "xy"
    plotter.camera.position = (
        plotter.camera.position[0] + 0.5,
        plotter.camera.position[1] + 0.5,
        plotter.camera.position[2] + 1.0,
    )
    plotter.camera.focal_point = (0.5, 0.5, -1.0)
    actor = plotter.add_mesh(
        grid,
        scalars=name,
        show_edges=False,
        cmap="coolwarm",
        clim=(-1.6, 1.6),
        show_scalar_bar=False,
    )
    cb_clim = actor.mapper.lookup_table.GetTableRange()

    cmap = mpl.cm.coolwarm
    norm = mpl.colors.Normalize(vmin=cb_clim[0], vmax=cb_clim[1])

    fig, ax = plt.subplots(figsize=(6, 0.5), layout="constrained")
    fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=ax,
        orientation="horizontal",
    )
    plt.savefig(f"{ERROR_FILE_PATH}/{dir_path}/u000_cbar{fileformat}")

    plotter.camera.tight()
    if pyvista.OFF_SCREEN:
        pyvista.start_xvfb(wait=0.01)
        plotter.screenshot(f"{ERROR_FILE_PATH}/{dir_path}/{name}.png")
    else:
        plotter.show()

except ModuleNotFoundError:
    print("'pyvista' is required to visualise the solution")
    print("Install 'pyvista' with pip: 'python3 -m pip install pyvista'")
###
