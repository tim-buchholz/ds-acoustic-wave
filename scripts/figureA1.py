#!/usr/bin/env python
"""\
This file can be used to reproduce Figure 2 in the preprint
'A domain splitting method for the acoustic wave equation'
Tim Buchholz, Marlis Hochbruck

Usage: python3 scripts/figure2.py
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


from Experiments import rreplace, move_files_to_directory, check_folder

USE_TIKZ = True
try:
    import tikzplotlib
    import scienceplots

    plt.style.use(["science", "high-vis", "muted"])
except ImportError:
    USE_TIKZ = False

target_folder = "results/FigureA1"

check_folder(target_folder)

mesh = dfx.mesh.create_unit_interval(MPI.COMM_WORLD, 300)
V = dfx.fem.functionspace(mesh, ("Lagrange", 1))
prob = ProblemData(125, V)

u = dfx.fem.Function(V)
u.interpolate(prob.dfExpression(prob.u0, V))

v = dfx.fem.Function(V)
v.interpolate(prob.dfExpression(prob.v0, V))
grid_x = V.mesh.geometry.x[:, 0]

RGBscale = lambda *args: tuple(1.0 / 255 * x for x in (args))
KITred = RGBscale(160, 30, 40)
KITblue = RGBscale(70, 100, 170)

plt.figure(3, figsize=(8, 6))
plt.plot(grid_x, u.x.array, color=KITred, linewidth=1.5, label="$u_h^0$")
plt.plot(
    grid_x,
    1.0 / 20 * v.x.array,
    color=KITblue,
    linewidth=1.5,
    label="$\\frac{1}{20} v_h^0$",
)
plt.legend()
plt.ylim(-1.1, 1.1)

if USE_TIKZ:
    tex_file = f"{target_folder}/figureA1.tex"
    tikzplotlib.save(tex_file)
plt.savefig(f"{target_folder}/figureA1.svg")
