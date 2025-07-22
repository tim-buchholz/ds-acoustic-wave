import sys

sys.path.append(".")
sys.path.append("..")
sys.path.append("../src")
sys.path.append("src")

import pandas as pd
import matplotlib.pyplot as plt

import numpy as np
from Config import *
from Norms import combine_norms
from Experiments import (
    parse_identifier,
    rreplace,
    move_files_to_directory,
    copy_files_to_directory,
    ERROR_FILE_PATH,
)
from typing import Optional, Tuple
import dolfinx as dfx
import SplittedGrids1D
import SplittedGrids2D

from scipy.stats import linregress
import pyvista

pyvista.OFF_SCREEN = True

USE_TIKZ = True
try:
    import tikzplotlib
    import scienceplots

    plt.style.use(["science", "high-vis", "muted"])
except ImportError:
    USE_TIKZ = False


def get_identifier(csv_filename: str) -> str:
    tail = csv_filename.split("/")[-1]
    head = tail.split(".csv")[0]
    return head


def get_x_axis_from_identifier(identifier: str):
    info = parse_identifier(identifier)
    keys = info.keys()
    if "tau" not in keys or "T" not in keys:
        x_axis = "tau"
    elif "h" not in "keys":
        x_axis = "h"
    elif "ell" not in "keys":
        x_axis = "ell"
    elif "c" not in "keys":
        x_axis = "c"
    else:
        x_axis = input(
            "Please provide the column in the dataframe to be used for the x axis"
        )
    return x_axis


def plot_convergence_from_csv(
    csv_file: str,
    x_axis: Optional[str] = None,
    predicted_order: float | int = 2,
    predicted_prefactor: float = 1.0,
    ylim: Tuple[Optional[float]] = (None, 1e0),
):
    identifier = get_identifier(csv_file)
    if x_axis is None:
        x_axis = get_x_axis_from_identifier(identifier)
    tex_labels = {"tau": "\\tau", "h": "h", "ell": "\\ell", "c": "\\kappa"}
    results = pd.read_csv(csv_file)
    plt.figure(figsize=(8, 6))
    plt.loglog(
        results[x_axis].values,
        results[H1ERROR_Q_STR].values,
        marker="x",
        fillstyle="none",
        label=H1ERROR_Q_STR,
    )
    plt.loglog(
        results[x_axis].values,
        results[L2ERROR_Q_STR].values,
        marker="d",
        fillstyle="none",
        label=L2ERROR_Q_STR,
    )
    plt.loglog(
        results[x_axis].values,
        results[L2ERROR_P_STR].values,
        marker="s",
        fillstyle="none",
        label=L2ERROR_P_STR,
    )
    plt.loglog(
        results[x_axis].values,
        results[HMERROR_P_STR].values,
        marker="v",
        fillstyle="none",
        label=HMERROR_P_STR,
    )
    plt.loglog(
        results[x_axis].values,
        [predicted_prefactor * tau**predicted_order for tau in results[x_axis].values],
        linestyle="--",
        color="gray",
        label=f"${tex_labels[x_axis]}^{{{predicted_order}}}$",
    )
    plt.xlabel(f"${tex_labels[x_axis]}$")
    plt.legend()
    plt.ylim(ylim[0], ylim[1])
    filename = rreplace(csv_file, ".csv", "", 1)
    if USE_TIKZ:
        tikzplotlib.save(f"{filename}.tex")
    plt.savefig(f"{filename}.png", dpi=200)
    plt.close()


def plot_no_save_convergence_comparison_from_csv(
    csv_file: str,
    x_axis: Optional[str] = None,
    predicted_order: float | int = 2,
    predicted_prefactor: float = 1.0,
    reference_label="CN error",
    ds_label="DS error",
    difference_label="$||\\text{DS} - \\text{CN}||$",
    norm: str = "H1L2",
    ylim: Tuple[Optional[float]] = (None, 1e0),
):
    identifier = get_identifier(csv_file)
    if x_axis is None:
        x_axis = get_x_axis_from_identifier(identifier)
    tex_labels = {"tau": "\\tau", "h": "h", "ell": "\\ell", "c": "\\kappa"}
    results = pd.read_csv(csv_file)
    plt.figure(figsize=(8, 6))

    ## plot reference error , then DS error then difference
    for prefix in ["Reference_", "", "Difference_"]:
        if norm == "H1L2":
            error = combine_norms(
                results[prefix + H1ERROR_Q_STR].values,
                results[prefix + L2ERROR_P_STR].values,
            )
        elif norm == "L2Hm1":
            error = combine_norms(
                results[prefix + L2ERROR_Q_STR].values,
                results[prefix + HMERROR_P_STR].values,
            )
        else:
            raise ValueError("Valid options are H1L2 or L2Hm1")

        if prefix == "Reference_":
            label = reference_label
            marker = "x"
        elif prefix == "":
            label = ds_label
            marker = "d"
        elif prefix == "Difference_":
            label = difference_label
            marker = "s"
        else:
            raise ValueError

        plt.loglog(
            results[x_axis].values,
            error,
            marker=marker,
            fillstyle="none",
            label=label,
        )

    plt.loglog(
        results[x_axis].values,
        [predicted_prefactor * tau**predicted_order for tau in results[x_axis].values],
        linestyle="--",
        color="gray",
        label=f"${tex_labels[x_axis]}^{{{predicted_order}}}$",
    )
    plt.xlabel(f"${tex_labels[x_axis]}$")
    plt.ylabel(f"{norm} norm")
    plt.legend()
    plt.ylim(ylim[0], ylim[1])
    filename = rreplace(csv_file, ".csv", "", 1)
    if USE_TIKZ:
        tikzplotlib.save(f"{filename}.tex")
    plt.savefig(f"{filename}.png", dpi=200)
    plt.close()


def combined_convergence_from_csv(
    csv_file: str,
    x_axis: Optional[str] = None,
    norm: str = "H1L2",
    predicted_order: float | int = 2,
    predicted_prefactor: float = 1.0,
    ylim: Tuple[Optional[float]] = (None, 1e0),
    fileformat: str = ".svg",
    plotting_dir: Optional[str] = None,
    print_errors: bool = False
):
    identifier = get_identifier(csv_file)
    if x_axis is None:
        x_axis = get_x_axis_from_identifier(identifier)
    tex_labels = {"tau": "\\tau", "h": "h", "ell": "\\ell", "c": "\\kappa"}
    results = pd.read_csv(csv_file, index_col=0)
    grouped = results.groupby("TimeIntegrator")
    marker = ["x", "d", "s", "v"]
    plt.figure(figsize=(8, 4))
    plt.loglog()

    values_x_axis = None
    for i, (groupname, group) in enumerate(grouped):
        if norm == "H1L2":
            error = combine_norms(
                group[H1ERROR_Q_STR].values, group[L2ERROR_P_STR].values
            )
        elif norm == "L2Hm1":
            error = combine_norms(
                group[L2ERROR_Q_STR].values, group[HMERROR_P_STR].values
            )
        else:
            raise ValueError("Valid options are H1L2 or L2Hm1")
        plt.plot(
            group[x_axis].values,
            error,
            marker=marker[i],
            fillstyle="none",
            label=groupname,
        )
        if print_errors:
            print(groupname)
            print("data:")
            for i, err in enumerate(error):
                print(group[x_axis].values[i],end="    ")
                print(err)
        values_x_axis = group[x_axis].values

    plt.loglog(
        values_x_axis,
        [predicted_prefactor * tau**predicted_order for tau in values_x_axis],
        linestyle="--",
        color="gray",
        label=f"$\\mathcal{{O}}({tex_labels[x_axis]}^{{{predicted_order}}})$",
    )
    plt.xlabel(f"${tex_labels[x_axis]}$")
    if norm == "H1L2":
        ylabel = "$H_0^1 \\times L^2$ error"
    elif norm == "L2Hm1":
        ylabel = "$L^2 \\times H^{-1}$ error"
    plt.ylabel(ylabel)
    plt.legend()
    plt.ylim(ylim[0], ylim[1])
    filename = rreplace(csv_file, ".csv", "", 1)
    if USE_TIKZ:
        tikzplotlib.save(f"{filename}.tex")
    plt.savefig(f"{filename}{fileformat}", dpi=200)
    plt.close()

    if plotting_dir is not None:
        move_files_to_directory(
            [csv_file, f"{filename}{fileformat}"],
            plotting_dir,
        )
        if USE_TIKZ:
            move_files_to_directory(
                [f"{filename}.tex"],
                plotting_dir,
            )


def combined_convergence_from_csvlist(
    csv_files: list[str],
    x_axis: Optional[str] = None,
    norm: str = "H1L2",
    ylim: Tuple[Optional[float]] = (None, 1e0),
    ref_csv_file: Optional[str] = None,
    groupby: str = "ell",
    ignore_cases: Optional[Tuple[str] | str] = [],
    fileformat: str = ".png",
    plotting_dir: Optional[str] = None,
):
    identifiers = [get_identifier(csv_file) for csv_file in csv_files]
    common_attributes = parse_identifier(identifiers[0])
    for i, identifier in enumerate(identifiers):
        for key, value in parse_identifier(identifier).items():
            if key in common_attributes:
                if value != common_attributes[key]:
                    del common_attributes[key]
    csv_file = "".join([f"{key}={value}::" for key, value in common_attributes.items()])
    csv_file = ERROR_FILE_PATH + "/" + csv_file.strip(":") + ".csv"

    if x_axis is None:
        x_axis = get_x_axis_from_identifier(identifiers[0])
    tex_labels = {"tau": "\\tau", "h": "h", "ell": "\\ell", "c": "\\kappa"}
    results = pd.concat([pd.read_csv(file, index_col=0) for file in csv_files])
    results.to_csv(csv_file)
    grouped = results.groupby(groupby)
    plt.figure(figsize=(8, 3))
    plt.loglog()
    if ref_csv_file is not None:
        results_ref = pd.read_csv(ref_csv_file, index_col=0)
        if norm == "H1L2":
            error_ref = combine_norms(
                results_ref[H1ERROR_Q_STR].values, results_ref[L2ERROR_P_STR].values
            )
        elif norm == "L2Hm1":
            error_ref = combine_norms(
                results_ref[L2ERROR_Q_STR].values, results_ref[HMERROR_P_STR].values
            )
        else:
            raise ValueError("Valid options are H1L2 or L2Hm1")
        plt.plot(
            results_ref[x_axis].values, error_ref, label="ref", marker="*", color="r"
        )
    marker = ["x", "d", "s", "v", "o"]
    for i, (groupname, group) in enumerate(grouped):
        if groupname in ignore_cases:
            continue
        if norm == "H1L2":
            error = combine_norms(
                group[H1ERROR_Q_STR].values, group[L2ERROR_P_STR].values
            )
        elif norm == "L2Hm1":
            error = combine_norms(
                group[L2ERROR_Q_STR].values, group[HMERROR_P_STR].values
            )
        else:
            raise ValueError("Valid options are H1L2 or L2Hm1")
        plt.plot(
            group[x_axis].values,
            error,
            label=groupname,
            marker=marker[i % len(marker)],
            linewidth=1.0,
            fillstyle="none",
        )

    plt.xlabel(f"${tex_labels[x_axis]}$")
    plt.ylabel(f"{norm} error")
    plt.legend()
    plt.ylim(ylim[0], ylim[1])
    filename = rreplace(csv_file, ".csv", "", 1)
    if USE_TIKZ:
        tikzplotlib.save(f"{filename}.tex")
    plt.savefig(f"{filename}{fileformat}", dpi=400)
    plt.close()

    if plotting_dir is not None:
        move_files_to_directory(
            [csv_file, f"{filename}{fileformat}"],
            plotting_dir,
        )
        if USE_TIKZ:
            move_files_to_directory(
                [f"{filename}.tex"],
                plotting_dir,
            )


def single_line_combined_convergence_from_csv(
    csv_file: str,
    x_axis: Optional[str] = None,
    norm: str = "H1L2",
    predicted_order: float | int = 2,
    predicted_prefactor: float = 1.0,
    ylim: Tuple[Optional[float]] = (None, 1e0),
    marker: str = "x",
    figsize: Tuple[float | int] = (8, 6),
    color: str = "r",
    linestyle: str = "solid",
    fillstyle: str = "none",
    label: Optional[str] = None,
    prefix: Optional[str] = None,
    plotting_folder: Optional[str] = None,
    fileformat: str = ".svg",
    **kwargs,
):
    identifier = get_identifier(csv_file)
    if x_axis is None:
        x_axis = get_x_axis_from_identifier(identifier)
    tex_labels = {"tau": "\\tau", "h": "h", "ell": "\\ell", "c": "\\kappa"}
    results = pd.read_csv(csv_file, index_col=0)
    grouped = results.groupby("TimeIntegrator")
    plt.figure(figsize=figsize)
    plt.loglog()

    values_x_axis = None
    for i, (groupname, group) in enumerate(grouped):
        if norm == "H1L2":
            if prefix is None:
                error = combine_norms(
                    group[H1ERROR_Q_STR].values, group[L2ERROR_P_STR].values
                )
            else:
                error = combine_norms(
                    group[prefix + H1ERROR_Q_STR].values,
                    group[prefix + L2ERROR_P_STR].values,
                )
        elif norm == "L2Hm1":
            if prefix is None:
                error = combine_norms(
                    group[L2ERROR_Q_STR].values, group[HMERROR_P_STR].values
                )
            else:
                error = combine_norms(
                    group[prefix + L2ERROR_Q_STR].values,
                    group[prefix + HMERROR_P_STR].values,
                )
        else:
            raise ValueError("Valid options are H1L2 or L2Hm1")
        if label is None:
            label = groupname
        plt.plot(
            group[x_axis].values,
            error,
            marker=marker,
            fillstyle=fillstyle,
            linestyle=linestyle,
            label=label,
            color=color,
            *kwargs,
        )
        values_x_axis = group[x_axis].values

    plt.loglog(
        values_x_axis,
        [predicted_prefactor * tau**predicted_order for tau in values_x_axis],
        linestyle="--",
        color="gray",
        label=f"$\\mathcal{{O}}({tex_labels[x_axis]}^{{{predicted_order}}})$",
    )
    plt.xlabel(f"${tex_labels[x_axis]}$")
    if norm == "H1L2":
        ylabel = "$H_0^1 \\times L^2$ error"
    elif norm == "L2Hm1":
        ylabel = "$L^2 \\times H^{-1}$ error"
    plt.ylabel(ylabel)
    plt.legend()
    plt.ylim(ylim[0], ylim[1])
    filename = rreplace(csv_file, ".csv", "", 1)
    if USE_TIKZ:
        tikzplotlib.save(f"{filename}.tex")
    plt.savefig(f"{filename}{fileformat}", dpi=200)
    plt.close()

    if plotting_folder is not None:
        files = [
            rreplace(csv_file, ".csv", fileformat, 1),
        ]
        if USE_TIKZ:
            files.append(rreplace(csv_file, ".csv", ".tex", 1))
        move_files_to_directory(files, plotting_folder)
    copy_files_to_directory([csv_file], plotting_folder)


def plot_tau_max_from_csv_files(
    csv_files: list[str],
    x_axis: Optional[str] = None,
    norm: str = "H1L2",
    ylim: Tuple[Optional[float]] = (None, 1e0),
    threshold: float = 1e0,
    hmin: Optional[float] = None,
    prefactor: float = 1.0,
    loglog: bool = False,
    fileformat: str = ".svg",
    target_dir: Optional[str] = None,
):
    identifiers = [get_identifier(csv_file) for csv_file in csv_files]
    common_attributes = parse_identifier(identifiers[0])
    for i, identifier in enumerate(identifiers):
        for key, value in parse_identifier(identifier).items():
            if key in common_attributes:
                if value != common_attributes[key]:
                    del common_attributes[key]
    csv_file = "".join([f"{key}={value}::" for key, value in common_attributes.items()])
    if target_dir is None: 
        csv_file += ".csv"
    else: 
        csv_file = ERROR_FILE_PATH + "/" + target_dir + "/" + csv_file + ".csv"

    if x_axis is None:
        x_axis = get_x_axis_from_identifier(identifiers[0])
    tex_labels = {"tau": "\\tau", "h": "h", "ell": "\\ell", "c": "\\kappa"}
    results = pd.concat([pd.read_csv(csv_file, index_col=0) for csv_file in csv_files])
    results.to_csv(csv_file)
    grouped = results.groupby("ell")
    x_axis_values = []
    y_axis_values = []
    for i, (groupname, group) in enumerate(grouped):
        if norm == "H1L2":
            error = combine_norms(
                group[H1ERROR_Q_STR].values, group[L2ERROR_P_STR].values
            )
        elif norm == "L2Hm1":
            error = combine_norms(
                group[L2ERROR_Q_STR].values, group[HMERROR_P_STR].values
            )
        else:
            raise ValueError("Valid options are H1L2 or L2Hm1")

        below_threshold_indices = np.where(error < threshold)[0]

        if len(below_threshold_indices) > 0:
            first_below_threshold_index = below_threshold_indices[0]
        else:
            print("No values below the threshold found.")
            exit()

        entries_after = error[first_below_threshold_index + 1 :]

        if np.all(entries_after < threshold):
            print("All entries after the threshold index are below the threshold.")
        else:
            raise ValueError(
                "Some entries after the threshold index are not below the threshold."
            )
        x_axis_values.append(groupname)
        y_axis_values.append(group[x_axis].values[first_below_threshold_index])
    if loglog:
        plt.loglog()
    x = hmin * np.array(x_axis_values)
    y = y_axis_values
    plt.plot(
        x,
        y,
        marker="x",
        fillstyle="none",
        label="$\\tau_{{\\max}}$",
    )
    lin_regression = linregress(x, y)
    prefactor = lin_regression.slope
    intercept = lin_regression.intercept
    if hmin is not None:
        plt.plot(
            hmin * np.array(x_axis_values),
            prefactor * hmin * np.array(x_axis_values) + intercept,
            linestyle="--",
            color="red",
            label=f"${prefactor:.3f}h_{{\\min}} \\ell + {intercept:.3f}$",
        )
    plt.xlabel("$h_{{\\min}} \\ell$")
    # plt.ylabel(f"$\\tau_{{\\max}}$")
    plt.legend()
    plt.ylim(ylim[0], ylim[1])
    filename = rreplace(csv_file, ".csv", "TAU_MAX", 1)
    if USE_TIKZ:
        tikzplotlib.save(f"{filename}.tex")
    plt.savefig(f"{filename}{fileformat}", dpi=400)
    plt.close()


def plot_subdomains(V, subdomain_conditions, constants, cmap="jet"):
    import pyvista

    print(constants)
    cells = [
        dfx.mesh.locate_entities(V.mesh, V.mesh.topology.dim, sdc)
        for sdc in subdomain_conditions
    ]
    num_cells_local = V.mesh.topology.index_map(V.mesh.topology.dim).size_local
    marker = np.zeros(num_cells_local)
    for i, cells_i in enumerate(cells):
        cells_i = cells_i[cells_i < num_cells_local]
        marker[cells_i] = constants[i]
    topology, cell_types, x = dfx.plot.vtk_mesh(
        V.mesh, V.mesh.topology.dim, np.arange(num_cells_local)
    )
    p = pyvista.Plotter(window_size=[800, 800])
    p.image_transparent_background = True
    grid = pyvista.UnstructuredGrid(topology, cell_types, x)
    grid.cell_data["Marker"] = marker
    grid.set_active_scalars("Marker")
    # p.add_mesh(grid, show_edges=True, cmap=cmap, show_scalar_bar=False)
    grid = grid.cell_data_to_point_data()
    warped = grid.warp_by_scalar(factor=0.5)
    p.add_mesh(warped, cmap=cmap, show_scalar_bar=False)
    p.camera.azimuth += 45
    p.camera.azimuth += 180
    # p.camera.tight()
    if pyvista.OFF_SCREEN:
        pyvista.start_xvfb(wait=0.1)
        figure = p.screenshot("subdomains_structured.png")
    else:
        p.show()


def plot_sol_pyvista(
    V: dfx.fem.function.FunctionSpace,
    sol: dfx.fem.function.Function = None,
    cmap: Optional[str] = None,
    clim: Optional[Tuple[float, float]] = None,
    name: str = "u",
    show_mesh: bool = True,
    show_cbar: bool = True,
    warp_by_scalar: bool = False,
    warping_factor: float = 0.5,
    show_edges: bool = False,
    jupyter_backend: Optional[str] = None,  # "static"
    dir_path: str = "plots"
):
    """
    Simple plotting with pyvista and dolfinx
    Args:
        V (dfx.fem.function.FunctionSpace): dfx.fem.FunctionSpace
        sol (dfx.fem.function.Function): solution function
        cmap (Optional[str], optional): colormap. Defaults to None.
        clim (Optional[Tuple[float,float]], optional): (vmin,vmax). Defaults to None.
        name (str, optional): name of solution. Defaults to "u".
        show_cbar (bool, optional):  Defaults to True.
        warp_by_scalar (bool, optional):  Defaults to False.
        warping_factor (float, optional):  Defaults to 0.5.
        show_edges (bool, optional):  Defaults to False.
        jupyter_backend (Optional[str], optional): Valid: 'trame','static','client','server','none'; Default: 'static'.
    """
    cells, types, x = dfx.plot.vtk_mesh(V)
    pyvista.start_xvfb()
    grid = pyvista.UnstructuredGrid(cells, types, x)
    if sol == None:
        grid.point_data[name] = 1.0
        clim = (0.0, 1.0)
    else:
        grid.point_data[name] = sol.x.array.real
    grid.set_active_scalars(name)

    plotter = pyvista.Plotter()
    if show_mesh:
        plotter.add_mesh(
            grid,
            scalars=name,
            show_edges=show_edges,
            cmap=cmap,
            clim=clim,
            show_scalar_bar=show_cbar and not warp_by_scalar,
        )
    if warp_by_scalar == True:
        warped = grid.warp_by_scalar(factor=warping_factor)
        plotter.add_mesh(
            warped, cmap=cmap, clim=clim, show_edges=show_edges, show_scalar_bar=False
        )
        if show_cbar:
            plotter.add_scalar_bar(name)
    else:
        plotter.view_xy()

    if pyvista.OFF_SCREEN:
        pyvista.start_xvfb(wait=0.1)
        plotter.screenshot(f"{dir_path}/{name}.png", window_size=[1800, 1800])
    else:
        if jupyter_backend is not None:
            plotter.show(jupyter_backend=jupyter_backend)
        else:
            plotter.show()


def plot_sol_pyvista_flat(
    V, sol, cmap="jet", clim=None, name="u", show_cbar=False, show_edges=True, dir_path = "plots"
):
    """
    motivates the mean averaging by plotting dofs with 1 function
    """
    try:
        import pyvista

        # pyvista.rcParams["transparent_background"] = True

        cells, types, x = dfx.plot.vtk_mesh(V)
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

        if clim is not None:
            plotter.add_mesh(
                grid,
                scalars=name,
                show_edges=show_edges,
                cmap=cmap,
                clim=clim,
                show_scalar_bar=show_cbar,
            )
        else:
            plotter.add_mesh(
                grid,
                scalars=name,
                show_edges=show_edges,
                cmap=cmap,
                show_scalar_bar=show_cbar,
            )
        plotter.camera.tight()
        if pyvista.OFF_SCREEN:
            pyvista.start_xvfb()
            plotter.screenshot(f"{dir_path}/{name}.png")
        else:
            plotter.show()

    except ModuleNotFoundError:
        print("'pyvista' is required to visualise the solution")
        print("Install 'pyvista' with pip: 'python3 -m pip install pyvista'")


def plot_sol_mpl(V, sol, deriv, t, tikzplot=False, ylim=(-1.1, 1.1)):
    cells, types, x = dfx.plot.vtk_mesh(V)
    plt.figure()
    plt.plot(x[:, 0], sol.x.array, label=f"q({t:.2f})")
    plt.plot(x[:, 0], 0.05 * deriv.x.array, label=f"0.05p({t:.2f})")
    if ylim is not None:
        plt.ylim(ylim[0], ylim[1])
    plt.legend()
    if tikzplot and USE_TIKZ:
        tikzplotlib.save(f"uh_{t:.2f}.tex")
    plt.savefig(f"uh_{t:.2f}.png")
    plt.close()


def plot_dofs_2D(Omega):
    """
    motivates the mean averaging by plotting dofs with 1 function
    """
    u = dfx.fem.Function(Omega.V)
    test = np.ones(Omega.dim)
    u.vector[:] = test
    local_sols = [Omega_i.restrict_to_local(u) for Omega_i in Omega.SDs]
    local_sols_plotting = [
        Omega_i.project_to_global(local_sols[i]) for i, Omega_i in enumerate(Omega.SDs)
    ]

    un_avg = Omega.avg(*local_sols)
    import matplotlib.pyplot as plt

    arrs = [u, *local_sols_plotting, un_avg]

    for i, sol in enumerate(arrs):
        plot_sol_pyvista(Omega.V, sol)


def gen_order_line(steps, errors, deg, offset=1):
    return (steps, (steps**deg) / (steps[-1] ** deg) * offset * min(errors))


def plot_exakt_sol(example_no, V, time_points, wave_propagation_speed=1.0, mode="mpl", dir_path="plots"):
    from ProblemDataUFL import ProblemData

    problem = ProblemData(example_no, V, wave_propagation_speed=wave_propagation_speed)
    u_exakt = problem.u_exakt
    v_exakt = problem.v_exakt
    for num, t in enumerate(time_points):
        func1 = dfx.fem.Function(V)
        func1.interpolate(problem.dfExpression(u_exakt(t), V))
        func2 = dfx.fem.Function(V)
        func2.interpolate(problem.dfExpression(v_exakt(t), V))
        if mode == "mpl":
            plot_sol_mpl(V, func1, func2, t, tikzplot=True)
        elif mode == "2D":
            plot_sol_pyvista(
                V,
                func1,
                cmap="coolwarm",
                clim=(-1.0, 1.0),
                name=f"u{str(num).zfill(3)}",
                show_edges=False,
                dir_path=dir_path
            )
        elif mode == "2D_flat":
            plot_sol_pyvista_flat(
                V,
                func1,
                cmap="coolwarm",
                clim=(-1.0, 1.0),
                name=f"u{str(num).zfill(3)}",
                show_edges=False,
                show_cbar=False,
                dir_path=dir_path
            )

        else:
            raise ValueError("mode must be '2D', '2D_flat' or 'mpl'")


if __name__ == "__main__":
    import pyvista

    # pyvista.rcParams["transparent_background"] = True
    pyvista.OFF_SCREEN = True

    Omega = SplittedGrids2D.DS_2D_4SD_cross_SQUARE(0, 1, 0.01, 8)
    # Omega = SplittedGrids1D.DS_1D_2SD(0, 1, 0.005, 8)
    time_points = np.linspace(0, 2, 41)
    # plot_sol_pyvista(Omega.V, show_edges=True)
    plot_exakt_sol(123, Omega.V, time_points, mode="mpl")

    """
    Omega = SplittedGrids2D.DS_2D_4SD_cross_SQUARE_linFEM(0, 1, 0.001, 1)
    print(Omega.avg_weights)
    u = dfx.fem.Function(Omega.V)
    u.x.array[:] = np.array(Omega.avg_weights)
    # plot_sol_pyvista_flat(Omega.V, u)
    # plot_dofs_2D(Omega)
    """

    """
    combined_convergence_from_csv(
        "results/series::problem=9::c=1.0::domain=DS_1D_2SD_linFEM::a=0.0::b=1.0::h=0.01::ell=8::sd=FEM_ml::T=1.0.csv",
        ylim=(1e-8, 1e1),
    )
    """

    """

    def Omega_0(x):
        return (x[0] <= 0.5) & (x[1] <= 0.5)

    def Omega_1(x):
        return (x[0] <= 0.5) & (x[1] >= 0.5)

    def Omega_2(x):
        return (x[0] >= 0.5) & (x[1] <= 0.5)

    def Omega_3(x):
        return (x[0] >= 0.5) & (x[1] >= 0.5)

    plot_subdomains(
        Omega.V,
        [Omega_0, Omega_1, Omega_2, Omega_3],
        [0.5 + 0.25 * (i + 1) for i in range(4)],
        cmap="jet",
    )
    """
