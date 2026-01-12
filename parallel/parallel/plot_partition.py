from mpi4py import MPI 
import dolfinx as dfx
from petsc4py import PETSc
import numpy as np
import pyvista
import matplotlib as mpl
import adios4dolfinx
from pathlib import Path
from Meshing import build_global_mesh, get_h

try:
    from dolfinx.graph import partitioner_scotch

    has_scotch = True
except ImportError:
    has_scotch = False
try:
    from dolfinx.graph import partitioner_kahip

    has_kahip = True
except ImportError:
    has_kahip = False
try:
    from dolfinx.graph import partitioner_parmetis

    has_parmetis = True
except ImportError:
    has_parmetis = False


show_partitioning = True  # or True


def print_mesh_info(mesh: dfx.mesh.Mesh):
    cell_map = mesh.topology.index_map(mesh.topology.dim)
    node_map = mesh.geometry.index_map()
    print(
        f"Rank {mesh.comm.rank}: number of owned cells {cell_map.size_local}",
        f", number of ghosted cells {cell_map.num_ghosts}\n",
        f"Number of owned nodes {node_map.size_local}",
        f", number of ghosted nodes {node_map.num_ghosts}",
    )


partitioner = dfx.mesh.create_cell_partitioner(partitioner_scotch())
# domain = dfx.mesh.create_rectangle(MPI.COMM_WORLD, [(0, 0), (1, 1)], (20, 20), partitioner=partitioner)
h = 0.05
domain, cell_tags, facet_tags = build_global_mesh(
    MPI.COMM_WORLD, 1.0, 1.0, h, partitioner=partitioner, mesh_refinement_factor=2,refinement_mode='center'
)
tdim = domain.topology.dim
fdim = tdim - 1
topology, cell_types, geometry = dfx.plot.vtk_mesh(domain)
num_cells_local = domain.topology.index_map(domain.topology.dim).size_local
num_cells_local_geom = domain.geometry.index_map().size_local
num_dofs_per_cell = topology[0]


# Map topology to global dof indices
topology_dofs = (np.arange(len(topology)) % (num_dofs_per_cell + 1)) != 0
global_dofs = domain.geometry.index_map().local_to_global(
    topology[topology_dofs].copy()
)

# Gather data
if show_partitioning:
    global_geometry = domain.comm.gather(geometry[:, :], root=0)
else:
    global_geometry = domain.comm.gather(geometry[:num_cells_local_geom, :], root=0)

    topology[topology_dofs] = global_dofs


global_entities = domain.topology.index_map(tdim).local_to_global(np.arange(num_cells_local)).copy()


global_topology = domain.comm.gather(
    topology[: (num_dofs_per_cell + 1) * num_cells_local], root=0
)
global_ct = domain.comm.gather(cell_types[:num_cells_local], root=0)


hmin_loc = get_h(domain, mode="min")
hmin = domain.comm.allreduce(hmin_loc, op=MPI.MIN)


if domain.comm.rank == 0:
    print(f"{has_scotch=}  {has_kahip=} {has_parmetis=}")
    print(f"Generated global mesh with h_min = {hmin}")

    root_geoms = (
        [np.vstack(global_geometry)] if not show_partitioning else global_geometry
    )
    root_tops = (
        [np.concatenate(global_topology)] if not show_partitioning else global_topology
    )
    root_cts = [np.concatenate(global_ct)] if not show_partitioning else global_ct

    plotter = pyvista.Plotter()
    cmap = mpl.colormaps["Set1"]
    colors = cmap(np.linspace(0.1, 0.9, domain.comm.size))

    for color, root_top, root_ct, root_geom in zip(
        colors, root_tops, root_cts, root_geoms
    ):
        grid = pyvista.UnstructuredGrid(root_top, root_ct, root_geom)
        plotter.add_mesh(grid, color=color, line_width=1, show_edges = True)
    plotter.view_xy()
    plotter.show()


entity_midpoints = {}
meshtags = {}

domain.topology.create_entities(tdim)
e_map = domain.topology.index_map(tdim)

# Compute midpoints of entities
entities = np.arange(e_map.size_local, dtype=np.int32)
domain.topology.create_connectivity(tdim, domain.topology.dim)
# entity_midpoints = dolfinx.mesh.compute_midpoints(mesh, i, entities)
# Associate each local index with its global index
values = np.full_like(np.arange(e_map.size_local, dtype=np.int32), domain.comm.rank)
meshtag = dfx.mesh.meshtags(domain, tdim, entities, values)

filename = Path("mesh_with_meshtags.bp")
adios4dolfinx.write_mesh(filename, domain)
adios4dolfinx.write_meshtags(
    filename, domain, meshtag, meshtag_name="subdomain_entities"
)
read_mesh = adios4dolfinx.read_mesh(filename, MPI.COMM_SELF)
read_meshtag = adios4dolfinx.read_meshtags(
    filename, read_mesh, meshtag_name=f"subdomain_entities"
)
read_mesh.topology.create_connectivity(tdim, read_mesh.topology.dim)
# print(read_meshtag.indices, read_meshtag.values)

new_entities_0 = read_meshtag.find(2)
#print(new_entities_0)
submesh_i, entity_map, _, _ = dfx.mesh.create_submesh(read_mesh, tdim, new_entities_0)
submesh_i.topology.create_connectivity(tdim, tdim)
sm_topology, sm_cell_types, sm_geometry = dfx.plot.vtk_mesh(submesh_i, tdim)
sm_grid = pyvista.UnstructuredGrid(sm_topology, sm_cell_types, sm_geometry)

# if domain.comm.rank == 0:
#     plotter2 = pyvista.Plotter()
#     plotter2.add_mesh(sm_grid, show_edges=True)
#     plotter2.view_xy()
#     plotter2.show()
