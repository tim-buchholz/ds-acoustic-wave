import sys

sys.path.append(".")
sys.path.append("..")
sys.path.append("../src")
sys.path.append("src")
print(sys.path)
import unittest
from mpi4py import MPI
import dolfinx as dfx
import numpy as np
from petsc4py import PETSc
from Domain import Domain, SubDomain, OvSubDomain, DS_reg
from SplittedGrids1D import (
    DS_1D_2SD,
    DS_1D_2SD_asym,
    DS_1D_2SD_alternating,
    DS_1D_2SD_distorted,
    DS_1D_4SD,
)
from SplittedGrids2D import DS_2D_2SDSQUARE
from SpaceDiscretization import SpaceDiscretization, FEM, FEM_ml

# from ProblemData import ProblemData
from TimeIntegration import TimeIntegratorWave, leapfrog, CrankNicolson
from test_utilities import (
    DummySpaceDiscretization,
    DummyProblemData,
    DummyTimeIntegratorWave,
)
from Config import DIRECT
import scipy.linalg as scpla
from typing import Union
from Matrices import sum_rows_to_diagonal, get_scipy_sparse_matrix, is_diagonal_matrix
import warnings
from DolfinVersion import DIRICHLET_BC_TYPE, FUNCTION_SPACE
from packaging.version import Version
from pathlib import Path

cache_dir = f"{str(Path.cwd())}./cache"


class TestFEniCSx(unittest.TestCase):
    def setUp(self) -> None:
        mesh = dfx.mesh.create_rectangle(
            comm=MPI.COMM_WORLD,
            points=((0.0, 0.0), (2.0, 1.0)),
            n=(32, 16),
            cell_type=dfx.mesh.CellType.triangle,
        )

        # Create a function space
        V = dfx.fem.functionspace(mesh, ("Lagrange", 1))

        # Initialize a function
        self.f = dfx.fem.Function(V)

    def test_dfx_version(self):
        self.assertGreaterEqual(Version(dfx.__version__), Version("0.5.2"))

        if Version(dfx.__version__) < Version("0.10.0"):
            warnings.warn(
                "Versions >= 0.10.0 are preferred, subdomain dofmaps might be slow in 0.5.2"
            )

    def test_function_initialization(self):
        # Access the vector of the function
        vector = self.f.x.petsc_vec[:]

        # Check if the vector is initialized as a zero vector
        np.testing.assert_allclose(vector, 0.0)


class TestMatrixOperations(unittest.TestCase):
    def setUp(self) -> None:
        self.M_np = scpla.toeplitz(np.array([4, -2, 1, 0, 0, 0, 0, 0, 0, 0]))
        self.M = PETSc.Mat().create()
        self.M.setSizes(self.M_np.shape)
        self.M.setType(PETSc.Mat.Type.SEQAIJ)  # Specify matrix type (sequential AIJ)
        self.M.setUp()
        for i in range(self.M_np.shape[0]):
            for j in range(self.M_np.shape[1]):
                self.M.setValue(i, j, self.M_np[i, j])
        self.M.assemble()

    def test_row_sum(self):
        summedM = sum_rows_to_diagonal(self.M)
        self.assertTrue(is_diagonal_matrix(get_scipy_sparse_matrix(summedM).toarray()))
        diagonal = summedM.getDiagonal()
        np.testing.assert_array_equal(
            diagonal[:], np.array([3.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 3.0])
        )


class TestDomain(unittest.TestCase):
    def setUp(self) -> None:
        self.nx = 25
        self.mesh = dfx.mesh.create_unit_square(
            MPI.COMM_WORLD, self.nx, self.nx, cell_type=dfx.mesh.CellType.triangle
        )
        self.domain = Domain(self.mesh, "Lagrange", 1)
        self.uD = dfx.fem.Function(self.domain.V)
        self.f = lambda x: np.sin(np.pi * x[0]) + np.cos(np.pi * x[1])
        self.uD.interpolate(self.f)

    def test_init(self) -> None:
        self.assertIsInstance(self.domain.mesh, dfx.mesh.Mesh)
        self.assertIsInstance(self.domain.V, FUNCTION_SPACE)
        self.assertEqual(self.domain.geom_dim, 2)
        self.assertEqual(self.domain.dim, (self.nx + 1) ** 2)
        self.assertEqual(len(self.domain.boundary_dofs), 4 * self.nx)
        boundary_dofs = self.domain.get_boundary_dofs()
        np.testing.assert_array_equal(boundary_dofs, self.domain.boundary_dofs)

    def test_get_boundary_dofs(self) -> None:
        dof_coordinates = self.domain.V.tabulate_dof_coordinates()
        for coord in dof_coordinates[self.domain.boundary_dofs]:
            self.assertAlmostEqual(max(np.abs(coord - np.array([0.5, 0.5, 0]))), 0.5)

    def test_DirichletBC(self) -> None:
        bc = self.domain.DirichletBC(self.uD)
        self.assertIsInstance(bc, DIRICHLET_BC_TYPE)
        b = dfx.fem.Function(self.domain.V)
        dfx.fem.set_bc(b.x.petsc_vec, [bc])
        dof_coordinates = self.domain.V.tabulate_dof_coordinates()
        for dof in self.domain.boundary_dofs:
            self.assertAlmostEqual(b.x.petsc_vec[dof], self.f(dof_coordinates[dof]))


class TestSubDomain(unittest.TestCase):
    def setUp(self) -> None:
        fem_type = "Lagrange"
        degree = 1
        self.nx = 24  # some multiple of 4
        self.nxh = int(np.round(self.nx / 2))
        self.parent_mesh = dfx.mesh.create_unit_square(
            MPI.COMM_WORLD, self.nx, self.nx, cell_type=dfx.mesh.CellType.triangle
        )
        self.parent_domain = Domain(self.parent_mesh, fem_type, degree)
        same = SubDomain(self.parent_mesh, fem_type, degree, self.parent_domain)
        left = SubDomain(
            dfx.mesh.create_rectangle(
                comm=MPI.COMM_WORLD,
                points=((0.0, 0.0), (0.5, 1.0)),
                n=(self.nxh, self.nx),
                cell_type=dfx.mesh.CellType.triangle,
            ),
            fem_type,
            degree,
            self.parent_domain,
        )
        right = SubDomain(
            dfx.mesh.create_rectangle(
                comm=MPI.COMM_WORLD,
                points=((0.5, 0.0), (1.0, 1.0)),
                n=(self.nxh, self.nx),
                cell_type=dfx.mesh.CellType.triangle,
            ),
            fem_type,
            degree,
            self.parent_domain,
        )
        top = SubDomain(
            dfx.mesh.create_rectangle(
                comm=MPI.COMM_WORLD,
                points=((0.0, 0.5), (1.0, 1.0)),
                n=(self.nx, self.nxh),
                cell_type=dfx.mesh.CellType.triangle,
            ),
            fem_type,
            degree,
            self.parent_domain,
        )
        bottom = SubDomain(
            dfx.mesh.create_rectangle(
                comm=MPI.COMM_WORLD,
                points=((0.0, 0.0), (1.0, 0.5)),
                n=(self.nx, self.nxh),
                cell_type=dfx.mesh.CellType.triangle,
            ),
            fem_type,
            degree,
            self.parent_domain,
        )
        middle = SubDomain(
            dfx.mesh.create_rectangle(
                comm=MPI.COMM_WORLD,
                points=((0.25, 0.25), (0.75, 0.75)),
                n=(self.nxh, self.nxh),
                cell_type=dfx.mesh.CellType.triangle,
            ),
            fem_type,
            degree,
            self.parent_domain,
        )
        self.subdomains = [same, left, right, top, bottom, middle]

    def test_g2lmap_1(self):
        for subdomain in self.subdomains:
            np.testing.assert_array_equal(
                subdomain.g2lmap, subdomain.global_to_local_dofmap()
            )

    def test_g2lmap_2(self):
        expr = lambda x: np.sin(np.pi * x[0] * x[0]) * np.sin(np.pi * x[1] * x[1])
        # test projetion to global -> restriction to local invariance
        for subdomain in self.subdomains:
            local_func = dfx.fem.Function(subdomain.V)
            local_func.interpolate(expr)
            projection = subdomain.project_to_global(local_func)
            restriction = subdomain.restrict_to_local(projection)
            np.testing.assert_array_equal(restriction.x.petsc_vec[:], local_func.x.petsc_vec[:])

    def test_g2lmap_3(self):
        expr = lambda x: np.sin(np.pi * x[0] * x[0]) * np.sin(np.pi * x[1] * x[1])
        # test zeros in restriction to local -> projetion to global
        for subdomain in self.subdomains:
            global_func = dfx.fem.Function(self.parent_domain.V)
            global_func.interpolate(expr)
            restriction = subdomain.restrict_to_local(global_func)
            projection = subdomain.project_to_global(restriction)

            expected = np.array(
                [
                    global_func.x.petsc_vec[i] if i in subdomain.g2lmap else 0
                    for i in range(self.parent_domain.dim)
                ]
            )
            values = projection.x.petsc_vec[:]
            np.testing.assert_array_almost_equal(values, expected, decimal=12)

    def test_parent_boundary_dofs(self):
        for subdomain in self.subdomains:
            dof_coordinates = subdomain.V.tabulate_dof_coordinates()
            np.testing.assert_array_equal(
                subdomain.parent_boundary_dofs, subdomain.get_parent_boundary_dofs()
            )
            for coord in dof_coordinates[subdomain.parent_boundary_dofs]:
                self.assertAlmostEqual(
                    max(np.abs(coord - np.array([0.5, 0.5, 0]))), 0.5
                )
            self.assertTrue(
                np.all(np.isin(subdomain.parent_boundary_dofs, subdomain.boundary_dofs))
            )

    def test_boundary_dofs(self):
        # check for testing the boundary dofs
        def is_rectangle(coordinates):
            if len(coordinates) < 4:
                return False

            x_coords = coordinates[:, 0]
            y_coords = coordinates[:, 1]

            min_x = np.min(x_coords)
            max_x = np.max(x_coords)
            min_y = np.min(y_coords)
            max_y = np.max(y_coords)

            if len(np.unique(coordinates, axis=0)) != len(coordinates):
                return False

            return np.all(
                np.logical_or(
                    np.isclose(y_coords, min_y) | np.isclose(y_coords, max_y),
                    np.isclose(x_coords, min_x) | np.isclose(x_coords, max_x),
                )
            )

        for subdomain in self.subdomains:
            np.testing.assert_array_equal(
                subdomain.boundary_dofs, subdomain.get_boundary_dofs()
            )
            np.testing.assert_array_equal(
                subdomain.boundary_dofs_global,
                subdomain.local_dof_to_global_dof(subdomain.boundary_dofs),
            )
            dof_coordinates = subdomain.V.tabulate_dof_coordinates()
            boundary_dofs = dof_coordinates[subdomain.boundary_dofs]

            self.assertTrue(is_rectangle(boundary_dofs))

    def test_interface_dofs(self):
        for subdomain in self.subdomains:
            np.testing.assert_array_equal(
                subdomain.interface_dofs, subdomain.get_interface_dofs()
            )
            np.testing.assert_array_equal(
                subdomain.interface_dofs_global,
                subdomain.local_dof_to_global_dof(subdomain.interface_dofs),
            )
            self.assertTrue(
                np.all(
                    ~np.isin(subdomain.interface_dofs, subdomain.parent_boundary_dofs)
                )
            )
            self.assertTrue(
                np.all(
                    ~np.isin(
                        subdomain.interface_dofs_global,
                        self.parent_domain.boundary_dofs,
                    )
                )
            )


class TestOvSubDomain(unittest.TestCase):
    def setUp(self):
        # Create a parent domain
        self.nx = 20  # some multiple of 10
        self.dnx4 = int(np.round(self.nx / 10)) * 4
        self.dnx6 = int(np.round(self.nx / 10)) * 6
        self.parent_mesh = dfx.mesh.create_rectangle(
            comm=MPI.COMM_WORLD,
            points=((0.0, 0.0), (2.0, 1.0)),
            n=(2 * self.nx, self.nx),
            cell_type=dfx.mesh.CellType.triangle,
        )
        self.parent_domain = Domain(self.parent_mesh, "Lagrange", 1)

        # Define a subdomain
        self.subdomain_mesh = dfx.mesh.create_rectangle(
            MPI.COMM_WORLD, ((0.3, 0.3), (0.7, 0.7)), (self.dnx4, self.dnx4)
        )
        self.ov_subdomain_mesh = dfx.mesh.create_rectangle(
            MPI.COMM_WORLD, ((0.2, 0.2), (0.8, 0.8)), (self.dnx6, self.dnx6)
        )
        self.subdomain = OvSubDomain(
            self.ov_subdomain_mesh,
            self.subdomain_mesh,
            "Lagrange",
            1,
            self.parent_domain,
        )

        coordinate_tol = 1e-5
        self.in_ov = (
            lambda x: x[0] > 0.2 - coordinate_tol
            and x[0] < 0.8 + coordinate_tol
            and x[1] > 0.2 - coordinate_tol
            and x[1] < 0.8 + coordinate_tol
        )
        self.in_non_ov = (
            lambda x: x[0] > 0.3 - coordinate_tol
            and x[0] < 0.7 + coordinate_tol
            and x[1] > 0.3 - coordinate_tol
            and x[1] < 0.7 + coordinate_tol
        )

    def test_restrict_to_non_overlapping_SD(self):
        expr = lambda x: np.sin(np.pi * x[0] * x[0]) * np.cos(np.pi * x[1] * x[1])
        ov_func = dfx.fem.Function(self.subdomain.V)
        ov_func.interpolate(expr)
        expected = np.array(
            [
                expr(coord)
                for coord in self.subdomain.non_ov.V.tabulate_dof_coordinates()
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            non_ov_func_via_global = (
                self.subdomain.restrict_to_non_overlapping_SD_via_global(ov_func)
            )
        non_ov_func = self.subdomain.restrict_from_ov_to_non_ov_SD(ov_func)
        np.testing.assert_array_almost_equal(
            non_ov_func_via_global.x.petsc_vec[:], non_ov_func.x.petsc_vec[:]
        )
        np.testing.assert_array_almost_equal(
            non_ov_func.x.petsc_vec[:], expected, decimal=12
        )

        projection = self.subdomain.non_overlapping_SD_to_global(non_ov_func)
        expected = np.array(
            [
                expr(coord) if self.in_non_ov(coord) else 0
                for coord in self.parent_domain.V.tabulate_dof_coordinates()
            ]
        )
        np.testing.assert_array_almost_equal(projection.x.petsc_vec[:], expected, decimal=12)

    def test_non_overlapping_SD_to_global(self):
        expr = lambda x: np.sin(np.pi * x[0] * x[0]) * np.cos(np.pi * x[1] * x[1])
        non_ov_func = dfx.fem.Function(self.subdomain.non_ov.V)
        non_ov_func.interpolate(expr)
        global_func = self.subdomain.non_overlapping_SD_to_global(non_ov_func)
        local_func = self.subdomain.restrict_to_local(global_func)
        restriction = self.subdomain.restrict_from_ov_to_non_ov_SD(local_func)
        expected = np.array(non_ov_func.x.petsc_vec[:])
        values = np.array(restriction.x.petsc_vec[:])
        np.testing.assert_array_almost_equal(values, expected, decimal=12)


class TestDS_reg(unittest.TestCase):
    def setUp(self):
        self.regular_decomps = [
            DS_1D_2SD,
            DS_1D_2SD_asym,
            DS_2D_2SDSQUARE,
            DS_1D_2SD_alternating,
            DS_1D_2SD_distorted,
            DS_1D_4SD,
        ]
        a = 0
        b = 1
        h = 0.01
        ell = 4
        self.domains = [domain(a, b, h, ell) for domain in self.regular_decomps]

    def test_averaging_ones(self):
        for Omega in self.domains:
            u = dfx.fem.Function(Omega.V)
            test = np.ones(Omega.dim)
            u.x.petsc_vec[:] = test
            sd_sols = [SD.restrict_to_local(u) for SD in Omega.SDs]
            avg = Omega.avg(*sd_sols)
            np.testing.assert_array_equal(test, avg.x.petsc_vec[:])

    def test_averaging_cont_func(self):
        expr = lambda x: np.sin(np.pi * x[0] * x[0]) * np.cos(np.pi * x[1] * x[1])
        for Omega in self.domains:
            u = dfx.fem.Function(Omega.V)
            u.interpolate(expr)
            sd_sols = [SD.restrict_to_local(u) for SD in Omega.SDs]
            avg = Omega.avg(*sd_sols)
            np.testing.assert_array_equal(u.x.petsc_vec[:], avg.x.petsc_vec[:])


class TestSpaceDiscretization(unittest.TestCase):
    def setUp(self) -> None:
        self.M_np = np.eye(10, 10)
        self.M_np[2, 2] = 3
        self.M_np[5, 7] = 2
        self.M_np[8, 4] = 1
        self.K_np = scpla.toeplitz(np.array([2, -1, 0, 0, 0, 0, 0, 0, 0, 0]))
        self.b_np = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        # Create a PETSc vector 'b' (3x1)
        self.b = PETSc.Vec().create()
        self.b.setSizes(self.M_np.shape[0])
        self.b.setUp()

        # Set the values of the vector 'b'
        self.b.setValues(range(self.M_np.shape[0]), self.b_np)
        self.b.assemble()
        return super().setUp()

    def test_linear_solver(self):
        space_disc = DummySpaceDiscretization(self.M_np, self.K_np)
        mesh = dfx.mesh.create_unit_interval(MPI.COMM_WORLD, 16)
        Omega = Domain(mesh, "Lagrange", 1)
        space_disc.assemble(Omega.V, 1.0, [])
        matrix = space_disc.MassMatrix
        solver = space_disc.LinearSolver(matrix, Omega.V)
        self.assertIsInstance(solver, Union[PETSc.KSP, PETSc.Mat])

        x = self.b.duplicate()

        # Solve the linear system: A * x = b
        solver.solve(self.b, x)

        # Access the solution vector 'x'
        np.testing.assert_array_equal(
            x.getArray(), np.linalg.solve(self.M_np, self.b_np)
        )

    def test_assemble_matrices(self):
        space_disc = DummySpaceDiscretization(self.M_np, self.K_np)
        mesh = dfx.mesh.create_unit_interval(MPI.COMM_WORLD, 16)
        V = dfx.fem.functionspace(mesh, ("Lagrange", 1))
        space_disc.assemble(V, 1.0, [])

        self.assertIsInstance(space_disc.MassMatrix, PETSc.Mat)
        self.assertIsInstance(space_disc.StiffnessMatrix, PETSc.Mat)

        x_M = self.b.duplicate()
        space_disc.solverM.solve(self.b, x_M)
        np.testing.assert_array_almost_equal(
            x_M.getArray(), np.linalg.solve(self.M_np, self.b_np)
        )

        x_K = self.b.duplicate()
        space_disc.solverK.solve(self.b, x_K)
        np.testing.assert_array_almost_equal(
            x_K.getArray(), np.linalg.solve(self.K_np, self.b_np)
        )

    def test_set_System(self):
        space_disc = DummySpaceDiscretization(self.M_np, self.K_np)
        mesh = dfx.mesh.create_unit_interval(MPI.COMM_WORLD, 16)
        V = dfx.fem.functionspace(mesh, ("Lagrange", 1))
        space_disc.assemble(V, 1.0, [])
        space_disc.set_System(0.5, 1.0, V, [])

        self.assertIsInstance(space_disc.SystemMatrix, PETSc.Mat)
        self.assertIsNotNone(space_disc.solverSystem)

        x = self.b.duplicate()
        space_disc.solverSystem.solve(self.b, x)
        np.testing.assert_array_almost_equal(
            x.getArray(), np.linalg.solve(self.M_np + 0.5 * self.K_np, self.b_np)
        )


"""
class TestFEM(unittest.TestCase):
    def setUp(self):
        self.fem = FEM()
        mesh = dfx.mesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
        self.Omega = Domain(mesh, "Lagrange", 1)

    def test_initialization(self):
        self.assertIsInstance(self.fem.mass_measure, ufl.measure.Measure)
        self.assertIsInstance(self.fem.stiffnes_measure, ufl.measure.Measure)
        self.assertIsNone(self.fem.solverM)
        self.assertIsNone(self.fem.solverSystem)
        self.assertEqual(self.fem.solvingType, DIRECT)

    def test_assemble_matrices(self):
        c = 1.0
        uD = dfx.fem.Function(self.Omega.V)
        uD.x.petsc_vec[:] = np.ones(uD.x.petsc_vec[:].shape)
        bc = self.Omega.DirichletBC(uD)
        self.fem.assemble(self.Omega.V, c, [bc])
        

    def test_set_SystemMatrix(self):
        c = 1.0
        uD = dfx.fem.Function(self.Omega.V)
        bc = self.Omega.DirichletBC(uD)
        self.fem.assemble(self.Omega.V, c, [bc])
        M, K = self.fem.MassMatrix, self.fem.StiffnessMatrix
        factor = 0.5
        self.fem.set_System(factor, 1.0, self.Omega.V, [bc])

        self.assertIsInstance(self.fem.SystemMatrix, PETSc.Mat)
        self.assertIsNotNone(self.fem.solverSystem)


class TestFEM_ml(unittest.TestCase):
    def setUp(self):
        self.fem = FEM_ml()
        mesh = dfx.mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
        self.Omega = Domain(mesh, "Lagrange", 1)
        mesh1D = dfx.mesh.create_unit_interval(MPI.COMM_WORLD, 8)
        self.Omega1D = Domain(mesh1D, "Lagrange", 1)

    def test_initialization(self):
        self.assertIsInstance(self.fem.MassMatrix, PETSc.Mat)
        self.assertIsInstance(self.fem.StiffnessMatrix, PETSc.Mat)
        self.assertIsInstance(self.fem.SystemMatrix, PETSc.Mat)
        self.assertIsNone(self.fem.solverM)
        self.assertIsNone(self.fem.solverSystem)
        self.assertEqual(self.fem.solvingType, DIRECT)

    def test_assemble_matrices(self):
        c = 1.0
        uD = dfx.fem.Function(self.Omega.V)
        uD.x.petsc_vec[:] = np.ones(uD.x.petsc_vec[:].shape)
        bc = self.Omega.DirichletBC(uD)
        self.fem.assemble_matrices(self.Omega.V, c, [bc])
        M, K = self.fem.MassMatrix, self.fem.StiffnessMatrix

        self.assertIsInstance(M, PETSc.Mat)
        self.assertIsInstance(K, PETSc.Mat)
        self.assertEqual(M.size[0], self.Omega.dim)
        self.assertEqual(K.size[0], self.Omega.dim)

        uD = dfx.fem.Function(self.Omega1D.V)
        uD.x.set(1.0)
        bc = self.Omega1D.DirichletBC(uD)
        self.fem.assemble_matrices(self.Omega1D.V, c, [bc])
        M, K = self.fem.MassMatrix, self.fem.StiffnessMatrix

        self.assertIsInstance(M, PETSc.Mat)
        self.assertIsInstance(K, PETSc.Mat)
        self.assertEqual(M.size[0], self.Omega1D.dim)
        self.assertEqual(K.size[0], self.Omega1D.dim)

    def test_set_SystemMatrix(self):
        c = 1.0
        uD = dfx.fem.Function(self.Omega.V)
        bc = self.Omega.DirichletBC(uD)
        self.fem.assemble_matrices(self.Omega.V, c, [bc])
        M, K = self.fem.MassMatrix, self.fem.StiffnessMatrix
        factor = 0.5
        self.fem.set_SystemMatrix(factor, 1.0, self.Omega.V, [bc])

        self.assertIsInstance(self.fem.SystemMatrix, PETSc.Mat)
        self.assertIsNotNone(self.fem.solverSystem)

        uD = dfx.fem.Function(self.Omega1D.V)
        bc = self.Omega1D.DirichletBC(uD)
        self.fem.assemble_matrices(self.Omega1D.V, c, [bc])
        M, K = self.fem.MassMatrix, self.fem.StiffnessMatrix
        factor = 0.5
        self.fem.set_SystemMatrix(factor, 1.0, self.Omega1D.V, [bc])

        self.assertIsInstance(self.fem.SystemMatrix, PETSc.Mat)
        self.assertIsNotNone(self.fem.solverSystem)

    def test_MassMatrixDiagonal(self):
        c = 1.0
        uD = dfx.fem.Function(self.Omega.V)
        uD.x.petsc_vec[:] = np.ones(uD.x.petsc_vec[:].shape)
        bc = self.Omega.DirichletBC(uD)
        self.fem.assemble_matrices(self.Omega.V, c, [bc])
        self.assertTrue(
            is_diagonal_matrix(get_scipy_sparse_matrix(self.fem.MassMatrix).toarray())
        )

        uD = dfx.fem.Function(self.Omega1D.V)
        uD.x.set(1.0)
        bc = self.Omega1D.DirichletBC(uD)
        self.fem.assemble_matrices(self.Omega1D.V, c, [bc])
        self.assertTrue(
            is_diagonal_matrix(get_scipy_sparse_matrix(self.fem.MassMatrix).toarray())
        )

"""


class TestTimeIntegratorWave(unittest.TestCase):
    def setUp(self) -> None:
        self.mesh = dfx.mesh.create_unit_square(MPI.COMM_WORLD, 10, 10)

    def test_startup(self):
        Omega = Domain(self.mesh, "Lagrange", 1)
        problem = DummyProblemData(Omega.V)
        integrator = DummyTimeIntegratorWave(
            1.0, 0.1, Omega, DummySpaceDiscretization, problem
        )

        qn, pn = integrator.startup()

        self.assertEqual(integrator.tt, 0.0)
        self.assertIsInstance(qn, dfx.fem.function.Function)
        self.assertIsInstance(pn, dfx.fem.function.Function)

    def test_integrate(self):
        Omega = Domain(self.mesh, "Lagrange", 1)
        problem = DummyProblemData(Omega.V)

        integrator = DummyTimeIntegratorWave(1.0, 0.1, Omega, FEM, problem)
        integrator.space_discretization.assemble(Omega.V, problem.c, [])

        qn, pn = integrator.integrate()
        self.assertAlmostEqual(integrator.tt, integrator.T)
        self.assertIsInstance(qn, dfx.fem.function.Function)
        self.assertIsInstance(pn, dfx.fem.function.Function)

    def test_leapfrog_step(self):
        Omega = Domain(self.mesh, "Lagrange", 1)
        problem = DummyProblemData(Omega.V)
        integrator = leapfrog(1.0, 0.1, Omega, FEM, problem)
        integrator.assemble_space_discretization()

        tn = 0.0
        tau = 0.1
        qn, pn = integrator.startup()

        def boundary(x, on_boundary):
            return on_boundary

        u_D = dfx.fem.Function(Omega.V)
        bc = dfx.fem.dirichletbc(u_D, Omega.boundary_dofs)

        qn_p, pn_p = integrator.step(tn, tau, qn, pn, bc)

        self.assertIsInstance(qn_p, dfx.fem.function.Function)
        self.assertIsInstance(pn_p, dfx.fem.function.Function)

    def test_cranknicolson_step(self):
        Omega = Domain(self.mesh, "Lagrange", 1)
        problem = DummyProblemData(Omega.V)
        integrator = CrankNicolson(1.0, 0.1, Omega, FEM, problem)
        integrator.assemble_space_discretization()

        tn = 0.0
        tau = 0.1
        qn, pn = integrator.startup()

        def boundary(x, on_boundary):
            return on_boundary

        u_D = dfx.fem.Function(Omega.V)
        bc = dfx.fem.dirichletbc(u_D, Omega.boundary_dofs)

        qn_p, pn_p = integrator.step(tn, tau, qn, pn, bc)

        self.assertIsInstance(qn_p, dfx.fem.function.Function)
        self.assertIsInstance(pn_p, dfx.fem.function.Function)


if __name__ == "__main__":
    unittest.main()
