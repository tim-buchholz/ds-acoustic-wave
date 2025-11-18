import sys

sys.path.append(".")
sys.path.append("..")
sys.path.append("../src")
sys.path.append("src")
print(sys.path)
import unittest

from mpi4py import MPI
import dolfinx as dfx
import dolfinx.fem.petsc
import numpy as np
from petsc4py import PETSc
from Domain import Domain, SubDomain, OvSubDomain, DS_reg
from SplittedGrids1D import DS_1D_2SD, DS_1D_2SD_asym
from SplittedGrids2D import DS_2D_2SDSQUARE
from SpaceDiscretization import SpaceDiscretization, FEM, FEM_ml

# from ProblemData import ProblemData
# from TimeIntegration import TimeIntegratorWave, leapfrog, CrankNicolson
from Config import DIRECT
import scipy.linalg as scpla
from typing import Union
from Matrices import get_scipy_sparse_matrix
import ufl
import warnings
from DolfinVersion import PETSC_PATH


class TestFEM_stationary(unittest.TestCase):
    def solvePoisson_ref(nx):
        # based on https://jsdokken.com/dolfinx-tutorial/chapter1/fundamentals_code.html
        domain = dfx.mesh.create_unit_square(MPI.COMM_WORLD, nx, nx)
        V = dfx.fem.functionspace(domain, ("Lagrange", 1))
        Vref = dfx.fem.functionspace(domain, ("Lagrange", 2))
        uex = dfx.fem.Function(Vref)
        uex.interpolate(lambda x: 1 + x[0] ** 2 + 2 * x[1] ** 2)

        tdim = domain.topology.dim
        fdim = tdim - 1
        domain.topology.create_connectivity(fdim, tdim)
        boundary_facets = dfx.mesh.exterior_facet_indices(domain.topology)
        boundary_dofs = dfx.fem.locate_dofs_topological(V, fdim, boundary_facets)
        uD = dfx.fem.Function(V)
        uD.interpolate(lambda x: 1 + x[0] ** 2 + 2 * x[1] ** 2)
        bc = dfx.fem.dirichletbc(uD, boundary_dofs)

        import ufl

        u = ufl.TrialFunction(V)
        v = ufl.TestFunction(V)
        from petsc4py.PETSc import ScalarType

        f = dfx.fem.Constant(domain, ScalarType(-6))
        a = ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
        L = f * v * ufl.dx
        problem = PETSC_PATH.LinearProblem(
            a,
            L,
            bcs=[bc],
            petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
            petsc_options_prefix="basic_LP",
        )
        uh = problem.solve()

        L2_error = dfx.fem.form(ufl.inner(uh - uex, uh - uex) * ufl.dx)
        error_local = dfx.fem.assemble_scalar(L2_error)
        error_L2 = np.sqrt(domain.comm.allreduce(error_local, op=MPI.SUM))

        return error_L2

    def solvePoisson_Nitsche(nx):
        domain = dfx.mesh.create_unit_square(MPI.COMM_WORLD, nx, nx)
        V = dfx.fem.functionspace(domain, ("Lagrange", 1))
        uD = dfx.fem.Function(V)
        x = ufl.SpatialCoordinate(domain)
        u_ex = 1 + x[0] ** 2 + 2 * x[1] ** 2
        uD.interpolate(dfx.fem.Expression(u_ex, V.element.interpolation_points))
        f = -ufl.div(ufl.grad(u_ex))

        u = ufl.TrialFunction(V)
        v = ufl.TestFunction(V)
        n = ufl.FacetNormal(domain)
        h = 2 * ufl.Circumradius(domain)
        alpha = dfx.fem.Constant(domain, PETSc.ScalarType(10))
        a = (
            ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
            - ufl.inner(n, ufl.grad(u)) * v * ufl.ds
        )
        a += (
            -ufl.inner(n, ufl.grad(v)) * u * ufl.ds
            + alpha / h * ufl.inner(u, v) * ufl.ds
        )
        L = ufl.inner(f, v) * ufl.dx
        L += (
            -ufl.inner(n, ufl.grad(v)) * uD * ufl.ds
            + alpha / h * ufl.inner(uD, v) * ufl.ds
        )
        problem = PETSC_PATH.LinearProblem(a, L, petsc_options_prefix='basic_LP')
        uh = problem.solve()

        error_form = dfx.fem.form(ufl.inner(uh - uD, uh - uD) * ufl.dx)
        error_local = dfx.fem.assemble_scalar(error_form)
        errorL2 = np.sqrt(domain.comm.allreduce(error_local, op=MPI.SUM))
        if domain.comm.rank == 0:
            print(rf"$L^2$-error: {errorL2:.2e}")

    def solvePoisson_FEM(nx):
        fem = FEM()
        mesh = dfx.mesh.create_unit_square(MPI.COMM_WORLD, nx, nx)
        Omega = Domain(mesh, "Lagrange", 1)
        Vref = dfx.fem.functionspace(mesh, ("Lagrange", 2))
        uex = dfx.fem.Function(Vref)
        uex.interpolate(lambda x: 1 + x[0] ** 2 + 2 * x[1] ** 2)
        uD = dfx.fem.Function(Omega.V)
        uD.interpolate(lambda x: 1 + x[0] ** 2 + 2 * x[1] ** 2)
        bc = Omega.DirichletBC(uD)
        fem.assemble(Omega.V, 1.0, [bc])
        solverStiffness = fem.LinearSolver(fem.stiffness_form, Omega.V, [bc])

        f = dfx.fem.Function(Omega.V)
        f.x.array[:] = -6
        v = ufl.TestFunction(Omega.V)
        L = dfx.fem.form(f * v * ufl.dx)
        b = PETSC_PATH.create_vector(Omega.V)
        # with b.localForm() as loc_b:
        #    loc_b.set(0)
        PETSC_PATH.assemble_vector(b, L)
        fem.apply_bc_rhs(b, [bc], fem.stiffness_form)
        # here we cannot directly use fem.MassMatrix*f.x.petsc_vec
        # this introduces an additional interpolation error
        # however later on discrete functions this is the way we
        # assemble most of our rhs (everything but f)
        x = b.duplicate()
        solverStiffness.solve(b, x)

        uh = dfx.fem.Function(Omega.V)
        uh.x.petsc_vec[:] = x[:]
        L2_error = dfx.fem.form(ufl.inner(uh - uex, uh - uex) * ufl.dx)
        error_local = dfx.fem.assemble_scalar(L2_error)
        error_L2 = np.sqrt(mesh.comm.allreduce(error_local, op=MPI.SUM))

        return error_L2

    def test_Poisson(self):
        for nx in [4, 8, 16, 32]:
            err_ref = TestFEM_stationary.solvePoisson_ref(nx)
            err = TestFEM_stationary.solvePoisson_FEM(nx)
            self.assertAlmostEqual(err, err_ref, places=10)


class TestFEM_HEAT(unittest.TestCase):
    def setUp(self) -> None:
        self.t = 0  # Start time
        self.T = 2  # End time
        self.num_steps = 100  # Number of time steps
        self.dt = (self.T - self.t) / self.num_steps  # Time step size
        self.alpha = 3
        self.beta = 1.2

        class exact_solution:
            def __init__(self, alpha, beta, t):
                self.alpha = alpha
                self.beta = beta
                self.t = t

            def __call__(self, x):
                return 1 + x[0] ** 2 + self.alpha * x[1] ** 2 + self.beta * self.t

        self.u_exact = exact_solution(self.alpha, self.beta, self.t)
        return super().setUp()

    def solveHeat_ref(self, nx):
        # based on https://jsdokken.com/dolfinx-tutorial/chapter2/heat_code.html
        domain = dfx.mesh.create_unit_square(
            MPI.COMM_WORLD, nx, nx, dfx.mesh.CellType.triangle
        )
        V = dfx.fem.functionspace(domain, ("Lagrange", 1))

        u_D = dfx.fem.Function(V)
        u_D.interpolate(self.u_exact)
        tdim = domain.topology.dim
        fdim = tdim - 1
        domain.topology.create_connectivity(fdim, tdim)
        boundary_facets = dfx.mesh.exterior_facet_indices(domain.topology)
        bc = dfx.fem.dirichletbc(
            u_D, dfx.fem.locate_dofs_topological(V, fdim, boundary_facets)
        )

        u_n = dfx.fem.Function(V)
        u_n.interpolate(self.u_exact)
        f = dfx.fem.Constant(domain, self.beta - 2 - 2 * self.alpha)

        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        F = (
            u * v * ufl.dx
            + self.dt * ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
            - (u_n + self.dt * f) * v * ufl.dx
        )
        a = dfx.fem.form(ufl.lhs(F))
        L = dfx.fem.form(ufl.rhs(F))

        A = PETSC_PATH.assemble_matrix(a, bcs=[bc])
        A.assemble()
        b = PETSC_PATH.create_vector(V)
        uh = dfx.fem.Function(V)

        solver = PETSc.KSP().create(domain.comm)
        solver.setOperators(A)
        solver.setType(PETSc.KSP.Type.PREONLY)
        solver.getPC().setType(PETSc.PC.Type.LU)

        for n in range(self.num_steps):
            # Update Diriclet boundary condition
            self.u_exact.t += self.dt
            u_D.interpolate(self.u_exact)

            # Update the right hand side reusing the initial vector
            with b.localForm() as loc_b:
                loc_b.set(0)
            PETSC_PATH.assemble_vector(b, L)

            # Apply Dirichlet boundary condition to the vector
            PETSC_PATH.apply_lifting(b, [a], [[bc]])
            b.ghostUpdate(
                addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE
            )
            PETSC_PATH.set_bc(b, [bc])

            # Solve linear problem
            solver.solve(b, uh.x.petsc_vec)
            uh.x.scatter_forward()

            # Update solution at previous time step (u_n)
            u_n.x.array[:] = uh.x.array

        # Compute L2 error and error at nodes
        V_ex = dfx.fem.functionspace(domain, ("Lagrange", 2))
        u_ex = dfx.fem.Function(V_ex)
        u_ex.interpolate(self.u_exact)
        error_L2 = np.sqrt(
            domain.comm.allreduce(
                dfx.fem.assemble_scalar(dfx.fem.form((uh - u_ex) ** 2 * ufl.dx)),
                op=MPI.SUM,
            )
        )
        return error_L2

    def solveHeat_FEM(self, nx):
        mesh = dfx.mesh.create_unit_square(
            MPI.COMM_WORLD, nx, nx, dfx.mesh.CellType.triangle
        )
        Omega = Domain(mesh, "Lagrange", 1)
        fem = FEM()
        uD = dfx.fem.Function(Omega.V)
        uD.interpolate(self.u_exact)
        bc = Omega.DirichletBC(uD)
        fem.assemble(Omega.V, 1, [bc])
        fem.set_System(self.dt, 1, Omega.V, [bc])

        u_n = dfx.fem.Function(Omega.V)
        u_n.interpolate(self.u_exact)

        f = dfx.fem.Constant(mesh, self.beta - 2 - 2 * self.alpha)
        v = ufl.TestFunction(Omega.V)
        b = PETSC_PATH.create_vector(Omega.V)
        uh = dfx.fem.Function(Omega.V)

        # MassMatrix = PETSC_PATH.assemble_matrix(fem.mass_form, bcs=[])
        # MassMatrix.assemble()
        for n in range(self.num_steps):
            # Update Diriclet boundary condition
            self.u_exact.t += self.dt
            uD.interpolate(self.u_exact)
            bc = Omega.DirichletBC(uD)

            # b = MassMatrix * u_n.x.petsc_vec + self.dt * bf
            b = PETSC_PATH.assemble_vector(
                dfx.fem.form((u_n * v + self.dt * f * v) * ufl.dx)
            )
            fem.apply_bc_rhs(b, [bc], form=fem.system_form)
            fem.solverSystem.solve(b, uh.x.petsc_vec)

            uh.x.scatter_forward()
            u_n.x.array[:] = uh.x.array

        V_ex = dfx.fem.functionspace(mesh, ("Lagrange", 2))
        u_ex = dfx.fem.Function(V_ex)
        u_ex.interpolate(self.u_exact)
        error_L2 = np.sqrt(
            mesh.comm.allreduce(
                dfx.fem.assemble_scalar(dfx.fem.form((u_n - u_ex) ** 2 * ufl.dx)),
                op=MPI.SUM,
            )
        )
        return error_L2

    def test_Heat(self):
        for nx in [4, 8, 16, 32, 64]:
            err_ref = self.solveHeat_ref(nx)
            err = self.solveHeat_FEM(nx)
            self.assertAlmostEqual(err, err_ref, places=10)


if __name__ == "__main__":
    unittest.main()
