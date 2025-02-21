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
from SplittedGrids1D import DS_1D_2SD, DS_1D_2SD_asym
from SplittedGrids2D import DS_2D_2SDSQUARE
from SpaceDiscretization import SpaceDiscretization, FEM, FEM_ml, DG
from ProblemDataUFL import TimeDependentUFLFunctor
import scipy.sparse as scsp
from typing import Type
from TimeIntegration import TimeIntegratorWave
import ufl
from DolfinVersion import DIRICHLET_BC_TYPE


class DummySpaceDiscretization(SpaceDiscretization):
    def __init__(self, M_np=None, K_np=None) -> None:
        if M_np is None:
            M_np = np.eye(10, 10)
        if K_np is None:
            K_np = np.eye(10, 10)
        super().__init__()
        self.M_np = M_np
        self.K_np = K_np
        self.mass_measure = ufl.dx

    def LinearSolver(
        self, Matrix: PETSc.Mat, V: dfx.fem.function.FunctionSpace
    ) -> PETSc.Mat | PETSc.KSP:
        solver = Matrix.copy()
        num_rows, num_cols = solver.getSize()
        rows = PETSc.IS().createStride(num_rows, first=0, step=1)
        cols = PETSc.IS().createStride(num_cols, first=0, step=1)
        # Factorize using LU factorization
        solver.factorLU(rows, cols)
        # Solve the linear system: A * x = b
        # solver.solve(b, x)
        return solver

    def assert_correct_config(self):
        from Config import FEM_TYPE

        assert FEM_TYPE in ["Lagrange", "CG", "DG"]

    def assemble(
        self,
        V: dfx.fem.function.FunctionSpace,
        c: float,
        bcs: list[DIRICHLET_BC_TYPE],
    ) -> None:
        self.MassMatrix = PETSc.Mat().create()
        self.StiffnessMatrix = PETSc.Mat().create()
        self.MassMatrix.setSizes(self.M_np.shape)
        self.StiffnessMatrix.setSizes(self.K_np.shape)
        self.MassMatrix.setType(
            PETSc.Mat.Type.SEQAIJ
        )  # Specify matrix type (sequential AIJ)
        self.StiffnessMatrix.setType(PETSc.Mat.Type.SEQAIJ)
        self.MassMatrix.setUp()
        self.StiffnessMatrix.setUp()
        for i in range(self.M_np.shape[0]):
            for j in range(self.M_np.shape[1]):
                self.MassMatrix.setValue(i, j, self.M_np[i, j])
                self.StiffnessMatrix.setValue(i, j, self.K_np[i, j])
        self.MassMatrix.assemble()
        self.StiffnessMatrix.assemble()

        self.solverM = self.LinearSolver(self.MassMatrix, V)
        self.solverK = self.LinearSolver(self.StiffnessMatrix, V)

    def set_System(
        self,
        factor_before_StiffnessMatrix: float,
        c: float,
        V: dfx.fem.function.FunctionSpace,
        bcs: list[DIRICHLET_BC_TYPE],
    ) -> None:
        self.StiffnessMatrix.scale(factor_before_StiffnessMatrix)
        self.SystemMatrix = self.MassMatrix + self.StiffnessMatrix
        self.StiffnessMatrix.scale(1.0 / factor_before_StiffnessMatrix)
        self.solverSystem = self.LinearSolver(self.SystemMatrix, V)


class DummyProblemData:
    def __init__(self, V):
        self.u0 = dfx.fem.Function(V)
        self.v0 = dfx.fem.Function(V)
        self.f = TimeDependentUFLFunctor(
            lambda t: dfx.fem.Constant(V.mesh, 0.0), V.mesh
        )
        self.c = 1.0
        self.u_bc = None

    def dfExpression(self, ufl_expr, V):
        try:
            return dfx.fem.Expression(ufl_expr, V.element.interpolation_points())
        except AttributeError as e:
            print(e)
        return dfx.fem.Expression(
            dfx.fem.Constant(V.mesh, 0.0), V.element.interpolation_points()
        )


class DummyTimeIntegratorWave(TimeIntegratorWave):
    def __init__(
        self,
        T: float,
        tau: float,
        Omega: Domain,
        SpaceDiscretizationClass: Type[SpaceDiscretization],
        problem: DummyProblemData,
    ) -> None:
        super().__init__(T, tau, Omega, SpaceDiscretizationClass, problem)
        self.tt = 0.0

    def assemble_space_discretization(self):
        return super().assemble_space_discretization()

    def step(self, tn, tau, qn, pn, bc):
        # only for test purpose, later
        # always iterate over step number
        self.tt += self.tau
        return qn, pn
