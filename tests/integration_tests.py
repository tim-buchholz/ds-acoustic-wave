import sys

sys.path.append(".")
sys.path.append("..")
sys.path.append("../src")
sys.path.append("src")
import unittest
import dolfinx as dfx
import numpy as np
from Domain import Domain, SubDomain, OvSubDomain, DS_reg
from SplittedGrids1D import *
from SplittedGrids2D import *
from SpaceDiscretization import SpaceDiscretization, FEM, FEM_ml
from TimeIntegration import TimeIntegratorWave, leapfrog, CrankNicolson
from DomainSplitting import DomainSplitting
from Config import *
from ProblemDataUFL import ProblemData
from Norms import norm_L2, norm_H1, norm_H10, norm_Hminus1, error_norm, EOC
import warnings

PYDEVD_WARN_EVALUATION_TIMEOUT = 10.0
warnings.filterwarnings("ignore")


class IntegrationTest(unittest.TestCase):
    def setUp(self):
        self.example_nos = [9]
        self.SpaceDiscretization_classes = [FEM, FEM_ml]
        self.TimeIntegratorWave_classes = [CrankNicolson, leapfrog, DomainSplitting]
        self.domains_1D = [
            DS_1D_2SD,
            DS_1D_2SD_asym,
            # DS_1D_2SD_distorted_linFEM,
            # DS_1D_2SD_alternating_linFEM,
        ]
        self.domains_2D = [
            DS_2D_2SDSQUARE,
        ]


class LocalTimeConvergenceTest(IntegrationTest):
    def __init__(self, methodName: str = "runTest") -> None:
        super().__init__(methodName)

    def setUp(self):
        return super().setUp()

    def single_check(self, DomainClass, TimeIntegrator, SpaceDiscr, example_no):
        Omega = DomainClass(0.0, 1.0, 0.0001, 4)
        taulst = np.geomspace(0.1, 0.01, 5)
        problem = ProblemData(
            example_number=example_no, V=Omega.V, wave_propagation_speed=1.0
        )
        H1_error_q = []
        L2_error_q = []
        L2_error_p = []
        H_1_error_p = []
        for tau in taulst:
            time_integrator = TimeIntegrator(tau, tau, Omega, SpaceDiscr, problem)
            time_integrator.assemble_space_discretization()
            q1, p1 = time_integrator.integrate()
            H1_error_q.append(error_norm(q1, problem.u_exakt(tau), "H10"))
            L2_error_q.append(error_norm(q1, problem.u_exakt(tau), "L2"))
            if problem.v_exakt is not None:
                L2_error_p.append(error_norm(p1, problem.v_exakt(tau), "L2"))
                H_1_error_p.append(error_norm(p1, problem.v_exakt(tau), "Hminus1"))
            else:
                L2_error_p.append(None)
                H_1_error_p.append(None)

        self.assertGreater(EOC(taulst, np.array(H1_error_q)), 2.9)
        self.assertGreater(EOC(taulst, np.array(L2_error_q)), 2.9)
        self.assertGreater(EOC(taulst, np.array(L2_error_p)), 2.9)
        self.assertGreater(EOC(taulst, np.array(H_1_error_p)), 2.9)

    def runTest(self):
        for DomainClass in self.domains_1D:
            for TimeIntegrator in self.TimeIntegratorWave_classes:
                for SpaceDiscr in self.SpaceDiscretization_classes:
                    if SpaceDiscr == FEM and TimeIntegrator == DomainSplitting:
                        pass
                    else:
                        for example_no in self.example_nos:
                            print(
                                f"Running local time convergence test for {DomainClass},{TimeIntegrator},{SpaceDiscr},{example_no}"
                            )
                            self.single_check(
                                DomainClass, TimeIntegrator, SpaceDiscr, example_no
                            )


class GlobalTimeConvergenceCNTest(IntegrationTest):
    def __init__(self, methodName: str = "runTest") -> None:
        super().__init__(methodName)

    def setUp(self):
        return super().setUp()

    def single_check_DS(self, DomainClass, TimeIntegrator, SpaceDiscr, example_no):
        geom = np.geomspace(0.01, 1.0 / 150, 5)
        taulst = np.array([1.0 / round(1.0 / tau) for tau in geom])
        h = 0.001
        ell = 10
        self.check_time_Conv(
            DomainClass, TimeIntegrator, SpaceDiscr, example_no, taulst, h, ell
        )

    def single_check_CN(self, DomainClass, TimeIntegrator, SpaceDiscr, example_no):
        geom = np.geomspace(0.1, 0.01, 5)
        taulst = np.array([1.0 / round(1.0 / tau) for tau in geom])
        h = 0.001
        self.check_time_Conv(
            DomainClass, TimeIntegrator, SpaceDiscr, example_no, taulst, h
        )

    def check_time_Conv(
        self, DomainClass, TimeIntegrator, SpaceDiscr, example_no, taulst, h, ell=4
    ):
        T = 1.0
        H1_error_q = []
        L2_error_q = []
        L2_error_p = []
        H_1_error_p = []
        for tau in taulst:
            Omega = DomainClass(0.0, 1.0, h, ell)
            problem = ProblemData(
                example_number=example_no, V=Omega.V, wave_propagation_speed=1.0
            )
            time_integrator = TimeIntegrator(T, tau, Omega, SpaceDiscr, problem)
            qn, pn = time_integrator.integrate()
            H1_error_q.append(error_norm(qn, problem.u_exakt(T), "H10"))
            L2_error_q.append(error_norm(qn, problem.u_exakt(T), "L2"))
            L2_error_p.append(
                None
                if problem.v_exakt is None
                else error_norm(pn, problem.v_exakt(T), "L2")
            )
            H_1_error_p.append(
                None
                if problem.v_exakt is None
                else error_norm(pn, problem.v_exakt(T), "Hminus1")
            )
        self.assertGreater(EOC(taulst, np.array(H1_error_q)), 1.9)
        self.assertGreater(EOC(taulst, np.array(L2_error_q)), 1.9)
        self.assertGreater(EOC(taulst, np.array(L2_error_p)), 1.9)
        self.assertGreater(EOC(taulst, np.array(H_1_error_p)), 1.9)

    def test_CN_glob_Conv(self):
        DomainClass = DS_1D_2SD
        TimeIntegrator = CrankNicolson
        TimeIntegratorDS = DomainSplitting
        for SpaceDiscr in self.SpaceDiscretization_classes:
            for example_no in self.example_nos:
                print(
                    f"Running time convergence test for {DomainClass},{TimeIntegrator},{SpaceDiscr},{example_no}"
                )
                self.single_check_CN(
                    DomainClass, TimeIntegrator, SpaceDiscr, example_no
                )
                if SpaceDiscr == FEM_ml:
                    self.single_check_DS(
                        DomainClass, TimeIntegratorDS, SpaceDiscr, example_no
                    )


if __name__ == "__main__":
    unittest.main()
