import sys

sys.path.append(".")
sys.path.append("..")
sys.path.append("../src")
sys.path.append("src")
import unittest
import numpy as np
from SplittedGrids1D import *
from SplittedGrids2D import *
from DomainSplitting import DomainSplitting
from Config import *
from ProblemDataUFL import ProblemData
from Norms import norm_L2, norm_H1, norm_H10, norm_Hminus1, error_norm, EOC
from integration_tests import IntegrationTest
import warnings

# export PYTHONWARNINGS="ignore"
warnings.filterwarnings("ignore")

# todo: make tau a constant in forms -> avoid recaching for different values of tau


class SpaceConvergenceTest(IntegrationTest):
    def __init__(self, methodName: str = "runTest") -> None:
        super().__init__(methodName)

    def setUp(self):
        return super().setUp()

    def single_check(self, DomainClass, TimeIntegrator, SpaceDiscr, example_no):
        tau = 0.0001
        T = 0.1
        hlst = np.array([0.1, 0.05, 0.025, 0.0125])
        H1_error_q = []
        L2_error_q = []
        L2_error_p = []
        H_1_error_p = []
        for h in hlst:
            Omega = DomainClass(0.0, 1.0, h, 1)
            problem = ProblemData(
                example_number=example_no, V=Omega.V, wave_propagation_speed=1.0
            )
            time_integrator = TimeIntegrator(T, tau, Omega, SpaceDiscr, problem)
            qn, pn = time_integrator.integrate()
            H1_error_q.append(error_norm(qn, problem.u_exakt(T), "H10"))
            L2_error_q.append(error_norm(qn, problem.u_exakt(T), "L2"))
            if problem.v_exakt is not None:
                L2_error_p.append(error_norm(pn, problem.v_exakt(T), "L2"))
                H_1_error_p.append(error_norm(pn, problem.v_exakt(T), "Hminus1"))
            else:
                L2_error_p.append(None)
                H_1_error_p.append(None)
        self.assertGreater(EOC(hlst, np.array(H1_error_q)), 0.9)
        self.assertGreater(EOC(hlst, np.array(L2_error_q)), 1.9)
        self.assertGreater(EOC(hlst, np.array(L2_error_p)), 1.9)
        self.assertGreater(EOC(hlst, np.array(H_1_error_p)), 1.9)

    def runTest(self):
        for DomainClass in [DS_1D_2SD, DS_1D_2SD_asym]:
            for TimeIntegrator in [DomainSplitting]:  # self.TimeIntegratorWave_classes:
                for SpaceDiscr in self.SpaceDiscretization_classes:
                    for example_no in self.example_nos:
                        print(
                            f"Running space convergence test for {DomainClass},{TimeIntegrator},{SpaceDiscr},{example_no}"
                        )
                        self.single_check(
                            DomainClass, TimeIntegrator, SpaceDiscr, example_no
                        )


if __name__ == "__main__":
    unittest.main()
