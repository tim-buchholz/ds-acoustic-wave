import sys

sys.path.append(".")
sys.path.append("..")
sys.path.append("../src")
sys.path.append("src")

from Experiments import *

mode = "norm"
if mode == "run":
    for ell in [4, 16, 8]:
        csvfile = time_convergence(
            problem_no=223,
            SDclass=SpaceDiscretization.FEM_ml,
            TIclass=DomainSplitting.DomainSplitting,
            # TIclass=TimeIntegration.CrankNicolson,
            SGclass=SplittedGrids2D.DS_2D_16SD_cross_SQUARE,
            h=0.001,
            ell=ell,
            tau_max=0.05,
            tau_min=0.0005,
            num_taus=16,
            parallelize_series=True,
            T=1.0,
        )
elif mode == "plot":
    from Plotting import *

    csvfiles = [
        "results/WAVES/series::TimeIntegrator=CrankNicolson::problem=223::c=1.0::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=1::N=4::M=4::sd=FEM_ml::T=1.0.csv",
        "results/WAVES/series::TimeIntegrator=DomainSplitting::problem=223::c=c_0::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=4::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0.csv",
        "results/WAVES/series::TimeIntegrator=DomainSplitting::problem=223::c=c_2068::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=16::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0.csv",
        "results/WAVES/series::TimeIntegrator=DomainSplitting::problem=223::c=c_4136::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=8::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0.csv",
    ]

    for csv in csvfiles:
        combined_convergence_from_csv(csv, predicted_order=2, predicted_prefactor=1e3)
        # combined_convergence_from_csvlist(csvfiles)
elif mode == "norm":
    from Norms import norm_H1, norm_L2, combine_norms

    Omega = SplittedGrids2D.DS_2D_16SD_cross_SQUARE(0, 1, 0.001, 8)
    problem_no = 223
    problem = ProblemDataUFL.ProblemData(problem_no, Omega.V)
    T = 1.0
    uh = dfx.fem.Function(Omega.V)
    # Create higher order function space

    degree = uh.function_space.ufl_element().degree
    family = uh.function_space.ufl_element().element_family

    mesh = uh.function_space.mesh
    W = dfx.fem.functionspace(mesh, (family, degree + 2))
    # Interpolate approximate solution

    H1_norm = norm_H1(W, problem.u_exakt(T))
    L2_norm = norm_L2(W, problem.v_exakt(T))
    norm_ex_sol = combine_norms(H1_norm, L2_norm)
    print("Norm of exact solution:")
    print(f"H1norm(u): {H1_norm}")
    print(f"L2norm(v): {L2_norm}")
    print(f"combined: {norm_ex_sol}")
