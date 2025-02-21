import sys

sys.path.append(".")
sys.path.append("..")
sys.path.append("../src")
sys.path.append("src")

from Experiments import *

if __name__ == "__main__":
    mode = "plot"
    if mode == "run":
        ell = 16  # for ell in [4, 16, 8]:
        csvfile = time_convergence_compare_no_save(
            problem_no=223,
            SDclass=SpaceDiscretization.FEM_ml,
            DSclass=DomainSplitting.DomainSplitting,
            SGclass=SplittedGrids2D.DS_2D_16SD_cross_SQUARE,
            Compet_TIclass=TimeIntegration.CrankNicolson,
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

        # plot_no_save_convergence_comparison_from_csv(
        #     "results/new/series::TimeIntegrator=DomainSplitting::problem=223::c=c_0::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=4::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0.csv"
        # )

        plot_no_save_convergence_comparison_from_csv(
            "results/new/series::TimeIntegrator=DomainSplitting::problem=223::c=c_0::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=16::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0.csv"
        )

        # csvfiles = [
        #     "results/WAVES/series::TimeIntegrator=CrankNicolson::problem=223::c=1.0::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=1::N=4::M=4::sd=FEM_ml::T=1.0.csv",
        #     "results/WAVES/series::TimeIntegrator=DomainSplitting::problem=223::c=c_0::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=4::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0.csv",
        #     "results/WAVES/series::TimeIntegrator=DomainSplitting::problem=223::c=c_2068::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=16::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0.csv",
        #     "results/WAVES/series::TimeIntegrator=DomainSplitting::problem=223::c=c_4136::domain=DS_2D_4x4SD_cross_SQUARE_linFEM::a=0.0::b=1.0::h=0.001::ell=8::N=4::M=4::sd=FEM_ml::fem=Lagrange-deg1::T=1.0.csv",
        # ]

        # for csv in csvfiles:
        #     combined_convergence_from_csv(csv, predicted_order=2, predicted_prefactor=1e3)
        # combined_convergence_from_csvlist(csvfiles)
