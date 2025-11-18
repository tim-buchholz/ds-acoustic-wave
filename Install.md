# Installation and dependencies

For convenience, we provide a reproduction environment via [conda-forge](https://conda-forge.org/).

## Miniforge
We recommend the installation of conda via 
*   [miniforge](https://github.com/conda-forge/miniforge)

While an installation via [Anaconda](https://anaconda.org/anaconda/conda) or [Miniconda](https://docs.anaconda.com/miniconda/) works fine in principal, be aware of Anaconda's recently changed licensing.

For the installation we refer to [miniforge](https://github.com/conda-forge/miniforge). E.g., on Unix-like platforms 
the installation of miniforge is usually as simple as running
  - `wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"`
  - `bash Miniforge3-$(uname)-$(uname -m).sh`
and then following the steps in the interactive installation.


## Setting up the environment
- create and activate an environment:
  - `conda create -n fenicsx-env`
  - `conda activate fenicsx-env`
- install the packages from *requirements.txt*:
  - `conda install --file requirements.txt`


## Alternative setup 
In rare cases, depending on the underlying distribution, conda might fail to reproduce the environment. In this case it is possible to re-create the environment using 

  - ``conda install -c conda-forge adios2 fenics-dolfinx==0.9.0 mpich pyvista scipy gmsh python-gmsh h5py pandas matplotlib==3.5 tikzplotlib scienceplots``

conda will try to resolve the dependencies on your underlying distribution.

## Testing the installation

The tests within *tests/* can be either ran manually or by using [pytest](https://docs.pytest.org/en/stable/).
- e.g. manual test run's can be perfomed by
  - `cd tests`
  - `python3 unit_tests.py && python3 tutorial_tests.py && python3 integration_tests.py && python3 space_convergence_tests.py`