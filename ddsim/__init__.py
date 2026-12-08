"""
ddsim - data-driven identification of slow invariant manifolds (SIMs) and
reduced models of multiscale dynamical systems.

Implements the framework of
  D. M. Manias, I. Muhammed, D. A. Goussis, H. Hatzikirou,
  "Data-driven framework for invariant manifold identification in multiscale systems".

Pipeline: SINDy surrogate -> Krylov-Arnoldi Jacobian -> CSP diagnostics ->
regression of the SIM -> weak SINDy reduced model on the SIM.
"""
from .model import Dataset, Model, load_csv
from .pipeline import Config, Results, run_framework

__version__ = "1.0.0"
__all__ = ["Model", "Dataset", "load_csv", "Config", "Results", "run_framework", "__version__"]
