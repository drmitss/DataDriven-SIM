"""
Model and data containers.

A user describes a dynamical system  dy/dt = g(y; p)  by giving

* the state variable names,
* the right-hand side of every equation as a text expression
  (any expression ``sympy`` can parse, written with the variable and parameter names),
* the parameter values, the initial condition and the integration interval.

The framework itself never uses the equations: it only sees the time series that
:meth:`Model.simulate` produces (or the time series the user supplies through
:class:`Dataset`).  The equations are used only to build the *reference* objects
against which the data-driven results are scored (exact-Jacobian CSP diagnostics,
QSSA slow invariant manifold, QSSA reduced model), exactly as in the paper.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import sympy as smp
from scipy.integrate import solve_ivp

__all__ = ["Model", "Dataset", "load_csv"]


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------
@dataclass
class Dataset:
    """Time series of the full state.

    Attributes
    ----------
    t : (T,) array
        Sampling times.
    Y : (T, N) array
        State values; column ``i`` is variable ``names[i]``.
    names : list of str
        Variable names (the order of the columns of ``Y``).
    """

    t: np.ndarray
    Y: np.ndarray
    names: List[str]
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.t = np.asarray(self.t, dtype=float).ravel()
        self.Y = np.asarray(self.Y, dtype=float)
        if self.Y.ndim == 1:
            self.Y = self.Y[:, None]
        if self.Y.shape[0] != self.t.size and self.Y.shape[1] == self.t.size:
            self.Y = self.Y.T
        if self.Y.shape[0] != self.t.size:
            raise ValueError("Y must have one row per time point")
        if len(self.names) != self.Y.shape[1]:
            raise ValueError("len(names) must equal the number of columns of Y")

    @property
    def n(self) -> int:
        return self.Y.shape[1]

    def index(self, name: str) -> int:
        return self.names.index(name)

    def column(self, name: str) -> np.ndarray:
        return self.Y[:, self.index(name)]

    def to_csv(self, path: str) -> None:
        import pandas as pd

        df = pd.DataFrame(self.Y, columns=self.names)
        df.insert(0, "t", self.t)
        df.to_csv(path, index=False, float_format="%.10e")


def load_csv(path: str, time_column: str = "t", columns: Optional[Sequence[str]] = None) -> Dataset:
    """Read a CSV file with one time column and one column per state variable."""
    import pandas as pd

    df = pd.read_csv(path, sep=None, engine="python")
    if time_column not in df.columns:
        raise ValueError(f"time column '{time_column}' not found in {path}")
    names = list(columns) if columns is not None else [c for c in df.columns if c != time_column]
    return Dataset(df[time_column].to_numpy(), df[names].to_numpy(), names)


# ---------------------------------------------------------------------------
# Model specification
# ---------------------------------------------------------------------------
class Model:
    """A dynamical system given by explicit equations.

    Parameters
    ----------
    name : str
        Short name, used for output folders and figure file names.
    variables : list of str
        State variable names, in the order of the state vector.
    equations : dict or list
        ``{"x": "-x + 0.5*y", ...}`` or a list of expressions in the order of
        ``variables``.
    parameters : dict, optional
        Parameter values, e.g. ``{"k1": 0.3426, ...}``.
    y0 : sequence of float
        Initial condition.
    t_span : (float, float)
        Integration interval.
    n_points : int
        Number of uniformly spaced output samples.
    latex_names : list of str, optional
        LaTeX labels for figures (without ``$``), e.g. ``["G_p", "A", "G_i"]``.
    time_unit : str
        Unit used in figure axis labels (``"s"``, ``"h"``, ``"d"``...).
    concentration_label : str
        Y-axis label of the trajectory figures.
    reference_sim : dict, optional
        Analytical slow invariant manifold(s) to compare with, given as
        ``{fast_variable: expression in the slow variables}``.  If several
        regimes exist, give a list of such dicts (one per regime, in time order).
    solver, rtol, atol : integration settings passed to ``scipy.integrate.solve_ivp``.
    """

    def __init__(
        self,
        name: str,
        variables: Sequence[str],
        equations: Union[Dict[str, str], Sequence[str]],
        parameters: Optional[Dict[str, float]] = None,
        y0: Optional[Sequence[float]] = None,
        t_span: Sequence[float] = (0.0, 1.0),
        n_points: int = 500,
        t_eval: Optional[Sequence[float]] = None,
        latex_names: Optional[Sequence[str]] = None,
        time_unit: str = "s",
        concentration_label: str = "Concentration",
        reference_sim: Optional[Union[Dict[str, str], List[Dict[str, str]]]] = None,
        solver: str = "LSODA",
        rtol: float = 1e-9,
        atol: float = 1e-12,
        description: str = "",
    ):
        self.name = name
        self.variables = list(variables)
        self.n = len(self.variables)
        self.parameters = dict(parameters or {})
        self.y0 = None if y0 is None else np.asarray(y0, dtype=float)
        self.t_span = (float(t_span[0]), float(t_span[1]))
        self.n_points = int(n_points)
        self.t_eval = None if t_eval is None else np.asarray(t_eval, dtype=float)
        self.latex_names = list(latex_names) if latex_names is not None else list(self.variables)
        self.time_unit = time_unit
        self.concentration_label = concentration_label
        self.solver = solver
        self.rtol = rtol
        self.atol = atol
        self.description = description

        if isinstance(equations, dict):
            missing = [v for v in self.variables if v not in equations]
            if missing:
                raise ValueError(f"no equation given for {missing}")
            eq_list = [equations[v] for v in self.variables]
        else:
            eq_list = list(equations)
        if len(eq_list) != self.n:
            raise ValueError("one equation per variable is required")

        # Symbols.  Use a local dictionary so that names such as S, E, I, N, Q,
        # beta, gamma... are read as plain symbols and not as sympy objects.
        self.y_syms = [smp.Symbol(v, real=True) for v in self.variables]
        self.p_syms = {k: smp.Symbol(k, real=True) for k in self.parameters}
        self.local_dict = {v: s for v, s in zip(self.variables, self.y_syms)}
        self.local_dict.update(self.p_syms)
        self.g_sym_param = smp.Matrix([self.parse(e) for e in eq_list])

        # Substitute numbers for the parameters -> numeric symbolic RHS.
        subs = {self.p_syms[k]: v for k, v in self.parameters.items()}
        self.g_sym = self.g_sym_param.subs(subs)
        free = set().union(*[e.free_symbols for e in self.g_sym]) - set(self.y_syms)
        if free:
            raise ValueError(f"unknown symbols in the equations: {sorted(map(str, free))}")
        self.J_sym = self.g_sym.jacobian(self.y_syms)

        self._g = smp.lambdify([self.y_syms], list(self.g_sym), modules="numpy")
        self._J = smp.lambdify([self.y_syms], self.J_sym.tolist(), modules="numpy")

        # Reference SIM(s)
        if reference_sim is None:
            self.reference_sim = None
        elif isinstance(reference_sim, dict):
            self.reference_sim = [reference_sim]
        else:
            self.reference_sim = list(reference_sim)

    # ------------------------------------------------------------------
    def parse(self, expr: Union[str, smp.Expr]) -> smp.Expr:
        """Parse a text expression written with the model variables and parameters."""
        if isinstance(expr, smp.Expr):
            return expr
        return smp.parse_expr(str(expr), local_dict=dict(self.local_dict))

    def parse_numeric(self, expr: Union[str, smp.Expr]) -> smp.Expr:
        """Parse an expression and substitute the parameter values."""
        e = self.parse(expr)
        return e.subs({self.p_syms[k]: v for k, v in self.parameters.items()})

    def symbol(self, name: str) -> smp.Symbol:
        return self.y_syms[self.variables.index(name)]

    # ------------------------------------------------------------------
    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        return np.asarray(self._g(np.asarray(y, dtype=float)), dtype=float).ravel()

    def jac(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(self._J(np.asarray(y, dtype=float)), dtype=float).reshape(self.n, self.n)

    def g(self, Y: np.ndarray) -> np.ndarray:
        """Vector field at every row of ``Y`` (shape (T, N))."""
        Y = np.atleast_2d(Y)
        return np.array([self.rhs(0.0, y) for y in Y])

    def jacobians(self, Y: np.ndarray) -> np.ndarray:
        """Exact Jacobian at every row of ``Y`` -> (T, N, N)."""
        Y = np.atleast_2d(Y)
        return np.array([self.jac(y) for y in Y])

    # ------------------------------------------------------------------
    def time_grid(self) -> np.ndarray:
        if self.t_eval is not None:
            return self.t_eval
        return np.linspace(self.t_span[0], self.t_span[1], self.n_points)

    def simulate(self, y0: Optional[Sequence[float]] = None, t_eval: Optional[np.ndarray] = None) -> Dataset:
        """Integrate the full model and return the reference data set."""
        y0 = self.y0 if y0 is None else np.asarray(y0, dtype=float)
        if y0 is None:
            raise ValueError("an initial condition y0 is required")
        t_eval = self.time_grid() if t_eval is None else np.asarray(t_eval, dtype=float)
        kw = dict(method=self.solver, t_eval=t_eval, rtol=self.rtol, atol=self.atol)
        if self.solver in ("LSODA", "BDF", "Radau"):
            kw["jac"] = lambda t, y: self.jac(y)
        sol = solve_ivp(self.rhs, (t_eval[0], t_eval[-1]), y0, **kw)
        if not sol.success:
            raise RuntimeError(f"integration failed: {sol.message}")
        return Dataset(sol.t, sol.y.T, list(self.variables), meta={"source": f"simulation of {self.name}"})

    def __repr__(self) -> str:
        eqs = "\n".join(f"  d{v}/dt = {e}" for v, e in zip(self.variables, self.g_sym_param))
        return f"Model '{self.name}' ({self.n} variables)\n{eqs}"
