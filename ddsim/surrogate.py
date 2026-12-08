"""
Step 2 - smooth surrogate of the vector field with SINDy.

g_hat(y) = Theta(y) Xi, with a polynomial library Theta and a sparse
coefficient matrix Xi found by sparse regression (STLSQ or SR3, pysindy).
A sweep over the sparsity threshold is performed; every candidate is
integrated from the first data point and the surrogate that reproduces the
data best (sparsest among the near-best) is kept.
"""
from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import sympy as smp
from scipy.integrate import solve_ivp

__all__ = ["Surrogate", "fit_surrogate"]


@dataclass
class Surrogate:
    """Polynomial surrogate  g_hat(y) = Theta(y) Xi."""

    names: List[str]
    powers: np.ndarray  # (n_features, N) exponents of every library term
    coef: np.ndarray  # (N, n_features)
    threshold: float = np.nan
    optimizer: str = "stlsq"
    sweep: list = field(default_factory=list)  # [(degree, threshold, n_terms, rel_err)]
    degree: int = 2

    # numeric evaluation ---------------------------------------------------
    def theta(self, Y: np.ndarray) -> np.ndarray:
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        return np.prod(Y[:, None, :] ** self.powers[None, :, :], axis=2)

    def F(self, Y: np.ndarray) -> np.ndarray:
        """Vector field at every row of Y -> (T, N)."""
        return self.theta(Y) @ self.coef.T

    def f(self, y: np.ndarray) -> np.ndarray:
        """Vector field at a single state -> (N,)."""
        return self.F(np.asarray(y, dtype=float)[None, :])[0]

    def rhs(self, t, y):
        return self.f(y)

    # symbolic -------------------------------------------------------------
    def expressions(self, digits: int = 4) -> List[smp.Expr]:
        syms = [smp.Symbol(n) for n in self.names]
        terms = [smp.Mul(*[s ** int(p) for s, p in zip(syms, row)]) for row in self.powers]
        out = []
        for i in range(len(self.names)):
            e = sum(smp.Float(c, digits) * term for c, term in zip(self.coef[i], terms) if c != 0.0)
            out.append(smp.sympify(e))
        return out

    def equations(self, digits: int = 4) -> List[str]:
        return [f"d{n}/dt = {e}" for n, e in zip(self.names, self.expressions(digits))]

    @property
    def n_terms(self) -> int:
        return int(np.count_nonzero(self.coef))


# ---------------------------------------------------------------------------
def _make_optimizer(ps, kind: str, threshold: float, max_iter: int):
    kind = kind.lower()
    if kind == "stlsq":
        return ps.STLSQ(threshold=threshold, normalize_columns=False)
    if kind == "sr3":
        params = inspect.signature(ps.SR3.__init__).parameters
        if "reg_weight_lam" in params:  # pysindy >= 2.0
            return ps.SR3(reg_weight_lam=threshold, regularizer="L1", max_iter=max_iter, normalize_columns=False)
        return ps.SR3(threshold=threshold, thresholder="l1", max_iter=max_iter, normalize_columns=False)  # 1.x
    raise ValueError(f"unknown optimizer '{kind}' (use 'stlsq' or 'sr3')")


def _fit_one(ps, X, t, names, degree, kind, threshold, ensemble, n_models, max_iter, seed):
    opt = _make_optimizer(ps, kind, threshold, max_iter)
    lib = ps.PolynomialLibrary(degree=degree, include_bias=True)
    use_fit_ensemble = False
    if ensemble:
        if hasattr(ps, "EnsembleOptimizer"):
            np.random.seed(seed)
            opt = ps.EnsembleOptimizer(opt=opt, bagging=True, n_models=n_models)
        else:  # pysindy 1.x
            use_fit_ensemble = True
    try:  # pysindy >= 2.0: feature names are passed to fit()
        model = ps.SINDy(optimizer=opt, feature_library=lib)
        if use_fit_ensemble:
            model.fit(X, t=t, ensemble=True, n_models=n_models)
        else:
            model.fit(X, t=t, feature_names=list(names))
    except TypeError:  # pysindy 1.x
        model = ps.SINDy(optimizer=opt, feature_library=lib, feature_names=list(names))
        model.fit(X, t=t, ensemble=use_fit_ensemble)
    powers = np.asarray(model.feature_library.powers_, dtype=int)
    coef = np.asarray(model.coefficients(), dtype=float)
    return powers, coef


def _trajectory_error(sur: Surrogate, t: np.ndarray, Y: np.ndarray, max_evals: int = 50000) -> float:
    """Relative RMS error of the surrogate trajectory started at Y[0]."""
    scale = np.maximum(np.std(Y, axis=0), 1e-12 * (np.max(np.abs(Y)) + 1e-300))
    bound = 1e3 * (np.max(np.abs(Y)) + 1.0)

    def blowup(t_, y_):
        return bound - np.max(np.abs(y_))

    blowup.terminal = True
    count = [0]

    def rhs(t_, y_):
        count[0] += 1
        if count[0] > max_evals:
            raise RuntimeError("too many evaluations")
        return sur.rhs(t_, y_)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            sol = solve_ivp(rhs, (t[0], t[-1]), Y[0], t_eval=t, method="LSODA",
                            rtol=1e-7, atol=1e-10, events=blowup)
        except Exception:
            return np.inf
    if sol.y.shape[1] != t.size or not np.all(np.isfinite(sol.y)):
        return np.inf
    err = np.sqrt(np.mean((sol.y.T - Y) ** 2, axis=0)) / scale
    return float(np.mean(err))


def fit_surrogate(
    t: np.ndarray,
    Y: np.ndarray,
    names: Sequence[str],
    degree: int = 2,
    thresholds: Sequence[float] = (1e-4, 1e-3, 5e-3, 1e-2, 2e-2, 3e-2, 4e-2, 5e-2, 0.1),
    optimizer: str = "stlsq",
    ensemble: bool = False,
    n_models: int = 20,
    max_iter: int = 1000,
    threshold: Optional[float] = None,
    selection_tol: float = 2.0,
    degree_sweep: bool = True,
    seed: int = 0,
    verbose: bool = True,
) -> Surrogate:
    """Fit SINDy surrogates over a (degree x threshold) sweep and keep the best one.

    Selection rule: every candidate is integrated from ``Y[0]``; among the
    candidates whose relative trajectory error is within ``selection_tol`` times
    the smallest error, the sparsest is kept (ties -> smaller error).  With
    ``degree_sweep`` all library degrees 1..``degree`` are tried, otherwise only
    ``degree``.  Give ``threshold`` to skip the threshold sweep.
    """
    import pysindy as ps

    t = np.asarray(t, dtype=float)
    Y = np.asarray(Y, dtype=float)
    ths = [threshold] if threshold is not None else list(thresholds)
    cands = []
    degrees = range(1, degree + 1) if degree_sweep else [degree]
    for deg in degrees:
        for th in ths:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    powers, coef = _fit_one(ps, Y, t, names, deg, optimizer, th, ensemble, n_models, max_iter, seed)
                except Exception as exc:  # pragma: no cover - reported to the user
                    if verbose:
                        print(f"  degree {deg} threshold {th:g}: fit failed ({exc})")
                    continue
            sur = Surrogate(list(names), powers, coef, th, optimizer)
            sur.degree = deg
            err = np.inf if np.count_nonzero(coef) == 0 else _trajectory_error(sur, t, Y)
            cands.append((th, sur, err))
            if verbose:
                print(f"  degree {deg} threshold {th:<8g} terms {sur.n_terms:<4d} trajectory rel. error {err:.3e}")
    finite = [c for c in cands if np.isfinite(c[2])]
    if not finite:
        raise RuntimeError("no SINDy surrogate reproduces the data; try other thresholds / a higher degree")
    best = min(c[2] for c in finite)
    ok = [c for c in finite if c[2] <= selection_tol * best + 1e-12]
    th, sur, err = min(ok, key=lambda c: (c[1].n_terms, c[2]))
    sur.sweep = [(c[1].degree, c[0], c[1].n_terms, c[2]) for c in cands]
    if verbose:
        print(f"  -> selected degree {sur.degree}, threshold {th:g} ({sur.n_terms} terms, rel. error {err:.2e})")
    return sur
