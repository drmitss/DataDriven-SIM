"""
Step 5b - regression-based identification of the slow invariant manifold.

For every fast variable y_f an explicit map  y_f = h*(y_s)  is fitted on the
near-manifold samples (Eq. 11 of the paper).

Back-ends
---------
``"pysr"``       symbolic regression with PySR (used in the paper; needs Julia).
``"rational"``   sparse rational regression  h = P(y_s) / (1 + Q(y_s))  with
                 polynomials P, Q; linearised least squares + Levenberg-Marquardt
                 refinement + pruning of negligible terms.  Pure Python.
``"polynomial"`` the special case Q = 0.
``"auto"``       PySR if it is installed and runs, otherwise ``"rational"``.
"""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import sympy as smp
from scipy.optimize import least_squares

__all__ = ["SIMMap", "fit_sim", "pysr_available"]


@dataclass
class SIMMap:
    """Explicit SIM  y_f = h(y_s)  for one fast variable."""

    fast: str
    slow: List[str]
    expr: smp.Expr  # in the symbols smp.Symbol(name) of the slow variables
    backend: str
    train_mse: float = np.nan
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self._f = smp.lambdify([[smp.Symbol(s) for s in self.slow]], self.expr, modules="numpy")

    def __call__(self, Ys: np.ndarray) -> np.ndarray:
        Ys = np.atleast_2d(np.asarray(Ys, dtype=float))
        out = self._f(Ys.T)
        return np.broadcast_to(np.asarray(out, dtype=float), (Ys.shape[0],)).copy()

    def pretty(self, digits: int = 5) -> str:
        return str(smp.N(self.expr, digits))


# ---------------------------------------------------------------------------
# PySR back-end (as in the paper notebooks)
# ---------------------------------------------------------------------------
def pysr_available() -> bool:
    try:
        import pysr  # noqa: F401
    except Exception:
        return False
    return True


def _fit_pysr(X, y, slow, fast, kwargs):
    from pysr import PySRRegressor

    opts = dict(
        niterations=1000,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=[],
        maxsize=25,
        model_selection="best",
        progress=False,
        verbosity=0,
    )
    opts.update(kwargs or {})
    var_names = [f"x{i}" for i in range(len(slow))]
    reg = PySRRegressor(**opts)
    reg.fit(X, y, variable_names=var_names)
    e = smp.simplify(reg.sympy())
    sub = {smp.Symbol(v): smp.Symbol(s) for v, s in zip(var_names, slow)}
    e = e.xreplace(sub)
    # PySR may create its own symbols with assumptions; map them by name
    by_name = {str(k): v for k, v in sub.items()}
    e = e.xreplace({s: by_name[str(s)] for s in e.free_symbols if str(s) in by_name})
    return e, {"equations": str(reg.equations_[["complexity", "loss", "equation"]]) if hasattr(reg, "equations_") else ""}


# ---------------------------------------------------------------------------
# Rational / polynomial back-end
# ---------------------------------------------------------------------------
def _exponents(nvar: int, degree: int, include_const: bool) -> List[tuple]:
    out = []
    for d in range(0 if include_const else 1, degree + 1):
        for c in itertools.combinations_with_replacement(range(nvar), d):
            e = [0] * nvar
            for j in c:
                e[j] += 1
            out.append(tuple(e))
    return out


def _monomials(Xs: np.ndarray, exps: List[tuple]) -> np.ndarray:
    if not exps:
        return np.zeros((Xs.shape[0], 0))
    E = np.asarray(exps, dtype=float)
    return np.prod(Xs[:, None, :] ** E[None, :, :], axis=2)


class _Rational:
    def __init__(self, p_exps, q_exps, scale):
        self.p_exps, self.q_exps, self.scale = list(p_exps), list(q_exps), scale

    def split(self, c):
        n = len(self.p_exps)
        return c[:n], c[n:]

    def eval(self, X, c):
        Xs = X / self.scale
        p, q = self.split(c)
        return (_monomials(Xs, self.p_exps) @ p) / (1.0 + _monomials(Xs, self.q_exps) @ q)

    def den(self, X, c):
        Xs = X / self.scale
        _, q = self.split(c)
        return 1.0 + _monomials(Xs, self.q_exps) @ q

    def linear_init(self, X, y):
        Xs = X / self.scale
        A = np.hstack([_monomials(Xs, self.p_exps), -y[:, None] * _monomials(Xs, self.q_exps)])
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        return c

    def sympy(self, c, syms):
        xs = [s / sc for s, sc in zip(syms, self.scale)]

        def poly(exps, coef):
            return sum(float(a) * smp.Mul(*[x**k for x, k in zip(xs, e)]) for a, e in zip(coef, exps))

        p, q = self.split(c)
        num = poly(self.p_exps, p)
        den = 1 + poly(self.q_exps, q)
        return smp.sympify(num / den) if self.q_exps else smp.expand(smp.sympify(num))


def _fit_rational_one(X, y, p_exps, q_exps, scale, prune_tol=1e-6):
    model = _Rational(p_exps, q_exps, scale)
    c0 = model.linear_init(X, y)

    def res(c):
        return model.eval(X, c) - y

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            c = least_squares(res, c0, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=5000).x if q_exps else c0
        except Exception:
            c = c0
    # prune negligible terms and refit
    for _ in range(3):
        Xs = X / scale
        P = _monomials(Xs, model.p_exps)
        Q = _monomials(Xs, model.q_exps)
        p, q = model.split(c)
        ry = np.sqrt(np.mean(y**2)) + 1e-300
        keep_p = [i for i in range(len(p)) if np.sqrt(np.mean((p[i] * P[:, i]) ** 2)) > prune_tol * ry]
        keep_q = [i for i in range(len(q)) if np.sqrt(np.mean((q[i] * Q[:, i]) ** 2)) > prune_tol]
        if len(keep_p) == len(p) and len(keep_q) == len(q):
            break
        if not keep_p:
            break
        model = _Rational([model.p_exps[i] for i in keep_p], [model.q_exps[i] for i in keep_q], scale)
        c0 = np.concatenate([p[keep_p], q[keep_q]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                c = least_squares(lambda cc: model.eval(X, cc) - y, c0, method="lm", xtol=1e-15, ftol=1e-15,
                                  gtol=1e-15, max_nfev=5000).x if model.q_exps else model.linear_init(X, y)
            except Exception:
                c = c0
    return model, c


def _refit(model, X, y, c0, linear_only=False):
    """Least-squares fit of the coefficients of a given rational structure
    (linearised fit; plus Levenberg-Marquardt refinement unless ``linear_only``)."""
    if not model.q_exps:
        Xs = X / model.scale
        return np.linalg.lstsq(_monomials(Xs, model.p_exps), y, rcond=None)[0]
    if linear_only:
        return model.linear_init(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return least_squares(lambda cc: model.eval(X, cc) - y, c0, method="lm", xtol=1e-15, ftol=1e-15,
                                 gtol=1e-15, max_nfev=3000).x
        except Exception:
            return c0


def _ok_denominator(model, X, c):
    if not model.q_exps:
        return True
    den = model.den(X, c)
    return np.min(den) * np.max(den) > 0 and np.min(np.abs(den)) > 1e-6


def _val_rmse(model, c, X, y):
    with np.errstate(all="ignore"):
        r = model.eval(X, c) - y
    return float(np.sqrt(np.mean(r**2))) if np.all(np.isfinite(r)) else np.inf


def _backward_eliminate(model, c, Xtr, ytr, Xv, yv, target):
    """Greedy removal of terms while the validation RMSE stays below ``target``."""
    while len(c) > 1:
        best = None
        n_p = len(model.p_exps)
        for k in range(len(c)):
            if k < n_p and n_p == 1:
                continue  # keep at least one numerator term
            pe = [e for i, e in enumerate(model.p_exps) if i != k]
            qe = [e for i, e in enumerate(model.q_exps) if i + n_p != k]
            m2 = _Rational(pe, qe, model.scale)
            c2 = _refit(m2, Xtr, ytr, np.delete(c, k), linear_only=True)
            if not np.all(np.isfinite(c2)) or not _ok_denominator(m2, Xtr, c2):
                continue
            e2 = _val_rmse(m2, c2, Xv, yv)
            if best is None or e2 < best[0]:
                best = (e2, m2, c2)
        if best is None or best[0] > target:
            break
        _, model, c = best
    return model, c


def _fit_rational(X, y, slow, max_num_degree=3, max_den_degree=2, allow_rational=True, val_every=4,
                  accuracy_tol=1e-3, prune_tol=1e-6):
    """Sparse polynomial / rational regression of y = P(x) / (1 + Q(x)).

    For every (numerator degree, denominator degree) the full structure is fitted
    and terms are removed greedily while the validation RMSE stays below
    ``accuracy_tol`` x range(y).  The model with the fewest coefficients that
    reaches the target is kept (ties: polynomial, then smaller error); if no
    model reaches it (noisy data), the simplest one within 10 % of the smallest
    validation error is kept.
    """
    n = X.shape[1]
    scale = np.maximum(np.max(np.abs(X), axis=0), 1e-300)
    idx = np.arange(X.shape[0])
    val = idx % val_every == val_every // 2
    tr = ~val
    if tr.sum() < 3 or val.sum() < 2:
        tr = val = np.ones_like(tr)
    yrange = float(np.ptp(y)) + 1e-300
    target = accuracy_tol * yrange
    cands = []
    q_degrees = range(0, (max_den_degree if allow_rational else 0) + 1)
    for dq in q_degrees:
        for dp in range(0, max_num_degree + 1):
            p_exps = _exponents(n, dp, True)
            q_exps = _exponents(n, dq, False)
            if len(p_exps) + len(q_exps) >= tr.sum():
                continue
            try:
                model, c = _fit_rational_one(X[tr], y[tr], p_exps, q_exps, scale, prune_tol)
            except Exception:
                continue
            if not np.all(np.isfinite(c)) or not _ok_denominator(model, X, c):
                continue
            rmse = _val_rmse(model, c, X[val], y[val])
            if not np.isfinite(rmse):
                continue
            if rmse <= target and len(c) <= 40:
                model, c = _backward_eliminate(model, c, X[tr], y[tr], X[val], y[val], target)
                c = _refit(model, X[tr], y[tr], c)
                rmse = _val_rmse(model, c, X[val], y[val])
            cands.append((rmse, len(c), 1 if model.q_exps else 0, dp, dq, model, c))
    if not cands:
        raise RuntimeError("rational SIM regression failed")
    ok = [cd for cd in cands if cd[0] <= target]
    if ok:
        rmse, ncoef, _, dp, dq, model, c = min(ok, key=lambda cd: (cd[1], cd[2], cd[0]))
    else:  # noise floor: simplest model within 10 % of the best validation error
        floor = min(cd[0] for cd in cands)
        near = [cd for cd in cands if cd[0] <= 1.1 * floor]
        rmse, ncoef, _, dp, dq, model, c = min(near, key=lambda cd: (cd[1], cd[2], cd[0]))
    # final fit of the selected structure on all near-manifold samples
    c = _refit(model, X, y, c)
    expr = model.sympy(c, [smp.Symbol(s) for s in slow])
    return expr, {"num_degree": dp, "den_degree": dq, "n_coefficients": int(len(c)),
                  "validation_rmse": rmse, "relative_validation_rmse": rmse / yrange}


# ---------------------------------------------------------------------------
def fit_sim(
    Ys: np.ndarray,
    yf: np.ndarray,
    slow: Sequence[str],
    fast: str,
    backend: str = "auto",
    pysr_kwargs: Optional[dict] = None,
    max_num_degree: int = 3,
    max_den_degree: int = 2,
    accuracy_tol: float = 1e-3,
    verbose: bool = True,
) -> SIMMap:
    """Fit  y_f = h(y_s)  on the near-manifold samples.

    ``accuracy_tol`` (rational/polynomial back-ends): target validation RMSE
    relative to the range of y_f; the simplest structure that reaches it is kept.
    """
    Ys = np.atleast_2d(np.asarray(Ys, dtype=float))
    yf = np.asarray(yf, dtype=float).ravel()
    slow = list(slow)
    b = backend.lower()
    if b == "auto":
        b = "pysr" if pysr_available() else "rational"
    expr = None
    info = {}
    if b == "pysr":
        try:
            expr, info = _fit_pysr(Ys, yf, slow, fast, pysr_kwargs)
        except Exception as exc:
            if backend.lower() == "pysr":
                raise
            if verbose:
                print(f"  PySR could not run ({type(exc).__name__}: {exc}); using the rational back-end")
            b = "rational"
    if b in ("rational", "polynomial"):
        expr, info = _fit_rational(Ys, yf, slow, max_num_degree, max_den_degree,
                                   allow_rational=(b == "rational"), accuracy_tol=accuracy_tol)
    if expr is None:
        raise ValueError(f"unknown SIM back-end '{backend}'")
    sim = SIMMap(fast, slow, expr, b, info=info)
    sim.train_mse = float(np.mean((sim(Ys) - yf) ** 2))
    return sim
