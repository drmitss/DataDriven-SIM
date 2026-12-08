"""
Reference (analytical) objects used to score the data-driven results.

They need the model equations and are never used by the framework itself.

* QSSA SIM:     g_f(y_s, y_f) = 0 solved for the fast variables (symbolically when
                 possible).  The QSSA reduced model is  dy_s/dt = g_s(y_s, h_QSSA(y_s)),
                 the "analytical reduced model" of the paper.
* CSP SIM:      f^m(y_s, y_f) = b^m(y) . g(y) = 0, m = 1..M, with the exact-Jacobian
                 CSP basis (solved point-wise).  Includes the first-order correction
                 that the leading-order QSSA misses.
* User SIM:     an analytical expression supplied with the model (``reference_sim``).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import sympy as smp
from scipy.optimize import root

from .csp import eigen
from .model import Model

__all__ = ["ReferenceSIM", "qssa_sim", "csp_sim", "user_sim", "qssa_reduced_rhs"]


@dataclass
class ReferenceSIM:
    name: str  # "QSSA", "CSP (exact Jacobian)", "analytical"
    fast: List[str]
    slow: List[str]
    evaluate: Callable  # (T, n_s) [+ initial guess (T, n_f)] -> (T, n_f)
    exprs: Optional[Dict[str, smp.Expr]] = None  # symbolic form if available

    def __call__(self, Ys: np.ndarray, guess: Optional[np.ndarray] = None) -> np.ndarray:
        return self.evaluate(np.atleast_2d(Ys), guess)

    def pretty(self, digits: int = 5) -> Dict[str, str]:
        if not self.exprs:
            return {}
        return {k: str(smp.N(v, digits)) for k, v in self.exprs.items()}


def _plain(expr: smp.Expr, model: Model) -> smp.Expr:
    """Replace the model symbols (with assumptions) by plain symbols of the same name."""
    return expr.xreplace({s: smp.Symbol(str(s)) for s in model.y_syms})


def _pointwise_solver(model: Model, fast: Sequence[str], slow: Sequence[str], residual: Callable):
    fi = [model.variables.index(v) for v in fast]
    si = [model.variables.index(v) for v in slow]

    def evaluate(Ys, guess=None):
        Ys = np.atleast_2d(Ys)
        out = np.full((Ys.shape[0], len(fi)), np.nan)
        x0 = None if guess is None else np.atleast_2d(guess)
        prev = None
        for k in range(Ys.shape[0]):
            g0 = x0[k] if x0 is not None else (prev if prev is not None else np.ones(len(fi)))

            def F(yf):
                y = np.zeros(model.n)
                y[si] = Ys[k]
                y[fi] = yf
                return residual(y)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sol = root(F, g0, method="hybr", options={"xtol": 1e-13})
            if sol.success or np.max(np.abs(F(sol.x))) < 1e-8 * (1 + np.max(np.abs(g0))):
                out[k] = sol.x
                prev = sol.x
        return out

    return evaluate


def qssa_sim(model: Model, fast: Sequence[str], slow: Sequence[str],
             Ys_data: Optional[np.ndarray] = None, Yf_data: Optional[np.ndarray] = None,
             try_symbolic: bool = True) -> ReferenceSIM:
    """Leading-order QSSA SIM  g_f(y) = 0."""
    fi = [model.variables.index(v) for v in fast]
    fsyms = [model.y_syms[i] for i in fi]
    eqs = [model.g_sym[i] for i in fi]
    slow_plain = [smp.Symbol(s) for s in slow]
    exprs = None
    if try_symbolic:
        try:
            sols = smp.solve(eqs, fsyms, dict=True)
        except Exception:
            sols = []
        cands = []
        for s in sols:
            if not all(v in s for v in fsyms):
                continue
            ex = {model.variables[i]: _plain(smp.simplify(s[model.y_syms[i]]), model) for i in fi}
            if any(e.free_symbols - set(slow_plain) for e in ex.values()):
                continue
            cands.append(ex)
        if cands:
            if len(cands) == 1 or Ys_data is None:
                exprs = cands[0]
            else:  # choose the physical branch: the one closest to the data
                errs = []
                for ex in cands:
                    f = smp.lambdify([slow_plain], [ex[v] for v in fast], modules="numpy")
                    with np.errstate(all="ignore"):
                        vals = np.column_stack([np.broadcast_to(np.asarray(c, dtype=complex), (Ys_data.shape[0],))
                                                for c in f(Ys_data.T)])
                    bad = np.abs(vals.imag).max() > 1e-9 * (1 + np.abs(vals.real).max())
                    e = np.inf if bad else np.nanmean((vals.real - Yf_data) ** 2)
                    errs.append(e)
                exprs = cands[int(np.argmin(errs))]
    if exprs is not None:
        f = smp.lambdify([slow_plain], [exprs[v] for v in fast], modules="numpy")

        def evaluate(Ys, guess=None):
            Ys = np.atleast_2d(Ys)
            with np.errstate(all="ignore"):
                cols = f(Ys.T)
            return np.column_stack([np.real(np.broadcast_to(np.asarray(c, dtype=complex), (Ys.shape[0],))) for c in cols])

        return ReferenceSIM("QSSA", list(fast), list(slow), evaluate, exprs)

    evaluate = _pointwise_solver(model, fast, slow, lambda y: model.rhs(0.0, y)[fi])
    return ReferenceSIM("QSSA", list(fast), list(slow), evaluate, None)


def csp_sim(model: Model, fast: Sequence[str], slow: Sequence[str], M: Optional[int] = None) -> ReferenceSIM:
    """SIM from the exact-Jacobian CSP condition f^m = b^m . g = 0 (m = 1..M)."""
    M = len(fast) if M is None else M

    def residual(y):
        _, A, B, _ = eigen(model.jac(y))
        return B[:M] @ model.rhs(0.0, y)

    return ReferenceSIM("CSP (exact Jacobian)", list(fast), list(slow),
                        _pointwise_solver(model, fast, slow, residual), None)


def user_sim(model: Model, spec: Dict[str, str], fast: Sequence[str], slow: Sequence[str]) -> Optional[ReferenceSIM]:
    """Analytical SIM supplied by the user (must cover all fast variables of the regime)."""
    if not spec or any(v not in spec for v in fast):
        return None
    slow_plain = [smp.Symbol(s) for s in slow]
    exprs = {v: _plain(model.parse_numeric(spec[v]), model) for v in fast}
    if any(e.free_symbols - set(slow_plain) for e in exprs.values()):
        return None
    f = smp.lambdify([slow_plain], [exprs[v] for v in fast], modules="numpy")

    def evaluate(Ys, guess=None):
        Ys = np.atleast_2d(Ys)
        cols = f(Ys.T)
        return np.column_stack([np.broadcast_to(np.asarray(c, dtype=float), (Ys.shape[0],)) for c in cols])

    return ReferenceSIM("analytical", list(fast), list(slow), evaluate, exprs)


def _combine_fractions(e: smp.Expr) -> smp.Expr:
    """Keep polynomial terms separate and combine the rational terms of a sum."""
    e = smp.expand(e)
    if not isinstance(e, smp.Add):
        return e
    poly = [a for a in e.args if a.is_polynomial()]
    rest = [a for a in e.args if not a.is_polynomial()]
    if len(rest) < 2:
        return e
    return smp.Add(*poly) + smp.factor(smp.cancel(smp.together(smp.Add(*rest))))


def qssa_reduced_rhs(model: Model, ref: ReferenceSIM):
    """dy_s/dt = g_s(y_s, h_QSSA(y_s)) - the analytical reduced model of the paper.

    Returns (rhs, expressions or None)."""
    fi = [model.variables.index(v) for v in ref.fast]
    si = [model.variables.index(v) for v in ref.slow]
    exprs = None
    if ref.exprs is not None:
        sub = {model.y_syms[i]: ref.exprs[model.variables[i]] for i in fi}
        exprs = []
        for i in si:
            e = _plain(model.g_sym[i], model).xreplace({smp.Symbol(model.variables[j]): sub[model.y_syms[j]] for j in fi})
            exprs.append(_combine_fractions(smp.simplify(e)))
        f = smp.lambdify([[smp.Symbol(s) for s in ref.slow]], exprs, modules="numpy")

        def rhs(t, ys):
            with np.errstate(all="ignore"):
                return np.real(np.asarray(f(np.asarray(ys, dtype=float)), dtype=complex)).ravel()

        return rhs, exprs

    state = {"yf": None}

    def rhs(t, ys):
        yf = ref(np.asarray(ys)[None, :], None if state["yf"] is None else state["yf"][None, :])[0]
        state["yf"] = yf
        y = np.zeros(model.n)
        y[si] = ys
        y[fi] = yf
        return model.rhs(t, y)[si]

    return rhs, None
