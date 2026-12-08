"""
Step 6 - identification of the reduced model on the learned SIM with weak SINDy.

Manifold-consistent trajectories  y_SIM(t) = (y_s(t), h*(y_s(t)))  are built
(Eq. 14) and a sparse model  dy_s/dt = Theta(.) xi  is identified with the weak
(integral) formulation of SINDy (Messenger & Bortz): with compactly supported
test functions phi_k,

    int phi_k  dy_s/dt dt = - int phi_k' y_s dt = int phi_k Theta(y) dt  xi,

so no numerical differentiation of the data is needed.

Libraries
---------
``"polynomial"``  monomials of the slow variables up to ``degree``.
``"augmented"``   monomials of the slow variables *and* of the learned SIM
                  expressions h*(y_s) up to ``degree``.  For mass-action
                  kinetics (quadratic in the full state) this library contains the
                  exact reduced vector field g_s(y_s, h(y_s)), including rational or
                  square-root terms that come from the reduction itself.
``"auto"``        both libraries are tried and the sparsest accurate model is kept.
"""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import sympy as smp
from scipy.integrate import solve_ivp

__all__ = ["ReducedModel", "build_library", "weak_sindy", "identify_reduced_model", "integrate_reduced"]


@dataclass
class ReducedModel:
    slow: List[str]
    terms: List[smp.Expr]  # library terms (functions of the slow symbols)
    coef: np.ndarray  # (n_slow, n_terms)
    library: str = ""
    display_terms: Optional[List[smp.Expr]] = None  # same terms written with the fast-variable symbols
    threshold: float = np.nan
    degree: int = 2
    sweep: list = field(default_factory=list)
    rel_error: float = np.nan

    def __post_init__(self):
        self._syms = [smp.Symbol(s) for s in self.slow]
        self._theta = smp.lambdify([self._syms], self.terms, modules="numpy")

    def theta(self, Ys: np.ndarray) -> np.ndarray:
        Ys = np.atleast_2d(np.asarray(Ys, dtype=float))
        cols = self._theta(Ys.T)
        return np.column_stack([np.broadcast_to(np.asarray(c, dtype=float), (Ys.shape[0],)) for c in cols])

    def rhs(self, t, ys):
        return (self.theta(np.asarray(ys)[None, :]) @ self.coef.T)[0]

    def expressions(self, digits: int = 4, expand_sim: bool = False) -> List[smp.Expr]:
        """Identified right-hand sides.  Terms built from the SIM are written with the
        fast-variable symbol (e.g. ``Gi`` meaning ``h*_Gi(Gp, A)``) unless ``expand_sim``."""
        terms = self.terms if (expand_sim or self.display_terms is None) else self.display_terms
        out = []
        for i in range(len(self.slow)):
            e = sum(smp.Float(c, digits) * term for c, term in zip(self.coef[i], terms) if c != 0.0)
            out.append(smp.sympify(e))
        return out

    def equations(self, digits: int = 4, expand_sim: bool = False) -> List[str]:
        return [f"d{s}/dt = {e}" for s, e in zip(self.slow, self.expressions(digits, expand_sim))]

    @property
    def n_terms(self) -> int:
        return int(np.count_nonzero(self.coef))


# ---------------------------------------------------------------------------
def build_library(slow: Sequence[str], degree: int = 2, sim_exprs: Optional[Dict[str, smp.Expr]] = None,
                  include_constant: bool = True, extra_terms: Optional[Sequence] = None):
    """Monomials of (slow variables [+ SIM expressions]) up to ``degree``.

    Returns ``(terms, display_terms)``: the evaluable terms (functions of the slow
    variables only) and the same terms with every SIM expression written as its
    fast-variable symbol."""
    base = [smp.Symbol(s) for s in slow]
    disp = list(base)
    if sim_exprs:
        base = base + [smp.sympify(e) for e in sim_exprs.values()]
        disp = disp + [smp.Symbol(k) for k in sim_exprs.keys()]
    terms = [smp.Integer(1)] if include_constant else []
    dterms = [smp.Integer(1)] if include_constant else []
    for d in range(1, degree + 1):
        for comb in itertools.combinations_with_replacement(range(len(base)), d):
            terms.append(smp.Mul(*[base[j] for j in comb]))
            dterms.append(smp.Mul(*[disp[j] for j in comb]))
    for e in extra_terms or []:  # user-supplied terms (functions of the slow variables)
        e = smp.sympify(e, locals={s_: smp.Symbol(s_) for s_ in slow})
        terms.append(e)
        dterms.append(e)
    # remove exact duplicates (e.g. when a SIM expression is linear in a slow variable)
    uniq, duniq, seen = [], [], set()
    for tm, dm in zip(terms, dterms):
        key = smp.srepr(smp.expand(tm))
        if key not in seen:
            seen.add(key)
            uniq.append(tm)
            duniq.append(dm)
    return uniq, duniq


def _test_functions(t: np.ndarray, n_points: int, K: int, p: int = 4):
    """Piecewise-polynomial bump test functions on K sub-intervals of n_points samples."""
    T = t.size
    n_points = int(min(max(n_points, 7), T))
    starts = np.unique(np.linspace(0, T - n_points, min(K, T - n_points + 1)).round().astype(int))
    rows_phi, rows_dphi, sl = [], [], []
    for s in starts:
        tt = t[s : s + n_points]
        a, b = tt[0], tt[-1]
        u = (tt - a) * (b - tt)
        phi = u**p
        dphi = p * u ** (p - 1) * (a + b - 2 * tt)
        nrm = np.max(np.abs(phi)) + 1e-300
        rows_phi.append(phi / nrm)
        rows_dphi.append(dphi / nrm)
        sl.append((s, s + n_points))
    return rows_phi, rows_dphi, sl


def _trap_weights(tt: np.ndarray) -> np.ndarray:
    w = np.zeros_like(tt)
    dt = np.diff(tt)
    w[:-1] += dt / 2
    w[1:] += dt / 2
    return w


def weak_system(t: np.ndarray, Xs: np.ndarray, Theta: np.ndarray, n_points: Optional[int] = None, K: int = 400):
    """Weak-form linear system  G xi = b."""
    T = t.size
    n_points = n_points or max(15, T // 8)
    phis, dphis, sl = _test_functions(t, n_points, K)
    G = np.zeros((len(sl), Theta.shape[1]))
    b = np.zeros((len(sl), Xs.shape[1]))
    for k, ((s, e), phi, dphi) in enumerate(zip(sl, phis, dphis)):
        w = _trap_weights(t[s:e])
        G[k] = (w * phi) @ Theta[s:e]
        b[k] = -(w * dphi) @ Xs[s:e]
    return G, b


def _stlsq(G, b, threshold, scale, max_iter=25, ridge=1e-10):
    """Sequentially thresholded least squares on the relative contribution |xi_j| * scale_j."""
    n = G.shape[1]
    Gn = G / scale[None, :]
    reg = ridge * np.eye(n)
    big = np.ones(n, dtype=bool)
    xi = np.zeros(n)
    for _ in range(max_iter):
        if not big.any():
            return np.zeros(n)
        A = Gn[:, big]
        sol = np.linalg.solve(A.T @ A + reg[np.ix_(big, big)] * np.trace(A.T @ A) / max(big.sum(), 1), A.T @ b)
        xi_n = np.zeros(n)
        xi_n[big] = sol
        ref = np.max(np.abs(xi_n)) + 1e-300
        new = np.abs(xi_n) >= threshold * ref
        if np.array_equal(new, big):
            break
        big = new
    A = Gn[:, big]
    xi_n = np.zeros(n)
    if big.any():
        xi_n[big] = np.linalg.lstsq(A, b, rcond=None)[0]
    return xi_n / scale


def weak_sindy(t, Xs, Theta, thresholds, n_points=None, K=400):
    """Return the list of (threshold, coefficient matrix) of the weak-SINDy sweep."""
    G, b = weak_system(t, Xs, Theta, n_points, K)
    scale = np.sqrt(np.mean(Theta**2, axis=0)) + 1e-300
    out = []
    for th in thresholds:
        coef = np.vstack([_stlsq(G, b[:, i], th, scale) for i in range(Xs.shape[1])])
        out.append((th, coef))
    return out


class _TooExpensive(Exception):
    pass


def integrate_reduced(rhs, t: np.ndarray, ys0: np.ndarray, method: str = "LSODA", rtol=1e-9, atol=1e-12,
                      max_evals: int = 200000):
    """Integrate a reduced model; returns (T, n_s) or None if it fails, blows up or
    needs more than ``max_evals`` right-hand-side evaluations (spurious stiffness)."""
    bound = 1e6 * (np.max(np.abs(ys0)) + 1.0)
    count = [0]
    f0 = rhs

    def rhs(t_, y_):
        count[0] += 1
        if count[0] > max_evals:
            raise _TooExpensive
        return f0(t_, y_)

    def blow(t_, y_):
        return bound - np.max(np.abs(y_))

    blow.terminal = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            sol = solve_ivp(rhs, (t[0], t[-1]), ys0, t_eval=t, method=method, rtol=rtol, atol=atol, events=blow)
        except Exception:
            return None
    if sol.y.shape[1] != t.size or not np.all(np.isfinite(sol.y)):
        return None
    return sol.y.T


def _traj_rel_error(Ysim, Ys):
    scale = np.maximum(np.std(Ys, axis=0), 1e-12 * (np.max(np.abs(Ys)) + 1e-300))
    return float(np.mean(np.sqrt(np.mean((Ysim - Ys) ** 2, axis=0)) / scale))


def identify_reduced_model(
    t: np.ndarray,
    Xs: np.ndarray,
    slow: Sequence[str],
    sim_exprs: Optional[Dict[str, smp.Expr]] = None,
    library: str = "auto",
    degree: int = 2,
    thresholds: Sequence[float] = (1e-4, 1e-3, 3e-3, 1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.3, 0.5),
    n_points: Optional[int] = None,
    K: int = 400,
    accuracy_tol: float = 1e-2,
    extra_terms: Optional[Sequence[str]] = None,
    verbose: bool = True,
) -> ReducedModel:
    """Weak-SINDy sweep (library x threshold).

    Every candidate is integrated from Xs[0]; its relative trajectory error is
    the RMS error divided by the std of each variable (averaged).  The sparsest
    candidate with error <= ``accuracy_tol`` is kept (ties: smaller error); if
    none reaches the target, the sparsest one within 1.5 x the smallest error."""
    libs = ["polynomial", "augmented"] if library == "auto" else [library]
    # every library is tried with degrees 1..degree (Occam: lower degrees first)
    if not sim_exprs:
        libs = [l for l in libs if l != "augmented"] or ["polynomial"]
    syms = [smp.Symbol(s) for s in slow]
    cands = []
    for lib, deg in [(l, d) for l in libs for d in range(1, degree + 1)]:
        terms, dterms = build_library(slow, deg, sim_exprs if lib == "augmented" else None,
                                      extra_terms=extra_terms)
        f_theta = smp.lambdify([syms], terms, modules="numpy")
        cols = f_theta(Xs.T)
        Theta = np.column_stack([np.broadcast_to(np.asarray(c, dtype=float), (Xs.shape[0],)) for c in cols])
        if not np.all(np.isfinite(Theta)):
            continue
        for th, coef in weak_sindy(t, Xs, Theta, thresholds, n_points, K):
            if np.count_nonzero(coef) == 0:
                continue
            rm = ReducedModel(list(slow), terms, coef, lib, dterms)
            rm.threshold = th
            rm.degree = deg
            Ysim = integrate_reduced(rm.rhs, t, Xs[0], rtol=1e-7, atol=1e-10, max_evals=20000)
            err = np.inf if Ysim is None else _traj_rel_error(Ysim, Xs)
            rm.rel_error = err
            cands.append(rm)
            if verbose:
                print(f"  library {lib:<10s} degree {deg} threshold {th:<7g} terms {rm.n_terms:<3d} trajectory rel. error {err:.3e}")
    finite = [c for c in cands if np.isfinite(c.rel_error)]
    if not finite:
        raise RuntimeError("weak SINDy did not produce a stable reduced model; adjust thresholds/library")
    ok = [c for c in finite if c.rel_error <= accuracy_tol]
    if not ok:  # accuracy target not reachable (e.g. noisy data): sparsest within 1.5 x the best error
        best = min(c.rel_error for c in finite)
        ok = [c for c in finite if c.rel_error <= 1.5 * best]
    chosen = min(ok, key=lambda c: (c.n_terms, c.rel_error))
    chosen.sweep = [(c.library, c.degree, c.threshold, c.n_terms, c.rel_error) for c in cands]
    if verbose:
        print(f"  -> selected: library '{chosen.library}' (degree {chosen.degree}), threshold {chosen.threshold:g}, "
              f"{chosen.n_terms} terms, rel. error {chosen.rel_error:.2e}")
    return chosen
