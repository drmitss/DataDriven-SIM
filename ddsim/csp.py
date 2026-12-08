"""
General Computational Singular Perturbation (CSP) module.

Derived from ``CSPmodule_biofilm.py`` and made independent of any particular
model.  Only the CSP tools used in the paper are kept:

* :func:`eigen`                - right/left CSP basis vectors (leading order: eigenvectors
                                  of the Jacobian), sorted from the fastest mode to the slowest
* :func:`calculate_timescales` - developing time scales  tau_i = 1/|lambda_i|
* :func:`amplitudes`           - CSP mode amplitudes  f^i = b^i . g  (sign-normalised so f^i >= 0)
* :func:`pointer`              - CSP (modal) pointer  Po^i = diag(a_i b^i)
* :func:`exhausted_modes`      - number M of exhausted (fast, dissipative) modes
* :func:`csp_sweep`            - all of the above along a trajectory

Index convention (0-based, Python):  ``tau[k, i]`` is the time scale of mode ``i``
at time ``t[k]``; ``Po[k, i, j]`` is the pointer of mode ``i`` on variable ``j``.
Mode 0 is the fastest mode (mode "1" in the paper).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.linalg import eig, inv

__all__ = [
    "eigen",
    "calculate_timescales",
    "amplitudes",
    "pointer",
    "exhausted_modes",
    "gap_modes",
    "csp_sweep",
    "CSPDiagnostics",
]

_TINY = 1e-60


# ---------------------------------------------------------------------------
# Basis vectors
# ---------------------------------------------------------------------------
def eigen(Jac: np.ndarray):
    """Real CSP basis from the eigen-decomposition of the Jacobian.

    Returns
    -------
    evalSM : (N,) |lambda| sorted in decreasing order (fastest first)
    ALPHA  : (N, N) right basis vectors (columns)
    BETA   : (N, N) left basis vectors (rows), BETA @ ALPHA = I
    evalRI : (N, 2) real and imaginary parts of the sorted eigenvalues

    A complex-conjugate pair is replaced by the real pair
    (Re v, -Im v) / (2 Re w, 2 Im w), which spans the same subspace.
    Each column of ALPHA is normalised so that its largest component is 1
    (complex pairs: largest modulus), BETA is rescaled accordingly.
    """
    Jac = np.asarray(Jac, dtype=float)
    nspec = Jac.shape[0]
    d, Vr = eig(Jac)
    ind = np.argsort(-np.abs(d), kind="stable")
    d = d[ind]
    Vs = Vr[:, ind]

    evalSM = np.abs(d)
    evalRI = np.zeros((nspec, 2))
    evalRI[:, 0] = np.real(d)
    evalRI[:, 1] = np.imag(d)

    Ws = inv(Vs)
    ALPHA = np.zeros((nspec, nspec))
    BETA = np.zeros((nspec, nspec))
    is_complex = np.abs(np.imag(d)) > 0.0

    i = 0
    pairs = []
    while i < nspec:
        if not is_complex[i]:
            ALPHA[:, i] = np.real(Vs[:, i])
            BETA[i, :] = np.real(Ws[i, :])
            i += 1
        elif i < nspec - 1:
            ALPHA[:, i] = np.real(Vs[:, i])
            ALPHA[:, i + 1] = -np.imag(Vs[:, i])
            BETA[i, :] = 2.0 * np.real(Ws[i, :])
            BETA[i + 1, :] = 2.0 * np.imag(Ws[i, :])
            pairs.append(i)
            i += 2
        else:  # unpaired complex value (should not happen for a real matrix)
            ALPHA[:, i] = np.real(Vs[:, i])
            BETA[i, :] = np.real(Ws[i, :])
            i += 1

    # Normalisation (as in CSPmodule_biofilm.eigen)
    i = 0
    while i < nspec:
        if i in pairs:
            compV = np.sqrt(ALPHA[:, i] ** 2 + ALPHA[:, i + 1] ** 2)
            k = int(np.argmax(compV))
            c1 = 1.0 / compV[k] ** 2
            c2, c3 = ALPHA[k, i], ALPHA[k, i + 1]
            normMat = np.array([[c1 * c2, -c1 * c3], [c1 * c3, c1 * c2]])
            ALPHA[:, i : i + 2] = ALPHA[:, i : i + 2] @ normMat
            BETA[i : i + 2, :] = inv(normMat) @ BETA[i : i + 2, :]
            i += 2
        else:
            k = int(np.argmax(np.abs(ALPHA[:, i])))
            normFac = ALPHA[k, i]
            if normFac != 0.0:
                ALPHA[:, i] = ALPHA[:, i] / normFac
                BETA[i, :] = BETA[i, :] * normFac
            i += 1

    return evalSM, ALPHA, BETA, evalRI


# ---------------------------------------------------------------------------
def calculate_timescales(evalRI: np.ndarray):
    """tau_i = 1/|lambda_i|.  The second array keeps only the explosive ones (Re lambda > 0)."""
    lam = np.linalg.norm(evalRI, axis=1)
    timescales = 1.0 / (lam + _TINY)
    exp_timescales = np.where(evalRI[:, 0] > 0.0, timescales, 0.0)
    return timescales, exp_timescales


def amplitudes(g: np.ndarray, ALPHA: np.ndarray, BETA: np.ndarray):
    """CSP amplitudes f^i = b^i . g, with a_i, b^i re-signed so that f^i >= 0."""
    Fi = BETA @ np.asarray(g, dtype=float)
    sign = np.sign(Fi)
    sign[sign == 0] = 1.0
    ALPHAs = ALPHA * sign[None, :]
    BETAs = BETA * sign[:, None]
    return Fi * sign, ALPHAs, BETAs


def pointer(evalRI: np.ndarray, ALPHA: np.ndarray, BETA: np.ndarray) -> np.ndarray:
    """CSP pointer Po[i, j] = b^i_j a_i^j (mode i, variable j).  Rows sum to 1."""
    nspec = ALPHA.shape[0]
    Po = np.zeros((nspec, nspec))
    i = 0
    while i < nspec:
        if evalRI[i, 1] != 0.0 and i < nspec - 1 and np.isclose(evalRI[i, 1], -evalRI[i + 1, 1]):
            for j in range(nspec):
                Po[i, j] = 0.5 * (BETA[i, j] * ALPHA[j, i] + BETA[i + 1, j] * ALPHA[j, i + 1])
                Po[i + 1, j] = 0.5 * (BETA[i + 1, j] * ALPHA[j, i] - BETA[i, j] * ALPHA[j, i + 1])
            i += 2
        else:
            Po[i, :] = BETA[i, :] * ALPHA[:, i]
            i += 1
    return Po


def exhausted_modes(
    y: np.ndarray,
    evalRI: np.ndarray,
    ALPHA: np.ndarray,
    Fi: np.ndarray,
    rtol: float = 1e-2,
    atol: float = 1e-6,
    max_fast: Optional[int] = None,
) -> int:
    """Number M of exhausted fast modes (classical CSP criterion).

    The first M modes are exhausted if they are all dissipative (Re lambda < 0) and

        tau_{M+1} | sum_{r<=M} a_r^i f^r |  <  rtol |y^i| + atol     for every i,

    i.e. the displacement the fast modes would cause over the next (slow) time
    scale is below the error tolerance.
    """
    n = len(Fi)
    max_fast = n - 1 if max_fast is None else min(max_fast, n - 1)
    tau = 1.0 / (np.linalg.norm(evalRI, axis=1) + _TINY)
    tol = rtol * np.abs(y) + np.asarray(atol, dtype=float)
    M = 0
    for m in range(1, max_fast + 1):
        if evalRI[m - 1, 0] >= 0.0:  # explosive / neutral modes cannot be exhausted
            break
        # complex pairs must be exhausted together
        if evalRI[m - 1, 1] != 0.0 and m < n and np.isclose(evalRI[m - 1, 1], -evalRI[m, 1]):
            continue
        contrib = ALPHA[:, :m] @ Fi[:m]
        if np.all(tau[m] * np.abs(contrib) < tol):
            M = m
        else:
            break
    return M


# ---------------------------------------------------------------------------
@dataclass
class CSPDiagnostics:
    """CSP diagnostics along a trajectory (all arrays indexed by time first)."""

    t: np.ndarray
    timescales: np.ndarray  # (T, N)
    exp_timescales: np.ndarray  # (T, N)
    amplitudes: np.ndarray  # (T, N)
    pointer: np.ndarray  # (T, N, N)  [time, mode, variable]
    evalRI: np.ndarray  # (T, N, 2)
    M: np.ndarray  # (T,) number of exhausted modes (amplitude criterion)
    epsilon: np.ndarray  # (T,) tau_1/tau_2
    label: str = ""
    M_gap: Optional[np.ndarray] = None  # (T,) number of fast modes from the largest time-scale gap

    def fast_variable_per_mode(self, k: int, M: int) -> list:
        """Greedy assignment of a distinct variable to each of the first M modes at time index k."""
        return assign_fast_variables(self.pointer[k, :M, :])


def assign_fast_variables(Po_fast: np.ndarray) -> list:
    """Assign one variable to each fast mode: the one the mode points at most strongly.

    ``Po_fast`` is (M, N).  Modes are processed in order of their strongest
    pointer value, and each variable can only be taken once.
    """
    P = np.abs(np.asarray(Po_fast, dtype=float)).copy()
    M = P.shape[0]
    chosen = [None] * M
    taken = set()
    order = np.argsort(-P.max(axis=1))
    for m in order:
        row = P[m].copy()
        for j in taken:
            row[j] = -np.inf
        j = int(np.argmax(row))
        chosen[m] = j
        taken.add(j)
    return chosen


def gap_modes(evalRI: np.ndarray, min_ratio: float = 5.0, max_fast: Optional[int] = None) -> int:
    """Number of fast modes M defined by the largest time-scale gap tau_{M+1}/tau_M >= min_ratio
    among the leading dissipative modes (0 if there is no such gap)."""
    n = evalRI.shape[0]
    max_fast = n - 1 if max_fast is None else min(max_fast, n - 1)
    tau = 1.0 / (np.linalg.norm(evalRI, axis=1) + _TINY)
    best, M = min_ratio, 0
    for m in range(1, max_fast + 1):
        if evalRI[m - 1, 0] >= 0.0:
            break
        if evalRI[m - 1, 1] != 0.0 and m < n and np.isclose(evalRI[m - 1, 1], -evalRI[m, 1]):
            continue
        r = tau[m] / (tau[m - 1] + _TINY)
        if r >= best:
            best, M = r, m
    return M


def csp_sweep(
    t: np.ndarray,
    Y: np.ndarray,
    G: np.ndarray,
    jacobians: np.ndarray,
    rtol: float = 1e-2,
    atol: float = 1e-3,
    max_fast: Optional[int] = None,
    label: str = "",
) -> CSPDiagnostics:
    """Run the CSP analysis at every time point.

    Parameters
    ----------
    t : (T,) times;  Y : (T, N) states;  G : (T, N) vector field values;
    jacobians : (T, N, N) Jacobian estimates.
    rtol, atol : exhaustion tolerances; the absolute one is relative to max|y_i| along the data.
    """
    T, N = Y.shape
    # absolute tolerance relative to the size of every variable along the data
    atol_vec = atol * np.maximum(np.max(np.abs(Y), axis=0), 1e-300)
    tau = np.zeros((T, N))
    etau = np.zeros((T, N))
    amp = np.zeros((T, N))
    Po = np.zeros((T, N, N))
    eRI = np.zeros((T, N, 2))
    M = np.zeros(T, dtype=int)
    for k in range(T):
        _, A, B, evalRI = eigen(jacobians[k])
        tau[k], etau[k] = calculate_timescales(evalRI)
        Fi, A, B = amplitudes(G[k], A, B)
        amp[k] = Fi
        Po[k] = pointer(evalRI, A, B)
        eRI[k] = evalRI
        M[k] = exhausted_modes(Y[k], evalRI, A, Fi, rtol=rtol, atol=atol_vec, max_fast=max_fast)
    eps = tau[:, 0] / (tau[:, 1] + 1e-300) if N > 1 else np.ones(T)
    Mg = np.array([gap_modes(eRI[k], max_fast=max_fast) for k in range(T)], dtype=int)
    return CSPDiagnostics(t, tau, etau, amp, Po, eRI, M, eps, label, Mg)
