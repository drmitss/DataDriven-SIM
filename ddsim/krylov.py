"""
Step 3 - matrix-free Jacobian estimation with a Krylov-Arnoldi procedure.

Only evaluations of the surrogate vector field are needed:

    J(y) v  ~  ( g_hat(y + eps v) - g_hat(y) ) / eps                (JVP)

The Arnoldi iteration builds an orthonormal Krylov basis V_r and the upper
Hessenberg matrix H_r = V_r^T J V_r, and the Jacobian is approximated by the
Galerkin reconstruction  J_r = V_r H_r V_r^T  (Eq. 3 of the paper).
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from numpy.linalg import norm

__all__ = ["jvp", "arnoldi", "krylov_jacobians"]


def jvp(f: Callable, y: np.ndarray, v: np.ndarray, eps: float = 1e-6, fy: Optional[np.ndarray] = None) -> np.ndarray:
    """Forward finite-difference Jacobian-vector product."""
    y = np.asarray(y, dtype=float)
    v = np.asarray(v, dtype=float)
    f0 = f(y) if fy is None else fy
    return (f(y + eps * v) - f0) / eps


def arnoldi(f: Callable, y: np.ndarray, m: int, eps: float = 1e-6, rng=None, breakdown_tol: float = 1e-12):
    """Arnoldi iteration with JVPs only.  Returns (V_r, H_r)."""
    rng = np.random.default_rng() if rng is None else rng
    y = np.asarray(y, dtype=float)
    n = y.size
    m = min(m, n)
    V = np.zeros((n, m + 1))
    H = np.zeros((m + 1, m))
    v0 = rng.standard_normal(n)
    V[:, 0] = v0 / norm(v0)
    fy = f(y)
    for j in range(m):
        w = jvp(f, y, V[:, j], eps, fy)  # ~ J(y) v_j
        for i in range(j + 1):  # (modified) Gram-Schmidt
            H[i, j] = np.dot(V[:, i], w)
            w = w - H[i, j] * V[:, i]
        H[j + 1, j] = norm(w)
        if H[j + 1, j] < breakdown_tol:  # invariant subspace found
            return V[:, : j + 1], H[: j + 1, : j + 1]
        V[:, j + 1] = w / H[j + 1, j]
    return V[:, :m], H[:m, :m]


def krylov_jacobians(
    f: Callable,
    Y: np.ndarray,
    r: Optional[int] = None,
    eps: float = 1e-6,
    relative_eps: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """Jacobian estimates J_r = V H V^T at every row of Y -> (T, N, N).

    ``r`` is the Krylov dimension (default N, as in all benchmarks of the paper).
    With ``relative_eps`` the finite-difference step is eps*(1+||y||).
    """
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    T, n = Y.shape
    r = n if r is None else int(r)
    rng = np.random.default_rng(seed)
    out = np.zeros((T, n, n))
    for k in range(T):
        e = eps * (1.0 + norm(Y[k])) if relative_eps else eps
        V, H = arnoldi(f, Y[k], r, e, rng)
        out[k] = V @ H @ V.T
    return out
