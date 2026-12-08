"""
Step 1 - pre-processing of sparse and/or noisy observations (Section 5 of the paper).

* :func:`downsample`            - keep a few equidistant observations (to emulate sparse data)
* :func:`add_noise`             - additive Gaussian noise scaled with the std of every variable
* :func:`savgol_interpolate`    - Savitzky-Golay smoothing (3rd order) + cubic / PCHIP interpolation
* :func:`dmd_augment`           - Hankel (time-delay) DMD reconstruction on a refined time grid
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.signal import savgol_filter

from .model import Dataset

__all__ = ["downsample", "add_noise", "savgol_interpolate", "dmd_augment"]


def downsample(data: Dataset, n_obs: int) -> Dataset:
    """Keep ``n_obs`` equidistant samples (first and last included)."""
    idx = np.unique(np.linspace(0, data.t.size - 1, n_obs).round().astype(int))
    return Dataset(data.t[idx], data.Y[idx], list(data.names), meta={**data.meta, "downsampled": n_obs})


def add_noise(data: Dataset, level: float = 0.05, seed: int = 42, nonnegative: bool = False) -> Dataset:
    """Add Gaussian noise with standard deviation ``level * std(y_i)`` to every variable."""
    rng = np.random.default_rng(seed)
    sigma = level * np.std(data.Y, axis=0, ddof=1)
    Y = data.Y + rng.normal(0.0, 1.0, data.Y.shape) * sigma[None, :]
    if nonnegative:
        Y = np.maximum(Y, 0.0)
    return Dataset(data.t.copy(), Y, list(data.names), meta={**data.meta, "noise": level})


def savgol_interpolate(
    data: Dataset,
    n_fine: int = 1000,
    window_length: int = 11,
    polyorder: int = 3,
    method: str = "cubic",
    nonnegative: bool = False,
) -> Dataset:
    """Savitzky-Golay smoothing followed by interpolation on a uniform fine grid."""
    m = data.t.size
    wl = min(window_length, m - 1 if (m - 1) % 2 == 1 else m - 2)
    wl = max(wl, polyorder + 2 + (polyorder + 2 + 1) % 2)
    if wl % 2 == 0:
        wl += 1
    Ys = np.column_stack([savgol_filter(data.Y[:, j], wl, polyorder, mode="interp") for j in range(data.n)])
    t_fine = np.linspace(data.t[0], data.t[-1], n_fine)
    interp = PchipInterpolator if method.lower() == "pchip" else CubicSpline
    Yf = np.column_stack([interp(data.t, Ys[:, j])(t_fine) for j in range(data.n)])
    if nonnegative:
        Yf = np.maximum(Yf, 0.0)
    return Dataset(t_fine, Yf, list(data.names), meta={**data.meta, "savgol": wl})


def dmd_augment(
    data: Dataset,
    n_fine: int = 1000,
    delays: Optional[int] = None,
    rank: Optional[int] = None,
    energy: float = 1.0 - 1e-10,
) -> Dataset:
    """Reconstruct a dense trajectory with time-delay (Hankel) DMD.

    The (uniformly sampled) observations are stacked in a Hankel matrix with
    ``delays`` rows per variable; exact DMD of that matrix gives modes Phi and
    continuous-time eigenvalues omega = log(mu)/dt, and the state is evaluated
    on a fine grid as  y(t) = [Phi exp(omega t) b]_{first N rows}.
    """
    t, Y = data.t, data.Y
    m, n = Y.shape
    dt = np.diff(t)
    if not np.allclose(dt, dt[0], rtol=1e-6, atol=1e-12):
        # DMD needs a uniform grid: resample the observations (cubic spline, same number of points)
        tu = np.linspace(t[0], t[-1], m)
        Y = np.column_stack([CubicSpline(t, Y[:, j])(tu) for j in range(n)])
        t = tu
    dt = t[1] - t[0]
    q = delays if delays is not None else max(2, min(m // 3, 20))
    cols = m - q + 1
    H = np.vstack([Y[i : i + cols, :].T for i in range(q)])  # (q*n, cols)
    X1, X2 = H[:, :-1], H[:, 1:]
    U, s, Vh = np.linalg.svd(X1, full_matrices=False)
    if rank is None:
        c = np.cumsum(s**2) / np.sum(s**2)
        rank = int(np.searchsorted(c, energy) + 1)
    r = min(rank, s.size)
    U, s, V = U[:, :r], s[:r], Vh[:r, :].conj().T
    Atil = U.conj().T @ X2 @ V / s
    mu, W = np.linalg.eig(Atil)
    Phi = X2 @ V / s @ W
    omega = np.log(mu.astype(complex)) / dt
    b = np.linalg.lstsq(Phi, H[:, 0], rcond=None)[0]
    t_fine = np.linspace(t[0], t[-1], n_fine)
    dyn = np.exp(np.outer(omega, t_fine - t[0])) * b[:, None]
    Yf = np.real(Phi[:n, :] @ dyn).T
    return Dataset(t_fine, Yf, list(data.names), meta={**data.meta, "dmd_rank": r, "dmd_delays": q})
