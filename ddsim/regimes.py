"""
Step 4/5a - from the CSP diagnostics to multiscale regimes.

At every time point the CSP diagnostics give the number M of exhausted fast
modes and, through the CSP pointer, the variable each fast mode points at.
Contiguous time intervals with the same (M, fast-variable set) form a
*regime*.  In each regime the fast variables y_f and the slow variables y_s
are known, and the time points where the M fast modes are exhausted are the
near-manifold samples used for the SIM regression.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .csp import CSPDiagnostics, assign_fast_variables

__all__ = ["Regime", "detect_regimes", "regimes_from_user"]


@dataclass
class Regime:
    index: int
    fast: List[str]  # fast variables (one per exhausted mode, mode order)
    slow: List[str]
    M: int  # number of exhausted modes
    window: Tuple[int, int]  # [start, end] indices (inclusive) of the regime on the time grid
    sample_mask: np.ndarray  # near-manifold samples used for the SIM regression
    t_window: Tuple[float, float] = (np.nan, np.nan)
    pointer_mean: Optional[np.ndarray] = None  # (M, N) mean |Po| of the fast modes in the regime
    source: str = "csp"

    @property
    def n_samples(self) -> int:
        return int(np.count_nonzero(self.sample_mask))

    def describe(self, unit: str = "") -> str:
        u = f" {unit}" if unit else ""
        how = {"csp-amplitude": "", "csp-gap": " (time-scale-gap criterion)", "user": " (user window)"}.get(self.source, "")
        return (f"Regime {self.index + 1}: t in [{self.t_window[0]:.4g}, {self.t_window[1]:.4g}]{u}, "
                f"M = {self.M} fast mode(s){how}, fast = {self.fast}, slow = {self.slow}, "
                f"{self.n_samples} near-manifold samples")


def _mode_filter(labels: list, width: int) -> list:
    """Majority filter that removes isolated label flips."""
    if width <= 1:
        return list(labels)
    h = width // 2
    out = []
    T = len(labels)
    for k in range(T):
        win = labels[max(0, k - h) : min(T, k + h + 1)]
        vals, counts = {}, {}
        for v in win:
            counts[v] = counts.get(v, 0) + 1
        best = max(counts.items(), key=lambda kv: (kv[1], kv[0] == labels[k]))[0]
        out.append(best)
    return out


def point_labels(diag: CSPDiagnostics, names: Sequence[str], criterion: str = "amplitude") -> list:
    """(M, fast set) at every time point; None where no mode is exhausted."""
    Ms = diag.M if criterion == "amplitude" else diag.M_gap
    labels = []
    for k in range(diag.t.size):
        M = int(Ms[k])
        if M == 0:
            labels.append(None)
            continue
        fast_idx = assign_fast_variables(diag.pointer[k, :M, :])
        labels.append((M, tuple(sorted(fast_idx))))
    return labels


def detect_regimes(
    diag: CSPDiagnostics,
    names: Sequence[str],
    min_fraction: float = 0.05,
    smooth: Optional[int] = None,
    merge_gap_fraction: float = 0.1,
    criterion: str = "auto",
    min_coverage: float = 0.25,
    n_relax: float = 5.0,
) -> List[Regime]:
    """Split the trajectory into regimes with a constant fast/slow partition.

    Parameters
    ----------
    criterion : "amplitude" - fast modes counted with the CSP exhaustion criterion
        (amplitudes); "gap" - fast modes counted from the largest time-scale gap
        (more robust to noise, all points of a regime are used as samples);
        "auto" - amplitude, falling back to gap when the near-manifold samples
        found by the amplitude criterion cover less than ``min_coverage`` of the data.
    n_relax : with the gap criterion, samples closer than n_relax fast time scales to
        the start of a regime (the fast transient) are not used for the SIM regression.
    min_fraction : regimes shorter than this fraction of the time grid are discarded.
    smooth : width of the majority filter applied to the point labels (default T/100).
    merge_gap_fraction : two pieces with the same label separated by a shorter gap are merged.
    """
    if criterion == "auto":
        regs = detect_regimes(diag, names, min_fraction, smooth, merge_gap_fraction, "amplitude", n_relax=n_relax)
        cover = sum(r.n_samples for r in regs) / diag.t.size
        if cover >= min_coverage or diag.M_gap is None:
            return regs
        regs_g = detect_regimes(diag, names, min_fraction, smooth, merge_gap_fraction, "gap", n_relax=n_relax)
        return regs_g if sum(r.n_samples for r in regs_g) > sum(r.n_samples for r in regs) else regs
    T = diag.t.size
    raw = point_labels(diag, names, criterion)
    width = smooth if smooth is not None else max(3, (T // 100) | 1)
    lab = _mode_filter(raw, width)

    # contiguous segments
    segs = []
    s = 0
    for k in range(1, T + 1):
        if k == T or lab[k] != lab[s]:
            segs.append([lab[s], s, k - 1])
            s = k
    segs = [g for g in segs if g[0] is not None]

    # merge same-label pieces separated by short gaps
    merged = []
    for g in segs:
        if merged and merged[-1][0] == g[0] and (g[1] - merged[-1][2]) <= merge_gap_fraction * T:
            merged[-1][2] = g[2]
        else:
            merged.append(g)
    merged = [g for g in merged if (g[2] - g[1] + 1) >= min_fraction * T]

    regimes = []
    for i, (label, a, b) in enumerate(merged):
        M, fast_set = label
        mask = np.zeros(T, dtype=bool)
        idx = np.arange(a, b + 1)
        mask[idx] = [raw[k] == label for k in idx]
        if criterion == "gap":  # skip the fast transient: n_relax fast time scales after the start
            tau_M = diag.timescales[idx, M - 1]
            mask[idx] &= (diag.t[idx] - diag.t[a]) >= n_relax * tau_M
        Pm = np.abs(diag.pointer[mask, :M, :]).mean(axis=0) if mask.any() else None
        order = assign_fast_variables(Pm) if Pm is not None else list(fast_set)
        fast = [names[j] for j in order]
        slow = [n for n in names if n not in fast]
        regimes.append(Regime(i, fast, slow, M, (a, b), mask, (diag.t[a], diag.t[b]), Pm,
                              "csp-amplitude" if criterion == "amplitude" else "csp-gap"))
    return regimes


def regimes_from_user(
    spec: Sequence[dict],
    t: np.ndarray,
    names: Sequence[str],
    diag: Optional[CSPDiagnostics] = None,
) -> List[Regime]:
    """Build regimes from a user specification.

    Every entry of ``spec`` is a dict with
      * ``t_window``: (t_start, t_end) - required
      * ``fast``: list of fast variable names - optional; if omitted, the
        CSP pointer of the ``M`` fastest modes (``M`` = ``n_fast`` or the most
        frequent value of the CSP M in the window) chooses them
      * ``samples``: "csp" (default, points where the fast modes are exhausted)
        or "all" (every point of the window)
    """
    regimes = []
    for i, r in enumerate(spec):
        t0, t1 = r["t_window"]
        win = (t >= t0) & (t <= t1)
        idx = np.flatnonzero(win)
        if idx.size < 5:
            raise ValueError(f"regime {i + 1}: fewer than 5 data points in t_window={r['t_window']}")
        a, b = int(idx[0]), int(idx[-1])
        fast = r.get("fast")
        if fast is None:
            if diag is None:
                raise ValueError("give the fast variables of every regime when no CSP diagnostics are available")
            Mw = diag.M[win]
            M = int(r.get("n_fast", np.bincount(Mw[Mw > 0]).argmax() if np.any(Mw > 0) else 1))
            Pm = np.abs(diag.pointer[win, :M, :]).mean(axis=0)
            fast = [names[j] for j in assign_fast_variables(Pm)]
        fast = list(fast)
        M = len(fast)
        mode = r.get("samples", "csp")
        mask = win.copy()
        if mode == "csp" and diag is not None:
            ok = diag.M >= M
            if np.count_nonzero(ok & win) >= max(5, 0.2 * idx.size):
                mask = ok & win
        Pm = np.abs(diag.pointer[win, :M, :]).mean(axis=0) if diag is not None else None
        slow = [n for n in names if n not in fast]
        regimes.append(Regime(i, fast, slow, M, (a, b), mask, (t[a], t[b]), Pm, "user"))
    return regimes
