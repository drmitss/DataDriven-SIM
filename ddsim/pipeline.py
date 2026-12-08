"""
The complete framework (Algorithm 1 of the paper) for a user model or data set.

    from ddsim import run_framework
    from ddsim.models import biofilm
    res = run_framework(biofilm.MODEL, config=biofilm.CONFIG)

Steps
-----
[1] (optional) pre-processing of sparse / noisy data: DMD or Savitzky-Golay
[2] SINDy surrogate  g_hat(y)
[3] Krylov-Arnoldi Jacobian  J_r(y(t_k))
[4] CSP diagnostics (time scales, amplitudes, pointers) -> regimes, fast/slow variables
[5] near-manifold samples -> regression of the SIM  y_f = h*(y_s)
[6] weak SINDy reduced model on the learned SIM

When the model equations are known, the same quantities are computed from the
exact Jacobian and the data-driven SIM / reduced model are scored against the
analytical ones (QSSA SIM, exact-Jacobian CSP SIM, user SIM, QSSA reduced model)
with the MSE / RMSE, as in the tables of the paper.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import sympy as smp

from . import plotting as P
from .csp import CSPDiagnostics, csp_sweep
from .krylov import krylov_jacobians
from .model import Dataset, Model
from .preprocessing import add_noise, dmd_augment, downsample, savgol_interpolate
from .reduced import ReducedModel, identify_reduced_model, integrate_reduced
from .reference import ReferenceSIM, csp_sim, qssa_reduced_rhs, qssa_sim, user_sim
from .regimes import Regime, detect_regimes, regimes_from_user
from .sim import SIMMap, fit_sim
from .surrogate import Surrogate, fit_surrogate

__all__ = ["Config", "RegimeResult", "Results", "run_framework"]


# ---------------------------------------------------------------------------
@dataclass
class Config:
    # [1] pre-processing (None = use the data as they are)
    preprocess: Optional[dict] = None  # {"kind": "dmd"|"savgol", "n_obs": 100, "noise": 0.05, "n_fine": 1000, ...}
    # [2] SINDy surrogate
    surrogate_degree: int = 2  # maximum polynomial degree of the library
    surrogate_degree_sweep: bool = True  # also try the lower degrees
    surrogate_optimizer: str = "sr3"  # "sr3" | "stlsq"
    surrogate_thresholds: Sequence[float] = (1e-4, 1e-3, 5e-3, 1e-2, 2e-2, 3e-2, 4e-2, 5e-2)
    surrogate_threshold: Optional[float] = None  # fix the threshold (skip the sweep)
    surrogate_ensemble: bool = False
    # [3] Krylov-Arnoldi
    krylov_dim: Optional[int] = None  # r (default N)
    krylov_eps: float = 1e-6
    seed: int = 0
    # [4] CSP diagnostics and regimes
    csp_rtol: float = 1e-2
    csp_atol: float = 1e-3  # relative to max|y_i|
    max_fast: Optional[int] = None
    regimes: Optional[List[dict]] = None  # user-defined regimes (see regimes.regimes_from_user)
    regime_criterion: str = "auto"  # "auto" | "amplitude" | "gap"
    min_regime_fraction: float = 0.05
    regime_smoothing: Optional[int] = None
    # [5] SIM regression
    sim_backend: str = "auto"  # "auto" | "pysr" | "rational" | "polynomial"
    sim_accuracy_tol: float = 1e-3
    sim_max_num_degree: int = 3
    sim_max_den_degree: int = 2
    pysr_kwargs: dict = field(default_factory=dict)
    # [6] weak SINDy reduced model
    reduced_library: str = "auto"  # "auto" | "polynomial" | "augmented"
    reduced_degree: int = 2
    reduced_thresholds: Sequence[float] = (1e-4, 1e-3, 3e-3, 1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.3, 0.5)
    reduced_test_points: Optional[int] = None
    reduced_K: int = 400
    reduced_accuracy_tol: float = 1e-2
    reduced_extra_terms: Optional[Sequence[str]] = None  # extra library terms in the slow variables
    # references (need the model equations)
    references: Sequence[str] = ("analytical", "csp", "qssa")
    # outputs
    outdir: str = "results"
    make_figures: bool = True
    figure_formats: Sequence[str] = ("pdf", "png")
    usetex: Union[str, bool] = "auto"
    reference_grid: int = 40
    verbose: bool = True

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "Config":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown configuration keys: {sorted(unknown)}")
        return cls(**d)


@dataclass
class RegimeResult:
    regime: Regime
    sims: Dict[str, SIMMap]
    references: List[ReferenceSIM]
    sim_errors: List[dict]  # rows: fast, reference, MSE, RMSE
    reduced: Optional[ReducedModel] = None
    analytical_reduced: Optional[List[str]] = None
    t_window: Optional[np.ndarray] = None
    traj_pred: Optional[np.ndarray] = None  # (T_w, N) data-driven reduced model + learned SIM
    traj_act: Optional[np.ndarray] = None  # (T_w, N) analytical reduced model + reference SIM
    traj_errors: List[dict] = field(default_factory=list)


@dataclass
class Results:
    name: str
    data: Dataset
    data_full: Optional[Dataset]
    surrogate: Surrogate
    diagnostics: CSPDiagnostics
    diagnostics_exact: Optional[CSPDiagnostics]
    regimes: List[RegimeResult]
    outdir: str
    figures: List[str] = field(default_factory=list)
    runtime: float = 0.0

    def summary(self) -> str:
        with open(os.path.join(self.outdir, "summary.md")) as fh:
            return fh.read()


# ---------------------------------------------------------------------------
def _log(cfg: Config, *a):
    if cfg.verbose:
        print(*a, flush=True)


def _mse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return np.nan, np.nan
    m = float(np.mean((a[ok] - b[ok]) ** 2))
    return m, float(np.sqrt(m))


def _preprocess(data: Dataset, spec: dict, cfg: Config):
    kind = spec.get("kind", "savgol").lower()
    obs = data
    if spec.get("n_obs"):
        obs = downsample(obs, int(spec["n_obs"]))
    if spec.get("noise"):
        obs = add_noise(obs, float(spec["noise"]), seed=int(spec.get("seed", 42)),
                        nonnegative=bool(spec.get("nonnegative", False)))
    n_fine = int(spec.get("n_fine", data.t.size))
    if kind == "dmd":
        used = dmd_augment(obs, n_fine, delays=spec.get("delays"), rank=spec.get("rank"))
    elif kind == "savgol":
        used = savgol_interpolate(obs, n_fine, window_length=int(spec.get("window_length", 11)),
                                  polyorder=int(spec.get("polyorder", 3)), method=spec.get("method", "cubic"),
                                  nonnegative=bool(spec.get("nonnegative", False)))
    elif kind == "none":
        used = obs
    else:
        raise ValueError(f"unknown pre-processing '{kind}'")
    _log(cfg, f"  pre-processing: {obs.t.size} observations -> {kind} -> {used.t.size} points")
    return obs, used


def _extra_terms(spec, r: Regime):
    """Extra library terms: a list (all regimes) or a list of lists (one per regime).
    Terms that use variables which are not slow in the regime are dropped."""
    if not spec:
        return None
    terms = spec[min(r.index, len(spec) - 1)] if isinstance(spec[0], (list, tuple)) else spec
    ok = []
    for e in terms:
        syms = {str(x) for x in smp.sympify(e, locals={v: smp.Symbol(v) for v in r.slow + r.fast}).free_symbols}
        if syms <= set(r.slow):
            ok.append(e)
    return ok or None


def _fmt(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.3e}"


# ---------------------------------------------------------------------------
def run_framework(
    model: Optional[Model] = None,
    data: Optional[Dataset] = None,
    config: Optional[Union[Config, dict]] = None,
    name: Optional[str] = None,
    latex_names: Optional[Sequence[str]] = None,
    time_unit: Optional[str] = None,
    concentration_label: Optional[str] = None,
) -> Results:
    """Run the data-driven SIM / reduced-model framework.

    Give a :class:`Model` (its simulation is used as data and its equations as
    reference), a :class:`Dataset` (pure data-driven run, no reference), or both.
    """
    t_start = time.time()
    cfg = config if isinstance(config, Config) else Config.from_dict(config)
    if model is None and data is None:
        raise ValueError("give a model and/or a data set")
    name = name or (model.name if model is not None else "data")
    latex = list(latex_names or (model.latex_names if model is not None else data.names))
    unit = time_unit if time_unit is not None else (model.time_unit if model is not None else "")
    ylab = concentration_label or (model.concentration_label if model is not None else "State")
    outdir = os.path.join(cfg.outdir, name)
    figdir = os.path.join(outdir, "figures")
    os.makedirs(figdir, exist_ok=True)
    fmts = list(cfg.figure_formats)
    if cfg.make_figures:
        P.set_style(cfg.usetex)

    # ------------------------------------------------------------------ data
    _log(cfg, f"\n=== Data-driven SIM framework: '{name}' ===")
    if data is None:
        _log(cfg, "[0] simulating the full model (reference data)")
        data = model.simulate()
    data_full = data
    obs = None
    if cfg.preprocess:
        _log(cfg, "[1] pre-processing of sparse/noisy observations")
        obs, data = _preprocess(data_full, cfg.preprocess, cfg)
    names = list(data.names)
    N = len(names)
    t, Y = data.t, data.Y
    figures = []

    # ------------------------------------------------------------ surrogate
    _log(cfg, f"[2] SINDy surrogate (degree {cfg.surrogate_degree}, {cfg.surrogate_optimizer.upper()} threshold sweep)")
    sur = fit_surrogate(t, Y, names, degree=cfg.surrogate_degree, thresholds=cfg.surrogate_thresholds,
                        optimizer=cfg.surrogate_optimizer, ensemble=cfg.surrogate_ensemble,
                        threshold=cfg.surrogate_threshold, degree_sweep=cfg.surrogate_degree_sweep,
                        seed=cfg.seed, verbose=cfg.verbose)
    G = sur.F(Y)

    # ------------------------------------------------------------ Jacobian
    _log(cfg, f"[3] Krylov-Arnoldi Jacobians (r = {cfg.krylov_dim or N}) at {t.size} points")
    Jr = krylov_jacobians(sur.f, Y, r=cfg.krylov_dim, eps=cfg.krylov_eps, seed=cfg.seed)

    # ------------------------------------------------------------ CSP
    _log(cfg, "[4] CSP diagnostics")
    diag = csp_sweep(t, Y, G, Jr, rtol=cfg.csp_rtol, atol=cfg.csp_atol, max_fast=cfg.max_fast, label="krylov")
    diag_ex = None
    if model is not None:
        diag_ex = csp_sweep(t, Y, model.g(Y), model.jacobians(Y), rtol=cfg.csp_rtol, atol=cfg.csp_atol,
                            max_fast=cfg.max_fast, label="exact")
    if cfg.regimes:
        regimes = regimes_from_user(cfg.regimes, t, names, diag)
    else:
        regimes = detect_regimes(diag, names, cfg.min_regime_fraction, cfg.regime_smoothing,
                                 criterion=cfg.regime_criterion)
    if not regimes:
        _log(cfg, "  no time-scale separation with exhausted fast modes was found (try larger csp_rtol/csp_atol "
                  "or define the regimes in the configuration)")
    for r in regimes:
        _log(cfg, "  " + r.describe(unit))

    # ------------------------------------------------------------ SIM + reduced
    results = []
    for r in regimes:
        si = [names.index(v) for v in r.slow]
        fi = [names.index(v) for v in r.fast]
        mask = r.sample_mask
        Ys_s, Yf_s = Y[mask][:, si], Y[mask][:, fi]
        a, b = r.window
        tw, Yw = t[a : b + 1], Y[a : b + 1]
        Ysw, Yfw = Yw[:, si], Yw[:, fi]

        _log(cfg, f"[5] Regime {r.index + 1}: SIM regression ({cfg.sim_backend}) on {r.n_samples} samples")
        sims = {}
        for j, v in enumerate(r.fast):
            sims[v] = fit_sim(Ys_s, Yf_s[:, j], r.slow, v, backend=cfg.sim_backend, pysr_kwargs=cfg.pysr_kwargs,
                              max_num_degree=cfg.sim_max_num_degree, max_den_degree=cfg.sim_max_den_degree,
                              accuracy_tol=cfg.sim_accuracy_tol, verbose=cfg.verbose)
            _log(cfg, f"  {v} = {sims[v].pretty()}")
        H = np.column_stack([sims[v](Ysw) for v in r.fast])  # learned SIM along the window

        # references
        refs: List[ReferenceSIM] = []
        if model is not None:
            if "analytical" in cfg.references and model.reference_sim:
                spec = model.reference_sim[min(r.index, len(model.reference_sim) - 1)]
                u = user_sim(model, spec, r.fast, r.slow)
                if u is not None:
                    refs.append(u)
            if "csp" in cfg.references:
                refs.append(csp_sim(model, r.fast, r.slow, r.M))
            if "qssa" in cfg.references:
                refs.append(qssa_sim(model, r.fast, r.slow, Ys_s, Yf_s))

        sim_err = []
        ref_vals = {}
        for ref in refs:
            Rv = ref(Ysw, Yfw)
            ref_vals[ref.name] = Rv
            for j, v in enumerate(r.fast):
                m_, r_ = _mse(H[:, j], Rv[:, j])
                sim_err.append({"fast": v, "reference": f"{ref.name} SIM", "MSE": m_, "RMSE": r_})
        for j, v in enumerate(r.fast):
            m_, r_ = _mse(sims[v](Ys_s), Yf_s[:, j])
            sim_err.append({"fast": v, "reference": "data (near-manifold samples)", "MSE": m_, "RMSE": r_})

        # reduced model
        _log(cfg, f"[6] Regime {r.index + 1}: weak SINDy reduced model for {r.slow}")
        sim_exprs = {v: sims[v].expr for v in r.fast}
        red = identify_reduced_model(tw, Ysw, r.slow, sim_exprs, library=cfg.reduced_library,
                                     degree=cfg.reduced_degree, thresholds=cfg.reduced_thresholds,
                                     n_points=cfg.reduced_test_points, K=cfg.reduced_K,
                                     accuracy_tol=cfg.reduced_accuracy_tol,
                                     extra_terms=_extra_terms(cfg.reduced_extra_terms, r), verbose=cfg.verbose)
        for e in red.equations():
            _log(cfg, "  " + e)
        ys0 = Ysw[0]
        Ys_pred = integrate_reduced(red.rhs, tw, ys0)
        traj_pred = None
        if Ys_pred is not None:
            traj_pred = np.zeros((tw.size, N))
            traj_pred[:, si] = Ys_pred
            traj_pred[:, fi] = np.column_stack([sims[v](Ys_pred) for v in r.fast])

        # analytical reduced model (QSSA) and trajectories
        an_red, traj_act = None, None
        traj_err = []
        if model is not None:
            q = next((x for x in refs if x.name == "QSSA"), None) or qssa_sim(model, r.fast, r.slow, Ys_s, Yf_s)
            rhs_q, ex_q = qssa_reduced_rhs(model, q)
            if ex_q is not None:
                an_red = [f"d{s}/dt = {smp.N(e, 4)}" for s, e in zip(r.slow, ex_q)]
            Ys_act = integrate_reduced(rhs_q, tw, ys0)
            fast_ref = next((x for x in refs if x.name == "analytical"), None) or q
            if Ys_act is not None:
                traj_act = np.zeros((tw.size, N))
                traj_act[:, si] = Ys_act
                traj_act[:, fi] = fast_ref(Ys_act, Yfw)
            if traj_pred is not None and traj_act is not None:
                for i, v in enumerate(names):
                    m_, r_ = _mse(traj_pred[:, i], traj_act[:, i])
                    traj_err.append({"variable": v, "type": "fast" if i in fi else "slow",
                                     "versus": "analytical reduced model", "MSE": m_, "RMSE": r_})
        if traj_pred is not None:
            for i, v in enumerate(names):
                m_, r_ = _mse(traj_pred[:, i], Yw[:, i])
                traj_err.append({"variable": v, "type": "fast" if i in fi else "slow",
                                 "versus": "full model / data", "MSE": m_, "RMSE": r_})

        results.append(RegimeResult(r, sims, refs, sim_err, red, an_red, tw, traj_pred, traj_act, traj_err))

    res = Results(name, data, data_full if cfg.preprocess else None, sur, diag, diag_ex, results, outdir)

    # ------------------------------------------------------------ outputs
    _write_diagnostics(res, outdir)
    if cfg.make_figures:
        _log(cfg, "[7] figures")
        res.figures = _make_figures(res, model, obs, latex, unit, ylab, figdir, fmts, cfg)
    res.runtime = time.time() - t_start
    _write_summary(res, model, cfg, unit)
    _log(cfg, f"Done in {res.runtime:.1f} s. Results in '{outdir}'.")
    return res


# ---------------------------------------------------------------------------
def _write_diagnostics(res: Results, outdir: str):
    """Text files with the CSP diagnostics (as CSPmodule write_* functions)."""
    import pandas as pd

    dd = os.path.join(outdir, "diagnostics")
    os.makedirs(dd, exist_ok=True)
    for diag in (res.diagnostics, res.diagnostics_exact):
        if diag is None:
            continue
        sfx = diag.label
        N = diag.timescales.shape[1]
        df = pd.DataFrame(diag.timescales, columns=[f"tau_{i + 1}" for i in range(N)])
        df.insert(0, "t", diag.t)
        df["M"] = diag.M
        df.to_csv(os.path.join(dd, f"timescales_{sfx}.txt"), sep="\t", float_format="%.8e", index=False)
        df = pd.DataFrame(diag.amplitudes, columns=[f"f{i + 1}" for i in range(N)])
        df.insert(0, "t", diag.t)
        df.to_csv(os.path.join(dd, f"amplitudes_{sfx}.txt"), sep="\t", float_format="%.8e", index=False)
        for m in range(N):
            df = pd.DataFrame(diag.pointer[:, m, :], columns=res.data.names)
            df.insert(0, "t", diag.t)
            df.to_csv(os.path.join(dd, f"pointer_mode{m + 1}_{sfx}.txt"), sep="\t", float_format="%.8e", index=False)
    res.data.to_csv(os.path.join(outdir, "data_used.csv"))
    for rr in res.regimes:
        if rr.traj_pred is not None:
            Dataset(rr.t_window, rr.traj_pred, res.data.names).to_csv(
                os.path.join(outdir, f"reduced_trajectory_regime{rr.regime.index + 1}.csv"))


def _exhausted_modes(res: Results) -> set:
    M = max([rr.regime.M for rr in res.regimes], default=0)
    return set(range(M))


def _make_figures(res, model, obs, latex, unit, ylab, figdir, fmts, cfg) -> List[str]:
    name = res.name
    figs = []
    data = res.data
    ex = _exhausted_modes(res)
    nmodes_po = max(1, len(ex))
    try:
        # trajectories
        base = res.data_full if res.data_full is not None else data
        figs += P.plot_trajectories(base.t, base.Y, latex, unit, ylab, figdir, f"trajectories_{name}", fmts)
        if obs is not None:
            figs += P.plot_trajectories(data.t, data.Y, latex, unit, ylab, figdir, f"trajectories_used_{name}",
                                        fmts, Y_obs=obs.Y, t_obs=obs.t)
        # CSP diagnostics
        for d, sfx in ((res.diagnostics_exact, ""), (res.diagnostics, "_Krylov")):
            if d is None:
                continue
            figs += P.plot_timescales(d.t, d.timescales, ex, unit, figdir, f"timescales_{name}{sfx}", fmts)
            figs += P.plot_amplitudes(d.t, d.amplitudes, ex, unit, figdir, f"amplitudes_{name}{sfx}", fmts)
            for m in range(nmodes_po):
                figs += P.plot_pointer(d.t, d.pointer, m, latex, unit, figdir, f"Pointer_{m + 1}_{name}{sfx}", fmts)
        figs += P.plot_csp_panel(res.diagnostics_exact, res.diagnostics, ex, nmodes_po, latex, unit, figdir,
                                 f"csp_diagnostics_{name}", fmts)
    except Exception as exc:  # keep going: figures are not essential
        print(f"  (figure error: {exc})")

    for rr in res.regimes:
        r = rr.regime
        tag = f"{name}_regime{r.index + 1}" if len(res.regimes) > 1 else name
        try:
            figs += _sim_figures(res, rr, model, latex, unit, ylab, figdir, fmts, tag, cfg)
        except Exception as exc:
            print(f"  (SIM figure error, regime {r.index + 1}: {exc})")
    return figs


def _best_ref(rr: RegimeResult):
    for nm in ("analytical", "CSP (exact Jacobian)", "QSSA"):
        for ref in rr.references:
            if ref.name == nm:
                return ref
    return None


def _sim_figures(res, rr, model, latex, unit, ylab, figdir, fmts, tag, cfg):
    figs = []
    names = res.data.names
    r = rr.regime
    a, b = r.window
    tw, Yw = res.data.t[a : b + 1], res.data.Y[a : b + 1]
    si = [names.index(v) for v in r.slow]
    fi = [names.index(v) for v in r.fast]
    ref = _best_ref(rr)
    ref_label = {"analytical": "Analytical", "CSP (exact Jacobian)": "CSP", "QSSA": "QSSA"}.get(ref.name) if ref else None
    H = np.column_stack([rr.sims[v](Yw[:, si]) for v in r.fast])
    R = ref(Yw[:, si], Yw[:, fi]) if ref is not None else None

    # full-system comparison (slow from data, fast on SIMs)
    figs += P.plot_full_comparison(tw, Yw, latex, fi, R if R is not None else Yw[:, fi], H, unit, ylab, figdir,
                                   f"full_systems_comparison_{tag}", fmts)
    # reduced-system comparison
    if rr.traj_pred is not None:
        act = rr.traj_act if rr.traj_act is not None else Yw
        figs += P.plot_reduced_comparison(tw, act, tw, rr.traj_pred, latex, unit, ylab, figdir,
                                          f"reduced_systems_comparison_{tag}", fmts)

    lx = lambda i: f"${latex[i]}$"
    if len(si) == 2 and len(fi) == 1:
        Ys_all = Yw[:, si]
        lo, hi = Ys_all.min(axis=0), Ys_all.max(axis=0)
        pad = 0.15 * (hi - lo + 1e-12)
        n = cfg.reference_grid
        gx, gy = np.meshgrid(np.linspace(lo[0] - pad[0], hi[0] + pad[0], n), np.linspace(lo[1] - pad[1], hi[1] + pad[1], n))
        grid = np.column_stack([gx.ravel(), gy.ravel()])
        Zp = rr.sims[r.fast[0]](grid).reshape(gx.shape)
        Zr = None
        if ref is not None:
            guess = np.full((grid.shape[0], 1), np.median(Yw[:, fi[0]]))
            Zr = ref(grid, guess)[:, 0].reshape(gx.shape)
        zlo = min(np.nanmin(Zp), np.nanmin(Zr) if Zr is not None else np.inf)
        zhi = max(np.nanmax(Zp), np.nanmax(Zr) if Zr is not None else -np.inf)
        lims = ((gx.min(), gx.max()), (gy.min(), gy.max()), (zlo, zhi))
        labels = (lx(si[0]), lx(si[1]), lx(fi[0]))
        # full-system solutions on the SIMs (notebook cell 26)
        tr_ref = (Yw[:, si[0]], Yw[:, si[1]], R[:, 0]) if R is not None else None
        tr_pred = (Yw[:, si[0]], Yw[:, si[1]], H[:, 0])
        figs += P.plot_sim_surface(gx, gy, Zr, Zp, tr_ref, tr_pred, labels, ref_label, figdir,
                                   f"SIM_full_system_solutions_{tag}", fmts, lims,
                                   (f"Solution on {ref_label.lower() if ref_label else 'reference'} SIM",
                                    "Solution on identified SIM"))
        # reduced-system solutions on the SIMs (notebook cell 36)
        if rr.traj_pred is not None:
            act = rr.traj_act if rr.traj_act is not None else Yw
            tr_ref = (act[:, si[0]], act[:, si[1]], act[:, fi[0]])
            tr_pred = (rr.traj_pred[:, si[0]], rr.traj_pred[:, si[1]], rr.traj_pred[:, fi[0]])
            figs += P.plot_sim_surface(gx, gy, Zr, Zp, tr_ref, tr_pred, labels, ref_label, figdir,
                                       f"SIM_reduced_system_solutions_{tag}", fmts, lims, ("Actual", "Predicted"))
    elif len(si) == 1 and len(fi) == 1:
        xs = Yw[:, si[0]]
        order = np.argsort(xs)
        xl = xs[order]
        yr = R[order, 0] if R is not None else None
        figs += P.plot_sim_curve(res.data.Y[r.sample_mask][:, si[0]], res.data.Y[r.sample_mask][:, fi[0]], xl, yr,
                                 H[order, 0], lx(si[0]), lx(fi[0]), ref_label, figdir, f"SIM_{tag}", fmts)
    for j, v in enumerate(r.fast):
        figs += P.plot_sim_timeseries(tw, R[:, j] if R is not None else Yw[:, fi[j]], H[:, j], latex[fi[j]], unit,
                                      ref_label or "Data", figdir, f"SIM_{v}_{tag}", fmts)
    return figs


# ---------------------------------------------------------------------------
def _write_summary(res: Results, model: Optional[Model], cfg: Config, unit: str):
    L = []
    L.append(f"# Data-driven SIM identification: `{res.name}`\n")
    if model is not None:
        L.append("## Model\n")
        L.append("```")
        for v, e in zip(model.variables, model.g_sym_param):
            L.append(f"d{v}/dt = {e}")
        L.append("```")
        if model.parameters:
            L.append("Parameters: " + ", ".join(f"{k} = {v:g}" for k, v in model.parameters.items()) + "\n")
        if model.y0 is not None:
            L.append("Initial condition: " + ", ".join(f"{v}(0) = {x:g}" for v, x in zip(model.variables, model.y0)) + "\n")
    d = res.data
    L.append(f"Data used: {d.t.size} points, t in [{d.t[0]:g}, {d.t[-1]:g}] {unit}"
             + (f"; pre-processing: {cfg.preprocess}" if cfg.preprocess else "") + "\n")

    s = res.surrogate
    L.append("## Step 2 - SINDy surrogate\n")
    L.append(f"Optimizer {s.optimizer.upper()}, library degree {s.degree}, threshold {s.threshold:g}, {s.n_terms} terms.\n")
    L.append("```")
    L += s.equations()
    L.append("```\n")

    L.append("## Step 4 - CSP diagnostics and regimes\n")
    if not res.regimes:
        L.append("No regime with exhausted fast modes was detected.\n")
    for rr in res.regimes:
        L.append("- " + rr.regime.describe(unit))
    L.append("")

    for rr in res.regimes:
        r = rr.regime
        L.append(f"## Regime {r.index + 1}: t in [{r.t_window[0]:.4g}, {r.t_window[1]:.4g}] {unit}\n")
        L.append(f"Fast variables: {', '.join(r.fast)}; slow variables: {', '.join(r.slow)}.\n")
        L.append("### Step 5 - Slow invariant manifold\n")
        L.append("| | expression |\n|---|---|")
        for v, h in rr.sims.items():
            L.append(f"| identified ({h.backend}) | `{v} = {h.pretty()}` |")
        for ref in rr.references:
            for v, e in ref.pretty().items():
                L.append(f"| {ref.name} | `{v} = {e}` |")
        L.append("\nErrors of the fast variables (identified SIM vs reference, along the data in the regime):\n")
        L.append("| fast variable | reference | MSE | RMSE |\n|---|---|---|---|")
        for row in rr.sim_errors:
            L.append(f"| {row['fast']} | {row['reference']} | {_fmt(row['MSE'])} | {_fmt(row['RMSE'])} |")
        L.append("\n### Step 6 - Reduced model\n")
        L.append("| analytical reduced model (QSSA) | identified model (weak SINDy) |\n|---|---|")
        ide = rr.reduced.equations() if rr.reduced else []
        ana = rr.analytical_reduced or []
        for k in range(max(len(ide), len(ana))):
            a_ = f"`{ana[k]}`" if k < len(ana) else ""
            i_ = f"`{ide[k]}`" if k < len(ide) else ""
            L.append(f"| {a_} | {i_} |")
        if rr.reduced is not None:
            L.append(f"\nWeak SINDy library: `{rr.reduced.library}` (degree {rr.reduced.degree}), threshold {rr.reduced.threshold:g}, "
                     f"{rr.reduced.n_terms} terms.")
            if rr.reduced.library == "augmented":
                L.append(f"Fast variables in the identified model stand for the identified SIM "
                         f"({', '.join(f'{v} = h*_{v}({chr(44).join(r.slow)})' for v in r.fast)}). "
                         "Expanded in the slow variables:\n")
                L.append("```")
                for sv, e in zip(r.slow, rr.reduced.expressions(4, expand_sim=True)):
                    L.append(f"d{sv}/dt = {smp.N(smp.expand(e) if not e.has(smp.Pow) or e.is_polynomial() else e, 4)}")
                L.append("```")
            L.append("")
        if rr.traj_errors:
            L.append("Trajectory errors of the data-driven reduced model (fast variables from the identified SIM):\n")
            L.append("| variable | type | versus | MSE | RMSE |\n|---|---|---|---|---|")
            for row in rr.traj_errors:
                L.append(f"| {row['variable']} | {row['type']} | {row['versus']} | {_fmt(row['MSE'])} | {_fmt(row['RMSE'])} |")
        L.append("")
    if res.figures:
        L.append("## Figures\n")
        for f in res.figures:
            if f.endswith(".png"):
                L.append(f"- `{os.path.relpath(f, res.outdir)}`")
    L.append(f"\nRun time: {res.runtime:.1f} s\n")
    with open(os.path.join(res.outdir, "summary.md"), "w") as fh:
        fh.write("\n".join(L))

    js = {
        "name": res.name,
        "surrogate": {"degree": s.degree, "threshold": s.threshold, "optimizer": s.optimizer, "equations": s.equations()},
        "regimes": [],
    }
    for rr in res.regimes:
        r = rr.regime
        js["regimes"].append({
            "t_window": [float(r.t_window[0]), float(r.t_window[1])],
            "fast": r.fast, "slow": r.slow, "M": r.M, "n_samples": r.n_samples,
            "sim": {v: h.pretty(8) for v, h in rr.sims.items()},
            "references": {ref.name: ref.pretty(8) for ref in rr.references},
            "sim_errors": rr.sim_errors,
            "reduced_model": rr.reduced.equations(6) if rr.reduced else None,
            "reduced_model_expanded": rr.reduced.equations(6, expand_sim=True) if rr.reduced else None,
            "analytical_reduced_model": rr.analytical_reduced,
            "trajectory_errors": rr.traj_errors,
        })
    with open(os.path.join(res.outdir, "summary.json"), "w") as fh:
        json.dump(js, fh, indent=2, default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else str(o))
