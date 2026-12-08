"""
Figures, in the style of ``Biofilm_Reduced.ipynb`` / ``CSPmodule_biofilm.py``:
6 x 5 in figures, Times/serif 18 pt, LaTeX labels, grey time-scale and
amplitude curves (black = exhausted fast mode), coloured pointers, solid
"Actual" vs dotted "Predicted" trajectories and 3-D SIM surfaces.
"""
from __future__ import annotations

import os
import shutil
from typing import Dict, List, Optional, Sequence

import numpy as np
import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

SPECIES_COLORS = ["r", "b", "g", "m", "c", "orange", "brown", "purple", "olive", "navy", "maroon", "teal"]
POINTER_COLORS = ['red', 'blue', 'green', 'orange', 'black', 'purple', 'brown', 'pink', 'grey',
                  'navy', 'maroon', 'crimson', 'teal', 'violet', 'salmon', 'turquoise']
MODE_STYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1, 1, 1)), (0, (5, 2)), (0, (1, 1)), (0, (3, 2, 1, 2))]

_STATE = {"usetex": False}


def set_style(usetex="auto", font_size: int = 18):
    """Apply the figure style of the paper notebooks."""
    if usetex == "auto":
        usetex = shutil.which("latex") is not None and (
            shutil.which("dvipng") is not None or shutil.which("gs") is not None)
    _STATE["usetex"] = bool(usetex)
    plt.rcParams["text.usetex"] = bool(usetex)
    plt.rcParams["font.size"] = font_size
    plt.rcParams["figure.autolayout"] = True
    if usetex:
        plt.rcParams["font.family"] = "serif"
        plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}\usepackage{mathptmx}"
    else:
        plt.rcParams["font.family"] = "serif"
        plt.rcParams["font.serif"] = ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"]
        plt.rcParams["mathtext.fontset"] = "stix"


def _save(fig, outdir: str, name: str, formats: Sequence[str], dpi: int = 400) -> List[str]:
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for fmt in formats:
        p = os.path.join(outdir, f"{name}.{fmt}")
        try:
            fig.savefig(p, dpi=dpi if fmt != "png" else 200, bbox_inches="tight", pad_inches=0.02)
        except Exception:
            # LaTeX problems: fall back to mathtext once
            if _STATE["usetex"]:
                set_style(usetex=False)
                fig.savefig(p, dpi=dpi if fmt != "png" else 200, bbox_inches="tight", pad_inches=0.02)
            else:
                raise
        paths.append(p)
    plt.close(fig)
    return paths


def _tex(name: str) -> str:
    return f"${name}$"


def _time_label(unit: str) -> str:
    return f"Time ({unit})" if unit else "Time"


# ---------------------------------------------------------------------------
def plot_trajectories(t, Y, latex_names, time_unit, ylabel, outdir, fname, formats, Y_obs=None, t_obs=None,
                      logy=False):
    fig = plt.figure(figsize=(6, 5))
    for i, nm in enumerate(latex_names):
        c = SPECIES_COLORS[i % len(SPECIES_COLORS)]
        plt.plot(t, Y[:, i], "-", color=c, label=_tex(nm + "(t)"))
        if Y_obs is not None:
            plt.plot(t_obs, Y_obs[:, i], "o", color=c, ms=3, alpha=0.6)
    if Y_obs is not None:
        h, l = plt.gca().get_legend_handles_labels()
        h += [Line2D([], [], color="k", ls="-"), Line2D([], [], color="k", marker="o", ls="", ms=3)]
        l += ["Data used", "Observations"]
        plt.legend(h, l, fontsize=14)
    else:
        plt.legend()
    plt.xlabel(_time_label(time_unit))
    plt.ylabel(ylabel)
    if logy:
        plt.yscale("log")
    return _save(fig, outdir, fname, formats)


def plot_timescales(t, tau, exhausted, time_unit, outdir, fname, formats, ylim=None):
    N = tau.shape[1]
    fig = plt.figure(figsize=(6, 5))
    for i in reversed(range(N)):
        col = "black" if i in exhausted else "dimgrey"
        plt.plot(t, tau[:, i], color=col, linestyle=MODE_STYLES[i % len(MODE_STYLES)], label=rf"$\tau_{{{i + 1}}}$")
    plt.xlabel(_time_label(time_unit))
    plt.ylabel(rf"$\tau_{{i}}$ ({time_unit})" if time_unit else r"$\tau_{i}$")
    plt.yscale("log")
    if ylim:
        plt.ylim(*ylim)
    plt.legend()
    return _save(fig, outdir, fname, formats)


def plot_amplitudes(t, amp, exhausted, time_unit, outdir, fname, formats, ylim=None):
    N = amp.shape[1]
    fig = plt.figure(figsize=(6, 5))
    for i in reversed(range(N)):
        col = "black" if i in exhausted else "dimgrey"
        plt.plot(t, np.maximum(amp[:, i], 1e-300), color=col, linestyle=MODE_STYLES[i % len(MODE_STYLES)],
                 label=rf"$f^{{{i + 1}}}$")
    plt.xlabel(_time_label(time_unit))
    plt.ylabel(r"$f^{i}$", rotation=0)
    plt.yscale("log")
    if ylim is None:
        pos = amp[amp > 0]
        lo = max(np.min(pos) if pos.size else 1e-12, 1e-12 * np.max(amp))
        ylim = (lo / 2, np.max(amp) * 5)
    plt.ylim(*ylim)
    plt.legend(loc="upper right", ncol=1)
    return _save(fig, outdir, fname, formats)


def plot_pointer(t, Po, mode, latex_names, time_unit, outdir, fname, formats):
    """Po: (T, N, N) [time, mode, variable]; mode is 0-based."""
    fig = plt.figure(figsize=(6, 5))
    for j, nm in enumerate(latex_names):
        plt.plot(t, Po[:, mode, j], color=POINTER_COLORS[j % len(POINTER_COLORS)], linestyle="-",
                 label=rf"$Po^{{{mode + 1}}}(\mathrm{{{nm}}})$")
    plt.xlabel(_time_label(time_unit))
    yl = plt.ylabel(rf"$Po^{{{mode + 1}}}$", rotation=0, labelpad=20)
    yl.set_position((yl.get_position()[0], 0.8))
    plt.ylim(-0.05, 1.05)
    plt.legend(loc="right", ncol=1, fontsize=14 if len(latex_names) > 3 else None)
    return _save(fig, outdir, fname, formats)


def plot_csp_panel(diag_exact, diag_dd, exhausted, n_pointer_modes, latex_names, time_unit, outdir, fname, formats):
    """Side-by-side comparison (exact Jacobian | data-driven Krylov), as in S3 Appendix."""
    cols = [d for d in (diag_exact, diag_dd) if d is not None]
    titles = (["Analytical"] if diag_exact is not None else []) + ["Data-driven (Krylov)"]
    nrows = 2 + n_pointer_modes
    fig, axes = plt.subplots(nrows, len(cols), figsize=(5.2 * len(cols), 3.6 * nrows), squeeze=False)
    for c, (d, ttl) in enumerate(zip(cols, titles)):
        N = d.timescales.shape[1]
        ax = axes[0, c]
        for i in reversed(range(N)):
            ax.plot(d.t, d.timescales[:, i], color="black" if i in exhausted else "dimgrey",
                    ls=MODE_STYLES[i % len(MODE_STYLES)], label=rf"$\tau_{{{i + 1}}}$")
        ax.set_yscale("log")
        ax.set_ylabel(rf"$\tau_i$ ({time_unit})")
        ax.set_title(ttl, fontsize=16)
        ax.legend(fontsize=11)
        ax = axes[1, c]
        for i in reversed(range(N)):
            ax.plot(d.t, np.maximum(d.amplitudes[:, i], 1e-300), color="black" if i in exhausted else "dimgrey",
                    ls=MODE_STYLES[i % len(MODE_STYLES)], label=rf"$f^{{{i + 1}}}$")
        ax.set_yscale("log")
        pos = d.amplitudes[d.amplitudes > 0]
        ax.set_ylim(max(np.min(pos), 1e-12 * np.max(pos)) / 2, np.max(pos) * 5)
        ax.set_ylabel(r"$f^i$")
        ax.legend(fontsize=11, loc="upper right")
        for m in range(n_pointer_modes):
            ax = axes[2 + m, c]
            for j, nm in enumerate(latex_names):
                ax.plot(d.t, d.pointer[:, m, j], color=POINTER_COLORS[j % len(POINTER_COLORS)],
                        label=rf"$Po^{{{m + 1}}}(\mathrm{{{nm}}})$")
            ax.set_ylim(-0.05, 1.05)
            ax.set_ylabel(rf"$Po^{{{m + 1}}}$")
            ax.legend(fontsize=11, loc="right")
        axes[-1, c].set_xlabel(_time_label(time_unit))
    return _save(fig, outdir, fname, formats)


def plot_full_comparison(t, Y, names_latex, fast_idx, Yf_actual, Yf_pred, time_unit, ylabel, outdir, fname, formats):
    """Full-system slow variables with fast variables on the reference SIM (solid) vs on the learned SIM (dotted)."""
    fig = plt.figure(figsize=(6, 5))
    handles, labels = [], []
    k = 0
    for i, nm in enumerate(names_latex):
        c = SPECIES_COLORS[i % len(SPECIES_COLORS)]
        if i in fast_idx:
            ya, yp = Yf_actual[:, fast_idx.index(i)], Yf_pred[:, fast_idx.index(i)]
        else:
            ya = yp = Y[:, i]
        h, = plt.plot(t, ya, "-", color=c)
        plt.plot(t, yp, ":", color=c, linewidth=3 if len(names_latex) > 3 else None)
        handles.append(h)
        labels.append(_tex(nm + "(t)"))
    handles += [Line2D([0], [0], color="black", lw=2, ls="-"), Line2D([0], [0], color="black", lw=2, ls=":")]
    labels += ["Actual", "Predicted"]
    plt.legend(handles, labels, loc="best", fontsize=14 if len(names_latex) > 3 else 16)
    plt.xlabel(_time_label(time_unit))
    plt.ylabel(ylabel)
    return _save(fig, outdir, fname, formats)


def plot_reduced_comparison(t_act, Y_act, t_pred, Y_pred, names_latex, time_unit, ylabel, outdir, fname, formats,
                            logy=False):
    """Actual (solid) vs Predicted (dotted) full-state trajectories of reduced models."""
    fig = plt.figure(figsize=(6, 5))
    handles, labels = [], []
    for i, nm in enumerate(names_latex):
        c = SPECIES_COLORS[i % len(SPECIES_COLORS)]
        h, = plt.plot(t_act, Y_act[:, i], "-", color=c)
        if Y_pred is not None:
            plt.plot(t_pred, Y_pred[:, i], ":", color=c, linewidth=3 if len(names_latex) > 3 else None)
        handles.append(h)
        labels.append(_tex(nm + "(t)"))
    handles += [Line2D([0], [0], color="black", lw=2, ls="-"), Line2D([0], [0], color="black", lw=2, ls=":")]
    labels += ["Actual", "Predicted"]
    plt.legend(handles, labels, loc="best", fontsize=14 if len(names_latex) > 3 else 16)
    plt.xlabel(_time_label(time_unit))
    plt.ylabel(ylabel)
    if logy:
        plt.yscale("log")
    return _save(fig, outdir, fname, formats)


def _mean_cmap_color(Z, cmap):
    Zmin, Zmax = np.nanmin(Z), np.nanmax(Z)
    Znorm = (Z - Zmin) / (Zmax - Zmin + 1e-14)
    return cmap(np.nanmean(Znorm))


def plot_sim_surface(grid_x, grid_y, Z_ref, Z_pred, traj_ref, traj_pred, labels_xyz, ref_label, outdir, fname,
                     formats, lims=None, line_labels=("Solution on analytical SIM", "Solution on identified SIM")):
    """3-D SIM surfaces (reference: Purples, identified: Blues) with trajectories (Biofilm notebook, cells 26/36)."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    handles = []
    if Z_ref is not None:
        handles.append(Patch(facecolor=_mean_cmap_color(Z_ref, plt.cm.Purples), edgecolor="none", alpha=0.5,
                             label=f"{ref_label} SIM"))
    handles.append(Patch(facecolor=_mean_cmap_color(Z_pred, plt.cm.PuBu), edgecolor="none", alpha=0.2,
                         label="Identified SIM"))
    if traj_ref is not None:
        l1, = ax.plot(*traj_ref, linewidth=2, color="dimgray", linestyle="-", label=line_labels[0])
        ax.plot([traj_ref[0][0]], [traj_ref[1][0]], [traj_ref[2][0]], marker="o", color="dimgray", markersize=5)
        handles.append(l1)
    if traj_pred is not None:
        l2, = ax.plot(*traj_pred, linewidth=2, color="navy", linestyle=":", label=line_labels[1])
        ax.plot([traj_pred[0][0]], [traj_pred[1][0]], [traj_pred[2][0]], marker="o", color="navy", markersize=5)
        handles.append(l2)
    ax.set_xlabel(labels_xyz[0], labelpad=-4, fontsize=13)
    ax.set_ylabel(labels_xyz[1], labelpad=-4, fontsize=13)
    ax.set_zlabel(labels_xyz[2], labelpad=-8, fontsize=13)
    if lims:
        ax.set_xlim(*lims[0])
        ax.set_ylim(*lims[1])
        ax.set_zlim(*lims[2])
    ax.set_box_aspect((1, 1, 0.5))
    ax.set_proj_type("persp")
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    if Z_ref is not None:
        ax.plot_surface(grid_x, grid_y, Z_ref, cmap="Purples", edgecolor="Purple", linewidth=0.0, antialiased=True,
                        alpha=0.5)
    ax.plot_surface(grid_x, grid_y, Z_pred, cmap="Blues", edgecolor="k", linewidth=0.0, antialiased=True, alpha=0.2)
    ax.view_init(elev=15, azim=250)
    ax.legend(handles, [h.get_label() for h in handles], loc="upper left", bbox_to_anchor=(0.08, 0.85),
              frameon=True, fontsize=10)
    plt.tight_layout()
    return _save(fig, outdir, fname, formats)


def plot_sim_curve(xs, yf_data, xs_line, y_ref, y_pred, xlabel, ylabel, ref_label, outdir, fname, formats):
    """1 slow / 1 fast variable: y_f versus y_s."""
    fig = plt.figure(figsize=(6, 5))
    plt.plot(xs, yf_data, "o", color="silver", ms=3, label="Near-manifold data")
    if y_ref is not None:
        plt.plot(xs_line, y_ref, "k--", lw=2, label=f"{ref_label} SIM")
    plt.plot(xs_line, y_pred, "r-", lw=2, alpha=0.8, label="Identified SIM")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(fontsize=14)
    return _save(fig, outdir, fname, formats)


def plot_sim_timeseries(t, y_ref, y_pred, fast_latex, time_unit, ref_label, outdir, fname, formats):
    """Fast variable along the data: reference SIM (green dotted) vs identified SIM (blue dash-dot) - TMDD style."""
    fig = plt.figure(figsize=(6, 5))
    plt.plot(t, y_pred, "b-.", lw=2, label=rf"${fast_latex}$ Predicted SIM")
    if y_ref is not None:
        plt.plot(t, y_ref, "g:", lw=3, label=rf"${fast_latex}$ {ref_label} SIM")
    plt.xlabel(_time_label(time_unit))
    plt.ylabel(rf"${fast_latex}$")
    plt.legend(fontsize=14)
    return _save(fig, outdir, fname, formats)
