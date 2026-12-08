"""
Target-mediated drug disposition (TMDD) model (Section 4.4 of the paper).

    dLd/dt = -ka Ld
    dL/dt  =  ka Ld - kel L - kpt L - kon L R + koff RL + ktp Lt
    dLt/dt =  kpt L - ktp Lt
    dR/dt  = -kon L R + koff RL + ksyn - kdeg R
    dRL/dt =  kon L R - koff RL - kint RL

S2 Appendix: t in [0, 50] d, 500 samples, y(0) = (D1/V, D2/V, 0, ksyn/kdeg, 0),
D1 = 100, D2 = 0, V = 3.

Two regimes are analysed in the paper: R, RL fast for 2 <= t <= 9 and
L, R, RL fast for t >= 13.
"""
from ddsim.model import Model

_p = dict(ka=0.5, kel=0.05, kpt=0.1, kon=100.0, koff=10.0, ktp=0.1, ksyn=2.0, kdeg=5.0, kint=10.0)
_V, _D1, _D2 = 3.0, 100.0, 0.0

MODEL = Model(
    name="tmdd",
    variables=["Ld", "L", "Lt", "R", "RL"],
    equations={
        "Ld": "-ka*Ld",
        "L": "ka*Ld - kel*L - kpt*L - kon*L*R + koff*RL + ktp*Lt",
        "Lt": "kpt*L - ktp*Lt",
        "R": "-kon*L*R + koff*RL + ksyn - kdeg*R",
        "RL": "kon*L*R - koff*RL - kint*RL",
    },
    parameters=_p,
    y0=[_D1 / _V, _D2 / _V, 0.0, _p["ksyn"] / _p["kdeg"], 0.0],
    t_span=(0.0, 50.0),
    n_points=500,
    solver="LSODA", rtol=1e-10, atol=1e-12,
    latex_names=["L_d", "L", "L_t", "R", "R_L"],
    time_unit="d",
    concentration_label=r"Concentration [mol L$^{-1}$]",
)

# Default: the two time windows of the paper (Section 4.4.2), chosen from the CSP
# diagnostics; the fast variables of each window are identified by the CSP pointer
# of the n_fast fastest modes (data-driven).
CONFIG = dict(
    surrogate_optimizer="sr3",
    regimes=[
        {"t_window": (2.0, 9.0), "n_fast": 2},
        {"t_window": (13.0, 50.0), "n_fast": 3},
    ],
)

# Same windows with the fast variables imposed as in the paper, and the extra
# weak-SINDy library term 20 L/(1 + 10 L) used in TMDD_sys1.ipynb for regime 1
CONFIG_PAPER = dict(
    surrogate_optimizer="sr3",
    regimes=[
        {"t_window": (2.0, 9.0), "fast": ["R", "RL"]},
        {"t_window": (13.0, 50.0), "fast": ["L", "R", "RL"]},
    ],
    reduced_library="polynomial",
    reduced_extra_terms=[["20*L/(1 + 10*L)"], []],
)

# Fully automatic regime detection from the CSP amplitudes (sensitive to the
# exhaustion tolerances for this model; see README)
CONFIG_AUTO = dict(
    surrogate_optimizer="sr3",
    csp_rtol=0.05,
)
