"""
TEMPLATE - run the framework on your own model.

Copy this file, edit MODEL (and optionally CONFIG), then run

    python -m ddsim --model examples/my_model_template.py

or from Python:

    from ddsim.models import load
    from ddsim import run_framework
    mod = load("examples/my_model_template.py")
    res = run_framework(mod.MODEL, config=mod.CONFIG)

Example used here: the Davis-Skodje model, a standard benchmark for slow
invariant manifolds (not part of the paper):

    dy1/dt = -y1
    dy2/dt = -gamma*y2 + ((gamma - 1)*y1 + gamma*y1**2) / (1 + y1)**2

For gamma >> 1, y2 is fast and the exact SIM is  y2 = y1 / (1 + y1).
"""
from ddsim import Model

MODEL = Model(
    name="davis_skodje",                       # output folder: results/davis_skodje
    variables=["y1", "y2"],                    # state variables (order of the state vector)
    equations={                                # right-hand sides (any sympy-readable expression)
        "y1": "-y1",
        "y2": "-gamma*y2 + ((gamma - 1)*y1 + gamma*y1**2)/(1 + y1)**2",
    },
    parameters={"gamma": 20.0},                # parameter values
    y0=[2.0, 0.0],                             # initial condition
    t_span=(0.0, 5.0),                         # integration interval
    n_points=500,                              # number of samples (the "data")
    latex_names=["y_1", "y_2"],                # labels in the figures
    time_unit="s",
    concentration_label="State value",
    # Optional: an analytical SIM to score the identified one against
    # (one dict per regime; expression in the slow variables and the parameters)
    reference_sim={"y2": "y1/(1 + y1)"},
)

# Optional settings (see ddsim.Config for all of them)
CONFIG = dict(
    # surrogate_optimizer="sr3",            # "sr3" or "stlsq"
    # csp_rtol=1e-2, csp_atol=1e-3,         # exhaustion tolerances of the CSP criterion
    # regimes=[{"t_window": (0.5, 5.0), "n_fast": 1}],   # fix the time window(s) yourself
    # sim_backend="pysr",                   # "auto" | "pysr" | "rational" | "polynomial"
    # reduced_library="augmented",          # "auto" | "polynomial" | "augmented"
    # preprocess={"kind": "dmd", "n_obs": 50},           # sparse data experiment
)

# Optional: instead of simulating MODEL, use measured data with the same variable names:
# from ddsim import load_csv
# DATA = load_csv("my_measurements.csv", time_column="t")
