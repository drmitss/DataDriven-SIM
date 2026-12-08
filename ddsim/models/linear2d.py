"""
Illustrative 2D linear model (Section 4.1 of the paper).

    dx/dt = -x + 0.5 y
    dy/dt = -0.1 x - 20 y

S2 Appendix: t in [0, 10], LSODA, rtol 1e-9, atol 1e-12, 500 samples, z(0) = (1, 1).
Analytical reduced model:  dx/dt = (-a + b c/d) x = -1.0025 x,  SIM  y = (c/d) x = -0.005 x.
"""
from ddsim.model import Model

MODEL = Model(
    name="linear2d",
    variables=["x", "y"],
    equations={"x": "-a*x + b*y", "y": "c*x - d*y"},
    parameters=dict(a=1.0, b=0.5, c=-0.1, d=20.0),
    y0=[1.0, 1.0],
    t_span=(0.0, 10.0),
    n_points=500,
    latex_names=["x", "y"],
    time_unit="s",
    concentration_label="State value",
    reference_sim={"y": "c/d*x"},
)

CONFIG = dict(
    surrogate_optimizer="stlsq",  # STLSQ as in 2D_linear_system.ipynb
    csp_rtol=5e-2,  # the surrogate couples x->y with ~30% error; fast amplitude floor ~4% of f2
    surrogate_thresholds=(1e-4, 1e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1, 0.5),
)
