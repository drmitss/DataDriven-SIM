"""
Biofilm growth model (Garde et al., 2020) - reference case of the paper (Section 4.3).

    dGp/dt = k1 GE Gp - k4 Gp - k2 A Gp
    dA/dt  = -k3 A + k5 Gi
    dGi/dt =  k4 Gp - k5 Gi

Parameters, initial condition and sampling as in S2 Appendix / Biofilm_Reduced.ipynb.
The analytical SIM (Eq. 38 of the paper, QSSA of Gi with first-order correction)
is given as reference.
"""
from ddsim.model import Model

MODEL = Model(
    name="biofilm",
    variables=["Gp", "A", "Gi"],
    equations={
        "Gp": "k1*GE*Gp - k4*Gp - k2*A*Gp",
        "A": "-k3*A + k5*Gi",
        "Gi": "k4*Gp - k5*Gi",
    },
    parameters=dict(k1=0.3426, k2=5.3, k3=4.0, k4=2.0, k5=30.0, GE=10.0),
    y0=[1.0, 1.0, 1.0],
    t_span=(0.0, 5.0),
    n_points=1000,
    solver="LSODA", rtol=1e-9, atol=1e-12,
    latex_names=["G_{p}", "A", "G_{i}"],
    time_unit="h",
    concentration_label=r"Concentration [mmol L$^{-1}$]",
    # Eq. (38): Gi = Gp k4/k5 (1 - (k1 GE - k4 - k2 A)/k5)
    reference_sim={"Gi": "Gp*(k4/k5 - k4/k5**2*(k1*GE - k4 - k2*A))"},
)

# Framework settings used for this case (everything else: defaults of ddsim.Config)
CONFIG = dict(
    surrogate_optimizer="sr3",  # SR3 (l1) as in Biofilm_Reduced.ipynb
)
