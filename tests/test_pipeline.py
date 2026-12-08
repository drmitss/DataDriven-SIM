import numpy as np
import pytest

from ddsim import run_framework
from ddsim.models import load


@pytest.mark.parametrize("name", ["linear2d", "biofilm"])
def test_framework_runs_and_is_accurate(name, tmp_path):
    mod = load(name)
    cfg = dict(mod.CONFIG, outdir=str(tmp_path), make_figures=False, verbose=False, sim_backend="rational")
    res = run_framework(mod.MODEL, config=cfg)
    assert len(res.regimes) >= 1
    rr = res.regimes[0]
    fast = {"linear2d": "y", "biofilm": "Gi"}[name]
    assert rr.regime.fast == [fast]
    # identified SIM close to the analytical SIM
    err = [r["MSE"] for r in rr.sim_errors if r["reference"] == "analytical SIM"][0]
    assert err < 1e-8
    # reduced model reproduces the full model on the regime window
    traj = [r["RMSE"] for r in rr.traj_errors if r["versus"] == "full model / data"]
    assert max(traj) < 1e-3


def test_linear2d_reduced_rate():
    mod = load("linear2d")
    cfg = dict(mod.CONFIG, make_figures=False, verbose=False, sim_backend="rational", outdir="/tmp/ddsim_test")
    res = run_framework(mod.MODEL, config=cfg)
    rm = res.regimes[0].reduced
    i = rm.terms.index(rm.terms[[str(t) for t in rm.terms].index("x")])
    assert abs(rm.coef[0, i] - (-1.0025)) < 5e-3
