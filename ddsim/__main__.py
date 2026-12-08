"""
Command line interface.

    python -m ddsim                                   # biofilm reference case
    python -m ddsim --model tmdd --paper-regimes      # TMDD with the windows of the paper
    python -m ddsim --model my_model.py               # your own model file
    python -m ddsim --data my_data.csv --name mydata  # your own time series (no equations)
    python -m ddsim --model biofilm --sparse 100 --noise 0.05 --preprocess savgol
"""
import argparse
import json
import sys

from . import load_csv, run_framework
from .models import AVAILABLE, load


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ddsim", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help=f"built-in model {AVAILABLE} or path to a model file "
                                                  "(default: biofilm)")
    ap.add_argument("--data", default=None, help="CSV file with a time column and one column per variable")
    ap.add_argument("--time-column", default="t")
    ap.add_argument("--name", default=None, help="name of the run (output sub-folder)")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--paper-regimes", action="store_true", help="use CONFIG_PAPER of the model file if present")
    ap.add_argument("--auto-regimes", action="store_true", help="use CONFIG_AUTO of the model file if present")
    ap.add_argument("--sim-backend", default=None, choices=["auto", "pysr", "rational", "polynomial"])
    ap.add_argument("--preprocess", default=None, choices=["dmd", "savgol"], help="pre-processing of sparse/noisy data")
    ap.add_argument("--sparse", type=int, default=None, help="keep only this many equidistant observations")
    ap.add_argument("--noise", type=float, default=None, help="Gaussian noise level (fraction of the std)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--no-latex", action="store_true", help="do not use LaTeX for figure text")
    ap.add_argument("--config", default=None, help="JSON string or file with extra configuration keys")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    model, data, cfg = None, None, {}
    if a.model is not None or a.data is None:
        mod = load(a.model or "biofilm")
        model = getattr(mod, "MODEL", None)
        data = getattr(mod, "DATA", None)
        if a.paper_regimes and hasattr(mod, "CONFIG_PAPER"):
            cfg = dict(mod.CONFIG_PAPER)
        elif a.auto_regimes and hasattr(mod, "CONFIG_AUTO"):
            cfg = dict(mod.CONFIG_AUTO)
        else:
            cfg = dict(getattr(mod, "CONFIG", {}))
    if a.data is not None:
        data = load_csv(a.data, time_column=a.time_column)
    if a.config:
        try:
            extra = json.loads(a.config)
        except json.JSONDecodeError:
            with open(a.config) as fh:
                extra = json.load(fh)
        cfg.update(extra)
    cfg["outdir"] = a.outdir
    if a.sim_backend:
        cfg["sim_backend"] = a.sim_backend
    if a.no_figures:
        cfg["make_figures"] = False
    if a.no_latex:
        cfg["usetex"] = False
    if a.quiet:
        cfg["verbose"] = False
    if a.preprocess or a.sparse or a.noise:
        pp = dict(cfg.get("preprocess") or {})
        pp["kind"] = a.preprocess or pp.get("kind", "savgol")
        if a.sparse:
            pp["n_obs"] = a.sparse
        if a.noise:
            pp["noise"] = a.noise
        cfg["preprocess"] = pp
        if a.name is None:
            a.name = f"{(model.name if model else 'data')}_{pp['kind']}" + (f"_n{a.sparse}" if a.sparse else "") + \
                     (f"_noise{a.noise:g}" if a.noise else "")

    res = run_framework(model=model, data=data, config=cfg, name=a.name)
    if not a.quiet:
        print("\n" + res.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
