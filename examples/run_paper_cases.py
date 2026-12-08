"""
All benchmark cases of the paper that are included in the package, with
dense data (Section 4) and with sparse / sparse+noisy data (Section 5).

    python examples/run_paper_cases.py            # everything
    python examples/run_paper_cases.py biofilm    # one model

Results: results/<case>/summary.md and results/<case>/figures/.
"""
import sys

from ddsim import run_framework
from ddsim.models import load

CASES = {
    # ---- Section 4: dense data ------------------------------------------------
    "linear2d": ("linear2d", {}),
    "biofilm": ("biofilm", {}),
    "tmdd": ("tmdd", {}),
    "tmdd_paper": ("tmdd", "CONFIG_PAPER"),
    # ---- Section 5.1: sparse data + Hankel-DMD reconstruction -----------------
    "linear2d_sparse_dmd": ("linear2d", {"preprocess": {"kind": "dmd", "n_obs": 30}}),
    "biofilm_sparse_dmd": ("biofilm", {"preprocess": {"kind": "dmd", "n_obs": 100}}),
    # ---- Section 5.2: sparse + 5 % noise, Savitzky-Golay + cubic interpolation --
    "linear2d_noisy": ("linear2d", {"preprocess": {"kind": "savgol", "n_obs": 30, "noise": 0.05},
                                    "regimes": [{"t_window": (0.5, 10.0), "n_fast": 1, "samples": "all"}]}),
    "biofilm_noisy": ("biofilm", {"preprocess": {"kind": "savgol", "n_obs": 100, "noise": 0.05},
                                  "regimes": [{"t_window": (0.3, 5.0), "n_fast": 1, "samples": "all"}]}),
}


def run(case):
    model_name, extra = CASES[case]
    mod = load(model_name)
    if isinstance(extra, str):
        cfg = dict(getattr(mod, extra))
    else:
        cfg = dict(mod.CONFIG)
        cfg.update(extra)
    return run_framework(mod.MODEL, config=cfg, name=case)


if __name__ == "__main__":
    wanted = sys.argv[1:] or list(CASES)
    for c in [c for c in CASES if any(c.startswith(w) for w in wanted)]:
        run(c)
