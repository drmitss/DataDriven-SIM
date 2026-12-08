# DataDriven-SIM

**Data-driven identification of slow invariant manifolds (SIMs) and reduced models of multiscale dynamical systems.**

This repository implements the framework of

> D. M. Manias, I. Muhammed, D. A. Goussis, H. Hatzikirou,
> *Data-driven framework for invariant manifold identification in multiscale systems*,
> submitted to PLOS Computational Biology.

You give a model (equations, parameters, initial conditions) or just a time series. The code then
identifies the fast variables $`\mathbf{y}_f`$ and the slow variables $`\mathbf{y}_s`$, learns an explicit algebraic SIM
$`\mathbf{y}_f = \mathbf{h}^*(\mathbf{y}_s)`$, identifies the reduced model
$`\dfrac{d\mathbf{y}_s}{dt} = \mathbf{g}_{\mathrm{red}}(\mathbf{y}_s)`$ on it, and scores both against the analytical
ones with the MSE and RMSE.

The framework itself only uses the **time series**. The model equations, when given, are used solely to
compute the reference objects the results are scored against: the exact-Jacobian CSP diagnostics, the
analytical / QSSA SIM and the QSSA reduced model.

---

## The pipeline (Algorithm 1 of the paper)

<p align="center"><img src="docs/figures/Graphical_Abstract.png" width="100%" alt="Graphical abstract: the six steps of the framework"></p>

For a system $`\dfrac{d\mathbf{y}}{dt} = \mathbf{g}(\mathbf{y})`$, $`\mathbf{y} \in \mathbb{R}^N`$, observed at times $`t_k`$:

| step | module | what it does |
|---|---|---|
| 1 | `ddsim/preprocessing.py` | sparse or noisy data: Hankel-DMD reconstruction, or Savitzky–Golay smoothing + cubic/PCHIP interpolation |
| 2 | `ddsim/surrogate.py` | SINDy surrogate $`\hat{\mathbf{g}}(\mathbf{y}) = \boldsymbol{\Theta}(\mathbf{y})\,\boldsymbol{\Xi}`$ (pysindy, SR3 or STLSQ) over a degree × threshold sweep; the surrogate that best reproduces the data (sparsest among the near-best) is kept |
| 3 | `ddsim/krylov.py` | matrix-free Jacobian–vector products $`\mathbf{J}\mathbf{v} \approx \left[\hat{\mathbf{g}}(\mathbf{y}+\varepsilon\mathbf{v}) - \hat{\mathbf{g}}(\mathbf{y})\right]/\varepsilon`$ and Arnoldi iteration, $`\mathbf{J}_r = \mathbf{V}_r \mathbf{H}_r \mathbf{V}_r^{\top}`$ |
| 4 | `ddsim/csp.py`, `ddsim/regimes.py` | general CSP module (derived from `CSPmodule_biofilm.py`): time scales $`\tau_i = 1/\lvert\lambda_i\rvert`$, amplitudes $`f^i = \mathbf{b}^i \cdot \mathbf{g}`$, pointers $`\mathrm{Po}^i = \mathrm{diag}(\mathbf{a}_i \mathbf{b}^i)`$, number $`M`$ of exhausted modes; regimes and fast variables |
| 5 | `ddsim/sim.py` | regression of $`\mathbf{y}_f = \mathbf{h}^*(\mathbf{y}_s)`$ on near-manifold samples: **PySR** (as in the paper) or a built-in sparse rational/polynomial regression |
| 6 | `ddsim/reduced.py` | weak (integral) SINDy on manifold-consistent trajectories $`\left(\mathbf{y}_s(t), \mathbf{h}^*(\mathbf{y}_s(t))\right)`$ |
| – | `ddsim/reference.py` | analytical references: user SIM, exact-Jacobian CSP SIM $`\mathbf{b}^m \cdot \mathbf{g} = 0`$, QSSA SIM $`\mathbf{g}_f = \mathbf{0}`$, QSSA reduced model |
| – | `ddsim/pipeline.py` | `run_framework(...)`: runs all steps, computes the MSE/RMSE tables and writes figures and `summary.md` |
| – | `ddsim/plotting.py` | figures in the style of `Biofilm_Reduced.ipynb` |

The weak form of Step 6 needs no numerical differentiation: with compactly supported test functions $`\phi_k(t)`$,

```math
\int \phi_k \,\frac{d\mathbf{y}_s}{dt}\, dt \;=\; -\int \phi_k'\, \mathbf{y}_s \, dt \;=\; \left(\int \phi_k\, \boldsymbol{\Theta}(\mathbf{y}_s)\, dt\right) \boldsymbol{\xi}, \qquad k = 1,\dots,K .
```

---

## Installation

Install into a dedicated environment, so the pinned versions of `numpy`, `scipy`, `sympy`, `pysindy` (and Julia,
if PySR is used) do not clash with your other projects.

```bash
git clone https://github.com/drmitss/DataDriven-SIM.git
cd DataDriven-SIM
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .                                       # or: pip install -r requirements.txt
```

With conda instead of `venv`:

```bash
conda create -n ddsim python=3.11 && conda activate ddsim
pip install -e .
```

Optional: [PySR](https://github.com/MilesCranmer/PySR) for the symbolic regression of the SIM used in the paper.
It installs Julia automatically the first time it runs:

```bash
pip install -e ".[pysr]"
```

Without PySR the built-in sparse rational/polynomial regression is used (`sim_backend="auto"` chooses PySR when it
is available). LaTeX is used for the figure text when it is installed; otherwise matplotlib's mathtext is used.

---

## Quick start: the biofilm reference case

```bash
python -m ddsim                 # same as: python examples/run_biofilm.py
```

Everything is written to `results/biofilm/`:

```
results/biofilm/
├── summary.md            # model, surrogate, regimes, SIMs, reduced models, error tables
├── summary.json          # the same, machine-readable
├── data_used.csv
├── reduced_trajectory_regime1.csv
├── diagnostics/          # timescales, amplitudes and pointers (exact and Krylov) as text files
└── figures/              # PDF + PNG
```

A step-by-step version with all figures is in [`examples/biofilm_demo.ipynb`](examples/biofilm_demo.ipynb).

### Biofilm model (Section 4.3)

```math
\begin{aligned}
\frac{dG_p}{dt} &= k_1 G_E G_p - k_4 G_p - k_2 A\, G_p \\
\frac{dA}{dt}   &= -k_3 A + k_5 G_i \\
\frac{dG_i}{dt} &= k_4 G_p - k_5 G_i
\end{aligned}
```

with $`k_1 = 0.3426`$, $`k_2 = 5.3`$, $`k_3 = 4`$, $`k_4 = 2`$, $`k_5 = 30`$, $`G_E = 10`$,
$`\mathbf{y}(0) = (1, 1, 1)`$, $`t \in [0, 5]`$ h and 1000 samples.

| <img src="docs/figures/trajectories_biofilm.png" width="90%"> | <img src="docs/figures/SIM_full_system_solutions_biofilm.png" width="100%"> | <img src="docs/figures/reduced_systems_comparison_biofilm.png" width="90%"> |
| :-----------------------------------------------------------: | :-------------------------------------------------------------------------: | :-------------------------------------------------------------------------: |

<!-- <p align="center">
<img src="docs/figures/trajectories_biofilm.png" width="30%">
<img src="docs/figures/SIM_full_system_solutions_biofilm.png" width="35%">
<img src="docs/figures/reduced_systems_comparison_biofilm.png" width="30%">
</p> -->

**Step 4 – CSP diagnostics.** Left column: exact Jacobian. Right column: data-driven Krylov Jacobian of the SINDy
surrogate. Black curves mark the exhausted fast mode. The pointer of mode 1 identifies $`G_i`$ as the fast variable.

<p align="center"><img src="docs/figures/csp_diagnostics_biofilm.png" width="70%"></p>

**Steps 5–6 – output of `python -m ddsim`** (built-in rational back-end):

| | result |
|---|---|
| regime | $`t \in [0.36, 5]`$ h, $`M = 1`$ exhausted mode, fast: $`G_i`$, slow: $`G_p, A`$ |
| identified SIM | $`G_i = 0.063535\, G_p + 0.011165\, A G_p + 0.000892\, A^2`$ |
| analytical SIM (Eq. 38) | $`G_i = G_p\,(0.063498 + 0.011778\, A)`$ |
| QSSA SIM | $`G_i = 0.066667\, G_p`$ |
| SIM error (vs analytical) | MSE $`1.6\times10^{-9}`$, RMSE $`4.0\times10^{-5}`$ |
| identified reduced model | $`\dot G_p = 1.426\, G_p - 5.300\, A G_p`$, $`\dot A = -3.997\, A + 29.97\, G_i`$, with $`G_i = h^*(G_p, A)`$ |
| analytical reduced model | $`\dot G_p = 1.426\, G_p - 5.300\, A G_p`$, $`\dot A = 2.000\, G_p - 4.000\, A`$ |

The analytical SIM of Eq. (38) is the QSSA with its first-order correction,

```math
G_i = \frac{k_4}{k_5}\, G_p \left(1 - \frac{k_1 G_E - k_4 - k_2 A}{k_5}\right).
```

As in the paper, the identified SIM follows this higher-order SIM (coefficient 0.0635), not the
leading-order QSSA ($`k_4/k_5 = 0.0667`$).

<!-- <p align="center">
<img src="docs/figures/SIM_reduced_system_solutions_biofilm.png" width="45%">
<img src="docs/figures/full_systems_comparison_biofilm.png" width="40%">
</p> -->

| <img src="docs/figures/SIM_reduced_system_solutions_biofilm.png" width="100%"> | <img src="docs/figures/full_systems_comparison_biofilm.png" width="90%"> |
| :----------------------------------------------------------------------------: | :----------------------------------------------------------------------: |



---

## Your own model

Copy [`examples/my_model_template.py`](examples/my_model_template.py), edit it and run it:

```python
from ddsim import Model

MODEL = Model(
    name="my_model",
    variables=["x", "y", "z"],
    equations={"x": "-k1*x + k2*y*z", "y": "k1*x - k3*y", "z": "-k4*z + x"},
    parameters={"k1": 1.0, "k2": 0.5, "k3": 50.0, "k4": 2.0},
    y0=[1.0, 0.0, 0.5],
    t_span=(0.0, 10.0), n_points=1000,
    latex_names=["x", "y", "z"], time_unit="s",
    reference_sim={"y": "k1/k3*x"},     # optional: an analytical SIM to compare with
)
CONFIG = dict()                         # optional settings, see below
```

```bash
python -m ddsim --model path/to/my_model.py
```

or from Python:

```python
from ddsim import run_framework
from ddsim.models import load
mod = load("path/to/my_model.py")
res = run_framework(mod.MODEL, config=mod.CONFIG)
print(res.summary())
```

The template uses the Davis–Skodje model, a standard SIM benchmark that is not in the paper:

```math
\frac{dy_1}{dt} = -y_1, \qquad
\frac{dy_2}{dt} = -\gamma\, y_2 + \frac{(\gamma - 1)\, y_1 + \gamma\, y_1^2}{(1 + y_1)^2}, \qquad \gamma = 20 .
```

From the data alone the framework recovers $`y_2 = \dfrac{1.0009\, y_1}{1 + 1.0027\, y_1}`$; the exact SIM is
$`y_2 = \dfrac{y_1}{1 + y_1}`$.

### Only data (no equations)

```bash
python -m ddsim --data data/biofilm_data.csv --name my_data      # CSV: a column t + one column per variable
```

```python
from ddsim import load_csv, run_framework
res = run_framework(data=load_csv("my_data.csv"), name="my_data", latex_names=["G_p", "A", "G_i"], time_unit="h")
```

Without equations, the SIM and the reduced model are scored against the data themselves.

### Sparse or noisy observations (Section 5)

```bash
python -m ddsim --model biofilm --sparse 100 --preprocess dmd                 # 100 observations, Hankel-DMD
python -m ddsim --model biofilm --sparse 100 --noise 0.05 --preprocess savgol \
       --config '{"regimes": [{"t_window": [0.3, 5], "n_fast": 1, "samples": "all"}]}'
```

---

## Configuration

All settings are fields of `ddsim.Config`. Pass them as a dict (`CONFIG` in a model file, `config=` in Python, or
`--config '{...}'` on the command line).

| key | default | meaning |
|---|---|---|
| `preprocess` | `None` | `{"kind": "dmd" \| "savgol", "n_obs": int, "noise": float, "n_fine": int, ...}` |
| `surrogate_optimizer` | `"sr3"` | SINDy optimizer, `"sr3"` or `"stlsq"` |
| `surrogate_degree` | `2` | maximum polynomial degree of $`\boldsymbol{\Theta}`$ (degrees $`1,\dots,`$ max are swept) |
| `surrogate_thresholds` | `(1e-4 … 5e-2)` | threshold sweep (`surrogate_threshold` fixes one value) |
| `krylov_dim`, `krylov_eps` | $`N`$, `1e-6` | Krylov dimension $`r`$ and finite-difference step $`\varepsilon`$ |
| `csp_rtol`, `csp_atol` | `1e-2`, `1e-3` | exhaustion tolerances $`\varepsilon_r`$, $`\varepsilon_a`$ of the criterion below |
| `regime_criterion` | `"auto"` | `"amplitude"` (CSP exhaustion), `"gap"` (time-scale gap + pointer), `"auto"` (amplitude, gap as fall-back) |
| `regimes` | `None` | user-defined regimes: `[{"t_window": (t0, t1), "fast": [...]} or {"t_window": ..., "n_fast": M}, ...]` |
| `sim_backend` | `"auto"` | `"pysr"`, `"rational"`, `"polynomial"` or `"auto"` (PySR if installed) |
| `sim_accuracy_tol` | `1e-3` | target validation RMSE of the SIM relative to the range of $`\mathbf{y}_f`$ (simplest model reaching it is kept) |
| `pysr_kwargs` | `{}` | passed to `PySRRegressor` (defaults: 1000 iterations, operators $`+, -, \times, \div`$, `maxsize=25`) |
| `reduced_library` | `"auto"` | `"polynomial"` (slow variables), `"augmented"` (slow variables + identified SIM), `"auto"` (both) |
| `reduced_degree` | `2` | maximum degree of the weak-SINDy library (degrees $`1,\dots,`$ max are swept) |
| `reduced_accuracy_tol` | `1e-2` | target relative trajectory error of the reduced model (sparsest model reaching it is kept) |
| `reduced_extra_terms` | `None` | extra library terms, e.g. `["20*L/(1 + 10*L)"]` for $`\dfrac{20L}{1+10L}`$ (one list per regime allowed) |
| `references` | `("analytical", "csp", "qssa")` | reference SIMs to compute when the equations are known |
| `outdir`, `figure_formats`, `usetex` | `"results"`, `("pdf","png")`, `"auto"` | outputs |

The first $`M`$ modes are counted as exhausted when they are dissipative ($`\mathrm{Re}\,\lambda_m < 0`$) and, for every
variable $`i`$,

```math
\tau_{M+1}\, \Big\lvert \sum_{r=1}^{M} a_r^{\,i} f^r \Big\rvert \;<\; \varepsilon_r \lvert y^i \rvert + \varepsilon_a \max_t \lvert y^i \rvert .
```

Command-line options: `python -m ddsim --help`.

---

## Benchmark cases of the paper

```bash
python examples/run_paper_cases.py              # all cases (about 2 min)
python examples/run_paper_cases.py tmdd         # one model
python -m ddsim --model tmdd --paper-regimes    # TMDD with the windows and fast variables of the paper
```

| model file | paper | notes |
|---|---|---|
| `ddsim/models/biofilm.py` | Sec. 4.3 | reference case, **default** |
| `ddsim/models/linear2d.py` | Sec. 4.1 | $`\dot x = -x + 0.5\,y`$, $`\dot y = -0.1\,x - 20\,y`$ |
| `ddsim/models/tmdd.py` | Sec. 4.4 | two regimes; `CONFIG` uses the time windows of the paper with the fast variables chosen by the CSP pointer; `CONFIG_PAPER` also imposes the fast variables and the extra library term of the notebook; `CONFIG_AUTO` detects the regimes automatically |

Results obtained with this code (built-in rational SIM back-end) next to the values reported in the paper:

| case | quantity | this code | paper |
|---|---|---|---|
| 2D linear | SIM error $`y`$ (MSE) | $`3.5\times10^{-12}`$ | $`3.38\times10^{-9}`$ |
| | reduced model | $`\dot x = -1.0026\,x`$ | $`\dot x = -1.0030\,x`$ |
| Biofilm | SIM error $`G_i`$ (MSE) | $`1.6\times10^{-9}`$ | $`1.48\times10^{-6}`$ |
| | reduced model | $`\dot G_p = 1.426\,G_p - 5.300\,G_pA`$, $`\dot A = -3.997\,A + 29.97\,G_i`$ | $`\dot G_p = 1.426\,G_p - 5.300\,G_pA`$, $`\dot A = 1.937\,G_p - 3.892\,A`$ |
| TMDD regime 1 ($`2 \le t \le 9`$) | fast variables | $`R,\ R_L`$ | $`R,\ R_L`$ |
| | SIM error $`R`$ / $`R_L`$ (MSE, vs QSSA) | $`1.1\times10^{-11}`$ / $`3.6\times10^{-9}`$ | $`3.8\times10^{-14}`$ / $`1.14\times10^{-10}`$ |
| | reduced model (`CONFIG_PAPER`) | $`\dot L = 0.460\,L_d - 0.156\,L - 13.1\,\dfrac{L}{1+10L}`$ | $`\dot L = 0.499\,L_d - 0.150\,L + 0.098\,L_t - 19.98\,\dfrac{L}{1+10L}`$ |
| TMDD regime 2 ($`t \ge 13`$) | fast variables | $`L,\ R,\ R_L`$ | $`L,\ R,\ R_L`$ |
| | SIM error $`L`$ / $`R`$ / $`R_L`$ (MSE, vs QSSA) | $`1.8\times10^{-7}`$ / $`3.5\times10^{-7}`$ / $`7.3\times10^{-8}`$ | $`6.99\times10^{-10}`$ / $`5.18\times10^{-8}`$ / $`4.66\times10^{-9}`$ |
| 2D linear, 30 obs. + DMD | SIM error / reduced model | $`1.5\times10^{-13}`$ / $`\dot x = -1.0027\,x`$ | $`3.34\times10^{-9}`$ / $`\dot x = -0.994\,x`$ |
| Biofilm, 100 obs. + DMD | SIM error $`G_i`$ | $`3.3\times10^{-9}`$ | $`4.02\times10^{-6}`$ |
| Biofilm, 100 obs. + 5 % noise | SIM error $`G_i`$ | $`1.4\times10^{-6}`$ | $`1.61\times10^{-5}`$ |
| | reduced model | $`\dot G_p = 1.382\,G_p - 5.090\,G_pA`$, $`\dot A = 2.021\,G_p - 4.046\,A`$ | $`\dot G_p = 1.492\,G_p - 0.531\,G_p^2 - 4.523\,G_pA`$, … |
| 2D linear, 30 obs. + 5 % noise | SIM error / reduced model | $`1.2\times10^{-3}`$ / $`\dot x = -1.0145\,x`$ | $`9.92\times10^{-5}`$ / $`\dot x = -1.135\,x`$ |

With `sim_backend="pysr"` the SIMs are found by symbolic regression exactly as in the paper notebooks, so the
expressions and errors will differ slightly from the table above.

---

## Notes and limitations

* **Time-scale values vs ordering.** Data lying on the SIM carry little information about the fast rates, so the
  data-driven fast time scales $`\tau_1, \dots, \tau_M`$ are less accurate than their ordering and the CSP pointers
  (Discussion of the paper). Fast variables are identified from the pointers, which are robust.
* **Regime detection.** Automatic detection uses the CSP exhaustion criterion on the amplitudes. When noise or an
  imperfect surrogate hides the exhaustion, it falls back to the time-scale gap $`\tau_{M+1}/\tau_M`$ together with
  the pointer. For difficult cases (TMDD, noisy data) give the time windows in `regimes`, as was done in the paper;
  the fast variables can still be chosen by the CSP pointer (`"n_fast"`).
* **Reduced model library.** With `reduced_library="augmented"`, terms built from the identified SIM are printed with
  the fast-variable symbol (e.g. $`29.97\,G_i`$ means $`29.97\,h^*_{G_i}(G_p, A)`$). `summary.md` also lists the model
  expanded in the slow variables. Use `reduced_library="polynomial"` for a library in the slow variables only, as in
  the paper.
* The method assumes the full state $`\mathbf{y}`$ is observed (see the Discussion of the paper).

## Repository structure

```
DataDriven-SIM/
├── ddsim/                    # the package
│   ├── model.py  csp.py  surrogate.py  krylov.py  regimes.py
│   ├── sim.py  reduced.py  reference.py  preprocessing.py
│   ├── pipeline.py  plotting.py  __main__.py
│   └── models/               # biofilm (default), linear2d, tmdd
├── examples/
│   ├── run_biofilm.py        # reference case
│   ├── run_paper_cases.py    # all cases, dense / sparse / noisy
│   ├── my_model_template.py  # start here for your own model
│   └── biofilm_demo.ipynb    # step-by-step notebook with figures
├── data/biofilm_data.csv     # example time series for the data-only mode
├── docs/figures/             # graphical abstract and figures shown in this README
├── tests/                    # pytest
├── pyproject.toml  requirements.txt  LICENSE  CITATION.cff
```

## Tests

```bash
pip install pytest && pytest -q
```

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

MIT, see `LICENSE`.
