"""
Reference case of the paper: the biofilm model (Section 4.3).

    python examples/run_biofilm.py

Figures, CSP diagnostics and summary.md are written to results/biofilm/.
"""
from ddsim import run_framework
from ddsim.models import biofilm

res = run_framework(biofilm.MODEL, config=biofilm.CONFIG)

rr = res.regimes[0]
print("\nFast variable(s):", rr.regime.fast, " slow:", rr.regime.slow)
for v, h in rr.sims.items():
    print(f"Identified SIM:  {v} = {h.pretty()}")
print("Identified reduced model:")
for e in rr.reduced.equations():
    print("   ", e)
print("Analytical reduced model:")
for e in rr.analytical_reduced:
    print("   ", e)
