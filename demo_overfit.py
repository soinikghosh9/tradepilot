"""Why one good backtest is weak evidence: test many strategies made of pure noise and look at the winner.

Synthetic data only. python demo_overfit.py
"""

import numpy as np
import pandas as pd

from overfit import deflated_sharpe, pbo

rng = np.random.default_rng(0)
days, tried = 1250, 50
noise = pd.DataFrame(rng.normal(0, 0.01, (days, tried))).add_prefix("noise_")
real = noise.copy()
real["real_edge"] = rng.normal(0.0015, 0.01, days)

for name, trials in {"50 strategies, all noise": noise, "the same plus one real edge": real}.items():
    d, p = deflated_sharpe(trials), pbo(trials, n_blocks=10)
    print(f"{name}\n  winner: {d['best']}, yearly Sharpe {d['best_sharpe_ann']}"
          f"\n  looks good on its own: {d['psr_vs_0']:.2f}   after counting every attempt: {d['dsr']:.2f}"
          f"\n  chance the in-sample winner falls below the median later: {p['pbo']:.2f}\n")

assert deflated_sharpe(noise)["dsr"] < 0.95 < deflated_sharpe(real)["dsr"]
assert deflated_sharpe(real)["best"] == "real_edge"
print("checks passed")
