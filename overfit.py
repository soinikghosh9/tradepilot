"""Multiple-testing control for backtests.

- Probabilistic Sharpe Ratio (Bailey & Lopez de Prado 2012) and Deflated Sharpe Ratio (2014): probability that the
  true Sharpe exceeds a benchmark, correcting for non-normal returns and, for the DSR, for the best of N trials.
- Probability of Backtest Overfitting via combinatorially symmetric cross-validation (Bailey, Borwein, Lopez de Prado,
  Zhu 2017): how often the in-sample winner ranks below the median out of sample.
Sharpe ratios here are per period (daily), not annualised, as the formulas require.
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy import stats

EULER = 0.5772156649


def sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else 0.0


def psr(x: np.ndarray, sr_benchmark: float = 0.0) -> float:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    sr, n = sharpe(x), len(x)
    g3, g4 = stats.skew(x), stats.kurtosis(x, fisher=False)
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return float(stats.norm.cdf((sr - sr_benchmark) * np.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    if n_trials < 2:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(var_sr) * ((1 - EULER) * z1 + EULER * z2))


def deflated_sharpe(trials: pd.DataFrame) -> dict:
    """trials: T x N daily (excess) returns, one column per configuration tried. Deflates the best column."""
    t = trials.dropna()
    srs = t.apply(lambda c: sharpe(c.to_numpy()))
    best = srs.idxmax()
    sr0 = expected_max_sharpe(t.shape[1], float(srs.var(ddof=1)) if t.shape[1] > 1 else 0.0)
    return {"n_trials": int(t.shape[1]), "n_obs": int(len(t)), "best": str(best),
            "best_sharpe_ann": round(float(srs[best] * np.sqrt(252)), 3),
            "expected_max_sharpe_ann_under_null": round(sr0 * np.sqrt(252), 3),
            "psr_vs_0": round(psr(t[best].to_numpy()), 4),
            "dsr": round(psr(t[best].to_numpy(), sr0), 4)}


def pbo(trials: pd.DataFrame, n_blocks: int = 16) -> dict:
    """CSCV probability of backtest overfitting. trials: T x N returns. Uses all C(S, S/2) block splits."""
    t = trials.dropna().to_numpy(float)
    T, N = t.shape
    S = n_blocks - n_blocks % 2
    edges = np.linspace(0, T, S + 1).astype(int)
    cnt = np.array([edges[i + 1] - edges[i] for i in range(S)], float)
    s1 = np.array([t[edges[i]:edges[i + 1]].sum(0) for i in range(S)])
    s2 = np.array([(t[edges[i]:edges[i + 1]] ** 2).sum(0) for i in range(S)])

    def sr(blocks):
        n, a, b = cnt[blocks].sum(), s1[blocks].sum(0), s2[blocks].sum(0)
        m = a / n
        v = (b - n * m ** 2) / (n - 1)
        return m / np.sqrt(np.maximum(v, 1e-18))

    logits, degr = [], []
    all_b = set(range(S))
    for is_b in combinations(range(S), S // 2):
        oos_b = sorted(all_b - set(is_b))
        r_is, r_oos = sr(list(is_b)), sr(oos_b)
        k = int(np.argmax(r_is))
        rank = stats.rankdata(r_oos)[k] / (N + 1)
        logits.append(np.log(rank / (1 - rank)))
        degr.append((r_is[k], r_oos[k]))
    logits = np.array(logits)
    d = np.array(degr) * np.sqrt(252)
    return {"n_trials": N, "n_blocks": S, "n_splits": comb(S, S // 2),
            "pbo": round(float((logits <= 0).mean()), 4),
            "median_is_sharpe_of_winner_ann": round(float(np.median(d[:, 0])), 3),
            "median_oos_sharpe_of_winner_ann": round(float(np.median(d[:, 1])), 3),
            "prob_oos_sharpe_below_0": round(float((d[:, 1] < 0).mean()), 4)}
