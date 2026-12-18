"""Backtest statistics and selection bias (AFML ch. 11, 12 and 14).

All Sharpe ratios here are *per observation*, not annualised: the tests need the
sample size and the Sharpe ratio in the same units.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew


def sharpe(returns) -> float:
    """Mean over standard deviation, per observation. 0 for a constant series."""
    r = np.asarray(returns, dtype=float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd > 0 else 0.0


def psr(returns, benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe ratio (AFML 14.7.2): P[true SR > benchmark].

    Z = (SR - SR*)·sqrt(T-1) / sqrt(1 - γ3·SR + (γ4-1)/4·SR²), with skewness γ3 and
    (non-excess) kurtosis γ4. Negative skew and fat tails widen the error bar.
    Assumes returns are serially independent.
    """
    r = np.asarray(returns, dtype=float)
    sr = sharpe(r)
    var = 1 - skew(r) * sr + (kurtosis(r, fisher=False) - 1) / 4 * sr**2
    return float(norm.cdf((sr - benchmark) * np.sqrt(len(r) - 1) / np.sqrt(var)))


def expected_max_sharpe(trial_sharpes) -> float:
    """False strategy theorem (AFML 14.7.3): the best SR you expect from N skill-less trials.

    E[max] ≈ sd(SR)·((1-γ)·Z⁻¹[1 - 1/N] + γ·Z⁻¹[1 - 1/(N·e)]), γ = Euler-Mascheroni.
    """
    s = np.asarray(trial_sharpes, dtype=float)
    n = len(s)
    if n < 2:
        return 0.0
    g = np.euler_gamma
    return float(s.std(ddof=1) * ((1 - g) * norm.ppf(1 - 1 / n)
                                  + g * norm.ppf(1 - 1 / (n * np.e))))


def dsr(returns, trial_sharpes) -> float:
    """Deflated Sharpe ratio: PSR against the best Sharpe luck alone would have produced."""
    return psr(returns, expected_max_sharpe(trial_sharpes))


def pbo(trials: pd.DataFrame, n_blocks: int = 10) -> float:
    """Probability of backtest overfitting by CSCV (AFML 11.6, 12).

    ``trials``: one column of returns per strategy tried. Cut time into ``n_blocks``; for every
    way to call half of them in-sample, pick the best in-sample strategy and rank it out of
    sample. PBO is the share of splits in which that winner lands at or below the median.
    """
    blocks = np.array_split(trials.to_numpy(dtype=float), n_blocks)
    n = np.array([len(b) for b in blocks])[:, None]
    s1 = np.array([b.sum(axis=0) for b in blocks])
    s2 = np.array([(b**2).sum(axis=0) for b in blocks])

    def block_sharpe(idx):
        m = n[idx].sum()
        mean = s1[idx].sum(axis=0) / m
        sd = np.sqrt(np.maximum(s2[idx].sum(axis=0) / m - mean**2, 1e-300))
        return mean / sd

    bad, splits = 0, list(combinations(range(n_blocks), n_blocks // 2))
    for ins in splits:
        outs = [i for i in range(n_blocks) if i not in ins]
        best = np.argmax(block_sharpe(list(ins)))
        oos = block_sharpe(outs)
        bad += (oos < oos[best]).mean() + (np.sum(oos == oos[best]) - 1) / 2 / len(oos) <= 0.5
    return bad / len(splits)


def cluster_ci(values: pd.Series, clusters, level: float = 0.95, n_boot: int = 4000,
               seed: int = 0) -> tuple[float, float, float]:
    """Mean and bootstrap interval, resampling whole clusters (e.g. calendar months).

    Coins move together, so two coins in one month are not two independent observations.
    """
    df = pd.DataFrame({"v": np.asarray(values, dtype=float), "c": np.asarray(clusters)}).dropna()
    g = df.groupby("c")["v"].agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    means = g[pick, 0].sum(axis=1) / g[pick, 1].sum(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(df["v"].mean()), float(lo), float(hi)
