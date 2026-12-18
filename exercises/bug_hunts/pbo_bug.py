"""Bug hunt 1: probability of backtest overfitting (AFML 11.6) as it shipped until Dec 2026.

The test in ``test_bug_hunts.py`` feeds it pure noise. Fix ``pbo`` here so the test passes.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def pbo(trials: pd.DataFrame, n_blocks: int = 10) -> float:
    """Share of CSCV splits in which the in-sample winner ranks at or below the median out of
    sample. One column of returns per strategy tried."""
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
        # 🐞 somewhere on the next line
        bad += (oos < oos[best]).mean() + (np.sum(oos == oos[best]) - 1) / 2 / len(oos) <= 0.5
    return bad / len(splits)
