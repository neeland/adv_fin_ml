"""Bug hunt 2: purged k-fold with an embargo (AFML 7.4) as it shipped until Dec 2026.

Fix ``split`` here so the test in ``test_bug_hunts.py`` passes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def split(t1: pd.Series, n_splits: int = 5, embargo_pct: float = 0.0):
    """Yield (train, test) positions. ``t1``: label end time, indexed by label start time."""
    n = len(t1)
    t0, t1v = t1.index.to_numpy(), t1.to_numpy()
    idx = np.arange(n)
    embargo = int(n * embargo_pct)
    for test in np.array_split(idx, n_splits):
        lo, hi = t0[test[0]], t1v[test].max()
        purged = (t0 <= hi) & (t1v >= lo)
        emb = np.zeros(n, dtype=bool)
        emb[test[-1] + 1:min(test[-1] + 1 + embargo, n)] = True  # 🐞 where does this start?
        yield idx[~purged & ~emb], test
