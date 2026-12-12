"""Sample weights (AFML ch. 4): overlapping labels are not IID, so weight them.

Every label i spans bars [t0_i, t1_i]. Bars covered by many labels are counted
many times; these functions measure and correct for that.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def num_concurrent(bar_index: pd.DatetimeIndex, t1: pd.Series) -> pd.Series:
    """c_t: how many labels span each bar (AFML 4.3)."""
    i0 = bar_index.searchsorted(t1.index)
    i1 = bar_index.searchsorted(t1.to_numpy(), side="right")
    delta = np.zeros(len(bar_index) + 1)
    np.add.at(delta, i0, 1)
    np.add.at(delta, i1, -1)
    return pd.Series(np.cumsum(delta[:-1]), index=bar_index)


def average_uniqueness(bar_index: pd.DatetimeIndex, t1: pd.Series,
                       c: pd.Series | None = None) -> pd.Series:
    """ū_i: the mean of 1/c_t over the bars label i spans (AFML 4.4)."""
    c = num_concurrent(bar_index, t1) if c is None else c
    inv = np.concatenate([[0.0], np.cumsum(1.0 / c.clip(lower=1).to_numpy())])
    i0 = bar_index.searchsorted(t1.index)
    i1 = bar_index.searchsorted(t1.to_numpy(), side="right")
    return pd.Series((inv[i1] - inv[i0]) / (i1 - i0), index=t1.index)


def indicator_matrix(bar_index: pd.DatetimeIndex, t1: pd.Series) -> np.ndarray:
    """1_{t,i} = 1 if label i spans bar t. Shape (bars, labels); only the bars some label uses."""
    i0 = bar_index.searchsorted(t1.index)
    i1 = bar_index.searchsorted(t1.to_numpy(), side="right")
    lo, hi = i0.min(), i1.max()
    m = np.zeros((hi - lo, len(t1)), dtype=np.float32)
    for j, (a, b) in enumerate(zip(i0, i1, strict=True)):
        m[a - lo:b - lo, j] = 1.0
    return m


def sequential_bootstrap(ind: np.ndarray, n_samples: int | None = None,
                         rng: np.random.Generator | None = None) -> np.ndarray:
    """Draw labels one at a time, favouring those that overlap least with the draws so far.

    P(pick j) ∝ the average uniqueness j *would* have if added to the sample (AFML 4.5.3).
    """
    rng = np.random.default_rng() if rng is None else rng
    n_samples = ind.shape[1] if n_samples is None else n_samples
    span = ind.sum(axis=0)
    c = np.zeros(ind.shape[0])
    picks = np.empty(n_samples, dtype=np.int64)
    for k in range(n_samples):
        u = (ind / (c[:, None] + 1)).sum(axis=0) / span  # ū_j if j were added
        j = rng.choice(ind.shape[1], p=u / u.sum())
        picks[k] = j
        c += ind[:, j]
    return picks


def mean_uniqueness_of_sample(ind: np.ndarray, picks: np.ndarray) -> float:
    """Average uniqueness of a bootstrap sample: the quantity sequential bootstrap raises."""
    sub = ind[:, picks]
    c = sub.sum(axis=1, keepdims=True)
    u = np.divide(sub, c, out=np.zeros_like(sub), where=c > 0).sum(axis=0) / sub.sum(axis=0)
    return float(u.mean())


def return_attribution(close: pd.Series, t1: pd.Series, c: pd.Series | None = None) -> pd.Series:
    """w_i ∝ |Σ_t r_t / c_t| over label i's span (AFML 4.6).

    Weights each label by the absolute return it uniquely owns.

    Normalised to sum to the number of labels.
    """
    c = num_concurrent(close.index, t1) if c is None else c
    r = np.log(close).diff().fillna(0.0) / c.clip(lower=1)
    cum = np.concatenate([[0.0], np.cumsum(r.to_numpy())])
    i0 = close.index.searchsorted(t1.index)
    i1 = close.index.searchsorted(t1.to_numpy(), side="right")
    w = pd.Series(np.abs(cum[i1] - cum[i0 + 1]), index=t1.index)
    return w * len(w) / w.sum()


def time_decay(uniqueness: pd.Series, last_weight: float = 1.0) -> pd.Series:
    """Linear decay over *cumulative uniqueness*, not clock time (AFML 4.7).

    The newest label gets weight 1; the oldest gets ``last_weight``. A negative
    ``last_weight`` zeroes out the oldest fraction of the history entirely.
    """
    x = uniqueness.sort_index().cumsum()
    total = x.iloc[-1]
    slope = (1 - last_weight) / total if last_weight >= 0 else 1 / ((last_weight + 1) * total)
    const = 1 - slope * x.iloc[-1]
    return (const + slope * x).clip(lower=0)
