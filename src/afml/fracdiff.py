"""Fractional differentiation (AFML ch. 5): stationary features that keep memory."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def ffd_weights(d: float, threshold: float = 1e-4, max_len: int = 100_000) -> np.ndarray:
    """Weights of (1-B)^d, truncated once |w_k| < threshold.

    w_0 = 1,  w_k = -w_{k-1} (d - k + 1) / k.  Returned oldest-first, so
    ``np.dot(w, x[t-len(w)+1 : t+1])`` is the differenced value at t.
    """
    w = [1.0]
    for k in range(1, max_len):
        nxt = -w[-1] * (d - k + 1) / k
        if abs(nxt) < threshold:
            break
        w.append(nxt)
    return np.array(w[::-1])


def frac_diff_ffd(series: pd.Series, d: float, threshold: float = 1e-4) -> pd.Series:
    """Fixed-width-window fractional differencing of ``series`` (AFML 5.5).

    The first ``len(weights) - 1`` values are dropped: they lack a full window.
    """
    w = ffd_weights(d, threshold)
    x = series.dropna().to_numpy(dtype=float)
    if len(x) < len(w):
        return pd.Series(dtype=float)
    out = np.convolve(x, w[::-1], mode="valid")
    return pd.Series(out, index=series.dropna().index[len(w) - 1:])


def min_ffd(series: pd.Series, ds: np.ndarray | None = None, threshold: float = 1e-4,
            alpha: float = 0.05) -> pd.DataFrame:
    """For each d: ADF statistic, p-value, and correlation with the original series.

    The smallest d with p-value < ``alpha`` is the most memory you can keep while
    passing a stationarity test (AFML 5.6).
    """
    from statsmodels.tsa.stattools import adfuller

    ds = np.linspace(0, 1, 11) if ds is None else ds
    rows = []
    for d in ds:
        fd = frac_diff_ffd(series, d, threshold)
        with warnings.catch_warnings():  # statsmodels 0.15 warns about its return type
            warnings.simplefilter("ignore", FutureWarning)
            stat, p, *_ = adfuller(fd, maxlag=1, regression="c", autolag=None)
        rows.append((d, stat, p, np.corrcoef(series.loc[fd.index], fd)[0, 1], len(fd)))
    out = pd.DataFrame(rows, columns=["d", "adf_stat", "p_value", "corr", "n_obs"]).set_index("d")
    out.attrs["min_d"] = out.index[out["p_value"] < alpha].min()
    return out
