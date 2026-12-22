"""Event-based sampling (AFML ch. 2.5): decide *when* to ask the model a question."""

from __future__ import annotations

import numpy as np
import pandas as pd


def cusum_filter(close: pd.Series, h: float | pd.Series,
                 return_side: bool = False,
                 skip: pd.Series | None = None) -> pd.DatetimeIndex | pd.Series:
    """Symmetric CUSUM filter on log returns.

    S⁺_t = max(0, S⁺_{t-1} + r_t),  S⁻_t = min(0, S⁻_{t-1} + r_t).
    An event fires (and both sums reset) when S⁺_t > h or S⁻_t < -h.

    ``h`` may be a constant or a Series aligned to ``close`` (e.g. a multiple of
    rolling volatility), so the filter adapts to the regime. Before the first threshold
    is known no event can fire: filling it backwards would use the future.

    ``skip`` marks bars whose return should count as 0, such as one spanning missing data
    (:func:`afml.bars.spans_silence`).
    """
    r = np.log(close).diff()
    r = (r if skip is None else r.mask(skip)).fillna(0.0).to_numpy()
    hh = (h.reindex(close.index).ffill().fillna(np.inf).to_numpy() if isinstance(h, pd.Series)
          else np.full(len(r), float(h)))
    events, sides, s_pos, s_neg = [], [], 0.0, 0.0
    for i in range(1, len(r)):
        s_pos, s_neg = max(0.0, s_pos + r[i]), min(0.0, s_neg + r[i])
        if s_pos > hh[i] or s_neg < -hh[i]:
            events.append(i)
            sides.append(1 if s_pos > hh[i] else -1)
            s_pos = s_neg = 0.0
    if return_side:  # which direction broke out: a ready-made primary model for meta-labelling
        return pd.Series(sides, index=close.index[events], name="side", dtype=int)
    return close.index[events]


def outside_band(close: pd.Series, window: int = 20, k: float = 2.0) -> pd.Series:
    """True where the close lies more than ``k`` rolling stds from its rolling mean."""
    roll = close.rolling(window)
    return (close - roll.mean()).abs() > k * roll.std()


def band_crossings(close: pd.Series, window: int = 20, k: float = 2.0) -> pd.DatetimeIndex:
    """Bars where the close moves from inside its Bollinger band to outside (AFML 2.5.2.1).

    The first bar with a band has no earlier one to compare with, so it is never a crossing.
    """
    out = outside_band(close, window, k)
    known = close.rolling(window).std().notna()
    inside_before = (known & ~out).shift(fill_value=False)
    return close.index[out & inside_before]


def share_following(events: pd.DatetimeIndex, index: pd.DatetimeIndex) -> float:
    """Share of events on the bar right after another event: how much a trigger repeats."""
    at = np.sort(index.get_indexer(events))
    return float(np.mean(np.diff(at, prepend=-2) == 1))


def block_cv(events: pd.DatetimeIndex, index: pd.DatetimeIndex, n_blocks: int = 20) -> float:
    """Coefficient of variation of events per bar over ``n_blocks`` equal runs of bars.

    0 means every stretch of the sample gets the same event rate. Blocks hold equal numbers of
    *bars*, not days, so a day with many bars does not count as unsteadiness.
    """
    hit = index.isin(events)
    rate = np.array([b.mean() for b in np.array_split(hit, n_blocks)])
    return float(rate.std(ddof=1) / rate.mean())
