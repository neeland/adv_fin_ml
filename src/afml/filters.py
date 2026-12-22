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
