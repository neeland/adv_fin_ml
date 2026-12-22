"""A small, honest feature set used by the modelling notebooks (ch. 3, 6-9).

Every feature at bar t uses only bars ≤ t. The order-flow features use the true
aggressor side recorded by the exchange, which AFML's equity data never had.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from afml.fracdiff import frac_diff_ffd


def bar_features(bars: pd.DataFrame, d: float = 0.3,
                 skip: pd.Series | None = None) -> pd.DataFrame:
    """Trailing features per bar.

    * ``ret_{n}``: log return over the last n bars (momentum / reversal)
    * ``vol_{n}``: std of bar log returns over n bars
    * ``ffd``: fractionally differenced log price, order ``d`` (memory with stationarity)
    * ``buy_share`` and its 20-bar mean: share of dollar volume bought by aggressors
    * ``log_duration``: log seconds the bar took to fill (activity clock)
    * ``hl_range``: (high - low) / close inside the bar

    ``skip`` marks bars that span missing data (:func:`afml.bars.spans_silence`). Their return
    is treated as 0, so it does not linger in every trailing window that follows, and their
    own range and duration are left empty.
    """
    logp = np.log(bars["close"])
    r = logp.diff()
    if skip is not None:
        r = r.mask(skip, 0.0)
        logp = logp.iloc[0] + r.fillna(0.0).cumsum()
    f = pd.DataFrame(index=bars.index)
    for n in (1, 5, 20, 50):
        f[f"ret_{n}"] = logp.diff(n)
    for n in (20, 50):
        f[f"vol_{n}"] = r.rolling(n).std()
    f["ffd"] = frac_diff_ffd(logp, d)
    f["buy_share"] = bars["buy_dollar"] / bars["dollar"]
    f["buy_share_20"] = f["buy_share"].rolling(20).mean()
    f["log_duration"] = np.log1p((bars.index - bars["start"]).dt.total_seconds())
    f["hl_range"] = (bars["high"] - bars["low"]) / bars["close"]
    if skip is not None:
        f.loc[skip, ["log_duration", "hl_range"]] = np.nan
    return f
