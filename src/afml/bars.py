"""Bars: turning ticks into a series you can model (AFML ch. 2.1).

Every bar function returns the same frame (see :func:`aggregate`), indexed by the
time of the bar's *last* trade, so a bar is only known once it has closed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BAR_COLUMNS = ["open", "high", "low", "close", "volume", "dollar", "vwap",
               "n_ticks", "buy_dollar", "start", "silence"]


def aggregate(trades: pd.DataFrame, bar_id: np.ndarray) -> pd.DataFrame:
    """Collapse ticks that share a ``bar_id`` (non-decreasing ints) into OHLCV bars.

    Trades stamped with the same millisecond are kept in one bar: they are one
    sweep through the book, and splitting them would give two bars with the same
    close time (a non-unique index that breaks every later join).

    ``silence`` is the longest wait for a trade inside the bar, counting the wait since the
    previous bar's last trade. A missing day can sit in the *middle* of a dollar bar, where
    comparing one bar's close with the next bar's start would never find it.
    """
    t = trades.index.asi8
    if len(t) > 1 and (np.diff(t) == 0).any():
        last_in_ms = np.r_[t[1:] != t[:-1], True]
        bar_id = pd.Series(np.where(last_in_ms, bar_id, np.nan)).bfill().to_numpy()
        bar_id = pd.factorize(bar_id)[0]
    wait = trades.index.to_series().diff().fillna(pd.Timedelta(0)).to_numpy()
    g = trades.assign(_bar=bar_id, _t=trades.index, _wait=wait,
                      _buy=np.where(trades["side"] > 0, trades["dollar"], 0.0)).groupby("_bar")
    bars = pd.DataFrame({
        "open": g["price"].first(),
        "high": g["price"].max(),
        "low": g["price"].min(),
        "close": g["price"].last(),
        "volume": g["qty"].sum(),
        "dollar": g["dollar"].sum(),
        "n_ticks": g["price"].size(),
        "buy_dollar": g["_buy"].sum(),
        "start": g["_t"].first(),
        "silence": g["_wait"].max(),
        "end": g["_t"].last(),
    })
    bars["vwap"] = bars["dollar"] / bars["volume"]
    return bars.set_index("end").rename_axis("time")[BAR_COLUMNS]


def time_bars(trades: pd.DataFrame, freq: str = "5min") -> pd.DataFrame:
    """Sample every ``freq`` of clock time. Empty intervals produce no bar."""
    t = trades.index.floor(freq)
    return aggregate(trades, pd.factorize(t)[0])


def _threshold_bars(trades: pd.DataFrame, x: np.ndarray, threshold: float) -> pd.DataFrame:
    # A bar closes when the running total crosses a multiple of the threshold.
    # Using the cumulative sum (not a reset counter) is vectorised; a single huge
    # trade then closes one bar rather than spawning several empty ones.
    return aggregate(trades, (np.cumsum(x) // threshold).astype(np.int64))


def tick_bars(trades: pd.DataFrame, n: int) -> pd.DataFrame:
    """Sample every ``n`` trades."""
    return aggregate(trades, np.arange(len(trades)) // n)


def volume_bars(trades: pd.DataFrame, v: float) -> pd.DataFrame:
    """Sample every ``v`` units of the asset traded."""
    return _threshold_bars(trades, trades["qty"].to_numpy(), v)


def dollar_bars(trades: pd.DataFrame, d: float) -> pd.DataFrame:
    """Sample every ``d`` dollars (USDT) traded."""
    return _threshold_bars(trades, trades["dollar"].to_numpy(), d)


def tick_rule(price: pd.Series | np.ndarray) -> np.ndarray:
    """AFML's tick rule: b_t = sign(Δp_t), carrying the last sign through zero changes.

    It *estimates* the aggressor side from prices alone. Our data also records
    the true side, so you can measure how often the rule is wrong.
    """
    p = np.asarray(price, dtype=float)
    b = np.sign(np.diff(p, prepend=p[0]))
    s = pd.Series(b).replace(0, np.nan).ffill().fillna(1.0)
    return s.to_numpy().astype(np.int8)


def information_bars(trades: pd.DataFrame, kind: str = "imbalance", weight: str = "tick",
                     side: str = "tick_rule", expected_ticks: int = 1000,
                     span: int = 20, clip: tuple[float, float] = (0.1, 10.0)) -> pd.DataFrame:
    """Imbalance or run bars (AFML 2.3.2): sample when order flow is more one-sided than expected.

    For each tick, ``b_t`` is the side (+1/-1) and ``w_t`` the weight (1, qty or dollars).

    * ``kind="imbalance"``: θ_T = Σ b_t w_t; close the bar when |θ_T| ≥ E[T]·|E[b w]|.
    * ``kind="run"``: θ_T = max(Σ_{b=+1} w_t, Σ_{b=-1} w_t); close the bar when
      θ_T ≥ E[T]·max(P[b=+1]·E[w|b=+1], P[b=-1]·E[w|b=-1]).

    The expectations are exponentially weighted means over the last ``span`` bars.
    ``clip`` bounds E[T] to a multiple of ``expected_ticks``. Without it the
    threshold feeds back on itself: short bars lower E[T], which makes bars
    shorter still. Try ``clip=(0, np.inf)`` to watch that happen.
    """
    if kind not in ("imbalance", "run"):
        raise ValueError("kind must be 'imbalance' or 'run'")
    b = (tick_rule(trades["price"]) if side == "tick_rule" else trades["side"].to_numpy())
    b = b.astype(float)
    w = {"tick": np.ones(len(trades)), "volume": trades["qty"].to_numpy(),
         "dollar": trades["dollar"].to_numpy()}[weight].astype(float)
    bw = b * w

    alpha = 2.0 / (span + 1)
    lo, hi = clip[0] * expected_ticks, clip[1] * expected_ticks
    warm = slice(0, min(expected_ticks, len(trades)))
    e_t = float(expected_ticks)
    e_bw = bw[warm].mean()                         # E[b w]
    e_up = np.where(b[warm] > 0, w[warm], 0).mean()  # P[b=+1] E[w | b=+1]
    e_dn = np.where(b[warm] < 0, w[warm], 0).mean()  # P[b=-1] E[w | b=-1]

    bar_id = np.empty(len(trades), dtype=np.int64)
    current, start, theta, up, dn = 0, 0, 0.0, 0.0, 0.0
    for i in range(len(trades)):
        bar_id[i] = current
        if kind == "imbalance":
            theta += bw[i]
            done = abs(theta) >= e_t * abs(e_bw)
        else:
            if b[i] > 0:
                up += w[i]
            else:
                dn += w[i]
            done = max(up, dn) >= e_t * max(e_up, e_dn)
        if done:
            n = i - start + 1
            e_t = min(max((1 - alpha) * e_t + alpha * n, lo), hi)
            seg = slice(start, i + 1)
            e_bw = (1 - alpha) * e_bw + alpha * bw[seg].mean()
            e_up = (1 - alpha) * e_up + alpha * up / n
            e_dn = (1 - alpha) * e_dn + alpha * dn / n
            current, start, theta, up, dn = current + 1, i + 1, 0.0, 0.0, 0.0
    return aggregate(trades, bar_id)


def spans_silence(bars: pd.DataFrame, max_gap: str = "1h") -> pd.Series:
    """True for bars whose return covers more than ``max_gap`` without a single trade."""
    return bars["silence"] > pd.Timedelta(max_gap)


def spliced_close(bars: pd.DataFrame, max_gap: str = "1h") -> pd.Series:
    """Close prices with the step across missing data taken out.

    Returns that cover a silence longer than ``max_gap`` count as 0, and the rest are compounded
    from the first close. Every other return is unchanged. Later *levels* shift by a constant
    factor, so use this for returns, signals and memory tests, not as a price to trade at.
    """
    r = np.log(bars["close"]).diff().mask(spans_silence(bars, max_gap), 0.0).fillna(0.0)
    return (bars["close"].iloc[0] * np.exp(r.cumsum())).rename("close")


def bar_stats(bars: pd.DataFrame, by: str = "1D", max_gap: str | None = None) -> pd.Series:
    """The properties AFML uses to compare bar types.

    ``max_gap`` drops returns that cover a longer silence than that (see
    :func:`spans_silence`): one return over a missing day can dominate every statistic.

    * ``bars_per_day_cv``: coefficient of variation of daily bar counts (stability)
    * ``ret_autocorr``: lag-1 autocorrelation of log returns (closer to 0 is better)
    * ``jarque_bera``: normality statistic of log returns (lower is closer to Gaussian)
    * ``ret_var_of_var``: variance of return variances over 20 equal chunks (heteroskedasticity)
    """
    from scipy import stats

    r = np.log(bars["close"]).diff()
    if max_gap is not None:
        r = r[~spans_silence(bars, max_gap)]
    r = r.dropna()
    counts = bars["close"].resample(by).size()
    counts = counts[counts > 0]  # days with no data at all are a data problem, not a bar property
    chunks = np.array_split(r.to_numpy(), 20)
    return pd.Series({
        "n_bars": len(bars),
        "bars_per_day_cv": counts.std() / counts.mean(),
        "ret_autocorr": r.autocorr(1),
        "jarque_bera": stats.jarque_bera(r / r.std()).statistic,
        "ret_var_of_var": np.var([c.var() / r.var() for c in chunks if len(c) > 1]),
    })
