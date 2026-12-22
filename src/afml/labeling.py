"""Labels (AFML ch. 3): fixed-horizon, triple-barrier and meta-labels."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd


def ewm_vol(close: pd.Series, span: int = 100, skip: pd.Series | None = None) -> pd.Series:
    """Exponentially weighted std of bar log returns: the unit barriers are measured in.

    ``skip`` marks returns to leave out, such as one spanning missing data
    (:func:`afml.bars.spans_silence`). A single such return can inflate the estimate for
    hundreds of bars. The estimate before it is carried over.
    """
    r = np.log(close).diff()
    return (r if skip is None else r.mask(skip)).ewm(span=span).std()


def crosses(t1: pd.Series, skip: pd.Series) -> pd.Series:
    """True for labels whose life (event time, ``t1``] contains a bar marked in ``skip``."""
    n = skip.astype(int).cumsum()
    return n.reindex(t1.to_numpy()).to_numpy() > n.reindex(t1.index)


def fixed_horizon_labels(close: pd.Series, h: int, tau: float) -> pd.Series:
    """The textbook approach AFML argues against: sign of the h-bar return, 0 inside ±tau."""
    r = close.shift(-h) / close - 1
    return pd.Series(np.select([r > tau, r < -tau], [1, -1], 0), index=close.index)[r.notna()]


def vertical_barrier(t_events: pd.DatetimeIndex, close: pd.Series,
                     n_bars: int | None = None, delta: pd.Timedelta | None = None) -> pd.Series:
    """Expiry time for each event: ``n_bars`` bars later or ``delta`` of clock time later.

    Events whose expiry runs off the end of the data get NaT (the label is unknowable).
    """
    pos = close.index.searchsorted(t_events)
    if n_bars is not None:
        end = pos + n_bars
    else:
        end = close.index.searchsorted(t_events + delta)
    t1 = pd.Series(pd.NaT, index=t_events, dtype=close.index.dtype)
    ok = end < len(close)
    t1[ok] = close.index[end[ok]]
    return t1


def triple_barrier(close: pd.Series, t_events: pd.DatetimeIndex, target: pd.Series,
                   t1: pd.Series | None, pt_sl: tuple[float, float] = (1.0, 1.0),
                   side: pd.Series | None = None, min_ret: float = 0.0,
                   zero_at_expiry: bool = False) -> pd.DataFrame:
    """Label each event by which barrier its path touches first (AFML 3.4).

    * upper (profit-take): return ≥ ``pt_sl[0] * target``  → label +1
    * lower (stop-loss):   return ≤ ``-pt_sl[1] * target`` → label -1
    * vertical (``t1``):   neither touched → label = sign of the return at ``t1``

    A barrier multiplier of 0 switches that barrier off. With ``side`` (+1/-1 from a
    primary model) returns are measured in the direction of the bet, and the label
    becomes the *meta-label*: 1 if the bet made money, 0 if not.

    ``target`` must be measured over the same horizon as the expiry. Over H bars a random walk
    spreads by about σ_bar·√H, so pair an H-bar expiry with ``ewm_vol(close) * np.sqrt(H)``.

    ``t1=None`` switches the vertical barrier off. An event that then touches nothing before the
    data ends has no label yet: ``barrier`` is 'open' and ``t1``, ``ret`` and ``label`` are missing.
    ``zero_at_expiry`` labels every vertical touch 0 instead of by the sign of its return.

    Returns columns ``t1`` (touch time), ``ret``, ``barrier`` ('pt'|'sl'|'t1'|'open'), ``label``.
    """
    tgt = target.reindex(t_events)
    keep = tgt.notna() & (tgt > min_ret)
    if t1 is not None:
        keep &= t1.reindex(t_events).notna()
    ev = t_events[keep.to_numpy()]
    px, idx = close.to_numpy(), close.index
    rows = []
    for t0 in ev:
        i0, i1 = idx.get_loc(t0), len(idx) - 1 if t1 is None else idx.get_loc(t1[t0])
        s = 1.0 if side is None else float(side[t0])
        path = (px[i0:i1 + 1] / px[i0] - 1) * s
        up = np.argmax(path >= pt_sl[0] * tgt[t0]) if pt_sl[0] > 0 else 0
        dn = np.argmax(path <= -pt_sl[1] * tgt[t0]) if pt_sl[1] > 0 else 0
        hit_up = pt_sl[0] > 0 and path[up] >= pt_sl[0] * tgt[t0]
        hit_dn = pt_sl[1] > 0 and path[dn] <= -pt_sl[1] * tgt[t0]
        first = min([j for j, h in ((up, hit_up), (dn, hit_dn)) if h], default=len(path) - 1)
        barrier = "pt" if hit_up and first == up else "sl" if hit_dn and first == dn else "t1"
        rows.append((t0, idx[i0 + first], path[first], barrier))
    out = pd.DataFrame(rows, columns=["t0", "t1", "ret", "barrier"]).set_index("t0")
    if side is None:
        out["label"] = np.sign(out["ret"]).astype(int)
    else:
        out["side"] = side.reindex(out.index)
        out["label"] = (out["ret"] > 0).astype(int)
    if zero_at_expiry:
        out.loc[out["barrier"] == "t1", "label"] = 0
    if t1 is None:  # what ran to the end of the data was not closed by any barrier
        still_open = out["barrier"] == "t1"
        out.loc[still_open, "barrier"] = "open"
        out["t1"] = out["t1"].mask(still_open)
        out[["ret", "label"]] = out[["ret", "label"]].mask(still_open)
    return out


def barrier_settings(close: pd.Series, t_events: pd.DatetimeIndex, target: pd.Series,
                     t1: pd.Series) -> pd.DataFrame:
    """Run all eight on/off combinations of [profit-take, stop-loss, expiry] (AFML 3.4).

    One row per setting, on the events that have a known ``t1``: the share of events ended by each
    barrier, the share still ``open`` when the data stops, and the median holding time in bars of
    those that ended. ``[0, 0, 0]`` never ends a trade, so all its events stay open.
    """
    ev = t_events[t1.reindex(t_events).notna().to_numpy()]
    rows = {}
    for pt, sl, expiry in product((1, 0), repeat=3):
        lab = triple_barrier(close, ev, target, t1 if expiry else None, pt_sl=(pt, sl))
        done = lab[lab["barrier"] != "open"]
        held = close.index.get_indexer(done["t1"]) - close.index.get_indexer(done.index)
        share = lab["barrier"].value_counts(normalize=True)
        rows[f"[{pt},{sl},{expiry}]"] = (
            {b: share.get(b, 0.0) for b in ("pt", "sl", "t1", "open")}
            | {"median bars held": np.median(held) if len(held) else np.nan})
    return pd.DataFrame(rows).T.rename_axis("[pt,sl,t1]")


def drop_rare_labels(labels: pd.DataFrame, min_share: float = 0.05) -> pd.DataFrame:
    """Drop the rarest class while it is rarer than ``min_share`` (AFML 3.9, dropLabels).

    One class goes at a time, because removing it raises the share of the others. It stops at
    two classes: with one class left there is nothing to learn.
    """
    while True:
        share = labels["label"].value_counts(normalize=True)
        if len(share) < 3 or share.min() >= min_share:
            return labels
        labels = labels[labels["label"] != share.idxmin()]
