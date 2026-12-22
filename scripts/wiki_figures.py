"""Draw the real-data charts used by the full chapter texts in ``wiki/afml/chapters``.

    uv run python scripts/wiki_figures.py     # needs the full DOGEUSDT 2022-10 file

The SVG files are committed, so building the wiki does not need the data.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from afml import bars, data, filters, labeling

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "wiki" / "afml" / "html" / "img"
VIDEO_DATA = ROOT / "videos" / "data"  # small arrays the lecture videos animate
BLUE, RED, GREEN, GREY = "#257de0", "#dc3c3d", "#1f8a3b", "#8a8a8a"
plt.rcParams.update({"figure.figsize": (9.4, 3.3), "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.hashsalt": "afml",
                     "figure.facecolor": "white"})


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(IMG / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)
    print(f"{name}.svg")


def ch02(trades: pd.DataFrame) -> None:
    video: dict = {}
    n = int(48 * (trades.index[-1] - trades.index[0]) / pd.Timedelta("1D"))
    dollars = trades["dollar"].sum()

    fig, ax = plt.subplots()
    for label, b, color in (("time bars (30 min)", bars.time_bars(trades, "30min"), GREY),
                            ("dollar bars", bars.dollar_bars(trades, dollars / n), BLUE)):
        per_day = b["close"].resample("1D").size()
        october = pd.date_range("2022-10-01", periods=31, freq="D", tz=per_day.index.tz)
        video[label.split()[0] + "_per_day"] = per_day.reindex(october, fill_value=0).tolist()
        ax.plot(per_day.index.day, per_day.where(per_day > 0), "o-", ms=4, color=color, label=label)
    ax.axvspan(28.5, 29.5, color=RED, alpha=0.15, lw=0)
    ax.text(28.4, 3, "no data", color=RED, ha="right")
    ax.set(yscale="log", xlabel="day of October 2022", ylabel="bars per day (log)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "ch02-bars-per-day")

    before = trades.loc[:"2022-10-28 23:59:59.999"]
    n = 48 * 28
    fig, ax = plt.subplots()
    edges = np.linspace(-10, 10, 61)
    by_dollar = bars.dollar_bars(before, before["dollar"].sum() / n)
    for label, b, color in (("time bars", bars.time_bars(before, "30min"), RED),
                            ("dollar bars", by_dollar, BLUE)):
        r = np.log(b["close"]).diff().dropna()
        dens, _ = np.histogram((r - r.mean()) / r.std(), edges, density=True)
        video[label.split()[0] + "_density"] = dens.round(5).tolist()
        ax.plot((edges[1:] + edges[:-1]) / 2, np.where(dens > 0, dens, np.nan), "o-", ms=4,
                color=color, label=label)
    x = np.linspace(-4.2, 4.2, 200)
    ax.plot(x, stats.norm.pdf(x), "--", color="#333", label="normal")
    ax.set(yscale="log", ylim=(5e-4, 1.5), xlabel="return, in standard deviations",
           ylabel="density (log)")
    ax.legend(frameon=False)
    save(fig, "ch02-returns")

    free = bars.information_bars(trades, "imbalance", "tick", expected_ticks=2000, span=100,
                                 clip=(0, np.inf))["n_ticks"]
    collapsed = (free.rolling(1000, min_periods=1).median() <= 1).to_numpy()
    end = min(int(collapsed.argmax()) + 3000, len(free))
    fig, ax = plt.subplots()
    part = free.to_numpy()[:end]
    video["imbalance_free_ticks"] = part[:: max(1, end // 1500)].tolist()
    ax.plot(np.arange(end), part, ",", color=BLUE, alpha=0.5, rasterized=True)
    ax.plot(pd.Series(part).rolling(201, center=True, min_periods=1).median(), color=RED,
            label="running median")
    ax.set(yscale="log", xlabel="bar number", ylabel="trades per bar (log)")
    ax.legend(frameon=False)
    save(fig, "ch02-imbalance-collapse")

    close = bars.dollar_bars(trades, dollars / 6000)["close"]
    side = filters.cusum_filter(close, 2 * labeling.ewm_vol(close, span=100), return_side=True)
    lo = 1200
    pos = pd.Series(np.arange(len(close)), close.index)
    fig, ax = plt.subplots()
    ax.plot(np.arange(400), close.to_numpy()[lo:lo + 400], color=GREY, lw=1.2)
    for s, marker, color, label in ((1, "^", GREEN, "up event"), (-1, "v", RED, "down event")):
        i = pos[side.index[side == s]].to_numpy()
        i = i[(i >= lo) & (i < lo + 400)]
        ax.scatter(i - lo, close.to_numpy()[i], marker=marker, color=color, zorder=3, label=label)
    ax.set(xlabel="dollar bar", ylabel="DOGE/USDT")
    ax.legend(frameon=False)
    save(fig, "ch02-cusum")
    video["cusum_close"] = close.to_numpy()[lo:lo + 400].round(6).tolist()
    side = side.reindex(close.index).fillna(0).to_numpy().astype(int)
    video["cusum_side"] = side[lo:lo + 400].tolist()
    video["hist_edges"] = edges.tolist()
    VIDEO_DATA.mkdir(parents=True, exist_ok=True)
    (VIDEO_DATA / "ch02.json").write_text(json.dumps(video, separators=(",", ":")))


def ch03(trades: pd.DataFrame) -> None:
    """Labels on 6,000 dollar bars: the set-up of notebook 03_labelling, measured."""
    from sklearn.ensemble import RandomForestClassifier

    from afml import cv, features

    video: dict = {}
    db = bars.dollar_bars(trades, trades["dollar"].sum() / 6000)
    close = db["close"]
    vol = labeling.ewm_vol(close, span=100)
    side = filters.cusum_filter(close, 1.5 * vol, return_side=True)
    t1 = labeling.vertical_barrier(side.index, close, n_bars=20)
    print(f"bars {len(db)}  events {len(side)}  long share {(side > 0).mean():.3f}")

    tau = vol.median()
    fh = labeling.fixed_horizon_labels(close, h=20, tau=tau)
    zero = fh.eq(0).groupby(fh.index.floor("1D")).mean()
    print(f"fixed horizon: tau {tau:.5f}; zero share overall {fh.eq(0).mean():.3f}, "
          f"by day min {zero.min():.3f} ({zero.idxmin():%d %b}) max {zero.max():.3f} ({zero.idxmax():%d %b})")
    video["fh_zero_share"] = zero.round(4).tolist()
    video["fh_days"] = [int(d.day) for d in zero.index]
    fig, ax = plt.subplots()
    ax.bar(zero.index.day, 100 * zero, color=GREY)
    ax.set(xlabel="day of October 2022", ylabel="label 0, % of bars", ylim=(0, 100))
    save(fig, "ch03-fixed-horizon")

    tb = labeling.triple_barrier(close, side.index, target=vol, t1=t1, pt_sl=(1, 1))
    mix = tb["barrier"].value_counts(normalize=True)
    print("triple barrier (1,1):", len(tb), mix.round(3).to_dict(),
          "labels", tb["label"].value_counts(normalize=True).round(3).to_dict())
    print("t1 label signs:", tb.loc[tb.barrier == "t1", "label"].value_counts().to_dict())
    held = [close.index.get_loc(b) - close.index.get_loc(a) for a, b in zip(tb.index, tb["t1"], strict=True)]
    print(f"bars held: median {np.median(held):.0f}, mean {np.mean(held):.1f}")
    for cfg in ((1, 1), (2, 1), (1, 2), (2, 2), (1, 0), (0, 1), (0, 0)):
        x = labeling.triple_barrier(close, side.index, target=vol, t1=t1, pt_sl=cfg)
        print(f"  pt_sl={cfg}: barrier {x['barrier'].value_counts(normalize=True).round(3).to_dict()}")
    video["barrier_mix"] = {k: round(float(v), 4) for k, v in mix.items()}

    ev = tb.index[len(tb) // 2]
    i0, i1 = close.index.get_loc(ev), close.index.get_loc(t1[ev])
    path = close.iloc[i0:i1 + 1].to_numpy()
    video["example_path"] = (path / path[0] - 1).round(6).tolist()
    video["example_target"] = float(vol[ev])
    video["example_barrier"] = tb.loc[ev, "barrier"]
    print("example event", ev, tb.loc[ev, "barrier"], f"target {vol[ev]:.5f}")

    meta = labeling.triple_barrier(close, side.index, vol, t1, pt_sl=(1, 1), side=side)
    X = features.bar_features(db).reindex(meta.index).assign(side=meta["side"])
    ok = X.notna().all(axis=1)
    X, y, t1m = X[ok], meta.loc[ok, "label"], meta.loc[ok, "t1"]
    rf = RandomForestClassifier(n_estimators=300, max_features=1, min_weight_fraction_leaf=0.05,
                                class_weight="balanced_subsample", n_jobs=-1, random_state=0)
    proba = pd.Series(np.nan, index=y.index)
    for train, test in cv.PurgedKFold(n_splits=5, t1=t1m, embargo_pct=0.01).split(X):
        proba.iloc[test] = rf.fit(X.iloc[train], y.iloc[train]).predict_proba(X.iloc[test])[:, 1]
    base = y.mean()
    q = np.linspace(0.40, 0.60, 21)
    prec = [float(y[proba > t].mean()) if (proba > t).sum() >= 20 else None for t in q]
    taken = [float((proba > t).mean()) for t in q]
    print(f"meta: {len(y)} bets, primary precision {base:.3f}")
    for t, p_, k in zip(q[::5], prec[::5], taken[::5], strict=True):
        print(f"  threshold {t:.2f}: precision {p_}, share taken {k:.3f}")
    pred = proba > 0.5
    tp = (pred & (y == 1)).sum()
    prec5, rec5 = tp / max(pred.sum(), 1), tp / max((y == 1).sum(), 1)
    print(f"  at 0.5: precision {prec5:.3f} recall {rec5:.3f} F1 {2 * prec5 * rec5 / (prec5 + rec5):.3f}; "
          f"primary F1 {2 * base / (1 + base):.3f}")
    video.update(meta_q=q.round(3).tolist(), meta_precision=prec, meta_taken=taken, meta_base=float(base))
    fig, ax = plt.subplots()
    ax.plot(q, 100 * np.array(prec, dtype=float), "o-", ms=4, color=BLUE, label="precision of bets taken")
    ax.axhline(100 * base, color=GREY, ls="--", label="primary model alone")
    ax.set(xlabel="meta-model threshold", ylabel="% of bets that made money")
    ax2 = ax.twinx()
    ax2.plot(q, 100 * np.array(taken), color=RED, label="share of bets taken")
    ax2.set(ylabel="% of bets taken", ylim=(0, 100))
    ax2.spines["right"].set_visible(True)
    fig.legend(frameon=False, loc="upper center", ncol=3)
    save(fig, "ch03-meta")
    (VIDEO_DATA / "ch03.json").write_text(json.dumps(video, separators=(",", ":")))


if __name__ == "__main__":
    import sys

    trades = data.load_trades()
    for name in sys.argv[1:] or ["ch02", "ch03"]:
        globals()[name](trades)
