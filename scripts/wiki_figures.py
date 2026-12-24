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


def diagrams(_: pd.DataFrame | None = None) -> None:
    """Concept pictures for both chapters. They use the slides' worked examples, not market data."""
    # one figure, three dates
    fig, ax = plt.subplots(figsize=(9.4, 2.2))
    day = {"previous\nfigure released": (45, GREEN), "quarter ends\n31 Mar": (90, GREY),
           "trade on\n15 Apr": (105, BLUE), "this figure\nreleased 10 May": (130, GREEN),
           "revised\nin August": (225, RED)}
    ax.plot([20, 245], [0, 0], color="#333", lw=1.5)
    for k, (label, (x, color)) in enumerate(day.items()):
        up = k % 2 == 0
        ax.plot(x, 0, "o", ms=9, color=color, zorder=3)
        ax.text(x, 0.35 if up else -0.35, label, ha="center", va="bottom" if up else "top", color=color)
    ax.axvspan(90, 130, ymin=0.46, ymax=0.54, color=RED, alpha=0.2, lw=0)
    ax.text(150, 0.3, "shaded: describes the past,\nbut nobody knows it yet", fontsize=9, color=RED)
    ax.set(xlim=(15, 250), ylim=(-1.4, 1.4))
    ax.axis("off")
    save(fig, "ch02-dates")

    # CUSUM on the worked example
    r = np.array([0.6, 0.5, -0.3, 0.4, -0.9, -0.7, 0.2])
    price, up, down, s_up, s_dn = np.r_[0, r.cumsum()], [0.0], [0.0], 0.0, 0.0
    events = []
    for i, x in enumerate(r, 1):
        s_up, s_dn = max(0.0, s_up + x), min(0.0, s_dn + x)
        up.append(s_up)
        down.append(s_dn)
        if s_up > 1 or s_dn < -1:
            events.append((i, s_up > 1))
            s_up = s_dn = 0.0
    fig, axes = plt.subplots(1, 2)
    axes[0].plot(price, "o-", color="#333")
    for i, is_up in events:
        axes[0].plot(i, price[i], "^" if is_up else "v", ms=13, color=GREEN if is_up else RED)
    axes[0].set(xlabel="step", ylabel="price change so far, %", title="price, with the two events")
    step = np.arange(8)
    axes[1].bar(step, up, color=GREEN, width=0.6, label="S⁺, rise from the low")
    axes[1].bar(step, down, color=RED, width=0.6, label="S⁻, fall from the high")
    for h in (1, -1):
        axes[1].axhline(h, color="#333", ls="--", lw=1)
    axes[1].set(xlabel="step", ylim=(-2, 2.6), title="the two totals, and the threshold ±1")
    axes[1].legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "ch02-cusum-steps")

    # the triple barrier on the worked example
    path = np.array([0, 1, -0.5, 2.5, 1, -2.5])
    fig, ax = plt.subplots()
    ax.fill_between([0, 5], -2, 2, color=BLUE, alpha=0.06, lw=0)
    ax.plot([0, 5], [2, 2], "--", color=GREEN)
    ax.plot([0, 5], [-2, -2], "--", color=RED)
    ax.plot([5, 5], [-2, 2], "--", color="#333")
    ax.plot(range(3, 6), path[3:], "o-", color="#bbb")
    ax.plot(range(4), path[:4], "o-", color=BLUE, lw=2.5)
    ax.plot(3, 2.5, "o", ms=15, mfc="none", mec=GREEN, mew=2.5)
    ax.text(3.15, 2.75, "first touch: label +1", color=GREEN)
    ax.text(0.05, 2.15, "profit-take +2%", color=GREEN)
    ax.text(0.05, -2.6, "stop-loss −2%", color=RED)
    ax.text(5.08, 0, "expiry", va="center")
    ax.text(4.0, 0.35, "never counted", color="#888", ha="right")
    ax.set(xlim=(-0.1, 5.6), ylim=(-3.1, 3.4), xlabel="bars after the event", ylabel="return, %")
    save(fig, "ch03-triple-barrier")

    # two models, two jobs
    fig, ax = plt.subplots(figsize=(9.4, 2.8))
    boxes = [("event", "when to ask", GREY), ("primary model", "side: +1 or −1", BLUE),
             ("secondary model", "chance of paying", BLUE), ("position", "side × size", GREY)]
    ax.add_patch(plt.Rectangle((3.35, -1.5), 3.35, 1, fill=False, ec=GREEN, lw=2, ls="--"))
    ax.text(5.025, -0.8, "triple barrier", ha="center", weight="bold", color=GREEN)
    ax.text(5.025, -1.2, "past sides: did each one pay? 1 or 0", ha="center", fontsize=9.5)
    ax.annotate("", (5.025, -0.03), (5.025, -0.47),
                arrowprops={"arrowstyle": "->", "color": GREEN, "lw": 1.5, "ls": "--"})
    ax.text(5.15, -0.33, "training only", color=GREEN, fontsize=9.5)
    for k, (head, body, color) in enumerate(boxes):
        ax.add_patch(plt.Rectangle((k * 2.1, 0), 1.65, 1, fill=False, ec=color, lw=2))
        ax.text(k * 2.1 + 0.825, 0.7, head, ha="center", weight="bold", color=color)
        ax.text(k * 2.1 + 0.825, 0.32, body, ha="center", va="center", fontsize=9.5)
        if k:
            ax.annotate("", (k * 2.1 - 0.04, 0.5), (k * 2.1 - 0.41, 0.5),
                        arrowprops={"arrowstyle": "->", "color": "#333", "lw": 1.5})
    ax.set(xlim=(-0.05, 8.05), ylim=(-1.55, 1.05))
    ax.axis("off")
    save(fig, "ch03-meta-flow")


def event_rates(close: pd.Series, k: float, scaled: bool, skip: pd.Series | None):
    """Number of CUSUM events and their rate in 20 equal blocks of bars."""
    vol = labeling.ewm_vol(close, skip=skip)
    events = filters.cusum_filter(close, k * (vol if scaled else vol.median()), skip=skip)
    hit = close.index.isin(events)
    return hit.sum(), np.array([b.mean() for b in np.array_split(hit, 20)])


def tape_window(trades: pd.DataFrame, pieces: int = 8, seconds: int = 24) -> dict:
    """Two hours of trades cut into ``pieces`` bars by each rule, for the re-cut animation.

    The marks are ``seconds``-long cells of the real tape: last price, dollars and net side.
    The cuts come from every trade, not from the cells.
    """
    w = trades.loc["2022-10-24 18:00":"2022-10-24 19:59:59.999"]
    second = ((w.index - w.index[0].floor("h")) / pd.Timedelta("1s")).to_numpy()
    cell = w.assign(signed=w["dollar"] * w["side"]).groupby((second // seconds).astype(int))
    out = {"seconds": seconds, "price": cell["price"].last().tolist(), "cell": list(cell.groups),
           "dollar": cell["dollar"].sum().round(0).tolist(), "n": cell["price"].size().tolist(),
           "side": np.sign(cell["signed"].sum()).astype(int).tolist(), "trades": len(w)}
    fourth = w["price"].to_numpy()[(second >= 2700) & (second < 3600)]  # the busiest quarter hour, as one bar
    out["bar"] = [float(v) for v in (fourth[0], fourth.max(), fourth.min(), fourth[-1])]
    dollar = w["dollar"].to_numpy()
    for name, x in (("time", None), ("tick", np.ones(len(w))), ("volume", w["qty"].to_numpy()),
                    ("dollar", dollar)):
        if x is None:
            bar = (second // (7200 / pieces)).astype(int)
        else:
            bar = np.minimum(np.cumsum(x) // (x.sum() / pieces), pieces - 1).astype(int)
        first = np.searchsorted(bar, np.arange(1, pieces))
        out[f"cut_{name}"] = second[first].round(1).tolist()
        out[f"held_{name}"] = [round(float(dollar[bar == k].sum() / 1e6), 3) for k in range(pieces)]
    return out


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
    day = (free.index[:end] - pd.Timestamp("2022-10-01", tz="UTC")) / pd.Timedelta("1D") + 1  # 4.5 = noon on the 4th
    mid = pd.Series(part).rolling(201, center=True, min_periods=1).median().to_numpy()
    at = np.unique(np.searchsorted(day, np.linspace(day[0], day[-1], 420)).clip(0, end - 1))
    video["free_day"], video["free_ticks"] = day[at].to_numpy().round(3).tolist(), part[at].tolist()
    video["free_median"] = mid[at].tolist()
    video["free_collapse_day"] = round(float(day[int((mid <= 1).argmax())]), 3)

    # Result 5: event rate per block of bars, with and without the return over the missing day
    video["tape"] = tape_window(trades)
    daily = trades.resample("1D").agg({"dollar": "sum", "qty": "sum"})
    video["day_price"] = [round(d / q, 5) if q else None for d, q in zip(daily["dollar"], daily["qty"], strict=True)]
    moved = trades["price"].diff().fillna(0).to_numpy() != 0
    wrong = bars.tick_rule(trades["price"]) != trades["side"].to_numpy()
    # no accuracies here: notebook 01 asks for a prediction first
    video["tick_rule"] = {"same_share": round(float((~moved).mean()), 4),
                          "same_share_of_errors": round(float((wrong & ~moved).sum() / wrong.sum()), 4)}
    db = bars.dollar_bars(trades, dollars / 6000)
    five = bars.time_bars(trades, "5min")
    fig, axes = plt.subplots(1, 2, sharey=True)
    for name, b in (("dollar", db), ("5-minute", five)):
        for cleaned in (False, True):
            skip = bars.spans_silence(b) if cleaned else None
            for scaled in (False, True):
                n_events, rate = event_rates(b["close"], 3, scaled, skip)
                print(f"{name} bars, gap {'left out' if cleaned else 'left in'}, "
                      f"{'scaled' if scaled else 'fixed'} 3 sigma: {n_events} events, "
                      f"CV {rate.std(ddof=1) / rate.mean():.3f}, lowest block {rate.min():.3f}")
                if name == "dollar":
                    video[f"rate_{'clean' if cleaned else 'raw'}_{'scaled' if scaled else 'fixed'}"] = \
                        rate.round(4).tolist()
                    axes[int(cleaned)].plot(np.arange(1, 21), 100 * rate, "o-", ms=4,
                                       color=BLUE if scaled else GREY,
                                       label="follows volatility" if scaled else "fixed")
    axes[0].set(title="missing day left in", ylabel="bars that are events, %", ylim=(0, None))
    axes[1].set_title("that one return left out")
    for ax in axes:
        ax.set_xlabel("block of 300 dollar bars")
        ax.legend(frameon=False, fontsize=9, loc="lower left")
    save(fig, "ch02-cusum-rate")
    vols = {k: labeling.ewm_vol(db["close"], skip=s) for k, s in
            (("raw", None), ("clean", bars.spans_silence(db)))}
    at = int(np.flatnonzero(bars.spans_silence(db))[0])
    print("volatility before, at and 100 bars after the gap bar (bp):",
          *(round(1e4 * vols["raw"].iloc[at + k], 1) for k in (-1, 0, 100)),
          "| cleaned, 100 bars after:", round(1e4 * vols["clean"].iloc[at + 100], 1))
    for k, v in vols.items():
        video[f"vol_{k}"] = (1e4 * v.iloc[at - 200:at + 400]).round(2).tolist()

    # Result 3: the whole month with the old and the new gap rule
    for name, b in (("time", bars.time_bars(trades, "30min")),
                    ("dollar", bars.dollar_bars(trades, dollars / 1488))):
        for gap in (None, "1h"):
            s = bars.bar_stats(b, max_gap=gap)
            print(f"{name}, max_gap={gap}: JB {s['jarque_bera']:.1f}, var of var {s['ret_var_of_var']:.3f}")
            video.setdefault("jb_month", {})[f"{name}_{'all' if gap is None else 'clean'}"] = round(float(s["jarque_bera"]), 1)
    i = int(np.flatnonzero(bars.spans_silence(b))[0])  # b holds the dollar bars here
    inside = trades.loc[b["start"].iloc[i]:b.index[i]]
    video["gap_bar"] = {
        "start": str(b["start"].iloc[i]), "end": str(b.index[i]), "size": round(dollars / 1488 / 1e6, 2),
        "open": float(b["open"].iloc[i]), "close": float(b["close"].iloc[i]),
        "before": round(float(inside.loc[:"2022-10-29", "dollar"].sum() / 1e6), 2),
        "after": round(float(inside.loc["2022-10-30":, "dollar"].sum() / 1e6), 2),
        "returns": (100 * np.log(b["close"]).diff().iloc[i - 20:i + 20]).round(3).tolist()}
    around = trades["price"].loc["2022-10-28 12:00":"2022-10-30 12:00"].resample("10min").last()
    video["gap_price"] = [None if np.isnan(v) else v for v in around]
    base = {"time": bars.time_bars(before, "30min"), "tick": bars.tick_bars(before, len(before) // (48 * 28)),
            "volume": bars.volume_bars(before, before["qty"].sum() / (48 * 28)), "dollar": by_dollar}
    video["before_gap"] = {k: {c: round(float(v), 4) for c, v in bars.bar_stats(b).items()} for k, b in base.items()}
    print(pd.DataFrame(video["before_gap"]))

    # Result 2: does the ranking survive a shift of where the first bar starts?
    for offset in (0, 0.25, 0.5, 0.75):
        row = []
        for w in (np.ones(len(before)), before["qty"].to_numpy(), before["dollar"].to_numpy()):
            total = w.cumsum()
            size = total[-1] / (48 * 28)
            b = bars.aggregate(before, ((total + offset * size) // size).astype(np.int64))
            row.append(bars.bar_stats(b)["jarque_bera"])
        video.setdefault("jb_offsets", []).append([round(float(x), 1) for x in row])
        print(f"offset {offset}: JB tick, volume, dollar", np.round(row, 1))
    half_hour = bars.time_bars(before, "30min")
    n_ticks = half_hour["n_ticks"]
    print("kurtosis of 30-minute returns:",
          round(stats.kurtosis(np.log(half_hour["close"]).diff().dropna(), fisher=False), 1),
          "predicted from trades per bar:", round(3 * (1 + (n_ticks.std() / n_ticks.mean()) ** 2), 1))

    video["kurtosis"] = {"cv": round(float(n_ticks.std() / n_ticks.mean()), 3), "measured": round(float(
        stats.kurtosis(np.log(half_hour["close"]).diff().dropna(), fisher=False)), 2)}

    # Result 4: what the clip hides. The histograms count bars whose length falls in each half-decade
    decades = np.arange(0, 7.01, 0.25)
    video["length_edges"] = decades.tolist()
    def lengths(name, x):
        counts, _ = np.histogram(np.log10(x), decades)
        video.setdefault("lengths", {})[name] = {"share": (counts / len(x)).round(5).tolist(), "bars": len(x),
                                                 "median": float(np.median(x)), "longest": int(x.max())}
    lengths("imbalance_free", free)
    for kind in ("imbalance", "run"):
        lengths(f"{kind}_clipped", bars.information_bars(trades, kind, "tick", expected_ticks=2000, span=100)["n_ticks"])
    for kind, clip, label in (("run", (0, np.inf), "no clip"), ("run", (1, 1), "E[T] fixed"),
                              ("imbalance", (1, 1), "E[T] fixed")):
        ticks = bars.information_bars(trades, kind, "tick", expected_ticks=2000, span=100,
                                      clip=clip)["n_ticks"]
        print(f"{kind}, {label}: {len(ticks)} bars, median {ticks.median():.0f}, "
              f"99% {ticks.quantile(.99):.0f}, longest {ticks.max()}")
        lengths(f"{kind}_{'free' if clip[0] == 0 else 'fixed'}", ticks)

    close = db["close"]
    skip = bars.spans_silence(db)
    vol = labeling.ewm_vol(close, skip=skip)
    for k in (1, 3, 4, 5):
        print(f"k={k}: {100 * len(filters.cusum_filter(close, k * vol, skip=skip)) / len(close):.1f}% events")
    print("free imbalance bars, longest:", free.max())
    side = filters.cusum_filter(close, 3 * labeling.ewm_vol(close, skip=skip), return_side=True,
                                skip=skip)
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
    # The video uses 3 sigma: the event rate at 2 sigma is a question in notebook 02b
    vol = labeling.ewm_vol(close, skip=skip)
    r = np.log(close).diff().mask(skip).fillna(0.0).to_numpy()
    h, up, dn = (3 * vol).fillna(np.inf).to_numpy(), 0.0, 0.0
    levels = []
    for i in range(lo + 400):
        up, dn = max(0.0, up + r[i]), min(0.0, dn + r[i])
        fired = 1 if up > h[i] else -1 if dn < -h[i] else 0
        levels.append((up, dn, h[i], fired))
        if fired:
            up = dn = 0.0
    up, dn, h, fired = map(np.array, zip(*levels[lo:], strict=True))
    video.update(cusum3_up=(100 * up).round(4).tolist(), cusum3_down=(100 * dn).round(4).tolist(),
                 cusum3_h=(100 * h).round(4).tolist(), cusum3_side=fired.tolist())
    video["event_rate"] = {str(k): round(float(event_rates(close, k, True, skip)[1].mean()), 4) for k in (1, 3, 4, 5)}
    print("event rate by k:", video["event_rate"])
    video["hist_edges"] = edges.tolist()
    VIDEO_DATA.mkdir(parents=True, exist_ok=True)
    (VIDEO_DATA / "ch02.json").write_text(json.dumps(video, separators=(",", ":")))


def zero_share(close: pd.Series, h: int, scaled: bool, skip: pd.Series) -> pd.DataFrame:
    """Per day: the share of fixed-horizon labels equal to 0, and the day's median volatility."""
    vol = labeling.ewm_vol(close, span=100, skip=skip)
    r = close.shift(-h) / close - 1
    over_gap = skip.astype(int).rolling(h).sum().shift(-h) > 0
    ok = r.notna() & vol.notna() & ~over_gap
    zero = (r.abs() <= (vol if scaled else vol.median()))[ok]
    day = zero.index.floor("1D")
    return pd.DataFrame({"zero": zero.groupby(day).mean(), "vol": vol[ok].groupby(day).median()})


def barrier_mix(close: pd.Series, configs, skip: pd.Series) -> np.ndarray:
    """Share of events ending at (pt, sl, t1) for each barrier configuration; sides ignored."""
    vol = labeling.ewm_vol(close, span=100, skip=skip)
    events = filters.cusum_filter(close, 1.5 * vol, skip=skip)
    t1 = labeling.vertical_barrier(events, close, n_bars=20).dropna()
    t1 = t1[~labeling.crosses(t1, skip)]
    events = t1.index
    return np.array([labeling.triple_barrier(close, events, vol, t1, pt_sl=c)["barrier"]
                     .value_counts(normalize=True).reindex(["pt", "sl", "t1"]).fillna(0) for c in configs])


def _touch_times(close: pd.Series, events, vol: pd.Series, t1: pd.Series, pt_sl) -> dict:
    """How many events end after 1, 2, ... 20 bars, by the barrier that ends them."""
    ends = labeling.triple_barrier(close, events, vol, t1, pt_sl=pt_sl)
    held = close.index.searchsorted(ends["t1"]) - close.index.searchsorted(ends.index)
    return {"median": float(np.median(held)), "mean": round(float(held.mean()), 2),
            **{b: np.bincount(held[(ends["barrier"] == b).to_numpy()], minlength=21).tolist()
               for b in ("pt", "sl", "t1")}}


def oof_probability(X, y, t1, seed: int = 0, trees: int = 300) -> pd.Series:
    """Out-of-fold P(y = 1) from a forest under purged 5-fold cross-validation."""
    from sklearn.ensemble import RandomForestClassifier

    from afml import cv

    rf = RandomForestClassifier(n_estimators=trees, max_features=1, min_weight_fraction_leaf=0.05,
                                class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    p = pd.Series(np.nan, index=y.index)
    for train, test in cv.PurgedKFold(n_splits=5, t1=t1, embargo_pct=0.01).split(X):
        p.iloc[test] = rf.fit(X.iloc[train], y.iloc[train]).predict_proba(X.iloc[test])[:, 1]
    return p


def ch03(trades: pd.DataFrame) -> None:
    """Chapter 3, measured: what a fixed threshold labels, barrier geometry, meta-labelling."""
    from sklearn.metrics import roc_auc_score

    from afml import features

    video: dict = {}
    rng = np.random.default_rng(0)
    db = bars.dollar_bars(trades, trades["dollar"].sum() / 6000)
    close, gap = db["close"], bars.spans_silence(db)  # leave out the return over 29 October

    # Result 1: fixed against volatility-scaled thresholds, on 5-minute bars and on dollar bars
    five = bars.time_bars(trades, "5min")
    fig, axes = plt.subplots(1, 2, sharey=True)
    for name, px, h, ax in (("5-minute bars", five, 12, axes[0]), ("dollar bars", db, 20, axes[1])):
        for scaled, color in ((False, RED), (True, BLUE)):
            d = zero_share(px["close"], h, scaled, bars.spans_silence(px))
            rho = stats.spearmanr(d["zero"], d["vol"])[0]
            print(f"{name} {'scaled' if scaled else 'fixed'}: by day {d.zero.min():.3f}-{d.zero.max():.3f}, "
                  f"sd {d.zero.std():.3f}, rank correlation with volatility {rho:+.2f}")
            label = f"{'scaled' if scaled else 'fixed'} threshold (rank corr. {rho:+.2f})"
            ax.plot(1e4 * d["vol"], 100 * d["zero"], "o", ms=5, color=color, alpha=0.75, label=label)
            key = f"zero_{name.split()[0].replace('-', '')}_{'scaled' if scaled else 'fixed'}"
            video[key] = [[round(1e4 * v, 3), round(100 * z, 2)] for z, v in d.to_numpy()]
        ax.set(xscale="log", xlabel="the day's volatility, bp per bar (log)", title=name)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("labels equal to 0, %")
    axes[0].set_ylim(0, 90)
    save(fig, "ch03-fixed-horizon")

    # Result 2: barrier geometry against a placebo that flips the sign of every bar return
    configs = [(1, 1), (2, 1), (1, 2), (2, 2), (3, 3), (4.5, 4.5)]
    real = barrier_mix(close, configs, gap)
    r = np.log(close).diff().mask(gap).fillna(0).to_numpy()
    placebo = np.array([barrier_mix(pd.Series(np.exp(np.cumsum(r * rng.choice([-1, 1], len(r)))),
                                              close.index), configs, gap) for _ in range(200)])
    for i, (a, b) in enumerate(configs):
        print(f"({a}, {b}) pt/sl/t1 {real[i].round(3)}  placebo pt {placebo[:, i, 0].mean():.3f} "
              f"± {placebo[:, i, 0].std():.3f}, t1 {placebo[:, i, 2].mean():.3f}; b/(a+b) {b / (a + b):.3f}, "
              f"with overshoot {(b + 0.583) / (a + b + 1.166):.3f}")
    video.update(configs=configs, mix=real.round(4).tolist(),
                 placebo_pt=placebo[:, :, 0].T.round(4).tolist())
    fig, ax = plt.subplots()
    ax.hist(100 * placebo[:, 1, 0], bins=20, color=GREY, alpha=0.7, label="200 placebo tapes (signs flipped)")
    ax.axvline(100 * real[1, 0], color=BLUE, lw=2.5, label="real tape")
    ax.axvline(100 / 3, color=RED, ls="--", label="b/(a+b), no overshoot")
    ax.axvline(100 * 1.583 / 4.166, color=GREEN, ls="--", label="with the overshoot correction")
    ax.set(xlabel="events hitting the +2σ barrier before −1σ, %", ylabel="placebo tapes")
    ax.set_ylim(0, 1.5 * ax.get_ylim()[1])
    ax.legend(frameon=False, ncol=2, loc="upper center")
    save(fig, "ch03-placebo")

    # one event whose path touches after a few bars, for the video
    vol = labeling.ewm_vol(close, span=100, skip=gap)
    side = filters.cusum_filter(close, 1.5 * vol, return_side=True, skip=gap)
    t1 = labeling.vertical_barrier(side.index, close, n_bars=20).dropna()
    t1 = t1[~labeling.crosses(t1, gap)]
    side = side[t1.index]
    print("events labelled", len(side))
    wide = labeling.triple_barrier(close, side.index, vol, t1, pt_sl=(3, 3))
    held = pd.Series(close.index.searchsorted(wide["t1"]) - close.index.searchsorted(wide.index), wide.index)
    ev = held.index[(held.between(9, 13) & wide["barrier"].eq("pt")).to_numpy()][5]
    i0 = close.index.get_loc(ev)
    path = close.iloc[i0:i0 + 21].to_numpy()
    video["event_path"] = (path / path[0] - 1).round(6).tolist()
    video["event_sigma"] = float(vol[ev])
    print("video event", ev, wide.loc[ev, ["ret", "barrier"]].tolist(), "held", held[ev])

    # Result 3: meta-labelling, over seeds and against shuffled labels
    meta = labeling.triple_barrier(close, side.index, vol, t1, pt_sl=(1, 1), side=side)
    X = features.bar_features(db, skip=gap).reindex(meta.index).assign(side=meta["side"])
    ok = X.notna().all(axis=1)
    X, y, ret, end = X[ok], meta.loc[ok, "label"], meta.loc[ok, "ret"], meta.loc[ok, "t1"]
    print(f"primary: {len(y)} bets, win rate {y.mean():.3f}, mean return {1e4 * ret.mean():.1f} bp "
          f"(s.e. {1e4 * ret.sem():.1f}), mean win {1e4 * ret[y == 1].mean():.0f} bp, "
          f"mean loss {1e4 * ret[y == 0].mean():.0f} bp")
    q = np.round(np.arange(0.44, 0.561, 0.01), 2)

    def curve(p, target):
        return [target[p > t].mean() if (p > t).sum() >= 50 else np.nan for t in q]

    seeds = [oof_probability(X, y, end, seed=s) for s in range(6)]
    for s, p in enumerate(seeds):
        print(f"  seed {s}: AUC {roc_auc_score(y, p):.3f}; at 0.50 precision {y[p > .5].mean():.3f} taking "
              f"{(p > .5).mean():.2f}, F1 {2 * (y[p > .5].sum()) / ((p > .5).sum() + y.sum()):.3f}; at 0.55 "
              f"{y[p > .55].mean():.3f} on {(p > .55).sum()}; mean return taken {1e4 * ret[p > .5].mean():.1f} bp")
    fake, fake_auc = [], []
    for k in range(100):
        shuffled = pd.Series(rng.permutation(y.to_numpy()), y.index)
        p = oof_probability(X, shuffled, end, seed=k)
        fake.append(curve(p, shuffled))
        fake_auc.append(roc_auc_score(shuffled, p))
    print(f"  shuffled labels: AUC {np.mean(fake_auc):.3f} ± {np.std(fake_auc):.3f}")
    lines = np.array([curve(p, y) for p in seeds])
    lo, hi = np.nanpercentile(np.array(fake), [5, 95], axis=0)
    fig, ax = plt.subplots()
    above = (lines > hi).sum(axis=0)
    best = np.nanmax(np.array(fake) - y.mean(), axis=1)  # each shuffle's best of all thresholds
    print("  seeds above the band, by threshold:", dict(zip(q.tolist(), above.tolist(), strict=True)))
    print(f"  best lift over all thresholds: real {np.nanmax(lines - y.mean(), axis=1).round(3)}, "
          f"shuffled 95th percentile {np.quantile(best, .95):.3f}, share of shuffles at or above the "
          f"median seed {(best >= np.median(np.nanmax(lines - y.mean(), axis=1))).mean():.2f}")
    print("  at 0.56:", lines[:, -1].round(3), "bets", [int((p > .56).sum()) for p in seeds])
    ax.fill_between(q, 100 * lo, 100 * hi, color=GREY, alpha=0.3, lw=0, label="shuffled labels, 5th-95th percentile")
    for k, line in enumerate(lines):
        ax.plot(q, 100 * line, color=BLUE, lw=1.2, alpha=0.7, label="real labels, six seeds" if k == 0 else None)
    ax.axhline(100 * y.mean(), color=RED, ls="--", lw=1, label="primary model alone")
    ax.set(xlabel="secondary model's threshold", ylabel="precision of bets taken, %")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "ch03-meta")
    video.update(meta_q=q.tolist(), meta_base=float(y.mean()),
                 meta_lines=[[None if np.isnan(v) else round(float(v), 4) for v in line] for line in lines],
                 meta_lo=[round(float(v), 4) for v in np.nan_to_num(lo, nan=y.mean())],
                 meta_hi=[round(float(v), 4) for v in np.nan_to_num(hi, nan=y.mean())])

    # the pieces only the video uses: the bets one by one, the time to first touch, a stretch of tape
    video.update(
        n_events=len(side), n_bets=len(y),
        meta_p=seeds[0].round(4).tolist(), meta_y=y.astype(int).tolist(),
        meta_taken=[[int((p > t).sum()) for t in q] for p in seeds],
        meta_auc=[round(float(roc_auc_score(y, p)), 4) for p in seeds],
        meta_best=np.nanmax(lines - y.mean(), axis=1).round(4).tolist(), meta_fake_best=best.round(4).tolist(),
        meta_fake_auc=[round(float(np.mean(fake_auc)), 4), round(float(np.std(fake_auc)), 4)],
        meta_ret_bp={k: round(float(1e4 * v), 2) for k, v in (
            ("mean", ret.mean()), ("se", ret.sem()), ("win", ret[y == 1].mean()), ("loss", ret[y == 0].mean()))},
        touch=[_touch_times(close, side.index, vol, t1, c) for c in configs])
    burst = slice("2022-10-24 12:00", "2022-10-27 00:00")  # calm, then the price jumps
    for name, px, h, thin in (("time", five, 12, 2), ("dollar", db, 20, 3)):
        sig = labeling.ewm_vol(px["close"], span=100, skip=bars.spans_silence(px))
        part = pd.DataFrame({"r": px["close"].shift(-h) / px["close"] - 1, "sig": sig}).loc[burst]
        video[f"burst_{name}"] = (1e4 * part.iloc[::thin]).round(1).to_numpy().tolist()
        video[f"tau_{name}"] = round(float(1e4 * sig.median()), 2)
    video["tape_r"] = (1e4 * np.log(close).diff().loc["2022-10-04 18:56":].iloc[:60]).round(1).tolist()
    (VIDEO_DATA / "ch03.json").write_text(json.dumps(video, separators=(",", ":")))


if __name__ == "__main__":
    import sys

    names = sys.argv[1:] or ["diagrams", "ch02", "ch03"]
    trades = data.load_trades() if set(names) - {"diagrams"} else None
    for name in names:
        globals()[name](trades)
