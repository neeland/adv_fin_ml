"""Draw the real-data charts used by the full chapter texts in ``wiki/afml/chapters``.

    uv run python scripts/wiki_figures.py     # needs the full DOGEUSDT 2022-10 file

The SVG files are committed, so building the wiki does not need the data.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from afml import bars, data, filters, labeling

IMG = Path(__file__).resolve().parents[1] / "wiki" / "afml" / "html" / "img"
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
    n = int(48 * (trades.index[-1] - trades.index[0]) / pd.Timedelta("1D"))
    dollars = trades["dollar"].sum()

    fig, ax = plt.subplots()
    for label, b, color in (("time bars (30 min)", bars.time_bars(trades, "30min"), GREY),
                            ("dollar bars", bars.dollar_bars(trades, dollars / n), BLUE)):
        per_day = b["close"].resample("1D").size()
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


if __name__ == "__main__":
    ch02(data.load_trades())
