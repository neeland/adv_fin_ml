# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 01 · Bars: sampling by information, not by the clock
#
# **AFML chapter 2.3.** Markets do not process information at a constant rate. Time bars sample a quiet Sunday
# night as often as a liquidation cascade, so their returns are serially correlated, heteroskedastic and fat-tailed.
# AFML proposes sampling whenever a fixed amount of *activity* has happened:
#
# | Bar | Close the bar when… |
# |---|---|
# | time | $\Delta t$ of clock time has passed |
# | tick | $n$ trades have printed |
# | volume | $\sum_t v_t \ge V$ units have traded |
# | dollar | $\sum_t p_t v_t \ge D$ USDT has traded (robust to the price doubling) |
#
# The claim to test: activity-based bars give returns **closer to IID Gaussian**. We check it on a month where the price doubled.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from afml import bars, data
from afml.lab import check, setup

setup()
trades = data.load_trades()
days = (trades.index[-1] - trades.index[0]) / pd.Timedelta("1D")
n_target = int(48 * days)  # about one bar per 30 minutes on average, for every bar type
print(f"{len(trades):,} trades over {days:.1f} days → about {n_target:,} bars of each type")

# %%
B = {
    "time": bars.time_bars(trades, "30min"),
    "tick": bars.tick_bars(trades, len(trades) // n_target),
    "volume": bars.volume_bars(trades, trades["qty"].sum() / n_target),
    "dollar": bars.dollar_bars(trades, trades["dollar"].sum() / n_target),
}
B["dollar"].head()

# %% [markdown]
# Every bar type has the same columns. The index is the time of the **last** trade, so a bar is known only once it has closed.
# `buy_dollar` (aggressor-bought USDT) and `start` come along for later notebooks.
#
# ## 1 · Where do the bars land?

# %%
per_day = pd.DataFrame({k: v["close"].resample("1D").size() for k, v in B.items()})
ax = per_day.plot(marker=".", title="bars per day (same total count for every type)")
ax.set_yscale("log")

# %% [markdown]
# Time bars are flat by construction (except the missing day). Tick, volume and dollar bars **speed up when the market does**.
# During the pump they sample many times more often, which is when the information is arriving.
#
# ## 2 · Are the returns better behaved?
#
# `bars.bar_stats` reports what AFML compares. Lower is better in every row except `n_bars`.
# We show it twice: as computed, and dropping the one return that spans the missing day (`max_gap="1h"`).

# %%
raw_stats = pd.DataFrame({k: bars.bar_stats(v) for k, v in B.items()})
clean_stats = pd.DataFrame({k: bars.bar_stats(v, max_gap="1h") for k, v in B.items()})
display(raw_stats.style.format("{:.3g}").set_caption("all returns"))
display(clean_stats.style.format("{:.3g}").set_caption("excluding returns across a > 1h gap"))

# %% [markdown]
# What to notice:
# * One return spanning a missing day can dominate the Jarque–Bera statistic. **Data defects swamp methodological choices.**
#   This is why notebook 00 comes first.
# * With the gap removed, compare the bar types on normality (`jarque_bera`) and on heteroskedasticity (`ret_var_of_var`).
#   AFML's ranking (dollar ≤ volume ≤ tick < time) is a hypothesis. Check whether it holds here, and in the smoke sample.

# %%
fig, ax = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
for a, (k, v) in zip(ax, B.items()):
    r = np.log(v["close"]).diff().dropna()
    stats.probplot((r - r.mean()) / r.std(), dist="norm", plot=a)
    a.set_title(k); a.set_xlabel(""); a.set_ylabel("")
fig.suptitle("QQ plots against the normal: straighter is more Gaussian", y=1.02)
plt.tight_layout()

# %% [markdown]
# ### ✏️ Your turn: dollar bars
# Implement `my_dollar_bars(trades, d)`: assign each trade a bar id that increases by one every time cumulative
# dollar volume crosses another multiple of `d`, then aggregate with `bars.aggregate(trades, bar_id)`.
# Using `cumsum // d` (no reset) is what the reference does. Think about what happens to a single 10·d trade.

# %%
def my_dollar_bars(trades: pd.DataFrame, d: float) -> pd.DataFrame:
    raise NotImplementedError  # ✏️ your code here


sample = trades.iloc[:200_000]
check(my_dollar_bars, bars.dollar_bars, sample, sample["dollar"].sum() / 500)

# %% [markdown]
# ## 3 · Information-driven bars and how they break
#
# **Imbalance bars** sample when order flow becomes more one-sided than expected. With signed flow $b_t w_t$
# ($w_t$ = 1, volume or dollars) a bar closes at the first $T$ where
#
# $$\Big|\theta_T\Big| = \Big|\sum_{t=1}^{T} b_t w_t\Big| \;\ge\; \mathbb{E}_0[T]\;\big|\mathbb{E}_0[b_t w_t]\big|,$$
#
# with both expectations as exponentially weighted means over previous bars. **Run bars** replace $\theta_T$
# with the longer one-sided run $\max\{\sum_{b_t=1} w_t, \sum_{b_t=-1} w_t\}$.
#
# The threshold feeds back on itself: a short bar lowers $\mathbb{E}[T]$, so the next bar is shorter still.
# Practitioners widely report this instability, and AFML does not address it. Our implementation clips
# $\mathbb{E}[T]$ to $[0.1, 10] \times$ `expected_ticks`.

# %%
info = {
    "tick imbalance (tick rule)": bars.information_bars(trades, "imbalance", "tick", expected_ticks=2000, span=100),
    "tick imbalance (true side)": bars.information_bars(trades, "imbalance", "tick", side="true", expected_ticks=2000, span=100),
    "tick runs (tick rule)": bars.information_bars(trades, "run", "tick", expected_ticks=2000, span=100),
    "dollar runs (true side)": bars.information_bars(trades, "run", "dollar", side="true", expected_ticks=2000, span=100),
}
pd.DataFrame({k: v["n_ticks"].describe(percentiles=[0.5, 0.99]) for k, v in info.items()}).T.astype(int)

# %%
unclipped = bars.information_bars(trades, "imbalance", "tick", expected_ticks=2000, span=100, clip=(0, np.inf))
ticks = unclipped["n_ticks"]
print(f"Without the clip: {len(unclipped):,} bars from {len(trades):,} trades, median {ticks.median():.0f} tick(s) per bar.")
collapsed = ticks.rolling(1000, min_periods=1).median().le(1)
if collapsed.any():
    print(f"The threshold collapsed to one-tick bars from {collapsed.idxmax():%Y-%m-%d %H:%M} onwards.")
else:
    print("No collapse on this sample. Run the full month (AFML_SMOKE unset) to see it happen.")
ticks.reset_index(drop=True).plot(logy=True, lw=0.5, title="ticks per bar, unclipped imbalance bars");

# %% [markdown]
# Even clipped, imbalance bars have a heavy right tail: some bars run for hundreds of thousands of ticks while the
# threshold waits for an imbalance that never comes. Run bars are far better behaved here.
#
# ## Exercises
# 1. **Fix imbalance bars.** Propose and implement a stabilisation (e.g. a fixed $\mathbb{E}[T]$, an EWMA of $|\theta_T|$
#    itself, or a floor on $|\mathbb{E}[bw]|$). Compare `bar_stats` against dollar bars.
# 2. **Dynamic dollar bars.** AFML suggests a threshold that tracks a moving fraction of daily dollar volume. Implement it
#    and compare bars per day during the pump.
# 3. **Tick-rule cost.** How different are the bar boundaries with `side="tick_rule"` versus `side="true"`?
# 4. **Multi-product series (AFML 2.4, the "ETF trick").** Load ETHUSDT for the same month and build the series of
#    $1 invested in a 50/50 DOGE/ETH basket, rebalanced daily, including the funding and fee costs you can find.
