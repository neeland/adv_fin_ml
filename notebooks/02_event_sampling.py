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
# # 02 · Event-based sampling: the CUSUM filter
#
# **AFML chapter 2.5.** Bars decide how to *summarise* the tape. A separate question is **when to ask the model for a
# prediction**. Asking at every bar gives many near-identical, highly overlapping samples (notebook 04 measures how bad
# that is). AFML samples only when something has happened: a **structural move** detected by a symmetric CUSUM filter on returns $r_t$:
#
# $$S^+_t = \max\big(0,\; S^+_{t-1} + r_t\big), \qquad S^-_t = \min\big(0,\; S^-_{t-1} + r_t\big)$$
#
# An event fires at $t$ when $S^+_t > h$ or $S^-_t < -h$, and both sums reset to zero.
# Unlike a Bollinger band, a series hovering around a threshold does not fire repeatedly: it must move $h$ *again*.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import pandas as pd

from afml import bars, data, filters, labeling
from afml.lab import check, setup

setup()
trades = data.load_trades()
db = bars.dollar_bars(trades, trades["dollar"].sum() / 6000)
close = db["close"]
print(f"{len(db):,} dollar bars")

# %% [markdown]
# ## 1 · A fixed threshold is regime-blind
#
# A constant $h$ fires rarely in quiet weeks and constantly in the pump. Scaling $h$ by recent volatility,
# $h_t = k\,\hat\sigma_t$, keeps the event rate closer to constant across regimes.

# %%
vol = labeling.ewm_vol(close, span=100)
h_fixed = 2 * vol.median()
ev_fixed = filters.cusum_filter(close, h_fixed)
ev_dyn = filters.cusum_filter(close, 2 * vol)

counts = pd.DataFrame({"fixed h": pd.Series(1, ev_fixed).resample("1D").sum(),
                       "h = 2·σ̂_t": pd.Series(1, ev_dyn).resample("1D").sum()}).fillna(0)
counts.plot(marker=".", title="CUSUM events per day")
print(f"fixed h={h_fixed:.4f}: {len(ev_fixed)} events · dynamic: {len(ev_dyn)} events")

# %%
side = filters.cusum_filter(close, 2 * vol, return_side=True)
window = close.loc[close.index[len(close) // 2]:].iloc[:400]
fig, ax = plt.subplots()
window.plot(ax=ax, color="0.4", lw=1, title="events on 400 dollar bars (▲ upward break, ▼ downward)")
s = side.loc[window.index[0]:window.index[-1]]
ax.scatter(s.index[s > 0], window.reindex(s.index[s > 0]), marker="^", color="seagreen", zorder=3)
ax.scatter(s.index[s < 0], window.reindex(s.index[s < 0]), marker="v", color="crimson", zorder=3)

# %% [markdown]
# `return_side=True` also returns *which way* the filter broke. That is a ready-made, high-recall **primary model**
# ("bet on continuation"), and notebook 03 uses it for meta-labelling.
#
# ### ✏️ Your turn: the symmetric CUSUM filter
# Implement `my_cusum_filter(close, h)` for a constant `h`, returning a `DatetimeIndex` of event times.
# Use log returns, and start the sums at zero on the first bar.

# %%
def my_cusum_filter(close: pd.Series, h: float) -> pd.DatetimeIndex:
    raise NotImplementedError  # ✏️ your code here


check(my_cusum_filter, filters.cusum_filter, close, h_fixed)

# %% [markdown]
# ## Exercises
# 1. **Event rate versus k.** Plot the number of events against $k$ in $h_t = k\hat\sigma_t$. What $k$ gives about one event per 5 bars?
# 2. **Does the filter add information?** Compare the distribution of the next 20-bar return after up-events, after down-events and after random bars.
# 3. **Look-ahead check.** `ewm_vol` at bar $t$ uses bars ≤ $t$. Prove it by perturbing a future price and checking that earlier events do not move.
