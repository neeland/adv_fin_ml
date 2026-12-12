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
# # 00 · The quant production chain, and the data it starts from
#
# **AFML chapters 1 and 2.1 (data types).** López de Prado's first argument is organisational: financial ML fails when
# one person ("a quant") does everything and is judged by one backtest. He proposes a production chain, and this course follows it:
#
# | Station | What they deliver | Notebook |
# |---|---|---|
# | Data curators | Clean, audited, well-structured data | **00**, 01, 02 |
# | Feature analysts | Labels, weights, informative features | 03, 04, 05, 08 |
# | Strategists | Models that turn features into bets | 06, 07, 09, 10 |
# | Backtesters | An honest estimate of how wrong we are | 11–15 |
# | Deployment / oversight | Allocation, monitoring, decommissioning | 16, 17–19 |
#
# **The data.** AFML's examples use E-mini S&P 500 futures ticks, which are not free. We use their closest free analogue:
# **Binance DOGE/USDT perpetual futures**, every aggregated trade in **October 2022**
# (Hugging Face dataset [`Obliviongt/binance-futures-aggtrades`](https://huggingface.co/datasets/Obliviongt/binance-futures-aggtrades)).
# DOGE was flat for three weeks, then roughly doubled on the Twitter-takeover news. That gives one regime change inside one file.
#
# This notebook is the data curator's job: **look at what the exchange actually published before modelling anything.**

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from afml import bars, data
from afml.lab import check, setup

setup()
raw = data.load_raw()
print(f"{len(raw):,} rows" + ("  (smoke mode: small sample)" if data.smoke() else ""))
raw.head()

# %% [markdown]
# Each row is an **aggregated trade**: one taker order filled at one price, possibly against several resting orders
# (`first_trade_id`…`last_trade_id`). `is_buyer_maker=True` means the buyer's order was resting, so the **seller** was the aggressor.
#
# ## 1 · Audit before you model
#
# A data curator's first deliverable is a list of what is wrong with the data. `data.audit` runs the checks below.

# %%
report = data.audit(raw)
display(report)
when, how_long = report.attrs["largest_silence"]
print(f"Largest silence: {how_long} starting {when}")

# %% [markdown]
# Read the table before going on:
#
# * **Shared milliseconds.** Around a quarter of trades share a timestamp with the previous one, so a time index is *not* unique.
#   Never `reindex` or `join` trades on time alone.
# * **Missing ids and the largest silence.** In the full month, ids jump by about 4.4 million and the clock by a whole day:
#   **29 October 2022 is missing.** That was the most active day of the pump. Any bar, label or backtest that spans it is silently wrong.
# * **Tick jumps.** These are robust-sigma outliers. Some are real (liquidation sweeps); the biggest is the missing day.
#
# Trades per hour make the hole and the regime change obvious:

# %%
trades = data.clean(raw)
per_hour = trades["price"].resample("1h").size()
fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 5))
trades["price"].resample("1h").last().plot(ax=ax[0], title="DOGE/USDT perpetual, hourly last price")
per_hour.plot(ax=ax[1], title="trades per hour (zero = no data)")
for a in ax:
    for t in per_hour.index[per_hour == 0]:
        a.axvspan(t, t + pd.Timedelta("1h"), color="crimson", alpha=0.15, lw=0)
plt.tight_layout()

# %% [markdown]
# ## 2 · Who was the aggressor? The tick rule against the truth
#
# Most of AFML's microstructure tools (imbalance bars, VPIN, Kyle's λ) need each trade's **aggressor side** $b_t$.
# Equity tape rarely records it, so AFML estimates it with the **tick rule**:
#
# $$b_t = \begin{cases} \operatorname{sign}(p_t - p_{t-1}) & p_t \neq p_{t-1} \\ b_{t-1} & p_t = p_{t-1}\end{cases}$$
#
# Binance records the true side, so we can measure how good the estimate is.
#
# ### ✏️ Your turn: implement the tick rule
# Write `my_tick_rule(price)` returning an array of ±1 (use +1 for the first trade). Then run the check.

# %%
def my_tick_rule(price: pd.Series) -> np.ndarray:
    raise NotImplementedError  # ✏️ your code here


check(my_tick_rule, bars.tick_rule, trades["price"].iloc[:100_000])

# %%
b_hat = bars.tick_rule(trades["price"])
moved = np.r_[True, np.diff(trades["price"].to_numpy()) != 0]
acc = pd.DataFrame({
    "share of trades": [moved.mean(), (~moved).mean(), 1.0],
    "tick rule accuracy": [(b_hat == trades["side"])[moved].mean(),
                           (b_hat == trades["side"])[~moved].mean(),
                           (b_hat == trades["side"]).mean()],
}, index=["price changed", "price unchanged (sign carried)", "all"])
acc

# %% [markdown]
# The tick rule is right about nine times in ten overall, and worse when the price did not move.
# Later notebooks let you choose `side="tick_rule"` (AFML's setting) or `side="true"`, so you can see what the error costs.
#
# ## 3 · Bursts: why one row is not one "event"

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
trades["n_fills"].clip(upper=50).plot.hist(bins=50, ax=ax[0], log=True, title="exchange fills per aggregated trade")
trades["dollar"].clip(lower=1).pipe(np.log10).plot.hist(bins=80, ax=ax[1], log=True, title="log10 USDT per trade")
plt.tight_layout()
trades.describe().T

# %% [markdown]
# Trade sizes span about seven orders of magnitude. Counting trades (tick bars) treats a 5 USDT retail fill like a
# 5 million USDT liquidation. That is the motivation for volume and dollar bars in the next notebook.
#
# ## Exercises
# 1. **Repair the hole.** Binance publishes daily files at
#    `https://data.binance.vision/data/futures/um/daily/aggTrades/DOGEUSDT/DOGEUSDT-aggTrades-2022-10-29.zip`.
#    Download it, check that its ids join the two sides of the gap exactly, and write `data.patch_gap(...)`. Do the bar statistics in 01 change?
# 2. **Timestamps.** What is the largest number of trades in a single millisecond? What would a time bar of 1 ms look like?
# 3. **Another market.** Load `data.load_trades("BTCUSDT", "2022-11")` (the FTX collapse, about 0.7 GB) and rerun the audit.
#    Which defects are specific to DOGE?
