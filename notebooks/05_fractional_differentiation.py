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
# # 05 · Fractional differentiation: stationarity without amnesia
#
# **AFML chapter 5.** Prices are non-stationary, so we model returns ($d = 1$). But differencing throws away memory:
# the return tells you nothing about *where* the price is. AFML differentiates by a real number $d \in [0, 1]$
# using the backshift operator $B$ ($B x_t = x_{t-1}$):
#
# $$(1-B)^d = \sum_{k=0}^{\infty} \binom{d}{k}(-B)^k, \qquad w_0 = 1,\quad w_k = -w_{k-1}\,\frac{d-k+1}{k}$$
#
# so $\tilde x_t = \sum_k w_k x_{t-k}$. The **fixed-width window** (FFD) variant drops weights once $|w_k| < \tau$, so every
# output uses the same history length. The recipe is to **find the smallest $d$ whose output passes an ADF stationarity
# test**. That $d$ keeps the most memory a stationary feature can carry.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from afml import bars, data, fracdiff
from afml.lab import check, setup

setup()
trades = data.load_trades()
db = bars.dollar_bars(trades, trades["dollar"].sum() / 6000)
logp = np.log(db["close"])

# %% [markdown]
# ## 1 · The weights

# %%
fig, ax = plt.subplots()
for d in [0.0, 0.25, 0.5, 0.75, 1.0]:
    w = fracdiff.ffd_weights(d, threshold=1e-3)[::-1]   # newest first
    ax.plot(np.arange(min(len(w), 30)), w[:30], marker=".", label=f"d={d}")
ax.set_xlabel("lag k"); ax.set_title("FFD weights $w_k$"); ax.legend()

# %% [markdown]
# At $d = 1$ the weights are $(1, -1)$, the ordinary first difference. At $d = 0.25$ they decay slowly, so the output still
# "remembers" prices from many bars ago.
#
# ### ✏️ Your turn: weights and the FFD transform
# * `my_ffd_weights(d, threshold)` returns the weights **oldest first**, stopping before the first $|w_k| < \tau$.
# * `my_frac_diff_ffd(series, d, threshold)` drops the first `len(w) - 1` values, which lack a full window.

# %%
def my_ffd_weights(d: float, threshold: float = 1e-4) -> np.ndarray:
    raise NotImplementedError  # ✏️ your code here


def my_frac_diff_ffd(series: pd.Series, d: float, threshold: float = 1e-4) -> pd.Series:
    raise NotImplementedError  # ✏️ your code here


check(my_ffd_weights, fracdiff.ffd_weights, 0.4, 1e-4)
check(my_frac_diff_ffd, fracdiff.frac_diff_ffd, logp, 0.4, 1e-4)

# %% [markdown]
# ## 2 · How little differencing is enough?

# %%
table = fracdiff.min_ffd(logp, ds=np.round(np.linspace(0, 1, 21), 2))
d_star = table.attrs["min_d"]
crit = -2.86  # 5% ADF critical value with a constant
fig, ax = plt.subplots()
table["adf_stat"].plot(ax=ax, marker=".", label="ADF statistic")
ax.axhline(crit, color="crimson", ls="--", label="5% critical value")
ax2 = ax.twinx(); table["corr"].plot(ax=ax2, color="orange", marker=".", label="corr with log price")
ax.axvline(d_star, color="0.5", ls=":"); ax.set_title(f"smallest stationary d = {d_star}")
ax.legend(loc="lower left"); ax2.legend(loc="center right")
table.loc[[0.0, d_star, 1.0]]

# %%
fd = fracdiff.frac_diff_ffd(logp, d_star)
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 6))
logp.plot(ax=ax[0], title="log price (d = 0): memory, not stationary")
fd.plot(ax=ax[1], title=f"FFD (d = {d_star}): stationary by ADF, still remembers levels")
logp.diff().plot(ax=ax[2], title="log returns (d = 1): stationary, no memory", lw=0.5)
plt.tight_layout()

# %% [markdown]
# **Caveat.** The ADF test assumes one regime, and this month contains a structural break (the pump). That the
# test passes at small $d$ partly reflects the test's low power across breaks. Notebook 17 returns to this with SADF.
#
# ## Exercises
# 1. **Threshold sensitivity.** Repeat the $d^*$ search for $\tau \in \{10^{-3}, 10^{-4}, 10^{-5}\}$. How many bars does each window consume?
# 2. **Expanding window.** Implement AFML's original (non-FFD) expanding-window version and show the drift it introduces.
# 3. **Pre-pump only.** Find $d^*$ on the first three weeks only. Is it stable across regimes?
# 4. **As a feature.** `features.bar_features(db, d=...)` uses FFD. Does $d^*$ beat $d=1$ in the meta-labelling model from notebook 03?
