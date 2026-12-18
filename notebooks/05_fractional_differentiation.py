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
# **AFML chapter 5 (Fractionally differentiated features)**
#
# ## 1 · Introduction
# Supervised ML models require **stationary** features whose distribution does not drift away over time, which is why
# practitioners routinely transform log-prices ($d = 0$) into first differences — log-returns ($d = 1$). Yet integer
# differencing imposes complete **memory loss**: a log-return series forgets price levels, support/resistance regimes,
# and slow mean-reverting dynamics.
#
# AFML Chapter 5 resolves this trade-off via **fixed-width window fractional differentiation (FFD)**, searching for the
# smallest real order $d^* \in [0, 1]$ that passes an **Augmented Dickey–Fuller (ADF)** stationarity test while keeping
# high correlation with the original log-price. This notebook implements and stress-tests FFD on real DOGE/USDT dollar
# bars: **Section 2** derives the binomial weight recursion step by step; **Section 3** defines our hypotheses and
# research questions; **Section 4** states the FFD algorithm; **Section 5** builds the series, verifies your
# implementations, and prompts a prediction; **Section 6** traces the ADF-versus-memory trade-off (including its
# structural-break caveat); **Section 7** lists follow-up exercises.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Snippets 5.1–5.4 · Audible PDF pp. 46–56).** Companion slides:
# > [ORIE 5256 Lecture 3/10 — Data Analysis](https://ssrn.com/abstract=3257419) ·
# > Paper: [*Beyond Econometrics: A Roadmap Towards Financial Machine Learning* (JFDS 2022)](https://ssrn.com/abstract=3365282).
#
# ## 2 · Background
# Using the **backshift operator** $B$ ($B x_t = x_{t-1}$), fractional differentiation of order $d \in [0, 1]$ is
# derived from the generalised binomial series in three steps:
#
# 1. **Fractional difference operator:**
#
# $$(1 - B)^d = \sum_{k=0}^{\infty} \binom{d}{k}(-B)^k = \sum_{k=0}^{\infty} w_k B^k. \tag{2.1}$$
#
# 2. **Exact weight recursion:**
#
# $$w_0 = 1, \qquad w_k = -w_{k-1}\,\frac{d - k + 1}{k} \quad (k \ge 1). \tag{2.2}$$
#
# 3. **Fixed-width window (FFD) truncation:** drop all lags $k \ge K$ once $|w_k| < \tau$, producing a fixed-length
#    causal filter applied uniformly at every bar $t \ge K - 1$:
#
# $$\tilde x_t = \sum_{k=0}^{K-1} w_k\, x_{t-k}. \tag{2.3}$$
#
# > **A note on FFD versus expanding-window differencing.** AFML's initial expanding-window formulation uses a
# > different weight sum at every bar $t$, which introduces a non-stationary drift early in the series. Truncating at
# > a fixed threshold $\tau$ guarantees the exact same filter operates at every observation, at the cost of dropping
# > the first $K - 1$ warm-up bars.
#
# | Order $d$ | Filter shape | Stationarity (ADF) | Correlation with $\log p_t$ (memory) |
# |---|---|---|---|
# | **$d = 0$** (log-price) | $w = [1]$ | Non-stationary | $1.00$ (full memory) |
# | **$d = d^* \in (0, 1)$** (FFD) | Slowly decaying negative tail | Passes 5% ADF hurdle | High — preserves level memory |
# | **$d = 1$** (log-return) | $w = [1, -1]$ | Strongly stationary | Near $0$ (amnesia) |
#
# ## 3 · Hypotheses and research questions
# ### 3.1 Hypotheses
# * **H1.** There exists an interior fractional order $d^* < 1$ at which FFD log-prices pass the 5% ADF stationarity
#   test (`adf_stat < -2.86`) while preserving substantially higher correlation with raw log-prices than $d = 1$.
# * **H2.** Because the standard ADF test assumes a single stable regime, passing ADF at a small $d^*$ on a series
#   containing a structural break (like DOGE's October 2022 pump) should be treated cautiously rather than as proof of
#   regime-invariant stationarity.
#
# ### 3.2 Research questions
# * **RQ 3.1** How do the FFD weights $w_k$ decay across $d \in \{0, 0.25, 0.5, 0.75, 1.0\}$?
# * **RQ 3.2** What is the smallest $d^* \in [0, 1]$ passing the 5% ADF critical value on DOGE/USDT dollar-bar
#   log-prices, and how much correlation with $\log p_t$ survives at $d^*$ compared with $d = 1$?
#
# **Falsification criteria:** **H1** is falsified if $d^* = 1.0$ is required to pass ADF, or if correlation with
# $\log p_t$ at $d^*$ is indistinguishable from $d = 1$.
#
# ## 4 · Proposed method
# ```text
# Algorithm 1 · Fixed-width window fractional differentiation (afml.fracdiff)
# 1. ffd_weights(d, threshold):
#      w = [1.0]; k = 1
#      while True:
#        w_next = -w[-1] * (d - k + 1) / k
#        if abs(w_next) < threshold: break
#        w.append(w_next); k += 1
#      return reversed(w)  # oldest weight first for dot product
# 2. frac_diff_ffd(series, d, threshold):
#      w = ffd_weights(d, threshold); K = len(w)
#      For t = K-1 .. T-1: output[t] = dot(w, series[t-K+1 : t+1])
# 3. min_ffd(series, ds):
#      Evaluate ADF test statistic and corr(series, ffd(series, d)) over grid ds;
#      return table with smallest d where adf_stat < 5% critical value.
# ```
#
# ## 5 · Experimental method
# ### 5.1 Dollar-bar log-prices
# We construct 6,000 scale-free dollar bars and work on `logp = np.log(db["close"])`.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from afml import bars, data, fracdiff
from afml.lab import check, compare_prediction, setup

setup()
trades = data.load_trades()
db = bars.dollar_bars(trades, trades["dollar"].sum() / 6000)
logp = np.log(db["close"])
print(f"{len(logp):,} dollar-bar log-prices")

# %% [markdown]
# ### 5.2 ✏️ Your turn: FFD weights and transform
# Implement both functions from Algorithm 1:
# * `my_ffd_weights(d, threshold)` returns the weights **oldest first**, stopping before the first $|w_k| < \tau$.
# * `my_frac_diff_ffd(series, d, threshold)` drops the first `len(w) - 1` observations lacking a full window.

# %%
def my_ffd_weights(d: float, threshold: float = 1e-4) -> np.ndarray:
    raise NotImplementedError  # ✏️ your code here


def my_frac_diff_ffd(series: pd.Series, d: float, threshold: float = 1e-4) -> pd.Series:
    raise NotImplementedError  # ✏️ your code here


check(my_ffd_weights, fracdiff.ffd_weights, 0.4, 1e-4)
check(my_frac_diff_ffd, fracdiff.frac_diff_ffd, logp, 0.4, 1e-4)

# %% [markdown]
# ### 5.3 🧭 Predict first
# Sweeping $d \in \{0.00, 0.05, \dots, 1.00\}$ on these dollar-bar log-prices, what will the **smallest stationary
# $d^*$** (5% ADF critical value `-2.86`) be?

# %%
my_prediction = None  # ✏️ between 0 and 1, e.g. 0.5

# %% [markdown]
# ## 6 · Findings and discussion
# ### 6.1 Interpreting results
# Read the dual-axis curve below by pairing the blue **ADF statistic** (crossing below the red `-2.86` 5% line means
# stationarity is no longer rejected) with the orange **correlation with $\log p_t$** (higher means more level memory
# preserved).
#
# ### 6.2 Fractional weights interpolate smoothly between level memory and first differences
# > *RQ 3.1 How do the FFD weights $w_k$ decay across $d \in \{0, 0.25, 0.5, 0.75, 1.0\}$?*

# %%
fig, ax = plt.subplots()
for d in [0.0, 0.25, 0.5, 0.75, 1.0]:
    w = fracdiff.ffd_weights(d, threshold=1e-3)[::-1]  # newest first
    ax.plot(np.arange(min(len(w), 30)), w[:30], marker=".", label=f"d={d}")
ax.set_xlabel("lag k")
ax.set_title("FFD weights $w_k$")
ax.legend()

# %% [markdown]
# At $d = 1$ the weights terminate immediately at $(1, -1)$ — an ordinary first difference with 1-bar memory. At
# $d = 0.25$ or $0.5$, negative weights decay algebraically across dozens of lags so the transformed feature still
# responds to where prices traded far back in the window.
#
# ### 6.3 An interior $d^* < 1$ clears the 5% ADF hurdle while preserving strong correlation with log-price
# > *RQ 3.2 What is the smallest $d^* \in [0, 1]$ passing the 5% ADF critical value on DOGE/USDT dollar-bar
# > log-prices, and how much correlation with $\log p_t$ survives at $d^*$ compared with $d = 1$?*

# %%
table = fracdiff.min_ffd(logp, ds=np.round(np.linspace(0, 1, 21), 2))
d_star = table.attrs["min_d"]
compare_prediction(my_prediction, d_star)
crit = -2.86  # 5% ADF critical value with a constant
fig, ax = plt.subplots()
table["adf_stat"].plot(ax=ax, marker=".", label="ADF statistic")
ax.axhline(crit, color="crimson", ls="--", label="5% critical value")
ax2 = ax.twinx()
table["corr"].plot(ax=ax2, color="orange", marker=".", label="corr with log price")
ax.axvline(d_star, color="0.5", ls=":")
ax.set_title(f"smallest stationary d = {d_star}")
ax.legend(loc="lower left")
ax2.legend(loc="center right")
display(table.loc[[0.0, d_star, 1.0]])

fd = fracdiff.frac_diff_ffd(logp, d_star)
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 6))
logp.plot(ax=ax[0], title="log price (d = 0): memory, not stationary")
fd.plot(ax=ax[1], title=f"FFD (d = {d_star}): stationary by ADF, still remembers levels")
logp.diff().plot(ax=ax[2], title="log returns (d = 1): stationary, no memory", lw=0.5)
plt.tight_layout()

# %% [markdown]
# **Nuance and structural-break caveat (H2).** Compare the `corr` column at `d = d_star` versus `d = 1.0`: FFD retains
# substantial level memory that log-returns erase completely. However, ADF assumes a **single regime** with constant
# mean/variance; on the full default month (`DOGEUSDT 2022-10`), the late-October pump introduces a violent structural
# break, and standard ADF has poor power and stability across breaks (and as notebook `05x_rough_volatility` shows,
# additive noise can also distort memory diagnostics). Chapter 17 (`17_structural_breaks`) addresses explosive regimes
# explicitly via SADF.
#
# ### 6.4 Summary of findings
#
# | Research question | Evidence in Section 6 outputs | Verdict |
# |---|---|---|
# | **RQ 3.1** Weight decay across $d \in [0, 1]$ | Weight curves decay slowly for $d < 1$ and truncate at lag 1 for $d = 1$ | **Supported (H1)** |
# | **RQ 3.2** Minimum stationary $d^*$ and preserved memory | `table.loc[[0.0, d_star, 1.0]]` clears ADF at $d^* < 1$ with far higher `corr` than $d = 1$ | **Supported (H1), with H2 caveat** |
#
# * **6.2** FFD provides a smooth, fixed-window knob between non-stationary prices and memoryless returns (**RQ 3.1**).
# * **6.3** Passing ADF requires far less than a full difference ($d^* < 1$), preserving level memory — subject to
#   ADF's single-regime assumption (**RQ 3.2**).
#
# ## 7 · Future research and exercises
# 1. **Truncation sensitivity.** Repeat the $d^*$ search for $\tau \in \{10^{-3}, 10^{-4}, 10^{-5}\}$. How many
#    warm-up bars $K - 1$ does each threshold consume, and how much does $d^*$ move?
# 2. **Expanding-window drift.** Implement AFML's expanding-window fractional difference and plot the artificial level
#    drift it injects near the start of the series compared with FFD.
# 3. **Regime stability.** Re-estimate $d^*$ on the quiet pre-pump weeks only (full month) and compare against the
#    full-month $d^*$.
# 4. **Downstream feature value.** `features.bar_features(db, d=...)` already accepts a fractional order `d`. Does
#    substituting $d^*$ for $d = 1$ improve purged-CV log-loss in notebook `03_labelling`?
