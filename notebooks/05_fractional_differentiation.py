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
# **AFML Chapter 5 (§5.1–5.7: The stationarity vs. memory dilemma, expanding vs. FFD windows, and minimum $d^*$)**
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
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Ch. 5, §5.1–5.7, Snippets 5.1–5.4, Table 5.1 · Audible PDF pp. 46–56).** Companion slides:
# > [ORIE 5256 Lecture 3/10 — Data Analysis](https://ssrn.com/abstract=3257419) ·
# > Paper: [*Beyond Econometrics: A Roadmap Towards Financial Machine Learning* (JFDS 2022)](https://ssrn.com/abstract=3365282).
#
# ## 2 · Background
# AFML §5.2–5.3 frames the **stationarity vs. memory dilemma**: supervised ML requires *stationary* features so unseen
# observations map cleanly to labelled training regimes, yet memory supplies predictive power. Classical Box–Jenkins
# ($d = 1$ returns) discards all level memory — which López de Prado suggests may have biased empirical finance toward
# the Efficient Market Hypothesis — while Engle–Granger cointegration preserves memory only on fragile, scarce asset
# pairs (§5.7). Using the **backshift operator** $B$ ($B x_t = x_{t-1}$), Hosking (1981) / AFML §5.4 derives
# fractional differentiation of real order $d \ge 0$ via the generalised binomial series:
#
# Using the **backshift operator** $B$ ($B^k x_t = x_{t-k}$), Hosking (1981) and AFML §5.4 define fractional
# differentiation of real order $d \ge 0$ via the generalised binomial expansion. We write the infinite series in
# equation (2.1a), expand the first three terms explicitly in (2.1b), extract the exact ratio $w_k / w_{k-1}$ in (2.1c),
# and truncate at $|w_k| < \tau$ to obtain the **Fixed-Width Window Fracdiff (FFD)** causal filter (§5.5.2, Snippet 5.3)
# in (2.1d):
#
# $$\begin{aligned}
# (1 - B)^d &= \sum_{k=0}^{\infty} \binom{d}{k}(-B)^k = \sum_{k=0}^{\infty} w_k B^k \tag{2.1a} \\
# &= 1 - d B + \frac{d(d - 1)}{2!} B^2 - \frac{d(d - 1)(d - 2)}{3!} B^3 + \cdots \tag{2.1b} \\
# w_0 &= 1, \qquad w_k = -w_{k-1}\,\frac{d - k + 1}{k} \quad (k \ge 1), \tag{2.1c} \\
# \tilde x_t &= \sum_{k=0}^{K - 1} w_k\, x_{t - k}, \qquad K = \min\bigl\{k \ge 1 : |w_k| < \tau\bigr\} \quad (t \ge K - 1). \tag{2.1d}
# \end{aligned}$$
#
# From equation (2.1c), integer orders $d \in \mathbb{Z}_{>0}$ terminate abruptly at $k = d$ ($w_k = 0\;\forall k > d$).
# For non-integer $d$, $|w_k / w_{k-1}| < 1$ for all $k > d$, so weights decay algebraically to $0^-$ when
# $d \in (0, 1)$ ($-1 < w_k < 0\;\forall k \ge 1$) and to $0^+$ when $d \in (1, 2)$ ($w_1 < -1$, $w_k > 0\;\forall k \ge 2$).
#
# > **A note on why FFD beats expanding-window differencing (AFML §5.5.1–5.5.2, Snippets 5.2–5.3).** Expanding-window
# > fractional differencing drops leading observations only when relative weight-loss
# > $\lambda_l = \sum_{j=T-l}^{T-1}|w_j| / \sum_{i=0}^{T-1}|w_i|$ exceeds $\tau$ (e.g. $0.01$). Because every
# > lag $k \ge 1$ has a *negative* weight for $d \in (0, 1)$, expanding the window appends more negative weights as $t$
# > increases, injecting an artificial **negative drift** across the series. FFD fixes the kernel width at $K$ lags so
# > the output is driftless (though non-Gaussian due to memory-induced skew and kurtosis).
#
# > **A note on AFML's cross-asset empirical benchmark (AFML §5.6, Table 5.1).** Across 87 of the world's most liquid
# > futures contracts, López de Prado finds that $d = 1$ over-differentiates *every single contract*: all 87 clear the
# > 5% ADF hurdle (`-2.8623`) at $d^* < 0.6$ (E-mini S&P 500 crosses near $d^* \approx 0.35$ while retaining $0.995$
# > correlation with log-price vs. $0.03$ for $d = 1$; some commodities like orange juice and live cattle already need
# > $d^* = 0$). Section 5.7 summarises the practical workflow: cumsum feature → scan FFD($d$) → pick minimal $d^*$
# > passing ADF → feed FFD($d^*$) to ML.
#
# | Order $d$ (AFML §5.6) | Filter shape | Stationarity (ADF) | Correlation with $\log p_t$ (memory) |
# |---|---|---|---|
# | **$d = 0$** (log-price) | $w = [1]$ | Non-stationary (unit root) | $1.00$ (full memory) |
# | **$d = d^* \in (0, 1)$** (FFD) | Slowly decaying negative tail | Passes 5% ADF hurdle | High — preserves level memory (non-Gaussian) |
# | **$d = 1$** (log-return) | $w = [1, -1]$ | Strongly stationary | Near $0$ (amnesia) |
# | **$d > 1$** (explosive / over-diff) | $w_1 < -1$, positive tail ($k\ge 2$) | Needed only for bubbles ($d^* > 1$) | Destroys signal & injects negative autocorrelation |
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
# We construct 6,000 scale-free dollar bars and work on the log of their closing prices. The default month has no trades
# on 29 October 2022, and one bar's return covers that whole day. FFD would carry this one artificial jump through every
# window that contains it, so `bars.spliced_close` takes it out and leaves all other returns as they are.
#
# > **Try it both ways.** Replace `bars.spliced_close(db)` with `db["close"]` on the full month and compare $d^*$ in
# > Section 6. If a single return can move it, how precisely has one month measured it?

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
logp = np.log(bars.spliced_close(db))  # without the step across missing data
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
# ### 6.3 Much less than a full difference clears the 5% ADF hurdle and keeps far more of the price level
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
logp.plot(ax=ax[0], title="log price (d = 0): full memory")
fd.plot(ax=ax[1], title=f"FFD (d = {d_star}): passes ADF, still remembers levels")
logp.diff().plot(ax=ax[2], title="log returns (d = 1): stationary, no memory", lw=0.5)
plt.tight_layout()

# %% [markdown]
# Look at the first row as well. If the price itself ($d = 0$) already passes, that says little about prices in general: a
# month in which the price happened to return to where it started can look stationary.
#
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
# 1. **Synthetic memory test & sinusoid recovery (AFML Ex 5.1, Ex 5.2, Ex 5.3).** Take a shifted sinusoid and cumsum
#    it (creating a non-stationary series with strong memory). Compare min $d^*$ under expanding-window fracdiff
#    ($\tau = 10^{-2}$) vs. FFD ($\tau = 10^{-5}$), then measure the sinusoidal $R^2$ preserved by FFD($d^*$) vs. $d=1$.
# 2. **Is FFD invertible? (AFML Ex 5.4).** Evaluate `frac_diff_ffd(frac_diff_ffd(logp, d), -d)` for $d \in [0, 1]$ and
#    explain why truncation $\tau > 0$ breaks exact inversion $(1-B)^{-d}(1-B)^d = 1$.
# 3. **Cointegration, normality & truncation sensitivity (AFML Ex 5.5).** Test FFD($d^*$) for Engle–Granger
#    cointegration with `logp` and Jarque–Bera normality (AFML §5.5.2 notes FFD retains non-Gaussian skew/kurtosis),
#    and sweep $\tau \in \{10^{-3}, 10^{-4}, 10^{-5}\}$ to track warm-up bar loss $K - 1$.
# 4. **Regime stability.** Re-estimate $d^*$ on the quiet pre-pump weeks only (full month) and compare against the
#    full-month $d^*$.
# 5. **End-to-end FFD feature pipeline (AFML Ex 5.6).** `features.bar_features(db, d=...)` already accepts a fractional
#    order `d`. Plug FFD($d^*$) into the CUSUM + triple-barrier + uniqueness-weighted pipeline (`02b` → `04`) and check
#    whether purged-CV log-loss beats $d = 1$.
