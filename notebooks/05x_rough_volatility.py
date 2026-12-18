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
# # 05x · Rough volatility: fact or artefact?
#
# **Frontier experiment for AFML chapter 5 (Fractionally differentiated features)**
#
# ## 1 · Introduction
# Chapter 5 of López de Prado introduces **fractional differentiation** to balance stationarity against memory. In
# quantitative finance, the liveliest modern debate about memory concerns volatility: empirical studies repeatedly
# measure a **Hurst exponent** $H \approx 0.1$ for log realised volatility, concluding that volatility paths are far
# rougher than Brownian motion ($H = \tfrac{1}{2}$).
# [*Rough Volatility: Fact or Artefact?*](https://doi.org/10.1007/s13571-024-00322-2) (Cont & Das, 2024) challenges
# that conclusion:
#
# > "the origin of the roughness observed in realized volatility time series lies in the estimation error rather than
# > the volatility process itself"
#
# This notebook builds a **smooth-volatility twin** matched to real cryptocurrency perpetual trades to separate true
# path roughness from measurement noise: **Section 2** derives why estimation error flattens the structure function;
# **Section 3** states our hypothesis, research questions, and frozen decision rule; **Section 4** calibrates the
# matched Ornstein–Uhlenbeck twin; **Sections 5–6** present single-month and 31-symbol-month findings; **Section 7**
# outlines follow-up diagnostics.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Snippets 5.1–5.4 · Audible PDF pp. 46–56).** Companion slides:
# > [ORIE 5256 Lecture 3/10 — Data Analysis](https://ssrn.com/abstract=3257419) ·
# > Paper: [*Beyond Econometrics: A Roadmap Towards Financial Machine Learning* (JFDS 2022)](https://ssrn.com/abstract=3365282).
#
# ## 2 · Background
# For a process $X_t$, the **second-order structure function** at lag $\Delta$ is
#
# $$m(\Delta) = \mathbb{E}\!\left[(X_{t+\Delta} - X_t)^2\right] \propto \Delta^{2H}. \tag{2.1}$$
#
# Taking logarithms gives a straight line with slope $2H$: $H = \tfrac{1}{2}$ corresponds to ordinary diffusion
# (Brownian / Ornstein–Uhlenbeck at short lags), $H > \tfrac{1}{2}$ is persistent, and $H < \tfrac{1}{2}$ is **rough**.
#
# Crucially, you never observe spot variance $\sigma_t^2$. You observe **realised variance** $RV_t$, the sum of $M$
# noisy squared intraday returns inside a window. Writing the log-estimation error as $\varepsilon_t$ (approximately
# independent across disjoint windows with $\mathbb{E}[\varepsilon_t] = 0$ and $\mathbb{V}[\varepsilon_t] = \sigma_\varepsilon^2$),
# we begin with the measurement model in equation (2.2a), take lag-$\Delta$ increments in (2.2b), expand the squared
# increment expectation in (2.2c), and drop vanishing cross-covariances for $\Delta \ge 1$ to obtain the observed
# structure function in (2.2d):
#
# $$\begin{aligned}
# \log RV_t &= \log\sigma_t^2 + \varepsilon_t, \tag{2.2a} \\
# \log RV_{t+\Delta} - \log RV_t &= \bigl(\log\sigma_{t+\Delta}^2 - \log\sigma_t^2\bigr) + (\varepsilon_{t+\Delta} - \varepsilon_t), \tag{2.2b} \\
# m_{\text{obs}}(\Delta) &= \mathbb{E}\!\left[\bigl(\log\sigma_{t+\Delta}^2 - \log\sigma_t^2\bigr)^2\right]
#   + \mathbb{E}\!\left[(\varepsilon_{t+\Delta} - \varepsilon_t)^2\right] \tag{2.2c} \\
# &= m_\sigma(\Delta) + 2\,\mathbb{V}[\varepsilon]. \tag{2.2d}
# \end{aligned}$$
#
# Because $2\,\mathbb{V}[\varepsilon]$ is a **positive constant that does not shrink as $\Delta \to 0$**, it lifts the
# left end of the log–log plot, flattens the slope, and pulls the estimated $\hat H$ down towards zero even when
# $\log\sigma_t^2$ is perfectly smooth ($H = \tfrac{1}{2}$).
#
# > **A note on linking AFML Chapter 5 ($d$) to the Hurst exponent ($H$) and calibrating the twin.** In fractional
# > integration (Hosking 1981, AFML §5.3–5.4), a fractional Brownian increment with Hurst exponent $H$ has memory
# > parameter $d_{\text{mem}} = H - \tfrac{1}{2}$ (so ordinary Brownian log-prices sit at $H = \tfrac{1}{2}$ and need
# > $d^* < 0.6$ in AFML Table 5.1, whereas "rough" log-volatility at $H \approx 0.1$ looks *anti-persistent* with
# > $d_{\text{mem}} \approx -0.4$ — just like an over-differenced series in AFML Ex 5.1). Crucially, independent
# > estimation noise $\varepsilon_t$ contributes zero to autocovariances at non-zero lags $\Delta \ge 1$. Matching the
# > twin's mean-reversion rate $\kappa$ and stationary spread $\text{sd}$ to the data's lag-12 and lag-72
# > autocovariances (1 hour and 6 hours) therefore isolates the slow volatility dynamics without fitting the short-lag
# > noise floor.
#
# | Series compared | True spot $H$ | Estimation error $\varepsilon_t$ | What its measured $\hat H$ tests |
# |---|---|---|---|
# | **Data: realised** ($\log RV_t$) | Unknown | Real intraday returns ($M=30$ per 5 min) | Empirical roughness reported in the literature |
# | **Twin: true spot** ($\log\sigma_t^2$) | $0.50$ (OU diffusion) | None | Sanity check that the simulated process is smooth |
# | **Twin: realised** ($\log RV_t^{\text{sim}}$) | $0.50$ (OU diffusion) | $M=30$ Gaussian returns per window | How much roughness estimation error alone creates |
#
# ## 3 · Hypotheses and research questions
# ### 3.1 Hypothesis
# * **H1.** Realised-variance estimation error from $M = 30$ intraday returns per 5-minute window is sufficient to make
#   a genuinely smooth volatility diffusion ($H = \tfrac{1}{2}$) appear as rough as real cryptocurrency volatility.
#
# ### 3.2 Research questions
# * **RQ 3.1** When a matched smooth Ornstein–Uhlenbeck volatility process ($H = \tfrac{1}{2}$) is measured through
#   5-minute realised variance of 10-second returns, does it produce a rough Hurst estimate ($\hat H_{\text{realised}} < 0.4$)?
# * **RQ 3.2** Does the smooth twin account for **all** of the roughness observed in real data, or is the real data
#   measurably rougher still ($\hat H_{\text{data}} - \hat H_{\text{realised}} < 0$)?
#
# **Falsification rule** (frozen in `research/claims.yml` before the sweep): **H1** (`ch05-roughness-is-an-artefact`)
# is **supported** if the 95% cluster interval for $H_{\text{data}} - H_{\text{realised}}$ is not below zero (the
# smooth twin is at least as rough as the data); **mixed** if the smooth twin is rough ($H_{\text{realised}} < 0.4$)
# yet the real data's interval sits strictly below the twin's; and **not supported** if the smooth twin stays smooth.
#
# ## 4 · Method
# ### 4.1 Realised variance and matched OU twin
# We sample last trade prices on a 10-second grid (`step_s=10`), sum squared log-returns into 5-minute windows
# (`window_s=300`, $M=30$ returns per window), and compute $\hat H$ over lags $\Delta \in \{1, 2, 3, 4, 6, 8, 12\}$.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from afml import data, experiments, roughness
from afml.lab import check, compare_prediction, setup

setup()
trades = data.load_trades()
log_rv = experiments.log_realised_variance(trades)  # 5-minute windows of 10-second returns
log_rv.plot(lw=0.5, title="log realised variance, 5-minute windows")
H_data = roughness.hurst(log_rv)
print(f"{log_rv.notna().sum():,} windows, H = {H_data:.3f}")

# %% [markdown]
# ### 4.2 The smooth-volatility placebo
# The measured $H$ above is rough, just as the rough-volatility literature reports. Now we simulate a **twin market**
# whose true log-variance follows a smooth Ornstein–Uhlenbeck diffusion ($H = \tfrac{1}{2}$), matched to this month's
# slow autocovariance decay ($\kappa, \text{sd}$), and measure its 5-minute realised variance from 30 Gaussian returns
# per window.
#
# ### 🧭 Predict first
# What $H$ will you measure from the smooth twin's *realised* variance?

# %%
my_prediction = None  # ✏️ between 0 and 0.5

# %% [markdown]
# ## 5 · Findings on one month
# > *RQ 3.1 & RQ 3.2 on the single loaded month: comparing the structure functions of real data, the smooth twin's
# > realised variance, and the smooth twin's true spot variance.*

# %%
twin = experiments.ou_twin(log_rv, 30, np.random.default_rng(0))
compare_prediction(my_prediction, twin["H_realised"])
spot, rv = roughness.simulate_log_vol_ou(len(log_rv), 30, twin["kappa"], twin["sd"], np.random.default_rng(1))
lags = np.arange(1, 13)
fig, ax = plt.subplots()
for name, x in (("data: realised", log_rv), ("twin: realised", rv), ("twin: true spot", spot)):
    m = roughness.structure_function(x, lags)
    ax.loglog(lags, m, marker="o", label=f"{name}, H = {roughness.hurst(x):.2f}")
ax.set_xlabel("lag Δ (5-minute windows)")
ax.set_ylabel("m(Δ)")
ax.legend()
pd.Series(twin).round(3)

# %% [markdown]
# Notice two things on the log–log plot above:
# 1. **Slopes:** the twin's true spot volatility stays near the $H \approx \tfrac{1}{2}$ we built in (bent slightly
#    down by mean reversion over 12 lags), whereas its *realised* volatility is sharply rough. Nobody put roughness in
#    the twin — thirty squared returns per window did.
# 2. **Heights:** although the twin matches the slow swings, the real data curve sits well above the twin at short
#    lags. Real 10-second crypto returns have fat tails and jumps, inflating $\mathbb{V}[\varepsilon]$ above Gaussian
#    sampling noise. Thus the twin proves that a low $\hat H$ is **not sufficient evidence** of rough volatility, while
#    leaving open whether the remaining gap is genuine roughness or non-Gaussian measurement noise.
#
# If estimation error drives the low slope, increasing $M$ (returns per window) in the smooth twin must lift $\hat H$:

# %%
pd.Series(
    {n: roughness.hurst(roughness.simulate_log_vol_ou(len(log_rv), n, twin["kappa"], twin["sd"],
                                                      np.random.default_rng(2))[1])
     for n in (10, 30, 100, 300)},
    name="twin's H",
).rename_axis("returns per window").round(3)

# %% [markdown]
# On real ticks you cannot increase $M$ indefinitely: at ultra-short intervals, bid–ask bounce injects microstructure
# noise faster than finer sampling shrinks $\mathbb{V}[\varepsilon]$ (exercise 1).
#
# ### ✏️ Your turn: the Hurst exponent
# Implement `my_hurst(x, lags)` from equation (2.1): half the linear regression slope of $\log m(\Delta)$ on
# $\log\Delta$, ignoring missing windows (`np.nanmean`).

# %%
def my_hurst(x, lags=(1, 2, 3, 4, 6, 8, 12)) -> float:
    raise NotImplementedError  # ✏️ your code here


check(my_hurst, roughness.hurst, log_rv)

# %% [markdown]
# ## 6 · Findings beyond one month
# ### 6.1 Interpreting the panel
# The frozen panel (`research/results/05x.csv`) runs the real-data measurement and 20-draw matched OU twin on all 31
# symbol-months (6 symbols, 23 calendar months). Confidence intervals are 95% calendar-month cluster bootstrap CIs.

# %%
panel = experiments.panel("05x")
panel["data_minus_twin"] = panel["H_data"] - panel["H_realised"]
print(f"{len(panel)} symbol-months, {panel['symbol'].nunique()} symbols, {panel['month'].nunique()} calendar months")
print(f"smooth twin looks rough (H_realised < 0.4): {(panel['H_realised'] < 0.4).sum()}/{len(panel)} "
      f"(range {panel['H_realised'].min():.3f} to {panel['H_realised'].max():.3f})")
print(f"smooth twin at least as rough as data (data_minus_twin >= 0): {(panel['data_minus_twin'] >= 0).sum()}/{len(panel)}")
ax = panel.plot.scatter("H_realised", "H_data", title="each point is one symbol-month")
lim = [0, max(panel["H_realised"].max(), panel["H_data"].max()) * 1.1]
ax.plot(lim, lim, "k--", lw=1)
ax.set_xlabel("H of the smooth twin, as measured")
ax.set_ylabel("H of the data")
display(experiments.summarise(panel, ["H_data", "H_spot", "H_realised", "data_minus_twin"]).round(3))
panel.groupby("symbol")[["H_data", "H_realised", "data_minus_twin"]].mean().round(3)

# %% [markdown]
# ### 6.2 Smooth volatility looks rough in 31/31 symbol-months once estimated from 30 returns
# > *RQ 3.1 When a matched smooth Ornstein–Uhlenbeck volatility process ($H = \tfrac{1}{2}$) is measured through
# > 5-minute realised variance of 10-second returns, does it produce a rough Hurst estimate ($\hat H_{\text{realised}} < 0.4$)?*
#
# Yes, unconditionally. Across all **31/31** symbol-months, the twin's true spot volatility has
# $H_{\text{spot}} = \mathbf{0.486}$ (95% CI `[0.485, 0.488]`), yet estimating it from thirty 10-second returns collapses
# the measured Hurst exponent to $H_{\text{realised}} = \mathbf{0.113}$ (`[0.105, 0.121]`, range `0.052` to `0.157`).
# Estimation error alone accounts for nearly 95% of the apparent drop from $H = 0.50$ down to the empirical
# $H_{\text{data}} = \mathbf{0.093}$ (`[0.086, 0.102]`).
#
# ### 6.3 Real crypto data remains slightly rougher than the Gaussian twin by 0.020 on average
# > *RQ 3.2 Does the smooth twin account for all of the roughness observed in real data, or is the real data
# > measurably rougher still ($\hat H_{\text{data}} - \hat H_{\text{realised}} < 0$)?*
#
# Under our pre-committed rule, the Gaussian smooth twin falls just short of explaining 100% of the measured roughness:
# `data_minus_twin` averages **−0.020** (95% CI `[−0.031, −0.007]`), with the entire interval below zero.
#
# **Nuance and disagreeing cases.** The residual gap is tiny (`0.020`) and highly heterogeneous across assets. In
# **8/31 (25.8%)** symbol-months, the smooth Gaussian twin is already **at least as rough as the real data**
# (`data_minus_twin >= 0`), and on `DOGEUSDT` (`+0.005`) and `1000PEPEUSDT` (`+0.005`) the mean gap is positive.
# Conversely, `SOLUSDT` (`−0.040`), `1000SHIBUSDT` (`−0.035`), and `1000BONKUSDT` (`−0.029`) sit slightly rougher than
# their Gaussian twins. As Section 5 noted, our twin assumes Gaussian intraday returns; heavy-tailed crypto returns
# inflate $\mathbb{V}[\varepsilon]$ further and could easily close that remaining `0.020` gap (exercise 3).
#
# ### 6.4 Summary of findings
#
# | Research question | Panel evidence (31 symbol-months, 95% cluster CI) | Verdict |
# |---|---|---|
# | **RQ 3.1** Smooth twin measures rough ($H_{\text{realised}} < 0.4$) | `H_realised = 0.113 [0.105, 0.121]` (31/31 below 0.4; `H_spot = 0.486`) | **Supported** |
# | **RQ 3.2** Smooth twin accounts for all roughness (`data_minus_twin >= 0`) | `H_data - H_realised = −0.020 [−0.031, −0.007]` (8/31 ≥ 0) | **Not supported** |
#
# * **6.2** Realised-variance estimation error turns a smooth $H = 0.486$ diffusion into an apparently rough
#   $H = 0.113$ series in every single month (**RQ 3.1**).
# * **6.3** Real crypto realised variance is slightly rougher still ($H = 0.093$, gap `−0.020`), though the twin already
#   matches or undercuts the data in 8/31 months (**RQ 3.2**).
# * **Overall claim verdict (`ch05-roughness-is-an-artefact` in `research/claims.yml`):** **Mixed** — estimation error
#   generates almost all of the apparent roughness, while a small `-0.020` residual remains against a Gaussian twin.
#
# ## 7 · Future research and exercises
# 1. **Volatility signature.** Recompute $H_{\text{data}}$ on the real trades with `step_s` in `{2, 5, 10, 30, 60}` and
#    `window_s=300` fixed. Does $H_{\text{data}}$ rise monotonically like the twin's, or turn over due to bid–ask bounce?
# 2. **A genuinely rough twin.** Simulate fractional log-volatility with $H = 0.1$ and the same $M = 30$ return noise.
#    Can this log–log estimator separate a true $H = 0.1$ process from a noisy $H = 0.5$ process, and at which lags?
# 3. **Fat-tailed estimation error.** Replace the Gaussian returns in `simulate_log_vol_ou` with Student-$t$ returns.
#    What degrees of freedom $\nu$ lift the twin's structure-function height to match the data, and does `data_minus_twin`
#    then cross zero?
# 4. **Noise-adjusted fit.** Fit $m(\Delta) = c + b\Delta^{2H}$ (equation 2.2) instead of a straight log–log line. What
#    $H$ survives once the noise floor $c = 2\,\mathbb{V}[\varepsilon]$ is subtracted?
# 5. **Link to AFML Chapter 5 (Ex 5.1, §5.6).** Notebook `05_fractional_differentiation` picks $d^*$ for log-prices
#    using an ADF test (where over-differencing creates anti-persistent negative autocorrelation, Ex 5.1). Which part
#    of that $d^*$ search can be fooled by additive measurement noise or bid–ask bounce in the same way?
