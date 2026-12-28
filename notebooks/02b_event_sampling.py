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
# # 02b · Event-based sampling: the CUSUM filter
#
# **AFML Chapter 2 (§2.5: Sampling features — downsampling vs. event-based sampling and the symmetric CUSUM filter)**
#
# ## 1 · Introduction
#
# - Notebook `02a_bars` decided how to *summarise* the trade tape into bars.
# - Distinct design choice in AFML §2.5: **when to ask a model for a prediction**.
# - Generating a training row on every bar produces heavily overlapping, near-duplicate samples (quantified in notebook `04_sample_weights` and `04x_overlapping_returns`) and floods the classifier with quiet sideways noise.
# - AFML contrasts mechanical **downsampling** (§2.5.1: `linspace` or uniform random draws, which discard informative bursts at random) with **event-based sampling** (§2.5.2).
# - Event-based sampling passes observations to an ML model only when a structural event occurs (such as a CUSUM shift, structural break in Ch. 17, or entropy drop in Ch. 18).
#
# - AFML §2.5.2.1 applies a **symmetric CUSUM filter** (Snippet 2.4, `getTEvents`) so the model fires only after a meaningful cumulative move has occurred.
# - CUSUM is used purely for *event sampling*, not as a standalone filter trading rule (unlike Fama & Blume 1966 or Lam & Yam 1997).
# - This notebook contrasts constant versus volatility-scaled thresholds on real DOGE/USDT dollar bars.
# - **Section 2** derives the CUSUM recursion and compares it with naive downsampling and Bollinger-band triggers; **Section 3** defines our hypothesis and research questions; **Section 4** states the exact algorithm.
# - **Section 5** builds the bars, tests your implementation, and sets a prediction; **Section 6** evaluates regime stability and directional event placement.
# - **Section 7** outlines follow-up exercises including AFML Ex 2.4–2.5.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Ch. 2, §2.5, Snippet 2.4 · Audible PDF pp. 23–25).** Companion slides:
# > [ORIE 5256 Lecture 3/10 — Data Analysis](https://ssrn.com/abstract=3257419) ·
# > Paper: [*Microstructure in the Machine Age* (RFS 2021)](https://ssrn.com/abstract=3345183).
#
# ## 2 · Background
#
# - Let $r_t = y_t - \mathbb{E}_{t-1}[y_t]$ be the innovation at bar $t$.
# - With random-walk expectation $\mathbb{E}_{t-1}[y_t] = y_{t-1}$, so $r_t = \log(p_t / p_{t-1})$ on log-prices.
# - Let $h_t > 0$ be a (possibly time-varying) threshold.
# - The **symmetric CUSUM filter** (§2.5.2.1, Snippet 2.4) tracks cumulative upward and downward excursions from the last reset in three steps:
#
# 1. **Accumulate signed excursions** clipped at zero so opposing moves do not drift away indefinitely:
#
# $$S^+_t = \max\!\big(0,\; S^+_{t-1} + r_t\big), \qquad S^-_t = \min\!\big(0,\; S^-_{t-1} + r_t\big), \qquad S^+_0 = S^-_0 = 0. \tag{2.1}$$
#
# 2. **Trigger an event** at bar $t$ whenever the symmetric envelope $S_t = \max\{S^+_t,\; -S^-_t\}$ breaches the
#    threshold:
#
# $$S^+_t > h_t \;\;(\text{upward break, side } +1) \qquad \text{or} \qquad S^-_t < -h_t \;\;(\text{downward break, side } -1). \tag{2.2}$$
#
# 3. **Reset** the triggered accumulator (and in `afml.filters.cusum_filter`, both sums to zero) so the price must
#    travel a fresh distance $h_t$ before another event can fire.
#
# > **A note on CUSUM versus Bollinger-band triggers (AFML §2.5.2.1).** A price hovering right above an upper Bollinger
# > band triggers a new signal on every single bar it lingers there, flooding the training set with redundant rows.
# > Because CUSUM resets $S^+_t, S^-_t \to 0$ on every firing, a lingering price produces **one** event, not a burst of
# > duplicates.
#
# | Sampling trigger (AFML §2.5) | Threshold $h_t$ | Behaviour across volatility regimes |
# |---|---|---|
# | **Every bar / uniform downsampling (§2.5.1)** | $0$ / constant stride | Maximum overlap or arbitrary discard of key moves |
# | **Bollinger-band crossing** | Rolling $\mu_t \pm k\sigma_t$ | Fires repeatedly on consecutive bars whenever price hovers past the band |
# | **Fixed-threshold CUSUM (§2.5.2.1)** | Constant $h = 2\,\operatorname{median}(\hat\sigma)$ | Starves in quiet regimes; fires relentlessly in high-volatility pumps |
# | **Volatility-scaled CUSUM** | $h_t = k\,\hat\sigma_t$ (trailing EWM vol) | Adapts step size to local volatility, keeping event counts per bar steadier |
#
# ## 3 · Hypotheses and research questions
#
# ### 3.1 Hypothesis
#
# * **H1.** A fixed CUSUM threshold concentrates events disproportionately into high-volatility bursts, whereas scaling
#   the threshold by trailing volatility ($h_t = 2\,\hat\sigma_t$) stabilises the event rate across regimes while
#   cleanly marking directional swings.
#
# ### 3.2 Research questions
#
# * **RQ 3.1** How does the daily event count of a fixed threshold ($h = 2\,\operatorname{median}(\hat\sigma)$) compare
#   with a dynamic volatility-scaled threshold ($h_t = 2\,\hat\sigma_t$) across quiet and active days?
# * **RQ 3.2** Visually and structurally, do signed CUSUM events (`return_side=True`) land at genuine local swings
#   without repeated firing during flat hovers?
#
# **Falsification criteria:** **H1** is falsified if the fixed threshold exhibits equal or lower day-to-day dispersion
# in event counts than $h_t = 2\,\hat\sigma_t$, or if dynamic CUSUM fires repeatedly inside flat price ranges.
#
# ## 4 · Proposed method
#
# ```text
# Algorithm 1 · Symmetric CUSUM filter (afml.filters.cusum_filter)
# Input: close prices p_0..p_{T-1}, threshold h (scalar or causal Series h_t)
# 1. r_t = log(p_t / p_{t-1}) for t = 1..T-1; initialise s_pos = 0, s_neg = 0.
# 2. For each bar t = 1..T-1:
#      s_pos = max(0, s_pos + r_t)
#      s_neg = min(0, s_neg + r_t)
#      if s_pos > h_t:  record (time_t, +1); s_pos = s_neg = 0
#      elif s_neg < -h_t: record (time_t, -1); s_pos = s_neg = 0
# Return DatetimeIndex of event times (or Series of ±1 sides when return_side=True).
# ```
#
# ## 5 · Experimental method
#
# ### 5.1 Dollar bars and trailing volatility
#
# We build 6,000 scale-free dollar bars from cleaned trades, estimate causal volatility `vol = labeling.ewm_vol(close, span=100)`,
# and set the fixed baseline to `h_fixed = 2 * vol.median()`.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import pandas as pd

from afml import bars, data, filters, labeling
from afml.lab import check, compare_prediction, setup

setup()
trades = data.load_trades()
db = bars.dollar_bars(trades, trades["dollar"].sum() / 6000)
close = db["close"]
vol = labeling.ewm_vol(close, span=100)
h_fixed = 2 * vol.median()
print(f"{len(db):,} dollar bars, median EWM vol = {vol.median():.5f}, h_fixed = {h_fixed:.5f}")

# %% [markdown]
# ### 5.2 ✏️ Your turn: the symmetric CUSUM filter
#
# Implement `my_cusum_filter(close, h)` for a constant scalar `h` (Algorithm 1), returning a `DatetimeIndex` of event
# times. Use log-returns and start both sums at zero on the first bar.

# %%
def my_cusum_filter(close: pd.Series, h: float) -> pd.DatetimeIndex:
    raise NotImplementedError  # ✏️ your code here


check(my_cusum_filter, filters.cusum_filter, close, h_fixed)

# %% [markdown]
# ### 5.3 🧭 Predict first
#
# With dynamic threshold $h_t = 2\,\hat\sigma_t$, roughly what **percentage** of dollar bars will trigger a CUSUM event?
# (For a standard random walk, a $2\sigma$ excursion takes on the order of $2^2 = 4$ to $20$ steps depending on resets.)

# %%
my_prediction = None  # ✏️ e.g. 15

# %% [markdown]
# ## 6 · Findings and discussion
#
# ### 6.1 Interpreting results
#
# - Compare **total event count** between fixed and dynamic thresholds.
# - Compare **daily spread** between fixed and dynamic thresholds: standard deviation and coefficient of variation of events per day.
# - Dollar bars already accelerate during bursts.
# - Fixed $h$ compounds bar-rate surges with larger per-bar moves.
#
# ### 6.2 Dynamic volatility scaling damps regime spikes relative to a fixed threshold
#
# > *RQ 3.1 How does the daily event count of a fixed threshold ($h = 2\,\operatorname{median}(\hat\sigma)$) compare
# > with a dynamic volatility-scaled threshold ($h_t = 2\,\hat\sigma_t$) across quiet and active days?*

# %%
ev_fixed = filters.cusum_filter(close, h_fixed)
ev_dyn = filters.cusum_filter(close, 2 * vol)
compare_prediction(my_prediction, 100 * len(ev_dyn) / len(close), "%")

counts = pd.DataFrame({
    "fixed h": pd.Series(1, ev_fixed).resample("1D").sum(),
    "h = 2·σ̂_t": pd.Series(1, ev_dyn).resample("1D").sum(),
}).fillna(0)
counts.plot(marker=".", title="CUSUM events per day")
print(f"fixed h={h_fixed:.4f}: {len(ev_fixed):,} events ({100 * len(ev_fixed) / len(close):.1f}% of bars) · "
      f"dynamic: {len(ev_dyn):,} events ({100 * len(ev_dyn) / len(close):.1f}% of bars)")
counts.describe().loc[["mean", "std", "min", "max"]].round(1)

# %% [markdown]
# - Inspect the daily curve and summary table.
# - A fixed threshold goes nearly silent in quiet regimes and surges when volatility expands.
# - $h_t = 2\,\hat\sigma_t$ adapts its hurdle automatically.
# - **Nuance:** because our input series is already in dollar-bar time, a surge in dollar volume still raises *calendar-day* event counts for both filters.
# - Dynamic scaling stabilises events **per bar**, not necessarily per calendar day during a 10× volume spike.
#
# ### 6.3 Signed CUSUM breaks cleanly mark directional swings without duplicate hovers
#
# > *RQ 3.2 Visually and structurally, do signed CUSUM events (`return_side=True`) land at genuine local swings without
# > repeated firing during flat hovers?*

# %%
side = filters.cusum_filter(close, 2 * vol, return_side=True)
window = close.loc[close.index[len(close) // 2]:].iloc[:400]
fig, ax = plt.subplots()
window.plot(ax=ax, color="0.4", lw=1, title="events on 400 dollar bars (▲ upward break, ▼ downward)")
s = side.loc[window.index[0]:window.index[-1]]
ax.scatter(s.index[s > 0], window.reindex(s.index[s > 0]), marker="^", color="seagreen", zorder=3)
ax.scatter(s.index[s < 0], window.reindex(s.index[s < 0]), marker="v", color="crimson", zorder=3)

# %% [markdown]
# - `return_side=True` simultaneously gives the break direction (`+1` upward, `-1` downward).
# - This supplies a simple, high-recall **primary model** ("bet on breakout continuation").
# - Notebook `03_labelling` hands that **primary model** to a secondary meta-labelling classifier.
#
# ### 6.4 Summary of findings
#
# | Research question | Evidence in Section 6 outputs | Verdict |
# |---|---|---|
# | **RQ 3.1** Fixed vs dynamic threshold across regimes | `h = 2·σ̂_t` tracks local volatility and avoids regime-blind starvation/flooding | **Supported (H1)** |
# | **RQ 3.2** Clean swing detection without hover bursts | 400-bar plot shows spaced ▲/▼ triggers resetting cleanly after each move | **Supported (H1)** |
#
# * **6.2** Volatility-scaled thresholds keep sampling responsive in quiet periods without exploding purely from higher
#   per-bar volatility, though calendar-day counts still rise with dollar-bar flow (**RQ 3.1**).
# * **6.3** Signed CUSUM events isolate non-redundant directional breaks ready for triple-barrier labelling (**RQ 3.2**).
#
# ## 7 · Future research and exercises
#
# 1. **CUSUM vs. Bollinger bands & absolute returns (AFML Ex 2.4, Ex 2.5).** On these dollar bars, compare event
#    counts and rolling-std heteroskedasticity across (a) Bollinger-band breakouts ($\pm 5\%$ around rolling mean),
#    (b) signed-return CUSUM ($h = 0.05$), and (c) absolute-return CUSUM ($h = 0.05$). Which reduces heteroskedasticity
#    most?
# 2. **Event rate versus $k$.** Sweep $k \in [0.5, 5.0]$ in $h_t = k\,\hat\sigma_t$ and plot events per bar against
#    $k$. What $k$ yields roughly one event every 5 dollar bars?
# 3. **Information content of breaks.** Compare the distribution of forward 20-bar returns after upward breaks,
#    downward breaks, and random bars. Is breakout continuation or mean reversion stronger here?
# 4. **Causality audit.** `ewm_vol` at bar $t$ should depend only on bars $\le t$. Prove it by perturbing a future
#    price $p_{t_0 + 50}$ and asserting that zero events at $t \le t_0$ shift or disappear.
# 5. **Intrinsic-time constant (`research/claims.yml`).** Test `ch02-intrinsic-time-constant` (`arxiv:2511.14408`):
#    extend CUSUM to count directional changes versus overshoots and check whether their ratio approaches $1 - 1/e \approx 0.632$.
