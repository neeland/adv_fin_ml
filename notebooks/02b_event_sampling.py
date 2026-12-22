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
# Notebook `02a_bars` decided how to *summarise* the trade tape into bars. A distinct design choice in AFML §2.5 is
# **when to ask a model for a prediction**. Generating a training row on every bar produces heavily overlapping,
# near-duplicate samples (quantified in notebook `04_sample_weights` and `04x_overlapping_returns`) and floods the
# classifier with quiet sideways noise. AFML contrasts mechanical **downsampling** (§2.5.1: `linspace` or uniform
# random draws, which discard informative bursts at random) with **event-based sampling** (§2.5.2), where observations
# are only passed to an ML model when a structural event occurs (such as a CUSUM shift, structural break in Ch. 17, or
# entropy drop in Ch. 18).
#
# AFML §2.5.2.1 applies a **symmetric CUSUM filter** (Snippet 2.4, `getTEvents`) so the model fires only after a
# meaningful cumulative move has occurred — using CUSUM purely for *event sampling*, not as a standalone filter trading
# rule (unlike Fama & Blume 1966 or Lam & Yam 1997). This notebook contrasts constant versus volatility-scaled
# thresholds on real DOGE/USDT dollar bars: **Section 2** derives the CUSUM recursion and compares it with naive
# downsampling and Bollinger-band triggers; **Section 3** defines our hypothesis and research questions; **Section 4**
# states the exact algorithm; **Section 5** builds the bars, tests your implementation, and sets a prediction;
# **Section 6** measures how steady the event rate is, with and without one day of missing data, and how often a trigger
# repeats itself; **Section 7** has a runnable Bollinger-band exercise and more to explore.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Ch. 2, §2.5, Snippet 2.4 · Audible PDF pp. 23–25).** Companion slides:
# > [ORIE 5256 Lecture 3/10 — Data Analysis](https://ssrn.com/abstract=3257419) ·
# > Paper: [*Microstructure in the Machine Age* (RFS 2021)](https://ssrn.com/abstract=3345183).
#
# ## 2 · Background
# Let $r_t = y_t - \mathbb{E}_{t-1}[y_t]$ be the innovation at bar $t$ (with random-walk expectation
# $\mathbb{E}_{t-1}[y_t] = y_{t-1}$, so $r_t = \log(p_t / p_{t-1})$ on log-prices) and $h_t > 0$ a (possibly
# time-varying) threshold. The **symmetric CUSUM filter** (§2.5.2.1, Snippet 2.4) tracks cumulative upward and downward
# excursions from the last reset in three steps:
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
# > band can trigger a new signal on every bar it stays there, and those rows are near-copies of each other. CUSUM starts
# > again from zero after each event, so a price that lingers does not fire it again: the price has to *travel* a further
# > $h_t$. Two events in a row are still possible when the market moves that far in a single bar.
#
# | Sampling trigger (AFML §2.5) | Threshold $h_t$ | Behaviour across volatility regimes |
# |---|---|---|
# | **Every bar / uniform downsampling (§2.5.1)** | $0$ / constant stride | Maximum overlap or arbitrary discard of key moves |
# | **Bollinger-band crossing** | Rolling $\mu_t \pm k\sigma_t$ | Can fire on several bars in a row while price stays past the band |
# | **Fixed-threshold CUSUM (§2.5.2.1)** | Constant $h = 2\,\operatorname{median}(\hat\sigma)$ | Fires on a smaller share of bars when volatility is low, a larger share when it is high |
# | **Volatility-scaled CUSUM** | $h_t = k\,\hat\sigma_t$ (trailing EWM vol) | Step size follows volatility, which should keep the event rate **per bar** steadier |
#
# ## 3 · Hypotheses and research questions
# ### 3.1 Hypothesis
# * **H1.** A fixed CUSUM threshold concentrates events disproportionately into high-volatility bursts, whereas scaling
#   the threshold by trailing volatility ($h_t = 2\,\hat\sigma_t$) makes the number of events *per bar* steadier, without
#   firing again and again on neighbouring bars.
#
# ### 3.2 Research questions
# * **RQ 3.1** Is the event rate per bar steadier with a volatility-scaled threshold ($h_t = 2\,\hat\sigma_t$) than with
#   a fixed one ($h = 2\,\operatorname{median}(\hat\sigma)$), and what does one day of missing data do to the answer?
# * **RQ 3.2** How often does a trigger fire on the bar right after its previous event, for CUSUM and for a Bollinger band?
#
# **Falsification criteria:** cut the sample into 20 equal blocks of bars and take the **coefficient of variation** (CV:
# standard deviation divided by mean) of the event rate across blocks. **H1** is falsified if that CV is not lower for
# the scaled threshold, after leaving out returns that span more than an hour without a trade, or if scaled CUSUM events
# directly follow another event at least as often as bars outside a Bollinger band do.
#
# > **These criteria were changed after seeing the data.** The first version of this notebook asked for lower "day-to-day
# > dispersion in event counts" and called H1 supported. A review found two faults. "Dispersion" was never defined: on the
# > full month the standard deviation of daily counts supported H1 and their CV contradicted it. And daily counts mostly
# > measure how many dollar bars a day has, which is not what H1 is about. So we now measure events *per bar*. The review
# > also found that a missing day had distorted the volatility estimate, so we now leave that return out. Both changes are
# > reasonable, but we made them knowing the numbers, and that weakens the evidence. The old measure is still printed
# > below, and exercise 1 in Section 7.2 asks for the fair test: the new rule on months it was not chosen on.
#
# ## 4 · Proposed method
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
# ### 5.1 Dollar bars and trailing volatility
# We build about 6,000 dollar bars and estimate volatility from past bars only, with `labeling.ewm_vol(close, span=100)`.
# On the full month, one dollar bar contains the missing day of 29 October (see `02a_bars`), and its return is not a
# market move we observed. `gap` marks such bars. `skip=gap` leaves their returns out of the volatility estimate and
# counts them as zero in the CUSUM sums.
#
# > **A note on look-ahead.** The scaled threshold uses only the past. The bar size and `h_fixed` do not: they use the
# > whole sample. That is fine for a comparison, and wrong for a live rule.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from afml import bars, data, filters, labeling
from afml.lab import check, compare_prediction, setup

setup()
trades = data.load_trades()
db = bars.dollar_bars(trades, trades["dollar"].sum() / 6000)
close = db["close"]
gap = bars.spans_silence(db)  # bars whose return covers more than 1h without a trade
vol = labeling.ewm_vol(close, span=100, skip=gap)
h_fixed = 2 * vol.median()
print(f"{len(db):,} dollar bars, {gap.sum()} spanning a silence of more than 1h")
print(f"median EWM vol = {vol.median():.5f}, h_fixed = {h_fixed:.5f}")

# %% [markdown]
# ### 5.2 ✏️ Your turn: the symmetric CUSUM filter
# Implement `my_cusum_filter(close, h)` for a constant scalar `h` (Algorithm 1), returning a `DatetimeIndex` of event
# times. Use log-returns and start both sums at zero on the first bar.
#
# * **Hint 1.** Try it by hand with `h = 2` on the returns `+1, +1, +1, -1, -2`. On which bars does an event fire?
# * **Hint 2.** If you fire too often, look at what happens to *both* sums after an event. If you fire at exactly `h`,
#   compare your inequality with equation (2.2).

# %%
def my_cusum_filter(close: pd.Series, h: float) -> pd.DatetimeIndex:
    raise NotImplementedError  # ✏️ your code here


check(my_cusum_filter, filters.cusum_filter, close, h_fixed)

# %% [markdown]
# ### 5.3 🧭 Predict first
# With dynamic threshold $h_t = 2\,\hat\sigma_t$, roughly what **percentage** of dollar bars will trigger a CUSUM event?
# (Two things to weigh: a random walk needs time to travel, and that time grows with the *square* of the distance. But
# neither sum can go below zero in the wrong direction, so it never has lost ground to make up.)

# %%
my_prediction = None  # ✏️ e.g. 15

# %% [markdown]
# ## 6 · Findings and discussion
# ### 6.1 Interpreting results
# Three numbers matter. The **event rate** is the share of bars with an event. Its **CV across 20 equal blocks of bars**
# says how steady that rate is (lower is steadier; `filters.block_cv`). The **repeat share** says how many events fall on
# the bar right after another one (`filters.share_following`).
#
# ### 6.2 Scaling steadies the event rate per bar, once the missing day is out
# > *RQ 3.1 Is the event rate per bar steadier with a volatility-scaled threshold than with a fixed one, and what does
# > one day of missing data do to the answer?*

# %%
def both_filters(skip):
    """Volatility and events for both thresholds, with or without leaving out gap returns."""
    v = labeling.ewm_vol(close, span=100, skip=skip)
    return v, {"fixed h": filters.cusum_filter(close, 2 * v.median(), skip=skip),
               "h = 2·σ̂_t": filters.cusum_filter(close, 2 * v, skip=skip)}


runs = {"every return": both_filters(None), "without gap returns": both_filters(gap)}
ev_dyn = runs["without gap returns"][1]["h = 2·σ̂_t"]
compare_prediction(my_prediction, 100 * len(ev_dyn) / len(close), "%")

rows = {}
for data_used, (_, events) in runs.items():
    for name, ev in events.items():
        daily = pd.Series(1, ev).resample("1D").sum()
        rows[data_used, name] = {
            "events": len(ev), "% of bars": 100 * len(ev) / len(close),
            "CV over 20 blocks": filters.block_cv(ev, close.index),
            "old measure: SD per day": daily.std(), "old measure: CV per day": daily.std() / daily.mean()}
pd.DataFrame(rows).T.style.format("{:.3f}").format("{:.0f}", subset=["events"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
bar_no = np.arange(len(close))
for (data_used, (v, _)), colour in zip(runs.items(), ("crimson", "tab:blue")):
    ax[0].plot(bar_no[100:], v.iloc[100:], color=colour, lw=1.2, ls="--" if data_used == "every return" else "-", label=data_used)
ax[0].set_yscale("log"); ax[0].legend(); ax[0].set_xlabel("dollar bar number")
ax[0].set_title("volatility estimate σ̂_t, after 100 warm-up bars")

v, events = runs["without gap returns"]
fifth = pd.qcut(v, 5, labels=["quietest", "2", "3", "4", "wildest"])
rate = pd.DataFrame({k: pd.Series(close.index.isin(e), close.index).groupby(fifth, observed=True).mean()
                     for k, e in events.items()})
(100 * rate).plot.bar(ax=ax[1], rot=0, color=["0.6", "tab:blue"], title="% of bars with an event, by volatility",
                      xlabel="fifth of bars, sorted by σ̂_t")
plt.tight_layout()

# %% [markdown]
# **How to read this:**
# * **The right-hand chart is the clearest evidence.** With a fixed threshold the event rate climbs from the quietest to
#   the wildest fifth. With a scaled one it is close to level. Note the size of the effect: the fixed filter does not go
#   silent in quiet markets, it fires less.
# * **On the full month, compare the two halves of the table.** With every return included, scaling makes the block CV
#   *worse*, and H1 would be falsified. The left-hand chart shows why. One return across the missing day lifts the
#   volatility estimate for hundreds of bars, the scaled threshold rises with it, and the filter goes almost blind just
#   when the market is busiest. The fixed threshold hardly notices. Leave that one return out, and the scaled filter
#   is the steadier one.
# * **An adaptive rule adapts to your data errors too.** That is the lesson to keep from this section.
# * The smoke sample has no gap, so both halves of its table agree and the two volatility lines coincide.
# * The old per-day measures are noisy, because a day with ten times more dollar bars has more events under any rule. On
#   the full month its two versions need not even agree with each other.
#
# ### 6.3 CUSUM rarely repeats itself; a Bollinger band often does
# > *RQ 3.2 How often does a trigger fire on the bar right after its previous event, for CUSUM and for a Bollinger band?*
#
# We add the two plain ways of thinning out a sample, with as many events as the scaled filter: evenly spaced bars and
# uniform random draws. The last column asks what each sampler catches: of the 5% of bars with the largest absolute
# returns, how many does it keep?

# %%
idx = close.index
n_ev = len(ev_dyn)
rng = np.random.default_rng(0)
samplers = {
    "every bar": idx,
    "evenly spaced": idx[np.linspace(0, len(idx) - 1, n_ev).astype(int)],
    "random draw": idx[np.sort(rng.choice(len(idx), n_ev, replace=False))],
    "outside a 20-bar, 2σ Bollinger band": idx[filters.outside_band(close, 20, 2)],
    "CUSUM, fixed h": events["fixed h"],
    "CUSUM, h = 2·σ̂_t": ev_dyn,
}
size = np.log(close).diff().mask(gap).abs()
big = idx[size > size.quantile(0.95)]
pd.DataFrame({k: {"events": len(e), "% right after another event": 100 * filters.share_following(e, idx),
                  "% of the largest moves kept": 100 * big.isin(e).mean()}
              for k, e in samplers.items()}).T.round(1)

# %%
side = filters.cusum_filter(close, 2 * vol, return_side=True, skip=gap)
centre = int(np.flatnonzero(gap)[0]) if gap.any() else len(close) // 2  # the gap, if there is one
near = np.arange(max(centre - 100, 0), min(centre + 100, len(close)))
s = side.reindex(idx[near])
outside = filters.outside_band(close, 20, 2).to_numpy()[near]

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(near, close.iloc[near], color="0.4", lw=1)
ax.scatter(near[outside], close.iloc[near][outside], color="orange", s=45, alpha=0.5, label="outside the Bollinger band")
for sign, marker, colour, name in ((1, "^", "seagreen", "CUSUM, upward"), (-1, "v", "crimson", "CUSUM, downward")):
    hit = (s == sign).to_numpy()
    ax.scatter(near[hit], close.iloc[near][hit], marker=marker, color=colour, zorder=3, label=name)
for i in np.flatnonzero(gap.to_numpy()[near]):
    ax.axvspan(near[i] - 1, near[i], color="0.85", zorder=0, label="spans missing data")
ax.set_xlabel("dollar bar number"); ax.legend(ncols=2, fontsize=8)
ax.set_title("scaled CUSUM events and Bollinger-band bars on 200 dollar bars")

# %% [markdown]
# * A large share of the bars outside the band come right after another one: look for the runs of orange dots. CUSUM
#   events seldom do, because each event needs a new move of size $h_t$. A random draw repeats more often than CUSUM even
#   though it has the same number of events.
# * Evenly spaced bars never repeat, but they keep the largest moves only by accident. CUSUM keeps far more of them, which
#   is what event-based sampling is for.
# * **Scaling has a price.** The fixed threshold keeps *more* of the largest moves than the scaled one. The largest moves
#   in absolute terms happen when volatility is high, and that is where a fixed threshold spends its events. Choose by
#   what you need: even coverage of all market states, or the biggest moves.
# * A triangle says "the price *has moved* by more than $h_t$ since the last event". It does not mark a turning point, and
#   it says nothing about what comes next. Many triangles sit in the middle of a move.
#
# `return_side=True` also gives the direction of the break. That is a simple **primary model** ("the move will go on"),
# which notebook `03_labelling` hands to a second model that decides which bets to take.
#
# ### 6.4 Summary of findings
#
# | Research question | Evidence in Section 6 outputs | Verdict |
# |---|---|---|
# | **RQ 3.1** Fixed vs scaled threshold | Lower block CV and a nearly level rate across volatility fifths, *once gap returns are out*. With the gap in, the full month says the opposite | **Supported (H1)**, under a criterion revised after seeing the data |
# | **RQ 3.2** Repeated firing | Scaled CUSUM events directly follow another event far less often than Bollinger-band bars do | **Supported (H1)** |
#
# * **6.2** Scaling the threshold by volatility evens out events per *bar*. It does not even out events per *day*, and it
#   passes a bad return straight into the sampling rule (**RQ 3.1**).
# * **6.3** CUSUM events are spread out and catch large moves. That makes them useful rows for a model, not trading
#   signals (**RQ 3.2**).
#
# ## 7 · Future research and exercises
# ### 7.1 ✏️ Bollinger-band crossings
# A fairer rival for CUSUM is the *crossing*: only the bar on which the price goes from inside its band to outside. Write
# `my_crossings(close, window, k)`, which returns the times of those bars. The band is the rolling mean plus or minus `k`
# rolling standard deviations over `window` bars, the current bar included.
#
# 🧭 **Predict first:** what percentage of crossings will fall on the bar right after another crossing? Reason it out from
# the definition before you count.
#
# * **Hint 1.** A crossing needs two bars to define. What do you need to know about the bar before?
# * **Hint 2.** The first bars have no band. Is a bar without a band "inside"? What does your answer do to the first bar
#   that has one?

# %%
my_repeat_share = None  # ✏️ your guess, in %


def my_crossings(close: pd.Series, window: int, k: float) -> pd.DatetimeIndex:
    raise NotImplementedError  # ✏️ your code here


check(my_crossings, filters.band_crossings, close, 20, 2)
try:
    mine = my_crossings(close, 20, 2)
    assert len(mine) < filters.outside_band(close, 20, 2).sum(), "a crossing is one bar of each visit outside the band"
    compare_prediction(my_repeat_share, 100 * filters.share_following(mine, idx), "%")
except NotImplementedError:
    pass

# %% [markdown]
# ### 7.2 More to explore
# 1. **The fair test of H1.** The criterion of Section 3 was revised on this month. Load two or three other symbol-months
#    with `data.load_trades`, and compute the block CV for both thresholds, using the same code and the same $k = 2$. Write
#    down how many months would change your mind *before* you run it.
# 2. **Does the sampler tame the variance? (adapted from AFML Ex 2.4–2.5).** Take the returns from one event to the next
#    for scaled CUSUM, band crossings and evenly spaced bars. Choose the band width so that all three have about as many
#    events. Cut each series into 20 chunks: whose chunk variances differ least?
# 3. **Event rate versus $k$.** Sweep $k$ from 0.5 to 5 in $h_t = k\,\hat\sigma_t$ and plot events per bar. Which $k$ gives
#    about one event every ten bars? Does the advantage in block CV hold at every $k$?
# 4. **What follows a break?** Compare 20-bar forward returns after upward breaks, downward breaks and random bars. Drop
#    any that span the gap. Is there continuation or reversal, and is it larger than the noise?
# 5. **Prove causality.** Change one price and check that no scaled event *before* it moves. Then try the same with
#    `h_fixed`. Why does that one fail?
# 6. **Intrinsic-time constant (`research/claims.yml`).** Test `ch02-intrinsic-time-constant` (`arxiv:2511.14408`):
#    extend CUSUM to count reversals and continuations, and compare the share of reversals with $1 - 1/e \approx 0.632$.
