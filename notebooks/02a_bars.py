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
# # 02a · Bars: sampling by information, not by the clock
#
# **AFML Chapter 2 (§2.3–2.4: Standard bars, information-driven bars, and multi-product series)**
#
# ## 1 · Introduction
# Financial markets do not process information uniformly in clock time: a quiet Sunday night and a liquidation cascade
# occupy the same 30 minutes on a wall clock yet contain completely different volumes of order flow. Sampling on fixed
# time intervals therefore produces returns that are **serially correlated**, **heteroskedastic**, and **fat-tailed**.
#
# AFML Chapter 2 proposes replacing clock time with **activity clocks** (tick, volume, and dollar bars) and
# **information-driven clocks** (imbalance and run bars). This notebook evaluates both families on real Binance
# DOGE/USDT perpetual trades: **Section 2** defines the bar-closing rules and return-quality metrics; **Section 3**
# states our falsifiable hypotheses and research questions; **Section 4** lays out the dollar-bar and imbalance-bar
# algorithms; **Section 5** builds equal-count bars, verifies your dollar-bar implementation, and prompts a prediction;
# **Section 6** compares return distributions, shows what one missing day does to them, and watches information bars
# collapse; **Section 7** has two runnable multi-product exercises (PCA weights and a contract roll) and more to explore.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Ch. 2, §2.3–2.4, Snippets 2.1–2.3 · Audible PDF pp. 14–22).** Companion slides:
# > [ORIE 5256 Lecture 3/10 — Data Analysis](https://ssrn.com/abstract=3257419) ·
# > YouTube animations (§2.4.3): [*Rolling WTI Crude Oil Futures*](https://youtu.be/uNgQ92EEOrQ) ·
# > [*Rolling Henry Hub Natural Gas Futures*](https://youtu.be/9v2mM4OSR_A) ·
# > [*WTI vs. RBOB Curves*](https://youtu.be/yS_Ja1V8xFo) ·
# > Papers: [*Bulk Volume Classification* (BVC)](https://ssrn.com/abstract=1989555) ·
# > [*Microstructure in the Machine Age* (RFS 2021)](https://ssrn.com/abstract=3345183).
#
# ## 2 · Background
# A **bar** aggregates consecutive trades from open to close and is stamped with the timestamp of its **last trade**
# (so its OHLC values are causal). Standard bar families (§2.3.1) and information-driven bars (§2.3.2) differ only in
# the stopping rule that closes bar $k$:
#
# | Bar type (AFML §2.3) | Closing rule | Strengths & failure modes |
# |---|---|---|
# | **Time bar (§2.3.1.1)** | $\Delta t$ of clock time has elapsed | Oversamples quiet hours, undersamples bursts; serial correlation & heteroskedasticity (motivating GARCH) |
# | **Tick bar (§2.3.1.2)** | $n$ trades have printed | Adapts to trade arrival rate, but vulnerable to open/close auction prints, order splitting, and whale vs. retail sizes |
# | **Volume bar (§2.3.1.3)** | $\sum_t v_t \ge V$ base units traded | Follows Clark (1973) subordinated clock, but drifts when price doubles or equity share counts change via buybacks |
# | **Dollar bar (§2.3.1.4)** | $\sum_t p_t v_t \ge D$ USDT traded | Scale-invariant to price changes (a 2× pump halves units per $1,000) and corporate actions; AFML's workhorse |
# | **Imbalance bar (§2.3.2.1–2)** | $|\theta_T| = |\sum_{t=1}^T b_t w_t| \ge \mathbb{E}_0[T]\,|\mathbb{E}_0[b_t w_t]|$ | Targets informed one-sided flow (TIB/VIB/DIB), but EWMA threshold feeds back on itself |
# | **Run bar (§2.3.2.3–4)** | $\max(\sum_{b_t=1} w_t, \sum_{b_t=-1} w_t) \ge \mathbb{E}_0[T]\,\max(P[b_t=1]\mathbb{E}_0[w_t^+], \dots)$ | Counts buy/sell totals without netting (TRB/VRB/DRB), so balanced flow cannot stall a bar; the threshold still feeds back on itself |
#
# For **imbalance bars** (AFML §2.3.2.1–2.3.2.2), we derive the stopping threshold step by step. Let
# $b_t \in \{-1, +1\}$ denote aggressor direction and $w_t \in \{1, v_t, p_t v_t\}$ the tick weight (unit, volume, or
# dollar notional). We begin in equation (2.1a) with cumulative signed flow $\theta_T$, take the conditional
# expectation at bar start ($t = 0$) in (2.1b), factor out expected bar length $\mathbb{E}_0[T]$ under independent
# tick increments in (2.1c), and decompose $\mathbb{E}_0[b_t w_t]$ into buy and sell expectations
# $v^+ = \mathbb{P}[b_t = 1]\,\mathbb{E}_0[w_t \mid b_t = 1]$ and
# $v^- = \mathbb{P}[b_t = -1]\,\mathbb{E}_0[w_t \mid b_t = -1]$ in (2.1d):
#
# $$\begin{aligned}
# \theta_T &= \sum_{t=1}^{T} b_t w_t, \tag{2.1a} \\
# \mathbb{E}_0[\theta_T] &= \mathbb{E}_0\!\left[\sum_{t=1}^{T} b_t w_t\right] \tag{2.1b} \\
# &= \mathbb{E}_0[T]\,\mathbb{E}_0[b_t w_t] \tag{2.1c} \\
# &= \mathbb{E}_0[T]\,(v^+ - v^-) = \mathbb{E}_0[T]\,\bigl(2v^+ - \mathbb{E}_0[w_t]\bigr), \tag{2.1d}
# \end{aligned}$$
#
# where in the tick-imbalance special case ($w_t = 1$) equation (2.1d) simplifies to
# $\mathbb{E}_0[\theta_T] = \mathbb{E}_0[T]\,(2\,\mathbb{P}[b_t = 1] - 1)$. Tracking $\mathbb{E}_0[T]$ and
# $\mathbb{E}_0[b_t w_t]$ by EWMAs over prior bars yields the stopping rules for **imbalance bars** (eq. 2.2a) and
# **runs bars** (§2.3.2.3–2.3.2.4, eq. 2.2b, which count buy and sell flow without netting):
#
# $$\begin{aligned}
# T^*_{\text{imb}} &= \arg\min_{T}\!\left\{\, |\theta_T| \ge \mathbb{E}_0[T]\,\bigl|\mathbb{E}_0[b_t w_t]\bigr| \,\right\}, \tag{2.2a} \\
# T^*_{\text{run}} &= \arg\min_{T}\!\left\{\, \max\!\Big(\sum_{b_t=1} w_t,\; \sum_{b_t=-1} w_t\Big)
#    \ge \mathbb{E}_0[T]\,\max(v^+,\; v^-) \,\right\}. \tag{2.2b}
# \end{aligned}$$
#
# > **A note on imbalance-bar feedback collapse.** Because $\mathbb{E}_0[T]$ is updated by an EWMA of past bar lengths,
# > a burst of short bars shrinks $\mathbb{E}_0[T]$, lowering the threshold further until the bar closes on almost every
# > single tick ($T = 1$). Conversely, if $\mathbb{E}_0[b_t w_t]$ drifts high during a quiet balanced market, one bar
# > can stall for hundreds of thousands of ticks. AFML omits bounds; `afml.bars.information_bars` clips $\mathbb{E}_0[T]$
# > to $[0.1, 10] \times \texttt{expected\_ticks}$ by default.
#
# > **A note on why run bars drift down too.** Take tick runs, and let $p^+$ and $p^-$ be the shares of buys and sells
# > *inside the bar*. The larger count at the close is $T\max(p^+, p^-)$, so, ignoring the overshoot of the last tick,
# > equation (2.2b) closes the bar at
# > $$T = \mathbb{E}_0[T]\;\frac{\max(\mathbb{E}_0[p^+],\, \mathbb{E}_0[p^-])}{\max(p^+,\, p^-)}. \tag{2.3}$$
# > The larger of two noisy shares is, on average, at least as large as the larger of their averages
# > ($\mathbb{E}[\max(p^+, p^-)] \ge \max(\mathbb{E}[p^+], \mathbb{E}[p^-])$). So the ratio tends to sit below 1, bars
# > tend to come in shorter than expected, and the EWMA lowers the next expectation. Short bars have noisier shares, which
# > makes the next step down larger. Netting is not needed for a collapse; feedback is enough.
#
# > **A note on multi-product series (AFML §2.4, Snippets 2.1–2.3).** Binance *perpetual* futures never expire — they
# > anchor to spot via periodic 8-hour funding payments instead of quarterly contract rolls. On expiring futures or
# > multi-leg baskets, naive spreads suffer artificial roll jumps and negative prices (e.g., contango sell-offs). AFML
# > solves this with three tools: (1) the **ETF trick** (§2.4.1), tracking $K_t = K_{t-1} + \sum_i h_{i,t-1}\varphi_{i,t}(\delta_{i,t}+d_{i,t})$
# > with rebalance costs kept outside $K_t$ so shorting does not invent profit; (2) **PCA weights** (§2.4.2, Snippet 2.1)
# > mapping covariance eigendecomposition $VW = W\Lambda$ to a target risk distribution $R$; and (3) **single-future roll
# > gaps** (§2.4.3, Snippets 2.2–2.3), using rolled prices for PnL but *raw* prices for position sizing and capital.
#
# ## 3 · Hypotheses and research questions
# ### 3.1 Hypotheses
# * **H1.** Matched to the same total bar count, activity-based bars (especially **dollar bars**) sample faster during
#   active periods and produce log-returns with lower heteroskedasticity (`ret_var_of_var`) and closer normality
#   (`jarque_bera`) than clock-time bars — once audited data holes are excluded.
# * **H2.** Unclipped **imbalance bars** suffer positive-feedback instability (collapsing to tiny bars or stalling with
#   extreme right tails), whereas unclipped **run bars** keep their length near the target.
#
# ### 3.2 Research questions
# * **RQ 3.1** How strongly do activity-based bars shift sampling density toward active days compared with time bars?
# * **RQ 3.2** Do dollar bars reduce serial correlation, heteroskedasticity (`ret_var_of_var`), and non-normality
#   (`jarque_bera`) relative to time bars — and how severely does a single unaudited gap distort those metrics?
# * **RQ 3.3** What happens to the lengths of imbalance bars *and* run bars when the clip on $\mathbb{E}_0[T]$ is
#   removed?
#
# **Falsification criteria:** **H1** is falsified if time bars match or beat dollar bars on both `ret_var_of_var` and
# `jarque_bera` after excluding returns that span a silence of more than one hour. **H2** makes two claims, and each can
# fail: the first if unclipped imbalance bars keep a median length within a factor of two of `expected_ticks`, the second
# if any unclipped run bar does *not*. (The second rule was added in review. An earlier version compared unclipped
# imbalance bars with *clipped* run bars, which is not a fair race.)
#
# ## 4 · Proposed method
# Vectorised **dollar bars** avoid slow Python tick loops and never split trades sharing the same millisecond:
#
# ```text
# Algorithm 1 · Dollar bars (afml.bars.dollar_bars)
# Input: trades (price, qty, dollar, side), dollars per bar D
# 1. Give every trade a bar number that never decreases, and that rises when the running dollar
#    total of the whole tape passes another multiple of D.
# 2. Trades that share a timestamp stay in one bar.
# 3. Aggregate each bar -> open, high, low, close, volume, dollar, buy_dollar, n_ticks, start, silence;
#    stamp each bar by its final trade timestamp.
# ```
#
# ## 5 · Experimental method
# ### 5.1 Matched-count bar construction
# We target an average rate of 48 bars per day (~1 bar per 30 minutes) across all four standard bar types by setting
# scale-free thresholds directly from the loaded sample (`len(trades) // n_target`, `qty.sum() / n_target`,
# `dollar.sum() / n_target`).
#
# > **A note on look-ahead.** Those thresholds use the total of the *whole* sample, which nobody knows until it ends. That
# > is fair for comparing bar types at equal counts. A live system must set its thresholds from past data only.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from afml import bars, data, multiproduct
from afml.lab import check, compare_prediction, setup

setup()
trades = data.load_trades()
days = (trades.index[-1] - trades.index[0]) / pd.Timedelta("1D")
n_target = int(48 * days)  # about one bar per 30 minutes on average, for every bar type
print(f"{len(trades):,} trades over {days:.1f} days → about {n_target:,} bars of each type")

B = {
    "time": bars.time_bars(trades, "30min"),
    "tick": bars.tick_bars(trades, len(trades) // n_target),
    "volume": bars.volume_bars(trades, trades["qty"].sum() / n_target),
    "dollar": bars.dollar_bars(trades, trades["dollar"].sum() / n_target),
}
B["dollar"].head()

# %% [markdown]
# ### 5.2 ✏️ Your turn: dollar bars
# Implement `my_dollar_bars(trades, d)`. Give each trade a bar number that goes up when the running dollar total passes
# another multiple of `d`, without a Python loop. `bars.aggregate(trades, bar_id)` then builds the bars and takes care of
# shared timestamps.
#
# * **Hint 1.** On paper: five trades of 40 dollars and `d = 100`. What is the running total just after each trade, and
#   which bar does each trade belong to?
# * **Hint 2.** A counter that restarts at zero after each bar slowly drifts away from this rule. What happens to the
#   dollars by which the last trade overshot?
# * **Think about it.** What should happen when a single trade is worth $10\,d$?

# %%
def my_dollar_bars(trades: pd.DataFrame, d: float) -> pd.DataFrame:
    raise NotImplementedError  # ✏️ your code here


sample = trades.iloc[:200_000]
check(my_dollar_bars, bars.dollar_bars, sample, sample["dollar"].sum() / 500)

# %% [markdown]
# ### 5.3 🧭 Predict first
# Excluding returns across any $> 1\text{ h}$ data gap, what will the ratio of **dollar-bar** `ret_var_of_var` to
# **time-bar** `ret_var_of_var` be (as a percentage, where `< 100%` means dollar bars have more stable variance)?

# %%
my_prediction = None  # ✏️ e.g. 50

# %% [markdown]
# ## 6 · Findings and discussion
# ### 6.1 Interpreting results
# How to read each row of `bars.bar_stats`:
#
# | Row | Meaning | Better |
# |---|---|---|
# | `n_bars` | number of bars | equal by design, so that the other rows can be compared |
# | `bars_per_day_cv` | how uneven the daily bar count is | not a contest: time bars are even *by construction* |
# | `ret_autocorr` | correlation of each return with the one before | closer to zero, from either side |
# | `jarque_bera` | distance from a normal distribution | lower |
# | `ret_var_of_var` | how much the variance itself changes along the sample | lower |
#
# We print the table twice, with every return and without those that span a silence of more than an hour, to separate
# defects in the data from effects of the bar type.
#
# ### 6.2 Activity-based bars accelerate sampling during volatile bursts
# > *RQ 3.1 How strongly do activity-based bars shift sampling density toward active days compared with time bars?*

# %%
per_day = pd.DataFrame({k: v["close"].resample("1D").size() for k, v in B.items()}).replace(0, np.nan)  # a gap, not a zero
ax = per_day.plot(marker=".", title="bars per day, log scale (about the same total for every type)")
ax.set_yscale("log")

# %% [markdown]
# Time bars are flat by construction, except where data is missing or the first or last day is incomplete. Tick, volume
# and dollar bars spend few bars on quiet days and many on busy ones: they sample in proportion to trading, not seconds.
# The range is widest on the full month with its pump. The smoke sample covers only a few quiet days, and its partial
# last day explains the final drop.
#
# ### 6.3 One missing day can reverse the verdict
# > *RQ 3.2 Do dollar bars reduce serial correlation, heteroskedasticity (`ret_var_of_var`), and non-normality
# > (`jarque_bera`) relative to time bars — and how severely does a single unaudited gap distort those metrics?*
#
# Start with a picture of the longest silence in the sample, and of the bars around it. Each block is one bar, from its
# first trade to its last. A red block *contains* more than an hour without a trade.

# %%
quiet = bars.spans_silence  # True for a bar whose return covers more than 1h without a trade
wait = trades.index.to_series().diff()
gap_end = wait.idxmax()
gap_start = gap_end - wait.max()
lo, hi = gap_start - pd.Timedelta("6h"), gap_end + pd.Timedelta("6h")

fig, ax = plt.subplots(figsize=(10, 2.8))
for row, v in enumerate(B.values()):
    near = v[(v.index > lo) & (v["start"] < hi)]
    inside = (near["start"] <= gap_start) & (near.index >= gap_end) & quiet(near)
    ax.barh([row] * len(near), near.index - near["start"], left=near["start"], height=0.6, edgecolor="white", lw=0.5,
            color=np.where(inside, "crimson", np.where(np.arange(len(near)) % 2, "0.55", "0.75")))
ax.set_yticks(range(len(B)), B); ax.set_xlim(lo, hi); ax.grid(False)
ax.set_title(f"bars around the longest silence ({wait.max().floor('s')})")

print("Bars whose return spans more than one hour without a trade:")
with_return = {k: v.assign(log_return=np.log(v["close"]).diff()) for k, v in B.items()}
pd.concat({k: v.loc[quiet(v), ["start", "silence", "log_return"]] for k, v in with_return.items()})

# %% [markdown]
# On the full month, the missing day sits *inside* one tick bar, one volume bar and one dollar bar. Comparing the end of
# one bar with the start of the next would never find it there: you have to look at the trades inside the bar. That is
# what the `silence` column records. Time bars are different. They close on schedule, so the gap falls *between* two of
# them, and the first bar after it carries the jump in its close-to-close return. The smoke sample has no such silence:
# its list is empty, no block is red, and the two tables below are the same.

# %%
raw_stats = pd.DataFrame({k: bars.bar_stats(v) for k, v in B.items()})
clean_stats = pd.DataFrame({k: bars.bar_stats(v, max_gap="1h") for k, v in B.items()})
vov_pct = 100 * clean_stats.loc["ret_var_of_var", "dollar"] / clean_stats.loc["ret_var_of_var", "time"]
compare_prediction(my_prediction, vov_pct, "%")
display(raw_stats.style.format("{:.3g}").set_caption("all returns"))
display(clean_stats.style.format("{:.3g}").set_caption("excluding returns across a > 1h gap"))

# %%
fig, ax = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
for a, (k, v) in zip(ax, B.items()):
    r = np.log(v["close"]).diff()[~quiet(v)].dropna()
    stats.probplot((r - r.mean()) / r.std(), dist="norm", plot=a)
    a.get_lines()[0].set_markersize(3)
    a.set_title(k); a.set_xlabel("normal quantile"); a.set_ylabel("")
ax[0].set_ylabel("return, in stds")
fig.suptitle("QQ plots without gap returns: the closer to the line, the closer to normal", y=1.02)
plt.tight_layout()

# %% [markdown]
# **How to read this:**
# * **On the full month, compare the two tables.** With every return included, activity bars look far *worse* than time
#   bars. Take out one return per column and the order flips. Nothing about the bars changed: a single unrecorded day had
#   decided the comparison. An earlier version of this notebook looked for gaps only between bars, missed this one, and
#   printed the wrong ordering.
# * **Without the gap**, volume and dollar bars beat time bars on both `jarque_bera` and `ret_var_of_var`. Check the tick
#   bars yourself: they win clearly on the full month and lose on the quiet smoke sample. On the full month the QQ plot
#   says the same: the time bars bend furthest away from the line.
# * **The order among tick, volume and dollar bars is not stable.** It changes between the full month and the smoke
#   sample. Read it from the table, and do not turn one month into a ranking.
# * `ret_autocorr` is small in every column. These samples do not show that one bar type removes serial correlation.
#
# ### 6.4 Without a clip, imbalance bars collapse, and tick runs follow more slowly
# > *RQ 3.3 What happens to the lengths of imbalance bars *and* run bars when the clip on $\mathbb{E}_0[T]$ is removed?*
#
# All bars below start from the same target of 2,000 ticks. `clip` keeps $\mathbb{E}_0[T]$ between 200 and 20,000.

# %%
target = 2000
kinds = {"tick imbalance (tick rule)": ("imbalance", "tick", "tick_rule"),
         "tick runs (tick rule)": ("run", "tick", "tick_rule"),
         "dollar runs (true side)": ("run", "dollar", "true")}
clips = {"clipped": (0.1, 10.0), "no clip": (0, np.inf)}
length = {(name, c): bars.information_bars(trades, kind, weight, side=s, expected_ticks=target, span=100,
                                           clip=clip)["n_ticks"].to_numpy()
          for name, (kind, weight, s) in kinds.items() for c, clip in clips.items()}
pd.DataFrame({k: {"bars": len(n), "median ticks": np.median(n), "99th percentile": np.quantile(n, 0.99),
                  "longest": n.max(), "median / target": np.median(n) / target} for k, n in length.items()}
             ).T.style.format("{:,.0f}").format("{:.3f}", subset="median / target")

# %%
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
for a, name in zip(ax, kinds):
    for c, style in (("clipped", dict(color="tab:blue", lw=4, alpha=0.5)), ("no clip", dict(color="crimson", lw=1.5))):
        n = length[name, c]
        slot = 2.5 * np.ceil(40 * np.cumsum(n) / n.sum())  # which 2.5% slice of all trades the bar ends in
        a.plot(pd.Series(n).groupby(slot).median(), label=c, **style)
    a.axhline(target, color="0.4", ls="--", lw=1)
    a.set_yscale("log"); a.set_title(name); a.set_xlabel("% of trades processed")
ax[0].set_ylabel("median ticks per bar"); ax[0].legend()
fig.suptitle("median bar length in each 2.5% slice of the trades (dashed: the 2,000-tick target)", y=1.02)
plt.tight_layout()

# %% [markdown]
# Read the red lines first, because the clip hides the problem. Where the clip never binds, red lies on top of blue.
# * **Imbalance bars** without a clip fall to about one tick per bar on the full month. On the smoke sample they do not
#   collapse, but their length swings widely and the typical bar is far shorter than the target. The clip prevents
#   the collapse on the full month but not the opposite failure: buys and sells cancel, and a few giant bars swallow
#   most of the trades (see `longest`, and the blue line far above the target).
# * **Tick runs** never stall, since nothing is netted. But they drift down as well. On the full month the unclipped
#   version ends at a few ticks per bar, and the clipped version only looks calm because it is pinned near the clip's
#   floor. On the smoke sample you can see the same drift begin. The note after equation (2.2b) explains the mechanism.
# * **Dollar runs** held up in both samples: their length wanders, but it comes back, and the clip changes nothing. That
#   is one asset and two samples, not a proof.
#
# So a clip is not a cure. If a series spends its life at the clip's floor, the clip is choosing the bar size, not the
# order flow. Always check how often it binds.
#
# ### 6.5 Summary of findings
#
# | Research question | Evidence in Section 6 outputs | Verdict |
# |---|---|---|
# | **RQ 3.1** Activity-clock adaptation | Daily counts of activity bars rise on busy days, time bars stay flat | **Supported (H1)** |
# | **RQ 3.2** Return regularity & gap sensitivity | Dollar bars beat time bars on both statistics once the gap return is out; with it in, the full month says the opposite | **Supported against time bars (H1)**; no stable order among activity bars |
# | **RQ 3.3** Imbalance bars vs run bars, no clip | Imbalance bars lose the target in both samples; tick runs collapse on the full month; dollar runs hold | **Partly supported (H2)**: run bars never stall, but tick runs collapse too on the full month |
#
# * **6.2** Activity clocks move samples from dead hours to busy ones (**RQ 3.1**).
# * **6.3** Remove returns that span missing data *before* comparing bars. After that, dollar bars have steadier variance
#   and more nearly normal returns than time bars (**RQ 3.2**).
# * **6.4** Adaptive thresholds feed back on themselves. Test information bars without the clip before you trust them with
#   it (**RQ 3.3**).
#
# ## 7 · Future research and exercises
# ### 7.1 ✏️ Choose where a portfolio's risk goes
# You hold several correlated products. **Principal components** are combinations of them that move independently of each
# other. Write `my_pca_weights(cov, risk, target)`: holdings whose variance is split over the components in the shares
# `risk` (largest component first), and whose standard deviation is `target`.
#
# The covariance below is made up: it only tests your algebra. Eigenvectors have no fixed sign, so two correct answers can
# differ in sign. The check therefore compares the *variance each component adds*, not the holdings.
#
# * **Hint 1.** How much variance does a holding of exactly one unit of component $n$ have?
# * **Hint 2.** First decide how much of each component you want. Then ask what that means in products.
# * **Hint 3.** Print the eigenvalues that `np.linalg.eigh` returns. In which order are they?

# %%
def my_pca_weights(cov, risk, target) -> np.ndarray:
    raise NotImplementedError  # ✏️ your code here


def my_risk_split(cov, risk, target):
    return multiproduct.risk_split(my_pca_weights(cov, risk, target), cov)


def reference_risk_split(cov, risk, target):
    return multiproduct.risk_split(multiproduct.pca_weights(cov, risk, target), cov)


made_up = np.random.default_rng(0).normal(size=(50, 4)) @ np.array([[1, .8, .5, .1], [0, 1, .6, .2], [0, 0, 1, .4], [0, 0, 0, 1]])
check(my_risk_split, reference_risk_split, np.cov(made_up.T), [0.4, 0.3, 0.2, 0.1], 0.02)

# %% [markdown]
# ### 7.2 ✏️ Remove a contract roll
# Perpetual futures never expire, so this tape has no rolls. We **inject one on purpose**: a quarter of the way in, every
# price from then on is 3% higher, as if a new and dearer contract had taken over. Nobody earned those 3%.
#
# Write `my_roll_adjust(close, open_, contract)`. Return a DataFrame with two columns: `adjusted`, the price without the
# jump between contracts (starting at the raw price), and `one_dollar`, the value of one dollar invested at the first bar.
#
# * **Hint 1.** At the roll you sell the old contract at its last close and buy the new one at its first open. Which part
#   of the change in the raw price did you earn?
# * **Hint 2.** To turn a price change into a percentage, divide by what one unit really cost. Which series tells you that?

# %%
def my_roll_adjust(close: pd.Series, open_: pd.Series, contract: pd.Series) -> pd.DataFrame:
    raise NotImplementedError  # ✏️ your code here


roll_at = len(B["dollar"]) // 4
contract = pd.Series(np.where(np.arange(len(B["dollar"])) < roll_at, "old", "new"), B["dollar"].index)
jump = np.where(contract == "new", 1.03, 1.0)
stitched = B["dollar"][["open", "close"]].mul(jump, axis=0)
check(my_roll_adjust, multiproduct.roll_adjust, stitched["close"], stitched["open"], contract)

near = slice(roll_at - 40, roll_at + 40)
ax = stitched["close"].iloc[near].reset_index(drop=True).plot(label="stitched, with the injected roll")
B["dollar"]["close"].iloc[near].reset_index(drop=True).plot(ax=ax, ls="--", label="what really traded")
ax.axvline(40, color="0.6", ls=":"); ax.set_xlabel("dollar bar (the roll is at 40)")
ax.set_title("a jump that no holder earned"); ax.legend()

# %% [markdown]
# ### 7.3 More to explore
# 1. **Do information bars earn their complexity? (adapted from AFML Ex 2.2).** Build dollar *imbalance* bars and compare
#    their `ret_autocorr` with that of plain dollar bars at the same bar count. Look at the number of bars first: with the
#    settings above, dollar imbalance bars can be so few that a correlation means nothing. Then propose a more stable
#    threshold (for example a fixed $\mathbb{E}_0[T]$) and show with a plot like the one in 6.4 that it holds.
# 2. **Steady from week to week? (adapted from AFML Ex 2.1).** On the full month, count bars per complete 7-day week for
#    each type and rank them by coefficient of variation. Is the dollar bar the steadiest here? Now let $D$ follow a
#    trailing average of daily dollar volume and compare again.
# 3. **Cost of tick-rule error.** How far do bar boundaries and return distributions move between `side="tick_rule"` and
#    `side="true"` for imbalance and run bars?
# 4. **A real spread (adapted from AFML Ex 2.3).** Load `ETHUSDT` for the same month and put both coins on one clock. Use
#    7.1 to put all risk on the *smallest* component. Do the resulting holdings give a stationary series? Estimate the
#    weights on the first half of the month and test on the second: does the answer survive?
# 5. **Is 48 bars a day special?** Repeat the two tables of 6.3 with 24, 96 and 192 bars a day. Which conclusions depend
#    on that choice?
