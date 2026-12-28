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
#
# - Financial markets do not process information uniformly in clock time.
# - A quiet Sunday night and a liquidation cascade occupy the same 30 minutes on a wall clock yet contain completely different volumes of order flow.
# - Sampling on fixed time intervals therefore produces returns that are **serially correlated**, **heteroskedastic**, and **fat-tailed**.
#
# - AFML Chapter 2 proposes replacing clock time with **activity clocks** (tick, volume, and dollar bars) and **information-driven clocks** (imbalance and run bars).
# - This notebook evaluates both families on real Binance DOGE/USDT perpetual trades.
# - **Section 2** defines the bar-closing rules and return-quality metrics; **Section 3** states our falsifiable hypotheses and research questions.
# - **Section 4** lays out the dollar-bar and imbalance-bar algorithms.
# - **Section 5** builds equal-count bars, verifies your dollar-bar implementation, and prompts a prediction.
# - **Section 6** compares return distributions, checks gap sensitivity, and diagnoses imbalance-bar feedback collapse; **Section 7** lists stabilisation and multi-product exercises.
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
#
# - A **bar** aggregates consecutive trades from open to close.
# - It is stamped with the timestamp of its **last trade** (so its OHLC values are causal).
# - Standard bar families (§2.3.1) and information-driven bars (§2.3.2) differ only in the stopping rule that closes bar $k$:
#
# | Bar type (AFML §2.3) | Closing rule | Strengths & failure modes |
# |---|---|---|
# | **Time bar (§2.3.1.1)** | $\Delta t$ of clock time has elapsed | Oversamples quiet hours, undersamples bursts; serial correlation & heteroskedasticity (motivating GARCH) |
# | **Tick bar (§2.3.1.2)** | $n$ trades have printed | Adapts to trade arrival rate, but vulnerable to open/close auction prints, order splitting, and whale vs. retail sizes |
# | **Volume bar (§2.3.1.3)** | $\sum_t v_t \ge V$ base units traded | Follows Clark (1973) subordinated clock, but drifts when price doubles or equity share counts change via buybacks |
# | **Dollar bar (§2.3.1.4)** | $\sum_t p_t v_t \ge D$ USDT traded | Scale-invariant to price changes (a 2× pump halves units per USD 1,000) and corporate actions; AFML's workhorse |
# | **Imbalance bar (§2.3.2.1–2)** | $|\theta_T| = |\sum_{t=1}^T b_t w_t| \ge \mathbb{E}_0[T]\,|\mathbb{E}_0[b_t w_t]|$ | Targets informed one-sided flow (TIB/VIB/DIB), but EWMA threshold feeds back on itself |
# | **Run bar (§2.3.2.3–4)** | $\max(\sum_{b_t=1} w_t, \sum_{b_t=-1} w_t) \ge \mathbb{E}_0[T]\,\max(P[b_t=1]\mathbb{E}_0[w_t^+], \dots)$ | Counts buy/sell totals without netting (TRB/VRB/DRB); catches sustained one-sided runs without zero-imbalance stalls |
#
# - For **imbalance bars** (AFML §2.3.2.1–2.3.2.2), derive the stopping threshold step by step.
# - Let $b_t \in \{-1, +1\}$ denote aggressor direction and $w_t \in \{1, v_t, p_t v_t\}$ the tick weight (unit, volume, or dollar notional).
# - Begin in equation (2.1a) with cumulative signed flow $\theta_T$; take the conditional expectation at bar start ($t = 0$) in (2.1b).
# - Factor out expected bar length $\mathbb{E}_0[T]$ under independent tick increments in (2.1c).
# - Decompose $\mathbb{E}_0[b_t w_t]$ into buy and sell expectations $v^+ = \mathbb{P}[b_t = 1]\,\mathbb{E}_0[w_t \mid b_t = 1]$ and $v^- = \mathbb{P}[b_t = -1]\,\mathbb{E}_0[w_t \mid b_t = -1]$ in (2.1d):
#
# $$\begin{aligned}
# \theta_T &= \sum_{t=1}^{T} b_t w_t, \tag{2.1a} \\
# \mathbb{E}_0[\theta_T] &= \mathbb{E}_0\!\left[\sum_{t=1}^{T} b_t w_t\right] \tag{2.1b} \\
# &= \mathbb{E}_0[T]\,\mathbb{E}_0[b_t w_t] \tag{2.1c} \\
# &= \mathbb{E}_0[T]\,(v^+ - v^-) = \mathbb{E}_0[T]\,\bigl(2v^+ - \mathbb{E}_0[w_t]\bigr), \tag{2.1d}
# \end{aligned}$$
#
# - In the tick-imbalance special case ($w_t = 1$), equation (2.1d) simplifies to $\mathbb{E}_0[\theta_T] = \mathbb{E}_0[T]\,(2\,\mathbb{P}[b_t = 1] - 1)$.
# - Track $\mathbb{E}_0[T]$ and $\mathbb{E}_0[b_t w_t]$ by EWMAs over prior bars.
# - This yields the stopping rules for **imbalance bars** (eq. 2.2a) and **runs bars** (§2.3.2.3–2.3.2.4, eq. 2.2b, which count buy and sell flow without netting):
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
# > to $[0.1, 10] \times \text{expected ticks}$ by default.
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
#
# ### 3.1 Hypotheses
#
# * **H1.** Matched to the same total bar count, activity-based bars (especially **dollar bars**) sample faster during
#   active periods and produce log-returns with lower heteroskedasticity (`ret_var_of_var`) and closer normality
#   (`jarque_bera`) than clock-time bars — once audited data holes are excluded.
# * **H2.** Unclipped **imbalance bars** suffer positive-feedback instability (collapsing to tiny bars or stalling with
#   extreme right tails), whereas **run bars** remain far better behaved.
#
# ### 3.2 Research questions
#
# * **RQ 3.1** How strongly do activity-based bars shift sampling density toward active days compared with time bars?
# * **RQ 3.2** Do dollar bars reduce serial correlation, heteroskedasticity (`ret_var_of_var`), and non-normality
#   (`jarque_bera`) relative to time bars — and how severely does a single unaudited gap distort those metrics?
# * **RQ 3.3** What happens to the bar-length distribution of tick imbalance bars when clipping is removed, compared
#   with clipped imbalance bars and run bars?
#
# - **Falsification criteria:**
# - **H1** is falsified if time bars match or beat dollar bars on both `ret_var_of_var` and `jarque_bera` after excluding $> 1\text{ h}$ gaps.
# - **H2** is falsified if unclipped imbalance bars maintain stable bar lengths near `expected_ticks` without collapse or extreme right-tail stalls.
#
# ## 4 · Proposed method
#
# Vectorised **dollar bars** avoid slow Python tick loops and never split trades sharing the same millisecond:
#
# ```text
# Algorithm 1 · Dollar bars (afml.bars.dollar_bars)
# 1. Compute cumulative notional C_i = cumsum(dollar_i).
# 2. Assign raw bar id b_i = floor(C_i / D)  (no mid-trade reset).
# 3. Keep trades sharing an identical timestamp in the same bar.
# 4. Aggregate each bar id -> open, high, low, close, volume, dollar, buy_dollar, n_ticks, start;
#    stamp each bar by its final trade timestamp.
# ```
#
# ## 5 · Experimental method
#
# ### 5.1 Matched-count bar construction
#
# - Target an average rate of 48 bars per day (~1 bar per 30 minutes).
# - Apply this target across all four standard bar types.
# - Set scale-free thresholds directly from the loaded sample: `len(trades) // n_target`, `qty.sum() / n_target`, `dollar.sum() / n_target`.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from afml import bars, data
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
#
# - Implement `my_dollar_bars(trades, d)` following Algorithm 1.
# - Assign each trade a bar id increasing by one whenever cumulative dollar volume crosses a multiple of `d` (`cumsum // d`, no reset).
# - Aggregate with `bars.aggregate(trades, bar_id)`.
# - (Think about what `cumsum // d` does when a single print has size $10\,d$.)

# %%
def my_dollar_bars(trades: pd.DataFrame, d: float) -> pd.DataFrame:
    raise NotImplementedError  # ✏️ your code here


sample = trades.iloc[:200_000]
check(my_dollar_bars, bars.dollar_bars, sample, sample["dollar"].sum() / 500)

# %% [markdown]
# ### 5.3 🧭 Predict first
#
# Excluding returns across any $> 1\text{ h}$ data gap, what will the ratio of **dollar-bar** `ret_var_of_var` to
# **time-bar** `ret_var_of_var` be (as a percentage, where `< 100%` means dollar bars have more stable variance)?

# %%
my_prediction = None  # ✏️ e.g. 50

# %% [markdown]
# ## 6 · Findings and discussion
#
# ### 6.1 Interpreting results
#
# - `bars.bar_stats` reports return diagnostics where **lower is better** in every row except `n_bars`.
# - Specifically `autocorr_lag1`, `ret_var_of_var` measuring variance-of-variance heteroskedasticity, and `jarque_bera` measuring departure from normality.
# - Always show both raw returns and gap-filtered returns (`max_gap="1h"`) to separate data defects from bar-construction effects.
#
# ### 6.2 Activity-based bars accelerate sampling during volatile bursts
#
# > *RQ 3.1 How strongly do activity-based bars shift sampling density toward active days compared with time bars?*

# %%
per_day = pd.DataFrame({k: v["close"].resample("1D").size() for k, v in B.items()})
ax = per_day.plot(marker=".", title="bars per day (same total count for every type)")
ax.set_yscale("log")

# %% [markdown]
# - Time bars are flat by construction (except where data is missing).
# - Tick, volume, and dollar bars compress quiet stretches.
# - They allocate many times more bars per day whenever activity surges.
# - Sampling is in proportion to information arrival rather than wall-clock seconds.
#
# ### 6.3 Gap defects can swamp bar choice; after filtering gaps, inspect normality and variance stability
#
# > *RQ 3.2 Do dollar bars reduce serial correlation, heteroskedasticity (`ret_var_of_var`), and non-normality
# > (`jarque_bera`) relative to time bars — and how severely does a single unaudited gap distort those metrics?*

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
    r = np.log(v["close"]).diff().dropna()
    stats.probplot((r - r.mean()) / r.std(), dist="norm", plot=a)
    a.set_title(k); a.set_xlabel(""); a.set_ylabel("")
fig.suptitle("QQ plots against the normal: straighter is more Gaussian", y=1.02)
plt.tight_layout()

# %% [markdown]
# **Nuance and diagnostic reading:**
# * Compare `all returns` against `excluding returns across a > 1h gap`: on the full default month (`DOGEUSDT 2022-10`),
#   a single return spanning the missing day (`2022-10-29`) can completely dominate `jarque_bera`. **Data defects swamp
#   methodological choices.**
# * With gaps removed, read `ret_var_of_var` and `jarque_bera` across the four columns (and compare the QQ tails
#   above). AFML's textbook ordering (`dollar ≤ volume ≤ tick < time`) is an empirical hypothesis — check directly in
#   the table whether it holds strictly on this sample, and notice that even dollar-bar returns retain heavy tails
#   relative to the Gaussian diagonal.
#
# ### 6.4 Imbalance bars suffer threshold feedback and heavy tails; run bars are far better behaved
#
# > *RQ 3.3 What happens to the bar-length distribution of tick imbalance bars when clipping is removed, compared with
# > clipped imbalance bars and run bars?*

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
# - Even *with* clipping, imbalance bars exhibit an extreme right tail: bars stalling for tens or hundreds of thousands of ticks while waiting for one-sided flow.
# - Without clipping, the full month triggers runaway feedback collapse down to single-tick bars.
# - Run bars avoid the zero-imbalance trap and keep bar lengths far tighter around the target.
#
# ### 6.5 Summary of findings
#
# | Research question | Evidence in Section 6 outputs | Verdict |
# |---|---|---|
# | **RQ 3.1** Activity-clock adaptation | Log-scale daily bar counts expand sharply on active days vs flat time bars | **Supported (H1)** |
# | **RQ 3.2** Return regularity & gap sensitivity | Gap-filtered `clean_stats` improves variance stability, though tails remain non-Gaussian | **Mixed / sample-dependent (H1)** |
# | **RQ 3.3** Imbalance-bar instability vs run bars | Imbalance bars show extreme tails and unclipped collapse on full month; run bars stay bounded | **Supported (H2)** |
#
# * **6.2** Activity clocks reallocate sampling density from dead hours to information bursts (**RQ 3.1**).
# * **6.3** Removing missing-data gaps is essential before comparing bar statistics; dollar bars generally reduce
#   variance-of-variance heteroskedasticity, while fat tails persist (**RQ 3.2**).
# * **6.4** Textbook unclipped imbalance bars are unstable in practice; run bars or explicit threshold bounds are
#   required (**RQ 3.3**).
#
# ## 7 · Future research and exercises
#
# 1. **Stabilising imbalance bars (AFML Ex 2.2).** Compare lag-1 serial correlation of dollar bars versus dollar
#    imbalance bars (DIBs), then propose a stabilisation (e.g., fixed $\mathbb{E}[T]$, an EWMA of $|\theta_T|$ directly,
#    or a floor on $|\mathbb{E}[b_t w_t]|$) and compare `bar_stats` against dollar bars.
# 2. **Dynamic dollar bars (AFML §2.3.1.4).** AFML suggests adapting $D$ dynamically to a trailing fraction of daily
#    dollar volume (or free-float market cap). Implement it and compare weekly bar-count stability (AFML Ex 2.1) across
#    the October 2022 pump.
# 3. **Cost of tick-rule error.** Quantify how much bar boundaries and return distributions shift between
#    `side="tick_rule"` and `side="true"` on imbalance and run bars.
# 4. **Multi-product series, ETF trick & PCA weights (AFML §2.4, Ex 2.3).** Load `ETHUSDT` for the same month, compute
#    PCA weights (`Snippet 2.1`: $\beta_n = \sigma\sqrt{R_n / \Lambda_{n,n}}$, $\omega = W\beta$, putting 100% risk on
#    the smallest-eigenvalue PC), build the USD 1 virtual ETF series $K_t$ rebalanced daily (keeping rebalance cost $c_t$
#    separate from $K_t$), and test the resulting spread for stationarity with ADF.
