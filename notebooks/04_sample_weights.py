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
# # 04 · Sample weights: overlapping labels are not IID
#
# **AFML chapter 4 (Sample weights: concurrency, uniqueness, sequential bootstrap, return attribution, and time decay)**
#
# ## 1 · Introduction
# Standard machine learning algorithms assume observations are **independent and identically distributed (IID)**. In
# finance, label $i$ spans an interval $[t_{i,0}, t_{i,1}]$ across many bars. Whenever two spans overlap, both labels
# share underlying bar returns, so $N$ rows contain far fewer than $N$ independent pieces of information (see also
# notebook `04x_overlapping_returns`, which measures how severely overlap inflates momentum $t$-statistics).
#
# AFML Chapter 4 quantifies bar-level overlap and converts it into **sample weights** and a **sequential bootstrap**.
# This notebook builds and tests the full Chapter 4 toolkit on real DOGE/USDT dollar bars: **Section 2** derives
# concurrency, average uniqueness, return attribution, and time decay; **Section 3** states our hypotheses and research
# questions; **Section 4** presents the indicator-matrix and sequential-bootstrap algorithms; **Section 5** runs a
# hand-verifiable toy check, tests your implementations, and asks for a prediction; **Section 6** evaluates overlap on
# CUSUM versus dense labels, compares standard versus sequential bootstrap, and inspects return/time-decay weights;
# **Section 7** provides follow-up exercises.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Snippets 4.1–4.11 · Audible PDF pp. 35–45).** Companion slides:
# > [ORIE 5256 Lecture 3/10 — Data Analysis](https://ssrn.com/abstract=3257419) ·
# > Overview: [Uniqueness Weighting & Sequential Bootstrap](https://quantresearch.org/Innovations.htm).
#
# ## 2 · Background
# Let $\mathbf{1}_{t,i} \in \{0, 1\}$ be the **indicator matrix** equal to $1$ whenever bar $t$ lies inside label $i$'s
# closed span $[t_{i,0}, t_{i,1}]$, and let $T_i = \sum_t \mathbf{1}_{t,i}$ be label $i$'s span length in bars. AFML's
# Chapter 4 weights build sequentially in four steps:
#
# 1. **Bar concurrency $c_t$:** the number of active labels sharing bar $t$:
#
# $$c_t = \sum_{i=1}^{N} \mathbf{1}_{t,i}. \tag{2.1}$$
#
# 2. **Average uniqueness $\bar u_i \in (0, 1]$:** the mean reciprocal concurrency across the bars label $i$ spans:
#
# $$\bar u_i = \frac{1}{T_i}\sum_{t=t_{i,0}}^{t_{i,1}} \frac{1}{c_t}. \tag{2.2}$$
#
# 3. **Return-attributed weight $\tilde w_i$:** weight each label by the absolute log-return it *uniquely* owns,
#    normalised to average $1$:
#
# $$\tilde w_i \propto \left|\sum_{t=t_{i,0}}^{t_{i,1}} \frac{r_t}{c_t}\right|. \tag{2.3}$$
#
# 4. **Time-decay weight $d(x)$:** decay older labels linearly in **cumulative uniqueness** $x_i = \sum_{j \le i} \bar u_j$
#    rather than calendar time, controlled by the oldest-observation multiplier $c_{\text{decay}} \in (-1, 1]$ (where
#    $c_{\text{decay}} < 0$ zeroes out the oldest portion completely).
#
# > **A note on effective sample size.** Summing average uniqueness $\sum_{i=1}^N \bar u_i$ estimates how many
# > non-overlapping labels' worth of information actually live inside $N$ rows. When dense 50-bar labels are sampled
# > every 2 bars, $c_t \approx 25$ and $\bar u_i \approx 0.04$: thousands of rows collapse to a few dozen independent
# > draws.
#
# | Chapter 4 tool | What it modifies | Problem it addresses |
# |---|---|---|
# | **Average uniqueness $\bar u_i$** | Per-row weight & `max_samples` | Equal weighting overcounts heavily overlapping stretches |
# | **Sequential bootstrap** | Tree bootstrap draw probabilities | Standard bootstrap draws redundant overlapping copies |
# | **Return attribution $\tilde w_i$** | Sample weight by unique $|r_t / c_t|$ | Small noisy moves and large structural moves weighted equally |
# | **Time decay** | Linear decay in cumulative $\bar u$ | Old market regimes carrying as much weight as recent ones |
#
# ## 3 · Hypotheses and research questions
# ### 3.1 Hypotheses
# * **H1.** Event-sampled CUSUM triple-barrier labels retain much higher average uniqueness than densely sampled
#   fixed-horizon labels, whose effective sample size collapses to a tiny fraction of their row count.
# * **H2.** Drawing bootstrap samples sequentially in proportion to marginal uniqueness yields systematically higher
#   in-bag uniqueness than the standard i.i.d. bootstrap.
#
# ### 3.2 Research questions
# * **RQ 3.1** How high is bar concurrency $c_t$ and average uniqueness $\bar u_i$ on CUSUM triple-barrier labels
#   compared with densely sampled 50-bar labels?
# * **RQ 3.2** By how much does AFML's **sequential bootstrap** raise average sample uniqueness across 100 Monte Carlo
#   draws relative to standard uniform bootstrap sampling?
# * **RQ 3.3** How differently do uniqueness weights, return-attribution weights, and cumulative-uniqueness time decay
#   concentrate weight across the month?
#
# **Falsification criteria:** **H1** is falsified if dense 50-bar labels have mean uniqueness comparable to CUSUM
# labels. **H2** is falsified if the sequential bootstrap's mean sample uniqueness does not exceed the standard
# bootstrap's across 100 draws.
#
# ## 4 · Proposed method
# ```text
# Algorithm 1 · Sequential bootstrap (AFML 4.5.2, afml.weights.sequential_bootstrap)
# Input: binary indicator matrix ind (T bars x N labels), draw count n_samples
# 1. Initialise drawn list phi = [] and running concurrency c = zeros(T).
# 2. For draw k = 1 .. n_samples:
#      For each candidate label j in 0..N-1:
#        Compute marginal average uniqueness u_bar[j] = mean(1 / (c[t] + 1) over t where ind[t, j] == 1).
#      Normalise probabilities p_j = u_bar[j] / sum(u_bar).
#      Sample next label j* ~ Categorical(p); append j* to phi; update c += ind[:, j*].
# Return array of drawn indices phi.
# ```
#
# ## 5 · Experimental method
# ### 5.1 Real labels and hand-verifiable toy example
# Build 6,000 scale-free dollar bars, sample $1.5\sigma$ CUSUM triple-barrier labels (`t1` = first-touch exit), and
# first verify concurrency and uniqueness on a 3-label, 6-bar toy matrix you can compute by hand.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from afml import bars, data, filters, labeling, weights
from afml.lab import check, compare_prediction, setup

setup()
trades = data.load_trades()
db = bars.dollar_bars(trades, trades["dollar"].sum() / 6000)
close = db["close"]
vol = labeling.ewm_vol(close, span=100)
ev = filters.cusum_filter(close, 1.5 * vol)
lab = labeling.triple_barrier(close, ev, vol, labeling.vertical_barrier(ev, close, n_bars=20), pt_sl=(1, 1))
t1 = lab["t1"]  # first-touch times: each label's true span
print(f"{len(t1)} CUSUM triple-barrier labels on {len(close):,} dollar bars")

# Hand-verifiable toy example: label 0 spans bars 0-2, label 1 spans 2-3, label 2 spans 4-5.
toy_idx = pd.date_range("2024-01-01", periods=6, freq="1min")
toy = pd.Series(toy_idx[[2, 3, 5]], index=toy_idx[[0, 2, 4]])
display(pd.DataFrame(weights.indicator_matrix(toy_idx, toy), index=range(6), columns=["label 0", "label 1", "label 2"]))
print("c_t:", weights.num_concurrent(toy_idx, toy).tolist())
print("ū_i:", weights.average_uniqueness(toy_idx, toy).round(3).tolist(), "  (by hand: (1+1+½)/3, (½+1)/2, 1)")

# %% [markdown]
# ### 5.2 ✏️ Your turn: concurrency and average uniqueness
# Implement `my_num_concurrent(bar_index, t1)` (equation 2.1) and `my_average_uniqueness(bar_index, t1)` (equation 2.2),
# where `t1` is indexed by label start and valued with label end (both inclusive bar timestamps).

# %%
def my_num_concurrent(bar_index: pd.DatetimeIndex, t1: pd.Series) -> pd.Series:
    raise NotImplementedError  # ✏️ your code here


def my_average_uniqueness(bar_index: pd.DatetimeIndex, t1: pd.Series) -> pd.Series:
    raise NotImplementedError  # ✏️ your code here


check(my_num_concurrent, weights.num_concurrent, close.index, t1)
check(my_average_uniqueness, weights.average_uniqueness, close.index, t1)

# %% [markdown]
# ### 5.3 🧭 Predict first
# Now imagine dropping CUSUM and instead placing a **50-bar fixed-horizon label on every second bar** (`close.index[::2]`).
# What will the **mean average uniqueness** $\bar u \in (0, 1]$ of those dense labels be?

# %%
my_prediction = None  # ✏️ between 0 and 1, e.g. 0.25

# %% [markdown]
# ## 6 · Findings and discussion
# ### 6.1 Interpreting results
# Compare $\bar u$ across sparse event-sampled labels versus dense overlapping labels, then verify how much uniqueness
# the sequential bootstrap recovers inside a 150-label slice.
#
# ### 6.2 CUSUM sampling preserves uniqueness; dense 50-bar labelling collapses effective sample size
# > *RQ 3.1 How high is bar concurrency $c_t$ and average uniqueness $\bar u_i$ on CUSUM triple-barrier labels compared
# > with densely sampled 50-bar labels?*

# %%
c = weights.num_concurrent(close.index, t1)
u = weights.average_uniqueness(close.index, t1, c)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
c.plot(ax=ax[0], lw=0.6, title="concurrency $c_t$ (CUSUM triple barrier)")
u.plot.hist(bins=40, ax=ax[1], title=f"average uniqueness (mean {u.mean():.2f})")
plt.tight_layout()

dense = labeling.vertical_barrier(close.index[::2], close, n_bars=50).dropna()
u_dense = weights.average_uniqueness(close.index, dense)
compare_prediction(my_prediction, u_dense.mean())
print(f"CUSUM labels: mean uniqueness {u.mean():.3f} → {len(u):,} rows ≈ {u.sum():.0f} independent labels")
print(f"dense labels: mean uniqueness {u_dense.mean():.3f} → {len(dense):,} rows ≈ {u_dense.sum():.0f} independent labels")

# %% [markdown]
# Event sampling (notebook `02`) already keeps label overlap modest, whereas dense 50-bar labelling drives $\bar u$
# down near $2 / 51 \approx 0.04$: thousands of rows carry only a tiny fraction of independent observations.
#
# ### 6.3 Sequential bootstrap lifts in-bag uniqueness cleanly above standard bootstrap
# > *RQ 3.2 By how much does AFML's sequential bootstrap raise average sample uniqueness across 100 Monte Carlo draws
# > relative to standard uniform bootstrap sampling?*

# %%
sub = t1.iloc[:150]
ind = weights.indicator_matrix(close.index, sub)
rng = np.random.default_rng(42)
mc = pd.DataFrame({
    "standard": [weights.mean_uniqueness_of_sample(ind, rng.integers(0, ind.shape[1], ind.shape[1])) for _ in range(100)],
    "sequential": [weights.mean_uniqueness_of_sample(ind, weights.sequential_bootstrap(ind, rng=rng)) for _ in range(100)],
})
mc.plot.hist(bins=30, alpha=0.6, title="average uniqueness of bootstrap samples (100 draws each)")
mc.describe().T

# %% [markdown]
# Because the sequential bootstrap penalises every candidate label that shares bars with already-drawn labels, the
# entire Monte Carlo distribution shifts upward. **Nuance:** exact sequential bootstrap costs $O(n^2 T)$, which is
# why notebook `06_ensembles` also tests AFML's fast approximation (`max_samples = u_bar`).
#
# ### ✏️ Your turn: sequential bootstrap
# Implement `my_sequential_bootstrap(ind, n_samples, rng)` following Algorithm 1. Because draws are stochastic, the
# check verifies that your mean sample uniqueness over 50 draws matches the reference distribution within `0.02`.

# %%
def my_sequential_bootstrap(ind: np.ndarray, n_samples=None, rng=None) -> np.ndarray:
    raise NotImplementedError  # ✏️ your code here


try:
    mine = [weights.mean_uniqueness_of_sample(ind, my_sequential_bootstrap(ind, rng=rng)) for _ in range(50)]
    gap = abs(np.mean(mine) - mc["sequential"].mean())
    print(("✅" if gap < 0.02 else "❌") + f" mean uniqueness {np.mean(mine):.3f} vs reference {mc['sequential'].mean():.3f}")
except NotImplementedError:
    print("⏭️  my_sequential_bootstrap: not implemented yet")

# %% [markdown]
# ### 6.4 Return attribution concentrates weight in volatile moves; time decay scales by cumulative uniqueness
# > *RQ 3.3 How differently do uniqueness weights, return-attribution weights, and cumulative-uniqueness time decay
# > concentrate weight across the month?*

# %%
w_ret = weights.return_attribution(close, t1, c)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
pd.DataFrame({"uniqueness": u / u.mean(), "return attribution": w_ret}).plot(
    ax=ax[0], lw=0.7, alpha=0.8, title="weights (normalised to mean 1)"
)
for last in [1.0, 0.5, 0.0, -0.5]:
    weights.time_decay(u, last).reset_index(drop=True).plot(ax=ax[1], label=f"last weight = {last}")
ax[1].set_title("time decay over cumulative uniqueness")
ax[1].legend()
ax[1].set_xlabel("label (oldest → newest)")
plt.tight_layout()

# %% [markdown]
# **Candid trade-off.** Return-attribution weights spike sharply during big price swings (especially the late-October
# pump on the full month). Whether that is desirable is a modelling choice: it instructs the classifier to prioritise
# high-return bars, at the risk of overfitting one dominant regime event.
#
# ### 6.5 Summary of findings
#
# | Research question | Evidence in Section 6 outputs | Verdict |
# |---|---|---|
# | **RQ 3.1** CUSUM vs dense label uniqueness | CUSUM keeps $\bar u$ high while dense 50-bar labels collapse to $\bar u \approx 0.04$ | **Supported (H1)** |
# | **RQ 3.2** Sequential vs standard bootstrap | Sequential bootstrap distribution sits cleanly above standard across 100 draws | **Supported (H2)** |
# | **RQ 3.3** Return attribution & time decay | Return attribution concentrates weight on large moves; negative decay drops old data | **Characterised** |
#
# * **6.2** Counting raw rows severely overstates sample size whenever labels overlap (**RQ 3.1**).
# * **6.3** Sequential bootstrap raises in-bag uniqueness directly at the cost of $O(n^2 T)$ runtime (**RQ 3.2**).
# * **6.4** Return attribution and time decay encode explicit economic priorities over *which* unique bars matter most
#   (**RQ 3.3**).
#
# ## 7 · Future research and exercises
# 1. **Interaction with class balance.** Combine return-attribution weights with `class_weight="balanced"`. How do the
#    effective positive and negative class shares change?
# 2. **Horizon scaling of effective sample size.** Compute $\sum_i \bar u_i$ versus raw row count $N$ for vertical
#    barriers `n_bars` in `{5, 20, 50, 200}`.
# 3. **Vectorising sequential bootstrap.** `weights.sequential_bootstrap` is $O(n^2 T)$. Vectorise or Numba-compile
#    the inner loop and benchmark it on 2,000 labels.
