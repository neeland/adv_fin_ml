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
# **AFML Chapter 4 (§4.1–4.8: Concurrency, average uniqueness, sequential bootstrap, return attribution, time decay, and class weights)**
#
# ## 1 · Introduction
#
# - Standard machine learning algorithms assume observations are **independent and identically distributed (IID)**.
# - In finance, label $i$ spans an interval $[t_{i,0}, t_{i,1}]$ across many bars.
# - Whenever two spans overlap, both labels share underlying bar returns, so $N$ rows contain far fewer than $N$ independent pieces of information.
# - See also notebook `04x_overlapping_returns`, which measures how severely overlap inflates momentum $t$-statistics.
#
# - AFML Chapter 4 quantifies bar-level overlap and converts it into **sample weights** and a **sequential bootstrap**.
# - This notebook builds and tests the full Chapter 4 toolkit on real DOGE/USDT dollar bars; **Section 2** derives concurrency, average uniqueness, return attribution, and time decay.
# - **Section 3** states our hypotheses and research questions; **Section 4** presents the indicator-matrix and sequential-bootstrap algorithms.
# - **Section 5** runs a hand-verifiable toy check, tests your implementations, and asks for a prediction.
# - **Section 6** evaluates overlap on CUSUM versus dense labels, compares standard versus sequential bootstrap, and inspects return/time-decay weights.
# - **Section 7** provides follow-up exercises.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Ch. 4, §4.1–4.8, Snippets 4.1–4.11 · Audible PDF pp. 35–45).** Companion slides:
# > [ORIE 5256 Lecture 3/10 — Data Analysis](https://ssrn.com/abstract=3257419) ·
# > Overview: [Uniqueness Weighting & Sequential Bootstrap](https://quantresearch.org/Innovations.htm).
#
# ## 2 · Background
#
# - AFML §4.2 likens overlapping financial labels to spilling blood from each patient tube into neighbouring tubes.
# - Label $i$ spans $[t_{i,0}, t_{i,1}]$; forcing strictly non-overlapping labels ($t_{i,1} \le t_{i+1,0}$) would waste most of the tape and break path-dependent barriers.
# - AFML quantifies overlap via the binary **indicator matrix** $\mathbf{1}_{t,i} \in \{0, 1\}$ (equal to $1$ whenever bar $t$ lies inside label $i$'s span, length $T_i = \sum_t \mathbf{1}_{t,i}$).
# - AFML builds four remedies:
#
# 1. **Bar concurrency $c_t$ (§4.3, Snippet 4.1 `mpNumCoEvents`):** the number of active labels sharing bar $t$:
#
# $$c_t = \sum_{i=1}^{N} \mathbf{1}_{t,i}. \tag{2.1}$$
#
# 2. **Average uniqueness $\bar u_i \in (0, 1]$ (§4.4, Snippet 4.2 `mpSampleTW`):** the reciprocal of the harmonic mean
#    of concurrency over label $i$'s lifespan:
#
# $$u_{t,i} = \mathbf{1}_{t,i}\,c_t^{-1}, \qquad \bar u_i = \frac{1}{T_i}\sum_{t=t_{i,0}}^{t_{i,1}} \frac{1}{c_t}. \tag{2.2}$$
#
# 3. **Return-attributed weight $\tilde w_i$ (§4.6, Snippet 4.10 `mpSampleW`):** weight each label by the absolute
#    log-return it *uniquely* owns, normalised so $\sum_{i=1}^N w_i = N$ (matching scikit-learn's default unit weight):
#
# $$\tilde w_i = \left|\sum_{t=t_{i,0}}^{t_{i,1}} \frac{r_{t-1,t}}{c_t}\right|, \qquad w_i = \tilde w_i\,N\left(\sum_{j=1}^N \tilde w_j\right)^{-1}. \tag{2.3}$$
#
# 4. **Piecewise-linear time decay on cumulative uniqueness (§4.7, Snippet 4.11 `getTimeDecay`):** let
#    $x_i = \sum_{j \le i} \bar u_j \in (0, S]$ be cumulative uniqueness ($S = \sum_j \bar u_j$) and
#    $c_{\text{decay}} \in (-1, 1]$ the oldest-observation factor, with $d[x] = \max\{0, a + bx\}$ and $d[S] = 1$:
#
# $$b = \begin{cases} \dfrac{1 - c_{\text{decay}}}{S} & c_{\text{decay}} \in [0, 1] \\[6pt] \dfrac{1}{(c_{\text{decay}} + 1)S} & c_{\text{decay}} \in (-1, 0), \end{cases} \qquad a = 1 - bS. \tag{2.4}$$
#
# - Decay by *cumulative uniqueness*, not calendar time.
# - This prevents bursts of redundant overlapping labels from erasing recent history too quickly.
# - Setting $c_{\text{decay}} \in (-1, 0)$ zeroes out the oldest $|c_{\text{decay}}|$ fraction of unique information entirely.
#
# > **A note on why standard bootstrap oversamples overlaps (AFML §4.5) and why using `t1` does not leak (§4.4).**
# > Under i.i.d. draws from $N$ rows, expected distinct draws are $(1 - e^{-1})N \approx 0.632 N$. When only $K \ll N$
# > non-overlapping blocks exist, drawing $N$ rows hits $(1 - e^{-N/K})K$, severely oversampling duplicates into every
# > tree bag (and inflating OOB accuracy; notebook `06_ensembles`). Notice also that computing $\bar u_i$ from future
# > exit times `t1` is **not** look-ahead leakage: sample weights are used strictly during training alongside labels,
# > never as input features or on test rows.
#
# > **A note on neutral labels and class weights (AFML §4.6, §4.8).** Return attribution (eq. 2.3) breaks down on
# > neutral `0` labels (whose returns sit near zero), so AFML recommends dropping neutral labels and inferring neutrality
# > from low predicted probability. For imbalanced classes (e.g., rare crashes or asymmetric meta-labels), apply
# > `class_weight="balanced"` or `"balanced_subsample"` (§4.8; beware `scikit-learn` issue `#4324` when sample weights
# > do not sum to $N$, which subtly alters effective regularisation).
#
# | Chapter 4 tool | What it modifies | Problem it addresses |
# |---|---|---|
# | **Average uniqueness $\bar u_i$ (§4.4)** | Per-row weight & `max_samples` | Equal weighting overcounts heavily overlapping stretches |
# | **Sequential bootstrap (§4.5)** | Tree bootstrap draw probabilities | Standard bootstrap draws redundant overlapping copies (AFML §4.5.4 MC lifts median $\bar u$ from $0.6 \to 0.7$) |
# | **Return attribution $\tilde w_i$ (§4.6)** | Sample weight by unique $|r_t / c_t|$ | Small noisy moves and large structural moves weighted equally |
# | **Time decay (§4.7) & class weights (§4.8)** | Decay in cumulative $\bar u$; class scaling | Old regimes & rare-class imbalance distorting fits |
#
# ## 3 · Hypotheses and research questions
#
# ### 3.1 Hypotheses
#
# * **H1.** Event-sampled CUSUM triple-barrier labels retain much higher average uniqueness than densely sampled
#   fixed-horizon labels, whose effective sample size collapses to a tiny fraction of their row count.
# * **H2.** Drawing bootstrap samples sequentially in proportion to marginal uniqueness yields systematically higher
#   in-bag uniqueness than the standard i.i.d. bootstrap.
#
# ### 3.2 Research questions
#
# * **RQ 3.1** How high is bar concurrency $c_t$ and average uniqueness $\bar u_i$ on CUSUM triple-barrier labels
#   compared with densely sampled 50-bar labels?
# * **RQ 3.2** By how much does AFML's **sequential bootstrap** raise average sample uniqueness across 100 Monte Carlo
#   draws relative to standard uniform bootstrap sampling?
# * **RQ 3.3** How differently do uniqueness weights, return-attribution weights, and cumulative-uniqueness time decay
#   concentrate weight across the month?
#
# - **Falsification criteria:**
# - **H1** is falsified if dense 50-bar labels have mean uniqueness comparable to CUSUM labels.
# - **H2** is falsified if the sequential bootstrap's mean sample uniqueness does not exceed the standard bootstrap's across 100 draws.
#
# ## 4 · Proposed method
#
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
#
# ### 5.1 Real labels and hand-verifiable toy example
#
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
#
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
#
# Now imagine dropping CUSUM and instead placing a **50-bar fixed-horizon label on every second bar** (`close.index[::2]`).
# What will the **mean average uniqueness** $\bar u \in (0, 1]$ of those dense labels be?

# %%
my_prediction = None  # ✏️ between 0 and 1, e.g. 0.25

# %% [markdown]
# ## 6 · Findings and discussion
#
# ### 6.1 Interpreting results
#
# Compare $\bar u$ across sparse event-sampled labels versus dense overlapping labels, then verify how much uniqueness
# the sequential bootstrap recovers inside a 150-label slice.
#
# ### 6.2 CUSUM sampling preserves uniqueness; dense 50-bar labelling collapses effective sample size
#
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
# Event sampling (notebook `02b_event_sampling`) already keeps label overlap modest, whereas dense 50-bar labelling drives $\bar u$
# down near $2 / 51 \approx 0.04$: thousands of rows carry only a tiny fraction of independent observations.
#
# ### 6.3 Sequential bootstrap lifts in-bag uniqueness cleanly above standard bootstrap
#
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
# - Sequential bootstrap penalises every candidate label sharing bars with already-drawn labels, so the entire Monte Carlo distribution shifts upward.
# - **Nuance:** exact sequential bootstrap costs $O(n^2 T)$.
# - Notebook `06_ensembles` therefore also tests AFML's fast approximation (`max_samples = u_bar`).
#
# ### ✏️ Your turn: sequential bootstrap
#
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
#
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
# - **Candid trade-off.** Return-attribution weights spike sharply during big price swings (especially the late-October pump on the full month).
# - Whether that is desirable is a modelling choice.
# - It instructs the classifier to prioritise high-return bars.
# - At the risk of overfitting one dominant regime event.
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
#
# 1. **Concurrency vs. volatility & AR(1) memory of uniqueness (AFML Ex 4.1, Ex 4.2).** Scatterplot bar concurrency
#    $c_t$ against trailing EWM volatility (`vol`) on DOGE/USDT, then compute the lag-1 AR(1) autocorrelation and
#    $t$-statistic of $\bar u_i$. Why is uniqueness itself strongly serially correlated?
# 2. **By-hand sequential bootstrap probabilities (AFML §4.5.3, Ex 4.6, Ex 4.7).** On the 3-label toy matrix in
#    Section 5.1 ($y_0 \sim [0,2], y_1 \sim [2,3], y_2 \sim [4,5]$), compute the exact draw-3 probabilities $\delta^{(3)}$
#    by hand if draws 1–2 were `(1, 2)` versus `(1, 1)`, and verify with `weights.sequential_bootstrap`.
# 3. **Exponential time decay (AFML Ex 4.4).** Replace the piecewise-linear decay in eq. (2.4) with exponential decay
#    over cumulative uniqueness and compare effective sample concentration against linear $c_{\text{decay}} = 0.5$.
# 4. **Interaction with class balance (AFML Ex 4.5).** Combine return-attribution weights with `class_weight="balanced"`
#    on imbalanced meta-labels. How do the effective positive and negative class shares and predicted class mix change?
# 5. **Horizon scaling & vectorisation.** Compute $\sum_i \bar u_i$ versus raw row count $N$ for `n_bars` in
#    `{5, 20, 50, 200}`, then vectorise or Numba-compile `weights.sequential_bootstrap` ($O(n^2 T)$) on 2,000 labels.
