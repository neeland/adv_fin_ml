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
# **AFML chapter 4.** Label $i$ spans bars $[t_{i,0}, t_{i,1}]$. When spans overlap, two "independent" samples share
# the same returns, so the effective sample size is far smaller than the row count. AFML measures overlap at each bar
# and turns it into weights.
#
# $$c_t = \sum_i 1_{t,i} \qquad\qquad \bar u_i = \frac{1}{T_i}\sum_{t=t_{i,0}}^{t_{i,1}} \frac{1}{c_t}$$
#
# Here $1_{t,i}$ is 1 if label $i$ spans bar $t$, $c_t$ is the **concurrency** at bar $t$, and $\bar u_i \in (0, 1]$ is label $i$'s
# **average uniqueness** ($T_i$ = number of bars it spans). From these come three tools:
#
# * **Sequential bootstrap:** draw label $j$ with probability proportional to the uniqueness it would have given the draws so far.
# * **Return attribution:** $w_i \propto \big|\sum_{t} r_t / c_t\big|$, which weights labels by the return they *uniquely* own.
# * **Time decay:** let weights decline linearly in *cumulative uniqueness*, not in calendar time.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from afml import bars, data, filters, labeling, weights
from afml.lab import check, setup

setup()
trades = data.load_trades()
db = bars.dollar_bars(trades, trades["dollar"].sum() / 6000)
close = db["close"]
vol = labeling.ewm_vol(close, span=100)
ev = filters.cusum_filter(close, 1.5 * vol)
lab = labeling.triple_barrier(close, ev, vol, labeling.vertical_barrier(ev, close, n_bars=20), pt_sl=(1, 1))
t1 = lab["t1"]  # first-touch times: each label's true span
print(f"{len(t1)} labels on {len(close):,} bars")

# %% [markdown]
# ## 1 · A toy example you can check by hand
# Three labels on six bars: label 0 spans bars 0–2, label 1 spans bars 2–3, label 2 spans bars 4–5.

# %%
toy_idx = pd.date_range("2024-01-01", periods=6, freq="1min")
toy = pd.Series(toy_idx[[2, 3, 5]], index=toy_idx[[0, 2, 4]])
display(pd.DataFrame(weights.indicator_matrix(toy_idx, toy), index=range(6), columns=["label 0", "label 1", "label 2"]))
print("c_t:", weights.num_concurrent(toy_idx, toy).tolist())
print("ū_i:", weights.average_uniqueness(toy_idx, toy).round(3).tolist(), "  (by hand: (1+1+½)/3, (½+1)/2, 1)")

# %% [markdown]
# ### ✏️ Your turn: concurrency and uniqueness
# Implement both functions. `t1` is a Series indexed by label start and valued with label end, both bar timestamps
# (inclusive). Check them on the real labels.

# %%
def my_num_concurrent(bar_index: pd.DatetimeIndex, t1: pd.Series) -> pd.Series:
    raise NotImplementedError  # ✏️ your code here


def my_average_uniqueness(bar_index: pd.DatetimeIndex, t1: pd.Series) -> pd.Series:
    raise NotImplementedError  # ✏️ your code here


check(my_num_concurrent, weights.num_concurrent, close.index, t1)
check(my_average_uniqueness, weights.average_uniqueness, close.index, t1)

# %% [markdown]
# ## 2 · How much overlap do the real labels have?

# %%
c = weights.num_concurrent(close.index, t1)
u = weights.average_uniqueness(close.index, t1, c)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
c.plot(ax=ax[0], lw=0.6, title="concurrency $c_t$")
u.plot.hist(bins=40, ax=ax[1], title=f"average uniqueness (mean {u.mean():.2f})")
plt.tight_layout()

# %% [markdown]
# Event sampling (notebook 02) already keeps overlap modest. Contrast this with labelling **every bar** at a 50-bar horizon:

# %%
dense = labeling.vertical_barrier(close.index[::2], close, n_bars=50).dropna()
print(f"dense labels: mean uniqueness {weights.average_uniqueness(close.index, dense).mean():.3f} "
      f"→ {len(dense):,} rows carry about {weights.average_uniqueness(close.index, dense).sum():.0f} labels' worth of information")

# %% [markdown]
# ## 3 · Sequential bootstrap
# A standard bootstrap of overlapping labels draws redundant samples. The sequential bootstrap lowers the probability
# of drawing a label that overlaps with labels already drawn.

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
# ### ✏️ Your turn: sequential bootstrap
# It is stochastic, so the check compares the *distribution* of sample uniqueness rather than the exact draws.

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
# ## 4 · Return attribution and time decay

# %%
w_ret = weights.return_attribution(close, t1, c)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
pd.DataFrame({"uniqueness": u / u.mean(), "return attribution": w_ret}).plot(ax=ax[0], lw=0.7, alpha=0.8,
                                                                            title="weights (normalised to mean 1)")
for last in [1.0, 0.5, 0.0, -0.5]:
    weights.time_decay(u, last).reset_index(drop=True).plot(ax=ax[1], label=f"last weight = {last}")
ax[1].set_title("time decay over cumulative uniqueness"); ax[1].legend(); ax[1].set_xlabel("label (oldest → newest)")
plt.tight_layout()

# %% [markdown]
# Return-attribution weights are dominated by the pump. Whether that is what you want is a modelling decision:
# it says "learn most from the bars that moved the most".
#
# ## Exercises
# 1. **Class weights.** Combine return attribution with `class_weight="balanced"`. Do the effective class shares change?
# 2. **Effective sample size.** Compare $\sum_i \bar u_i$ with the number of rows for `n_bars` in {5, 20, 50, 200}.
# 3. **Speed.** `sequential_bootstrap` is $O(n^2 T)$. Vectorise or numba-compile it, and time it on 2,000 labels.
