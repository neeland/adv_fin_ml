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
# # 03 · Labelling: the triple-barrier method and meta-labelling
#
# **AFML chapter 3.** Most papers label with a **fixed horizon**: $y_i = \operatorname{sign}(r_{t_i, t_i+h})$, or 0 inside $\pm\tau$.
# AFML objects on two counts:
#
# 1. A fixed $\tau$ ignores volatility, so the label mix changes with the regime rather than with the signal.
# 2. It ignores the **path**: a position that would have been stopped out halfway is labelled a win if it recovers by $t+h$.
#
# **Triple barrier.** For an event at $t_0$ with volatility $\sigma_{t_0}$, the label is set by whichever barrier the path touches first:
#
# | Barrier | Level | Label |
# |---|---|---|
# | upper (profit-take) | $r \ge \pi \sigma_{t_0}$ | +1 |
# | lower (stop-loss) | $r \le -\varsigma\sigma_{t_0}$ | −1 |
# | vertical (expiry) | $t = t_1$ | $\operatorname{sign}(r_{t_0,t_1})$ |
#
# **Meta-labelling.** When a primary model already picks the side, relabel each event as 1 if that bet made money, else 0.
# A secondary model then learns *when to trust the primary*, which sets the bet **size** (and whether to bet at all).

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

from afml import bars, cv, data, features, filters, labeling
from afml.lab import check, setup

setup()
trades = data.load_trades()
db = bars.dollar_bars(trades, trades["dollar"].sum() / 6000)
close = db["close"]
vol = labeling.ewm_vol(close, span=100)

# %% [markdown]
# ## 1 · Fixed-horizon labels drift with the regime

# %%
tau = vol.median()
fh = labeling.fixed_horizon_labels(close, h=20, tau=tau)
mix = fh.groupby(fh.index.floor("1D")).value_counts(normalize=True).unstack().fillna(0)
mix.plot.area(title=f"fixed-horizon label mix per day (τ = {tau:.4f})", color=["crimson", "0.8", "seagreen"])
plt.legend(title="label", loc="upper left")

# %% [markdown]
# In quiet weeks, most labels are 0. In the pump, almost none are. A model trained on this learns the volatility regime, not a signal.
#
# ## 2 · Triple-barrier labels

# %%
side = filters.cusum_filter(close, 1.5 * vol, return_side=True)   # events + primary side (from 02)
t1 = labeling.vertical_barrier(side.index, close, n_bars=20)
tb = labeling.triple_barrier(close, side.index, target=vol, t1=t1, pt_sl=(1, 1))
print(f"{len(tb)} events")
pd.crosstab(tb["barrier"], tb["label"], margins=True)

# %%
ev = tb.index[len(tb) // 2]
i0, i1 = close.index.get_loc(ev), close.index.get_loc(t1[ev])
path = close.iloc[max(i0 - 10, 0): i1 + 5]
fig, ax = plt.subplots()
path.plot(ax=ax, color="0.3", marker=".", title=f"one event: touched '{tb.loc[ev, 'barrier']}' → label {tb.loc[ev, 'label']:+d}")
p0, s = close.iloc[i0], vol[ev]
ax.hlines([p0 * (1 + s), p0 * (1 - s)], ev, t1[ev], colors=["seagreen", "crimson"], linestyles="--")
ax.axvline(ev, color="0.6"); ax.axvline(t1[ev], color="0.6", ls=":")
ax.axvline(tb.loc[ev, "t1"], color="orange", lw=2, label="first touch"); ax.legend()

# %% [markdown]
# ### ✏️ Your turn: triple barrier
# Implement `my_triple_barrier(close, t_events, target, t1, pt_sl)` with no `side`. It must return a frame indexed by event
# start with columns `t1` (first touch), `ret`, `barrier` (`'pt'`, `'sl'` or `'t1'`) and `label`.
# Hint: for each event, slice the path from $t_0$ to $t_1$ and use `np.argmax` on a boolean array to find the first touch.

# %%
def my_triple_barrier(close, t_events, target, t1, pt_sl=(1.0, 1.0)) -> pd.DataFrame:
    raise NotImplementedError  # ✏️ your code here


check(my_triple_barrier, labeling.triple_barrier, close, side.index[:200], vol, t1, (1.0, 1.0))

# %% [markdown]
# ## 3 · Meta-labelling the CUSUM breakout
#
# **Primary model:** bet in the direction the CUSUM filter broke. It has high recall (it bets on every event), and
# its precision is the share of meta-labels equal to 1.
# **Secondary model:** a random forest on trailing bar features predicts whether the primary bet will pay.
# It is scored with **purged** cross-validation (notebook 07 explains why).

# %%
meta = labeling.triple_barrier(close, side.index, vol, t1, pt_sl=(1, 1), side=side)
X = features.bar_features(db).reindex(meta.index).assign(side=meta["side"])
ok = X.notna().all(axis=1)
X, y, t1_meta = X[ok], meta.loc[ok, "label"], meta.loc[ok, "t1"]
print(f"primary precision (share of profitable bets): {y.mean():.3f} over {len(y)} bets")

rf = RandomForestClassifier(n_estimators=300, max_features=1, min_weight_fraction_leaf=0.05,
                            class_weight="balanced_subsample", n_jobs=-1, random_state=0)
pkf = cv.PurgedKFold(n_splits=5, t1=t1_meta, embargo_pct=0.01)
proba = pd.Series(np.nan, index=y.index)
for train, test in pkf.split(X):
    proba.iloc[test] = rf.fit(X.iloc[train], y.iloc[train]).predict_proba(X.iloc[test])[:, 1]
print(classification_report(y, proba > 0.5, digits=3))

# %%
thresholds = np.linspace(0.4, 0.6, 21)
taken = [(proba > q).mean() for q in thresholds]
prec = [y[proba > q].mean() if (proba > q).any() else np.nan for q in thresholds]
fig, ax = plt.subplots()
ax.plot(thresholds, prec, marker=".", label="precision of bets taken")
ax.axhline(y.mean(), color="0.5", ls="--", label="primary alone")
ax2 = ax.twinx(); ax2.plot(thresholds, taken, color="orange", label="share of bets taken"); ax2.set_ylim(0, 1)
ax.set_xlabel("secondary-model threshold"); ax.legend(loc="upper left"); ax2.legend(loc="upper right")

# %% [markdown]
# **Be honest about this result.** On this data the secondary model barely beats a coin flip, and precision hardly
# rises as it filters more bets. That is the normal outcome for naive features on a liquid market, and the right
# reaction is to improve the features (notebooks 05, 08, 17–19), not to tune until it looks good (notebook 11).
#
# ## Exercises
# 1. **Asymmetric barriers.** Try `pt_sl=(2, 1)` and `(1, 2)`. How does the label mix change, and what does each say about the strategy you are labelling?
# 2. **Mean-reversion primary.** Flip the side (`-side`). Is the primary precision the mirror image? Why not exactly?
# 3. **Drop rare labels.** With `pt_sl=(3, 3)` most events hit the vertical barrier. Use `labeling.drop_rare_labels` and discuss what you lose.
# 4. **Fixed versus triple barrier on the same events.** Train the same model on both label sets and compare purged CV log-loss.
