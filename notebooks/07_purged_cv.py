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
# # 07 · Cross-validation in finance: purging and embargo
#
# **AFML chapter 7.** k-fold CV assumes rows are IID. Financial labels overlap in time, so a training label can contain
# the very returns a test label is scored on. The model then "predicts" by remembering. AFML's fix has two parts:
#
# * **Purge.** Drop training label $j$ whenever its span overlaps the test set's span:
#   $[t_{j,0}, t_{j,1}] \cap [\min_{i\in\text{test}} t_{i,0}, \max_{i\in\text{test}} t_{i,1}] \neq \emptyset$.
# * **Embargo.** Also drop training labels that start within a fraction $h$ of the sample *after* each test fold, because
#   trailing features (moving windows) computed after the test period still embed test-period prices.
#
# And never shuffle.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold

from afml import bars, cv, data, features, labeling
from afml.lab import setup

setup()
trades = data.load_trades()
db = bars.dollar_bars(trades, trades["dollar"].sum() / 6000)
close = db["close"]

t1 = labeling.vertical_barrier(close.index[::2], close, n_bars=50).dropna()
ret = close.reindex(t1.to_numpy()).to_numpy() / close.reindex(t1.index).to_numpy() - 1
y = pd.Series(np.sign(ret), index=t1.index)
X = features.bar_features(db).reindex(t1.index)
ok = X.notna().all(axis=1) & (y != 0)
X, y, t1 = X[ok], y[ok], t1[ok]
print(f"{len(y):,} labels, each spanning 50 bars, one every 2 bars")

# %% [markdown]
# ## 1 · The same model, four ways to validate it

# %%
rf = RandomForestClassifier(300, n_jobs=-1, random_state=0)
schemes = {
    "k-fold, shuffled": KFold(5, shuffle=True, random_state=0),
    "k-fold, contiguous": KFold(5),
    "purged": cv.PurgedKFold(5, t1, embargo_pct=0.0),
    "purged + 2% embargo": cv.PurgedKFold(5, t1, embargo_pct=0.02),
}
scores = pd.DataFrame({name: cv.cv_score(rf, X, y, s, scoring="accuracy") for name, s in schemes.items()})
scores.index.name = "fold"
display(scores.T.assign(mean=scores.mean()).round(3))
ax = scores.mean().plot.barh(xerr=scores.std(), title="CV accuracy (mean ± fold std)")
ax.axvline(max(y.mean(), 1 - y.mean()), color="crimson", ls="--")

# %% [markdown]
# Shuffled k-fold reports an edge that the purged schemes, and the market, will not deliver: shuffling puts a
# label's near-duplicate neighbours in the training set. Contiguous folds remove most of that leak. What is left is
# the labels straddling each fold boundary, about one label horizon's worth per fold. Here that is a few percent of
# the training set, so purging moves the score only a little. It matters more as horizons lengthen (exercise 2),
# and it is the only version you can defend.
#
# ## 2 · What purging removes

# %%
fold = 2
train, test = list(schemes["purged + 2% embargo"].split(X))[fold]
plain_train = np.setdiff1d(np.arange(len(y)), test)
purged = np.setdiff1d(plain_train, train)
lo, hi = t1.index[test].min(), t1.iloc[test].max()
emb = purged[t1.index[purged] > hi]
fig, ax = plt.subplots(figsize=(10, 2.2))
pos = np.arange(len(y))
ax.scatter(pos[train], np.zeros(len(train)), s=2, color="steelblue", label="train")
ax.scatter(pos[test], np.zeros(len(test)), s=2, color="orange", label="test")
ax.scatter(np.setdiff1d(purged, emb), np.zeros(len(purged) - len(emb)), s=8, color="crimson", label="purged")
ax.scatter(emb, np.zeros(len(emb)), s=8, color="purple", label="embargoed")
ax.set_yticks([]); ax.set_xlabel("label number"); ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.4))
print(f"fold {fold}: {len(test)} test, {len(train)} train, {len(purged) - len(emb)} purged, {len(emb)} embargoed")

# %% [markdown]
# ### ✏️ Your turn: purged k-fold
# Write a generator `my_purged_splits(t1, n_splits, embargo_pct)` yielding `(train_idx, test_idx)`, with the same
# contiguous test folds as `np.array_split(np.arange(n), n_splits)`. Then compare with the reference.

# %%
def my_purged_splits(t1: pd.Series, n_splits: int = 5, embargo_pct: float = 0.0):
    raise NotImplementedError  # ✏️ your code here
    yield


try:
    ref = list(cv.PurgedKFold(5, t1, 0.02).split(X))
    mine = list(my_purged_splits(t1, 5, 0.02))
    same = all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(mine, ref, strict=True))
    print("✅ splits match" if same else "❌ splits differ")
except NotImplementedError:
    print("⏭️  my_purged_splits: not implemented yet")

# %% [markdown]
# ## Exercises
# 1. **Sweep the embargo.** Plot mean CV accuracy against `embargo_pct` in [0, 0.1]. Where does it flatten out?
# 2. **Label horizon.** Repeat section 1 with `n_bars` in {5, 20, 50, 200}. How does the shuffled-k-fold inflation scale with overlap?
# 3. **Weighted scoring.** Pass `sample_weight=weights.average_uniqueness(...)` to `cv.cv_score`. Why does AFML insist the *score* is weighted too?
# 4. **Hyperparameters (AFML ch. 9).** Wrap `PurgedKFold` in `RandomizedSearchCV` with log-uniform priors, scoring `neg_log_loss`.
