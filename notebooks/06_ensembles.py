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
# # 06 · Ensembles: why random forests overfit finance, and three fixes
#
# **AFML chapter 6.** The mean squared error of a prediction splits into bias² + variance + noise.
# Bagging averages $N$ models fit on bootstrap samples. With average pairwise correlation $\bar\rho$ between their
# predictions, each with variance $\bar\sigma^2$, the ensemble's variance is
#
# $$\mathbb{V}\Big[\frac1N\sum_i \varphi_i\Big] = \bar\sigma^2\Big(\bar\rho + \frac{1-\bar\rho}{N}\Big).$$
#
# Bagging only helps when $\bar\rho < 1$. With overlapping labels, bootstrap samples are near-copies of each other, so $\bar\rho \to 1$.
# The **out-of-bag (OOB) score** is also contaminated: an "unseen" row shares its label's returns with rows the tree did see.
#
# AFML's remedies for a random forest:
# 1. `max_features` small, to force diversity between trees;
# 2. bagged decision trees with `max_samples` = **average uniqueness**;
# 3. a random forest whose bootstrap respects uniqueness (here approximated by option 2 with `max_features=1`).

# %%
# %matplotlib inline
import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from afml import bars, cv, data, features, labeling, weights
from afml.lab import setup

setup()
trades = data.load_trades()
db = bars.dollar_bars(trades, trades["dollar"].sum() / 6000)
close = db["close"]

# %% [markdown]
# A deliberately leaky set-up: a label at every other bar, each spanning the next 50 bars.

# %%
t1 = labeling.vertical_barrier(close.index[::2], close, n_bars=50).dropna()
ret = close.reindex(t1.to_numpy()).to_numpy() / close.reindex(t1.index).to_numpy() - 1
y = pd.Series(np.sign(ret), index=t1.index)
X = features.bar_features(db).reindex(t1.index)
ok = X.notna().all(axis=1) & (y != 0)
X, y, t1 = X[ok], y[ok], t1[ok]
u_bar = weights.average_uniqueness(close.index, t1).mean()
print(f"{len(y):,} labels, average uniqueness {u_bar:.3f}: about {u_bar * len(y):.0f} labels' worth of information")

# %%
models = {
    "RF default": RandomForestClassifier(300, oob_score=True, n_jobs=-1, random_state=0),
    "RF max_features=1": RandomForestClassifier(300, max_features=1, oob_score=True, n_jobs=-1, random_state=0),
    "Bagged trees, max_samples=ū": BaggingClassifier(DecisionTreeClassifier(), n_estimators=300, max_samples=u_bar,
                                                     oob_score=True, n_jobs=-1, random_state=0),
    "Bagged trees, max_samples=ū, max_features=1": BaggingClassifier(
        DecisionTreeClassifier(max_features=1, min_weight_fraction_leaf=0.05), n_estimators=300,
        max_samples=u_bar, oob_score=True, n_jobs=-1, random_state=0),
}
pkf = cv.PurgedKFold(5, t1, embargo_pct=0.02)
rows = {}
for name, m in models.items():
    m.fit(X, y)
    rows[name] = {"OOB accuracy": m.oob_score_,
                  "purged CV accuracy": cv.cv_score(m, X, y, pkf, scoring="accuracy").mean(),
                  "purged CV neg log-loss": cv.cv_score(m, X, y, pkf).mean()}
res = pd.DataFrame(rows).T
res

# %%
ax = res[["OOB accuracy", "purged CV accuracy"]].plot.barh(title="what the model claims (OOB) vs what it delivers (purged CV)")
ax.axvline(max(y.mean(), 1 - y.mean()), color="crimson", ls="--", label="majority class")
ax.legend(loc="lower right")

# %% [markdown]
# Read the table:
# * **OOB accuracy is inflated** for the default forest. Its out-of-bag rows overlap in time with in-bag rows.
# * Shrinking `max_samples` to $\bar u$ makes each tree see about as many rows as there are independent labels.
#   The OOB estimate moves toward the purged-CV truth, and the trees decorrelate.
# * None of these models has much edge out of sample. The fixes are about *knowing that*, not about creating alpha.
#
# ## Exercises
# 1. **Measure $\bar\rho$.** Compute the average pairwise correlation of the individual trees' out-of-sample predictions for each ensemble.
# 2. **Boosting.** Add `HistGradientBoostingClassifier`. AFML argues boosting is riskier with noisy labels. Does purged CV agree?
# 3. **PCA rotation.** AFML suggests fitting on PCA-rotated features to help axis-aligned trees. Try it.
# 4. **Event-sampled labels.** Rerun the table on the CUSUM / triple-barrier labels from notebook 03 (ū ≈ 0.8). How much does the OOB gap shrink?
