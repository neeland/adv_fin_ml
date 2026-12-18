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
# **AFML chapter 6 (Ensemble methods: bagging with correlated learners and OOB inflation)**
#
# ## 1 · Introduction
# Bagging (Bootstrap Aggregating) is designed to slash the variance of high-variance base learners such as deep
# decision trees. Yet AFML Chapter 6 warns that a **default random forest** applied to overlapping financial labels
# quietly fails on two fronts: its trees become **highly correlated** (because overlapping labels put near-identical
# stretches into every bootstrap bag), and its **out-of-bag (OOB) accuracy** becomes severely **inflated** (because an
# "unseen" out-of-bag row shares its 50-bar return window with neighbouring in-bag rows).
#
# This notebook runs a controlled 4-model experiment on deliberately overlapping 50-bar DOGE/USDT labels: **Section 2**
# derives the correlated-bagging variance identity step by step; **Section 3** defines our hypotheses and research
# questions; **Section 4** lays out AFML's three random-forest remedies; **Section 5** constructs the leaky dataset
# and asks for a prediction; **Section 6** compares OOB claims against purged-CV reality; **Section 7** sets follow-up
# ensemble exercises.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Snippets 6.1–6.2 · Audible PDF pp. 56–61).** Companion slides:
# > [ORIE 5256 Lecture 4/10 — Modelling](https://ssrn.com/abstract=3257420) ·
# > [*Three Machine Learning Solutions to the Bias-Variance Dilemma* (2020)](https://ssrn.com/abstract=3588594).
#
# ## 2 · Background
# Decomposing prediction mean-squared error into $\text{bias}^2 + \text{variance} + \text{irreducible noise}$,
# bagging averages $N$ base estimators $\varphi_1, \dots, \varphi_N$ each having prediction variance $\bar\sigma^2$ and
# average pairwise correlation $\bar\rho$:
#
# 1. **Variance of the average:**
#
# $$\mathbb{V}\!\left[\frac{1}{N}\sum_{i=1}^{N}\varphi_i\right] = \frac{1}{N^2}\left(\sum_{i=1}^{N}\mathbb{V}[\varphi_i] + \sum_{i \neq j}\operatorname{Cov}(\varphi_i, \varphi_j)\right). \tag{2.1}$$
#
# 2. **Substitute $\mathbb{V}[\varphi_i] = \bar\sigma^2$ and $\operatorname{Cov}(\varphi_i, \varphi_j) = \bar\rho\,\bar\sigma^2$**
#    across $N$ diagonal and $N(N-1)$ off-diagonal terms:
#
# $$\mathbb{V}\!\left[\frac{1}{N}\sum_{i=1}^{N}\varphi_i\right] = \bar\sigma^2\!\left(\bar\rho + \frac{1 - \bar\rho}{N}\right). \tag{2.2}$$
#
# 3. **Large-ensemble limit ($N \to \infty$):** variance floors out at $\bar\rho\,\bar\sigma^2$. Adding more trees
#    cannot reduce variance if overlapping labels push $\bar\rho \to 1$.
#
# > **A note on OOB leakage.** In i.i.d. data, rows excluded from a tree's bootstrap draw (~37% of rows) form a free
# > validation set. When consecutive rows share 48 of 50 bars, an "out-of-bag" row is practically a duplicate of an
# > in-bag neighbour — so OOB accuracy measures **memorisation**, not generalisation.
#
# | Model configuration | Feature subsampling | Bag size (`max_samples`) | Leaf regularisation | Role in experiment |
# |---|---|---|---|---|
# | **RF default** | $\sqrt{p}$ | $1.0\,N$ | Unrestricted | Baseline showing OOB inflation |
# | **RF `max_features=1`** | $1$ | $1.0\,N$ | Unrestricted | Remedy 1: force split diversity |
# | **Bagged trees, `max_samples=ū`** | All $p$ | $\bar u\,N$ | Unrestricted | Remedy 2: cap draws at unique info |
# | **Bagged trees, `max_samples=ū`, `max_features=1`** | $1$ | $\bar u\,N$ | `min_weight_fraction_leaf=0.05` | Remedy 3: combined uniqueness + diversity |
#
# ## 3 · Hypotheses and research questions
# ### 3.1 Hypotheses
# * **H1.** On densely overlapping 50-bar labels ($\bar u \ll 1$), a default random forest reports an OOB accuracy far
#   above its true out-of-sample accuracy measured by purged 5-fold CV.
# * **H2.** Restricting `max_samples = u_bar` (matching Chapter 4's average uniqueness) and regularising tree diversity
#   shrinks the OOB-versus-purged-CV gap, bringing internal diagnostics back into agreement with out-of-sample reality.
#
# ### 3.2 Research questions
# * **RQ 3.1** How large is the gap between reported `OOB accuracy` and `purged CV accuracy` for a default random
#   forest on 50-bar labels sampled every 2 bars?
# * **RQ 3.2** How do AFML's three remedies (`max_features=1`, `max_samples=u_bar`, and combined leaf regularisation)
#   affect both OOB calibration and true out-of-sample purged-CV accuracy and log-loss?
#
# **Falsification criteria:** **H1** is falsified if the default RF's OOB accuracy sits close to its purged-CV accuracy.
# **H2** is falsified if setting `max_samples = u_bar` fails to narrow the OOB-minus-purged-CV gap relative to the
# default RF.
#
# ## 4 · Proposed method
# ```text
# Algorithm 1 · Uniqueness-aware bagged ensemble (AFML 6.5)
# 1. Compute average uniqueness u_bar = mean(average_uniqueness(close.index, t1)) in (0, 1].
# 2. Construct BaggingClassifier around DecisionTreeClassifier(max_features=1, min_weight_fraction_leaf=0.05)
#    with max_samples = u_bar so each tree sees roughly one effective independent sample.
# 3. Evaluate every candidate ensemble using BOTH internal OOB accuracy and external PurgedKFold(5, t1, embargo=2%).
# ```
#
# ## 5 · Experimental method
# ### 5.1 Deliberately overlapping dataset
# We construct 6,000 dollar bars and place a **50-bar directional label on every second bar** (`close.index[::2]`),
# intentionally creating heavy overlap ($\bar u \ll 1$) so the OOB pathology is clearly visible.

# %%
# %matplotlib inline
import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from afml import bars, cv, data, features, labeling, weights
from afml.lab import compare_prediction, setup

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
u_bar = weights.average_uniqueness(close.index, t1).mean()
print(f"{len(y):,} labels, average uniqueness {u_bar:.3f}: about {u_bar * len(y):.0f} labels' worth of information")

# %% [markdown]
# ### 5.2 🧭 Predict first
# Fit `RandomForestClassifier(300, oob_score=True)` on these heavily overlapping 50-bar labels. By how many **percentage
# points** will its reported `OOB accuracy` overshoot its honest `purged CV accuracy`?

# %%
my_prediction = None  # ✏️ e.g. 5

# %% [markdown]
# ## 6 · Findings and discussion
# ### 6.1 Interpreting results
# Compare the two bars for each model side by side against the dashed crimson majority-class baseline: a wide gap
# between `OOB accuracy` and `purged CV accuracy` diagnoses overlap memorisation, while `purged CV neg log-loss`
# (closer to `0`, or above `-ln(2) ≈ -0.693`) measures probability calibration.
#
# ### 6.2 Default random-forest OOB accuracy is heavily inflated; `max_samples = u_bar` narrows the gap
# > *RQ 3.1 How large is the gap between reported `OOB accuracy` and `purged CV accuracy` for a default random forest?*
# > *RQ 3.2 How do AFML's three remedies affect OOB calibration and true purged-CV performance?*

# %%
models = {
    "RF default": RandomForestClassifier(300, oob_score=True, n_jobs=-1, random_state=0),
    "RF max_features=1": RandomForestClassifier(300, max_features=1, oob_score=True, n_jobs=-1, random_state=0),
    "Bagged trees, max_samples=ū": BaggingClassifier(
        DecisionTreeClassifier(), n_estimators=300, max_samples=u_bar, oob_score=True, n_jobs=-1, random_state=0
    ),
    "Bagged trees, max_samples=ū, max_features=1": BaggingClassifier(
        DecisionTreeClassifier(max_features=1, min_weight_fraction_leaf=0.05),
        n_estimators=300, max_samples=u_bar, oob_score=True, n_jobs=-1, random_state=0,
    ),
}
pkf = cv.PurgedKFold(5, t1, embargo_pct=0.02)
rows = {}
for name, m in models.items():
    m.fit(X, y)
    rows[name] = {
        "OOB accuracy": m.oob_score_,
        "purged CV accuracy": cv.cv_score(m, X, y, pkf, scoring="accuracy").mean(),
        "purged CV neg log-loss": cv.cv_score(m, X, y, pkf).mean(),
    }
res = pd.DataFrame(rows).T
res["OOB − purged gap"] = res["OOB accuracy"] - res["purged CV accuracy"]
compare_prediction(my_prediction, 100 * res.loc["RF default", "OOB − purged gap"], " pp")
display(res.round(4))

ax = res[["OOB accuracy", "purged CV accuracy"]].plot.barh(
    title="what the model claims (OOB) vs what it delivers (purged CV)"
)
ax.axvline(max(y.mean(), 1 - y.mean()), color="crimson", ls="--", label="majority class")
ax.legend(loc="lower right")

# %% [markdown]
# **Honest discussion and nuance:**
# * **Severe OOB inflation:** the default forest reports an eye-catching OOB score far above the majority class, yet
#   collapses once evaluated under purged CV. Its OOB rows overlapped heavily in time with in-bag training rows.
# * **Effect of `max_samples = u_bar`:** capping each tree's bootstrap draw at $\bar u$ drastically shrinks the
#   `OOB − purged gap` and improves `purged CV neg log-loss` (reducing overconfident wrong probabilities), because each
#   tree now trains on roughly the true number of independent labels.
# * **No manufactured alpha:** notice that *none* of the four ensembles achieves strong out-of-sample accuracy over the
#   majority baseline on basic bar features. AFML's Chapter 6 remedies are about **honest variance control and honest
#   diagnostics**, not about conjuring alpha out of uninformative features.
#
# ### 6.3 Summary of findings
#
# | Research question | Evidence in Section 6 outputs | Verdict |
# |---|---|---|
# | **RQ 3.1** Default RF OOB inflation | Large positive `OOB − purged gap` for `RF default` on 50-bar overlapping labels | **Supported (H1)** |
# | **RQ 3.2** Effect of `max_samples = u_bar` & regularisation | Shrinks `OOB − purged gap` sharply and improves purged log-loss without inventing alpha | **Supported (H2)** |
#
# * **6.2** Overlapping labels turn standard OOB scores into a mirage of skill (**RQ 3.1**), and scaling
#   `max_samples` to average uniqueness $\bar u$ plus regularising leaves pulls OOB estimates back toward purged-CV
#   reality (**RQ 3.2**).
#
# ## 7 · Future research and exercises
# 1. **Measure $\bar\rho$ directly.** Extract individual tree out-of-sample probability predictions across the 300
#    estimators in each ensemble and compute their mean pairwise correlation $\bar\rho$ from equation (2.2).
# 2. **Boosting under noise.** Add `HistGradientBoostingClassifier` to `models`. AFML argues boosting overfits noisy
#    financial labels more severely than bagging — does purged-CV log-loss agree?
# 3. **PCA feature rotation.** AFML Chapter 6 suggests orthogonalising features via PCA so axis-aligned tree splits
#    capture diagonal boundaries. Fit PCA strictly inside each purged training fold and re-score.
# 4. **Event-sampled labels.** Repeat the table on the sparse CUSUM triple-barrier labels from notebook `03_labelling`
#    (where $\bar u$ is much higher). How much smaller is the default RF's OOB inflation?
