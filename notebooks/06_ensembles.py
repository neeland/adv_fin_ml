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
# **AFML Chapter 6 (§6.1–6.7: Bias–variance–noise, correlated bagging, Condorcet accuracy, RF remedies, bagging vs. boosting, and scalability)**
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
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Ch. 6, §6.1–6.7, Snippets 6.1–6.2 · Audible PDF pp. 56–61).** Companion slides:
# > [ORIE 5256 Lecture 4/10 — Modelling](https://ssrn.com/abstract=3257420) ·
# > [*Three Machine Learning Solutions to the Bias-Variance Dilemma* (2020)](https://ssrn.com/abstract=3588594) ·
# > YouTube: [*Robust Cross-Section Studies in the Presence of Outliers: OLS vs. RANSAC*](https://youtu.be/vCsGzS9k0HI) ·
# > [*Three Quant Lessons from COVID-19*](https://youtu.be/zQ_rL6DjWEU).
#
# ## 2 · Background
# AFML §6.2 decomposes expected squared prediction error for $y = f(\mathbf{x}) + \varepsilon$
# ($\mathbb{E}[\varepsilon] = 0$, $\mathbb{V}[\varepsilon] = \sigma_\varepsilon^2$) into **three sources of error** —
# squared bias, estimator variance, and irreducible noise:
#
# $$\mathbb{E}\!\left[\bigl(y - \hat f(\mathbf{x})\bigr)^2\right]
#   = \underbrace{\bigl(\mathbb{E}[\hat f(\mathbf{x})] - f(\mathbf{x})\bigr)^2}_{\text{Bias}^2}
#   + \underbrace{\mathbb{E}\!\left[\bigl(\hat f(\mathbf{x}) - \mathbb{E}[\hat f(\mathbf{x})]\bigr)^2\right]}_{\text{Variance}}
#   + \underbrace{\sigma_\varepsilon^2}_{\text{Noise}}. \tag{2.1}$$
#
# Bagging averages $N$ base estimators $\varphi_1, \dots, \varphi_N$ each having common prediction variance
# $\mathbb{V}[\varphi_i] = \bar\sigma^2$ and average pairwise correlation
# $\operatorname{Corr}(\varphi_i, \varphi_j) = \bar\rho$ ($i \neq j$). We derive the **correlated-bagging variance
# floor** (§6.3.1, Fig. 6.1) by expanding the variance of the sample mean into diagonal and off-diagonal terms in
# (2.2a), substituting $\operatorname{Cov}(\varphi_i, \varphi_j) = \bar\rho\,\bar\sigma^2$ across the $N$ diagonal and
# $N(N - 1)$ off-diagonal pairs in (2.2b), and simplifying in (2.2c)–(2.2d):
#
# $$\begin{aligned}
# \mathbb{V}\!\left[\frac{1}{N}\sum_{i=1}^{N}\varphi_i\right]
#   &= \frac{1}{N^2}\left(\sum_{i=1}^{N}\mathbb{V}[\varphi_i] + \sum_{i \neq j}\operatorname{Cov}(\varphi_i, \varphi_j)\right) \tag{2.2a} \\
#   &= \frac{1}{N^2}\Bigl(N\,\bar\sigma^2 + N(N - 1)\,\bar\rho\,\bar\sigma^2\Bigr) \tag{2.2b} \\
#   &= \bar\sigma^2\!\left(\bar\rho + \frac{1 - \bar\rho}{N}\right) \tag{2.2c} \\
#   &\xrightarrow{N \to \infty} \bar\rho\,\bar\sigma^2. \tag{2.2d}
# \end{aligned}$$
#
# Equation (2.2d) reveals the fundamental limit of bagging in finance: adding more trees *cannot* push ensemble
# variance below $\bar\rho\,\bar\sigma^2$, so when overlapping labels drive $\bar\rho \to 1$, bagging stops reducing
# variance altogether (§6.3.3).
#
# Complementarily, **Condorcet's Jury Theorem** (§6.3.2, Snippet 6.1) analyses $N$ *independent* $k$-class classifiers
# voting by plurality with individual accuracy $p$. Writing $X \sim \operatorname{Binomial}(N, p)$ for the number of
# correct votes, the probability of exceeding the necessary plurality threshold $N/k$ is:
#
# $$\mathbb{P}\!\left[X > \frac{N}{k}\right] = 1 - \sum_{i=0}^{\lfloor N/k \rfloor}\binom{N}{i}\, p^i (1 - p)^{N - i}. \tag{2.3}$$
#
# Whenever $p > 1/k$ and $N > p(1 - p)(p - 1/k)^{-2}$, ensemble accuracy beats individual accuracy $p$; if $p < 1/k$,
# bagging cannot rescue biased weak learners — confirming bagging targets **variance**, never bias.
#
# > **A note on OOB leakage and RF overfitting (AFML §6.3.3–6.4, Snippet 6.2).** Because default random forests draw
# > bootstrap bags of size $1.0\,N$, overlapping labels put near-identical copies in both in-bag and out-of-bag sets
# > (~37% excluded rows). Trees collapse into copies of one overfit tree ($\bar\rho \approx 1$) and OOB accuracy
# > measures **memorisation**, not generalisation. AFML §6.4 recommends five fixes: lowering `max_features`, early
# > stopping via `min_weight_fraction_leaf` (e.g. `0.05`), capping bag draws to `max_samples = u_bar` inside
# > `BaggingClassifier` (around `DecisionTreeClassifier` or `RandomForestClassifier(n_estimators=1, bootstrap=False)`),
# > using sequential bootstrap (Ch. 4), and **PCA-rotating features** so axis-aligned splits align with variance axes.
# > *(Also note AFML §6.3 flags `scikit-learn` issue `#8933` when OOB labels are non-sequential integers.)*
#
# > **A note on bagging vs. boosting and scalability in finance (AFML §6.5–6.7).** Boosting (AdaBoost/GBDT) fits
# > sequentially and up-weights misclassified points — cutting both bias and variance, but chasing noisy/mislabeled
# > financial outliers into severe overfitting. Because finance's low signal-to-noise ratio makes **variance
# > (overfitting)** far deadlier than bias (underfitting), AFML generally favours **bagging** over boosting — and
# > §6.7 notes bagging also scales slow learners (like SVMs on $10^6$ rows) via parallel small bags with tight early
# > stopping (`max_iter`, `tol`).
#
# | Model configuration (AFML §6.4, Snippet 6.2) | Feature subsampling | Bag size (`max_samples`) | Leaf regularisation | Role in experiment |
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

gap = bars.spans_silence(db)  # bars whose return covers more than 1h without a trade
t1 = labeling.vertical_barrier(close.index[::2], close, n_bars=50).dropna()
t1 = t1[~labeling.crosses(t1, gap)]  # a label across missing data records a jump nobody could trade
ret = close.reindex(t1.to_numpy()).to_numpy() / close.reindex(t1.index).to_numpy() - 1
y = pd.Series(np.sign(ret), index=t1.index)
X = features.bar_features(db, skip=gap).reindex(t1.index)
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
# 1. **Measure $\bar\rho$ & Condorcet curve directly (AFML §6.3.1–6.3.2, Snippet 6.1).** Extract individual tree
#    out-of-sample probabilities across the 300 estimators in each ensemble and compute their mean pairwise correlation
#    $\bar\rho$ (eq. 2.2), then plot Condorcet bagging accuracy (eq. 2.3) for $p = 0.52, k = 2$ as $N$ grows from $1$
#    to $1{,}000$.
# 2. **Sampling with vs. without replacement & RF replication (AFML Ex 6.1, Ex 6.3).** Test `bootstrap=False` inside
#    `BaggingClassifier` (`max_samples=u_bar`) and configure `BaggingClassifier(RandomForestClassifier(n_estimators=1,
#    bootstrap=False, ...))` (AFML Snippet 6.2 method 3). Compare OOB and purged CV scores.
# 3. **Boosting under noise & tree-count scaling (AFML §6.6, Ex 6.4).** Add `HistGradientBoostingClassifier` to
#    `models` and check whether boosting overfits purged-CV log-loss worse than bagging; also test how small vs. huge
#    `n_estimators` behaves relative to feature count $p$ and observation count $N$.
# 4. **PCA feature rotation & OOB vs. shuffled CV (AFML §6.4, Ex 6.5).** Fit PCA strictly inside each purged training
#    fold so axis-aligned tree splits capture diagonal boundaries, and compare default RF's OOB accuracy directly
#    against shuffled stratified $k$-fold CV (`07_purged_cv`).
# 5. **Event-sampled labels.** Repeat the table on the sparse CUSUM triple-barrier labels from notebook `03_labelling`
#    (where $\bar u$ is several times higher). How much smaller is the default RF's OOB inflation?
