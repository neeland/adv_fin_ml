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
# **AFML Chapter 7 (§7.1–7.5: Why k-fold fails in finance, purging, post-test embargo, `PurgedKFold`, and scikit-learn CV bugs)**
#
# ## 1 · Introduction
# Standard $k$-fold cross-validation assumes rows are independent draws. In financial time series, labels span
# multi-bar intervals $[t_{j,0}, t_{j,1}]$ and features rely on trailing rolling windows. Shuffling rows before
# splitting places near-duplicate overlapping neighbours on both sides of the train/test boundary, letting a tree
# model score high accuracy purely by **memorising the test period**.
#
# AFML Chapter 7 repairs $k$-fold CV with three strict rules: **never shuffle**, **purge** every training label whose
# span overlaps the test fold, and **embargo** training labels immediately following the test fold. This notebook
# benchmarks all four CV variants on the same random forest and overlapping 50-bar DOGE/USDT labels: **Section 2**
# derives the exact purging and embargo set conditions; **Section 3** defines our hypotheses and research questions;
# **Section 4** states the `PurgedKFold` algorithm; **Section 5** builds the dataset, verifies your splitter
# implementation, and prompts a prediction; **Section 6** compares all four CV scores and visualises the excised
# boundary regions; **Section 7** lists follow-up exercises.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Ch. 7, §7.1–7.5, Snippets 7.1–7.4 · Audible PDF pp. 62–67).** Companion slides:
# > [ORIE 5256 Lecture 4/10 — Modelling](https://ssrn.com/abstract=3257420) ·
# > [*Overfitting: Causes and Solutions* (2020)](https://ssrn.com/abstract=3544431) ·
# > Paper: [*The Three Types of Backtests* (JPM 2024)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4897573).
#
# ## 2 · Background
# AFML §7.2–7.3 distinguishes two distinct reasons standard $k$-fold cross-validation breaks down in finance:
# (1) **train/test leakage** (addressed in Chapter 7), where *jointly* correlated features ($X_t \approx X_{t+1}$) and
# overlapping labels ($Y_t \approx Y_{t+1}$) let a classifier memorise test outcomes even from completely irrelevant
# features (notice that overlapping features alone do *not* leak if labels are independent); and (2) **multiple testing
# / selection bias** from reusing the same test folds repeatedly across trials (addressed in Chapters 11–14).
#
# Partition the chronologically ordered observations $0, \dots, N-1$ into $K$ contiguous test folds. For a test fold
# $\mathcal{I}_{\text{test}}$ spanning $[t_{\text{lo}}, t_{\text{hi}}]$, where
# $t_{\text{lo}} = \min_{i \in \mathcal{I}_{\text{test}}} t_{i,0}$ and
# $t_{\text{hi}} = \max_{i \in \mathcal{I}_{\text{test}}} t_{i,1}$:
#
# 1. **Purge condition (§7.4.1, Snippet 7.1):** drop candidate training observation $j \notin \mathcal{I}_{\text{test}}$
#    whenever its closed label span intersects the test span — covering all three overlap geometries (train starts
#    inside test, train ends inside test, or train envelops test):
#
# $$[t_{j,0},\; t_{j,1}] \cap [t_{\text{lo}},\; t_{\text{hi}}] \neq \emptyset \;\Longleftrightarrow\; (t_{j,0} \le t_{\text{hi}}) \;\land\; (t_{j,1} \ge t_{\text{lo}}). \tag{2.1}$$
#
# 2. **Embargo condition (§7.4.2, Snippet 7.2):** let $m = \lfloor h \cdot N \rfloor$ be the embargo length for fraction
#    $h$ (typically $h \approx 1\%$–$2\%$). Extend the test span rightward to $t_{\text{embargo}}$ and drop any post-test
#    training observation $j$ starting inside $[t_{\text{hi}}, t_{\text{embargo}}]$, because trailing rolling features
#    computed right after the test fold still contain test-period prices.
#
# > **A note on why embargo is asymmetric (after test, not before) and the $k \to T$ leakage test (AFML §7.4.1–7.4.2).**
# > A training observation strictly *before* the test fold whose label ends before $t_{\text{lo}}$ uses only pre-test
# > prices in both its features and its label. A training observation starting right *after* $t_{\text{hi}}$ has a clean
# > label, but its trailing moving-window features still look back into the test period — hence the post-test embargo.
# > As a practical diagnostic, AFML notes that under unresolved leakage, CV scores rise endlessly as $k \to T$ (more
# > leaky boundaries); with adequate purging + embargo, score rises with $k$ then **plateaus** past some $k^*$.
#
# > **A note on two scikit-learn CV bugs documented in AFML §7.5 (Snippet 7.4 `cvScore`).** Never pass `PurgedKFold`
# > blindly into `sklearn.model_selection.cross_val_score`:
# > 1. `scikit-learn/issues/9144`: `cross_val_score` forwards `sample_weight` to `.fit()`, but silently **drops**
# >    `sample_weight` when computing the test-fold metric (`log_loss`, `accuracy_score`), corrupting weighted CV.
# > 2. `scikit-learn/issues/6231`: `log_loss` crashes whenever a test fold omits a rare class unless `labels=clf.classes_`
# >    is passed explicitly. `afml.cv.cv_score` fixes both.
#
# | CV scheme (AFML Ch. 7) | Shuffled? | Purges overlapping spans? | Post-test embargo? | Leakage risk |
# |---|---|---|---|---|
# | **`k-fold, shuffled` (§7.3)** | Yes | No | No | Severe — overlapping neighbours sit in both train & test |
# | **`k-fold, contiguous`** | No | No | No | Boundary leakage across fold edges |
# | **`purged` (§7.4.1)** | No | Yes (eq. 2.1) | No | Label overlap removed; trailing-feature boundary leak remains |
# | **`purged + 2% embargo` (§7.4.2–7.4.3)** | No | Yes (eq. 2.1) | Yes ($2\%$) | Defensible leakage-controlled CV |
#
# ## 3 · Hypotheses and research questions
# ### 3.1 Hypotheses
# * **H1.** Shuffled 5-fold CV massively overstates out-of-sample accuracy on overlapping 50-bar labels relative to
#   chronological purged-and-embargoed CV.
# * **H2.** Moving from contiguous $k$-fold to purged + embargoed CV removes a clean, bounded slice of overlapping and
#   post-test boundary rows, producing a smaller incremental score adjustment at moderate horizons that remains
#   essential for methodological validity.
#
# ### 3.2 Research questions
# * **RQ 3.1** By how much does `k-fold, shuffled` inflate CV accuracy over `purged + 2% embargo`, and how close is
#   `k-fold, contiguous` to `purged + 2% embargo` at a 50-bar horizon?
# * **RQ 3.2** Exactly how many observations are purged versus embargoed around an interior test fold, and where do
#   they sit along the timeline?
#
# **Falsification criteria:** **H1** is falsified if `k-fold, shuffled` agrees closely with `purged + 2% embargo`.
#
# ## 4 · Proposed method
# ```text
# Algorithm 1 · PurgedKFold with embargo (AFML 7.4, afml.cv.PurgedKFold)
# Input: label end times t1 (indexed by start times t0), n_splits K, embargo_pct h
# 1. Split indices 0..N-1 into K contiguous folds via np.array_split(np.arange(N), K).
# 2. Compute embargo count m = int(N * h).
# 3. For each test fold test_idx:
#      t_lo = t0[test_idx].min();  t_hi = t1.iloc[test_idx].max()
#      Purge:   drop every j whose life [t0[j], t1[j]] touches [t_lo, t_hi]  (this includes the test rows).
#      Embargo: also drop the first m rows that start after t_hi, so it begins where the purge ends.
#      Yield (remaining train_idx, test_idx).
# ```
#
# ## 5 · Experimental method
# ### 5.1 Overlapping 50-bar dataset
# We use the exact same 6,000 dollar bars and 50-bar labels every 2 bars as notebook `06_ensembles`, evaluated with one
# fixed `RandomForestClassifier(300, random_state=0)`.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold

from afml import bars, cv, data, features, labeling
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
print(f"{len(y):,} labels, each spanning 50 bars, one every 2 bars")

# %% [markdown]
# ### 5.2 ✏️ Your turn: purged k-fold splitter
# Implement a generator `my_purged_splits(t1, n_splits, embargo_pct)` following Algorithm 1, yielding `(train_idx, test_idx)`
# with the same contiguous test folds as `np.array_split(np.arange(n), n_splits)`. Compare against `cv.PurgedKFold`.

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
# ### 5.3 🧭 Predict first
# On these 50-bar overlapping labels, by how many **percentage points** will `k-fold, shuffled` accuracy overshoot
# `purged + 2% embargo` accuracy for the exact same random forest?

# %%
my_prediction = None  # ✏️ e.g. 10

# %% [markdown]
# ## 6 · Findings and discussion
# ### 6.1 Interpreting results
# Every row of the table evaluates the **identical** random forest on the **identical** feature matrix `X` and labels
# `y` — only the validation split changes. Any accuracy gap is pure **leakage illusion**.
#
# ### 6.2 Shuffled k-fold manufactures a huge mirage of accuracy; contiguous folds remove most of it
# > *RQ 3.1 By how much does `k-fold, shuffled` inflate CV accuracy over `purged + 2% embargo`, and how close is
# > `k-fold, contiguous` to `purged + 2% embargo` at a 50-bar horizon?*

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
compare_prediction(my_prediction, 100 * (scores["k-fold, shuffled"].mean() - scores["purged + 2% embargo"].mean()), " pp")
display(scores.T.assign(mean=scores.mean()).round(3))
ax = scores.mean().plot.barh(xerr=scores.std(), title="CV accuracy (mean ± fold std)")
ax.axvline(max(y.mean(), 1 - y.mean()), color="crimson", ls="--")

# %% [markdown]
# **Candid nuance.** Shuffled $k$-fold reports a dramatic edge that neither the purged schemes nor live trading will
# ever deliver, because shuffling scatters near-duplicate neighbours into both train and test. Switching to contiguous
# folds eliminates the bulk of that leak immediately. At a 50-bar horizon across ~3,000 labels, the boundary strip
# straddling each fold edge is only a few percent of the training set, so purging and embargo shift the mean score
# modestly here — yet that boundary leak grows rapidly at longer horizons (exercise 2), and purged + embargoed CV is
# the only scheme defensible in a research audit.
#
# ### 6.3 Purging excises both fold boundaries; embargo shields the post-test trailing window
# > *RQ 3.2 Exactly how many observations are purged versus embargoed around an interior test fold, and where do they
# > sit along the timeline?*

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
ax.set_yticks([])
ax.set_xlabel("label number")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.4))
print(f"fold {fold}: {len(test)} test, {len(train)} train, {len(purged) - len(emb)} purged, {len(emb)} embargoed")

# %% [markdown]
# The timeline diagram confirms the exact geometry of Algorithm 1: crimson **purged** labels appear immediately
# *before* the test fold (whose forward spans bleed across $t_{\text{lo}}$), while purple **embargoed** labels sit
# strictly *after* $t_{\text{hi}}$ to buffer trailing-feature memory.
#
# ### 6.4 Summary of findings
#
# | Research question | Evidence in Section 6 outputs | Verdict |
# |---|---|---|
# | **RQ 3.1** Shuffled vs purged+embargoed CV inflation | Large accuracy drop from `k-fold, shuffled` to `purged + 2% embargo`; contiguous removes most | **Supported (H1 & H2)** |
# | **RQ 3.2** Geometry of purged & embargoed strips | Fold-2 plot separates pre-test purged spans (crimson) and post-test embargo buffer (purple) | **Supported (H2)** |
#
# * **6.2** Shuffled $k$-fold is fatally broken on overlapping labels; chronological splitting removes most leakage and
#   purging + embargo closes the remaining fold-boundary gaps (**RQ 3.1**).
# * **6.3** Visualising the excluded indices confirms asymmetric protection: purging guards label overlap at entry,
#   while embargo guards trailing-feature overlap after exit (**RQ 3.2**).
#
# ## 7 · Future research and exercises
# 1. **10-fold shuffled vs. purged benchmark & $k \to T$ leakage diagnostic (AFML §7.4.1, Ex 7.1–7.3).** Sweep
#    $K \in \{3, 5, 10, 20, 40\}$ for both `KFold(K, shuffle=False)` and `PurgedKFold(K, t1, embargo_pct=0.02)`. Does
#    unpurged accuracy keep climbing as $K$ grows while purged accuracy plateaus?
# 2. **Embargo sensitivity sweep.** Plot mean `PurgedKFold` accuracy and log-loss against `embargo_pct` in `[0, 0.1]`.
#    Where does the curve flatten out relative to your longest feature look-back window?
# 3. **Scaling with label horizon.** Repeat Section 6.2 with `n_bars` in `{5, 20, 50, 200}`. How quickly does both the
#    shuffled inflation and the contiguous-minus-purged gap grow with horizon?
# 4. **Uniqueness-weighted scoring (AFML §7.5, Snippet 7.4).** Pass `sample_weight=weights.average_uniqueness(close.index, t1)`
#    into `cv.cv_score` and compare against sklearn's default `cross_val_score`. Why does AFML insist that both
#    *training* and *scoring* be weighted by uniqueness?
# 5. **Selection bias across 1,000 configurations (AFML Ex 7.4, Ex 7.5).** Even with flawless `PurgedKFold`, why does
#    searching 1,000 model configs and keeping only the best still fail — even with a 3-way train/val/test split? (See
#    notebooks `11x_leaky_oracle` and `14x_sharpe_inference`.)
