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
# **AFML Chapter 3 (§3.1–3.9: Fixed-horizon flaws, dynamic thresholds, triple barriers, meta-labelling, quantamental integration, and rare labels)**
#
# ## 1 · Introduction
#
# - Most financial ML pipelines label observations with a **fixed horizon**: take the $h$-bar return and assign $+1$, $-1$, or $0$ against a constant threshold $\tau$.
# - AFML Chapter 3 argues that fixed-horizon labels fail on two practical counts:
# - A constant $\tau$ drifts with the volatility regime.
# - Evaluating only the terminal bar ignores the **path** (a trade that would have hit its stop-loss halfway through gets labelled a win if it later recovers).
#
# - AFML introduces **triple-barrier labelling** to encode realistic exit rules and **meta-labelling** to decouple *which side to bet* from *whether and how much to bet*.
# - This notebook tests both on real DOGE/USDT dollar bars.
# - **Section 2** derives the barrier equations and compares all three schemes; **Section 3** defines our hypotheses and research questions.
# - **Section 4** lays out the triple-barrier algorithm; **Section 5** builds events, checks your implementation, and asks for a prediction.
# - **Section 6** presents empirical findings — including an honest assessment of meta-labelling performance; **Section 7** lists follow-up exercises.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Ch. 3, §3.1–3.9, Snippets 3.1–3.8 · Audible PDF pp. 26–34).** Companion slides:
# > [ORIE 5256 Lecture 3/10 — Data Analysis](https://ssrn.com/abstract=3257419) ·
# > Video: [*Meta-Labeling* (2026)](https://youtu.be/XkchUyk6eOI).
#
# ## 2 · Background
#
# - Event opened at time $t_0$ with price $p_{t_0}$ and trailing volatility scale $\sigma_{t_0}$ (Snippet 3.1, §3.3).
# - AFML §3.2 highlights two fatal flaws of **fixed-time horizon** labelling:
# - Pairing static thresholds $\tau$ with volatile regimes (e.g. $\sigma \approx 10^{-4}$ overnight vs. $10^{-2}$ at open collapses quiet labels into `0`).
# - Ignoring the **intra-horizon path** (crediting profits to trades that would have hit stop-losses or margin calls along the way).
#
# 1. **Fixed-horizon label (§3.2)** with horizon $h$ and constant dead-zone $\tau$:
#
# $$y_i^{\text{FH}} = \begin{cases} +1 & r_{t_0, t_0+h} > \tau \\ -1 & r_{t_0, t_0+h} < -\tau \\ 0 & |r_{t_0, t_0+h}| \le \tau. \end{cases} \tag{2.1}$$
#
# 2. **Triple-barrier first touch (§3.4–3.5, Snippets 3.2–3.5)** over path returns $r(t) = p_t / p_{t_0} - 1$ for
#    $t \in [t_0, t_1^{\max}]$ with profit-take and stop-loss multipliers $(\pi, \varsigma)$:
#
# $$t_{\text{pt}} = \min\{t : r(t) \ge \pi\sigma_{t_0}\}, \qquad t_{\text{sl}} = \min\{t : r(t) \le -\varsigma\sigma_{t_0}\}, \qquad t_1 = \min(t_{\text{pt}}, t_{\text{sl}}, t_1^{\max}). \tag{2.2}$$
#
# - Essential symmetry rule (§3.5): without an exogenous primary side, profit-taking and stop-loss are indistinguishable.
# - So barriers must be **symmetric** ($\pi = \varsigma$, e.g. `[1, 1, 1]` with vertical expiry).
# - Only once a primary model provides the side can barriers become asymmetric (e.g. `[1, 2, 1]` or `[0, 1, 1]`).
#
# 3. **Directional versus meta-label (§3.6–3.7, Snippets 3.6–3.7):** without a primary side,
#    $y_i = \operatorname{sign}(r(t_1))$ (AFML's default on vertical touches; Exercise 3.3 tests setting vertical
#    touches to `0`). When a **primary model** already supplies a side $s_i \in \{-1, +1\}$, compute the signed path
#    return $s_i \cdot r(t)$ and set the binary **meta-label**:
#
# $$y_i^{\text{meta}} = \mathbf{1}\!\left[s_i \cdot r(t_1) > 0\right] \in \{0, 1\}, \qquad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}. \tag{2.3}$$
#
# > **A note on why meta-labelling lifts $F_1$ and enables the "Quantamental Way" (AFML §3.6–3.8).** A high-recall,
# > low-precision primary model (e.g., CUSUM breakout, fundamental thesis, or discretionary PM call) flags candidate
# > bets; the secondary ML model learns purely *whether to act and how much to size*, filtering out false positives to
# > boost **precision** and **$F_1$**. AFML §3.6–3.8 highlights four structural benefits: (1) wrapping white-box or
# > fundamental theories cleanly, (2) limiting overfitting since ML only sizes, (3) allowing separate long vs. short
# > secondary models, and (4) keeping ML capacity focused on avoiding large losing bets.
#
# > **A note on rare labels (AFML §3.9, Snippet 3.8).** When wide barriers leave a minority class under ~5% of events,
# > `labeling.drop_rare_labels` (`dropLabels`) recursively drops rare classes while retaining at least two classes so
# > tree probability calibration is not distorted.
#
# | Labelling scheme (AFML Ch. 3) | Path-dependent? | Volatility-scaled? | Output meaning |
# |---|---|---|---|
# | **Fixed horizon (§3.2, eq. 2.1)** | No | No | Terminal sign outside $\pm\tau$ (drifts with regime) |
# | **Triple barrier (§3.4–3.5, eq. 2.2)** | Yes | Yes | First barrier touched (`pt`, `sl`, or `t1` expiry); symmetric when side unknown |
# | **Meta-labelling (§3.6–3.8, eq. 2.3)** | Yes | Yes | Binary $1/0$: act/pass & bet size on top of a primary side model |
#
# ## 3 · Hypotheses and research questions
#
# ### 3.1 Hypotheses
#
# * **H1.** Fixed-horizon labels with a constant threshold $\tau$ suffer severe regime drift (mostly $0$ in quiet
#   periods, mostly $\pm 1$ in volatile periods), whereas volatility-scaled triple barriers maintain balanced touches.
# * **H2.** On basic trailing bar features alone, a secondary random-forest meta-labeller evaluated under purged 5-fold
#   CV may fail to lift precision meaningfully above the raw CUSUM primary model's base rate.
#
# ### 3.2 Research questions
#
# * **RQ 3.1** How dramatically does the daily class mix of fixed-horizon labels shift across quiet versus volatile
#   days?
# * **RQ 3.2** How are events distributed across `pt`, `sl`, and `t1` barriers under symmetric volatility-scaled
#   barriers `pt_sl=(1, 1)`?
# * **RQ 3.3** Under purged 5-fold CV, does a random-forest meta-labeller on basic bar features improve precision over
#   the primary CUSUM breakout model as its probability threshold tightens?
#
# - **Falsification criteria:**
# - **H1** is falsified if the fixed-horizon zero-class share remains roughly constant day to day.
# - **H2** is falsified if secondary-model precision rises cleanly and monotonically above primary precision while retaining a meaningful share of bets.
#
# ## 4 · Proposed method
#
# ```text
# Algorithm 1 · Triple-barrier labelling (afml.labeling.triple_barrier)
# Input: close prices, event times t_events, vol target, vertical barrier t1, pt_sl=(pi, sigma), optional side
# 1. For each event t0 in t_events:
#      Slice path p[t0 : t1[t0]] and compute signed returns r_path = (p / p[t0] - 1) * side_0.
# 2. Find first index where r_path >= pi * target[t0] (pt) and first where r_path <= -sigma * target[t0] (sl).
# 3. Set exit time t_touch = min(t_pt, t_sl, t1[t0]), barrier in {'pt', 'sl', 't1'}, ret = r_path[t_touch].
# 4. Set label = 1 if ret > 0 else 0 (meta-labelling) or sign(ret) (directional).
# ```
#
# ## 5 · Experimental method
#
# ### 5.1 Dollar bars, volatility scale, and CUSUM events
#
# We build 6,000 scale-free dollar bars, compute trailing EWM volatility (`span=100`), sample signed CUSUM events at
# $1.5\,\hat\sigma_t$, and attach a 20-bar vertical expiry barrier `t1`.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

from afml import bars, cv, data, features, filters, labeling
from afml.lab import check, compare_prediction, setup

setup()
trades = data.load_trades()
db = bars.dollar_bars(trades, trades["dollar"].sum() / 6000)
close = db["close"]
vol = labeling.ewm_vol(close, span=100)
side = filters.cusum_filter(close, 1.5 * vol, return_side=True)  # events + primary side (from 02b)
t1 = labeling.vertical_barrier(side.index, close, n_bars=20)
print(f"{len(db):,} dollar bars, {len(side):,} CUSUM events")

# %% [markdown]
# ### 5.2 ✏️ Your turn: triple barrier
#
# - Implement `my_triple_barrier(close, t_events, target, t1, pt_sl)` (Algorithm 1, with no `side`).
# - Return a DataFrame indexed by event start with columns `t1` (first touch time), `ret`, `barrier` (`'pt'`, `'sl'`, or `'t1'`), and `label`.
# - Hint: slice each event's path from $t_0$ to $t_1$ and use `np.argmax` on a boolean mask to find the first touch.

# %%
def my_triple_barrier(close, t_events, target, t1, pt_sl=(1.0, 1.0)) -> pd.DataFrame:
    raise NotImplementedError  # ✏️ your code here


check(my_triple_barrier, labeling.triple_barrier, close, side.index[:200], vol, t1, (1.0, 1.0))

# %% [markdown]
# ### 5.3 🧭 Predict first
#
# Take the naive **primary model** — bet in the direction of every $1.5\sigma$ CUSUM breakout with symmetric
# `pt_sl=(1, 1)` barriers and a 20-bar expiry. What **percentage** of those bets will finish profitable (`label == 1`)?

# %%
my_prediction = None  # ✏️ e.g. 55

# %% [markdown]
# ## 6 · Findings and discussion
#
# ### 6.1 Interpreting results
#
# All secondary-model probabilities are computed strictly out of sample with **purged 5-fold CV** (`PurgedKFold`, 1%
# embargo; explained in notebook `07_purged_cv`) so overlapping 20-bar label spans cannot leak across folds.
#
# ### 6.2 Fixed-horizon labels drift with the volatility regime
#
# > *RQ 3.1 How dramatically does the daily class mix of fixed-horizon labels shift across quiet versus volatile days?*

# %%
tau = vol.median()
fh = labeling.fixed_horizon_labels(close, h=20, tau=tau)
mix = fh.groupby(fh.index.floor("1D")).value_counts(normalize=True).unstack().fillna(0)
mix.plot.area(title=f"fixed-horizon label mix per day (τ = {tau:.4f})", color=["crimson", "0.8", "seagreen"])
plt.legend(title="label", loc="upper left")

# %% [markdown]
# - In quiet stretches, a large share of bars fall inside the grey `0` dead-zone.
# - When volatility rises—especially during the October 2022 pump on the full month—the grey band vanishes and almost every bar becomes `±1`.
# - A model trained on fixed-horizon labels ends up learning the volatility regime instead of directional alpha.
#
# ### 6.3 Volatility-scaled triple barriers encode path-dependent exits cleanly
#
# > *RQ 3.2 How are events distributed across `pt`, `sl`, and `t1` barriers under symmetric volatility-scaled barriers
# > `pt_sl=(1, 1)`?*

# %%
tb = labeling.triple_barrier(close, side.index, target=vol, t1=t1, pt_sl=(1, 1))
print(f"{len(tb)} triple-barrier events")
display(pd.crosstab(tb["barrier"], tb["label"], margins=True))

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
# The cross-tab confirms that every `pt` touch maps to `+1`, every `sl` touch maps to `-1`, and only paths staying
# inside both horizontal rails until expiry resolve at the vertical barrier `t1`.
#
# ### 6.4 On basic bar features, meta-labelling does not create alpha out of thin air
#
# > *RQ 3.3 Under purged 5-fold CV, does a random-forest meta-labeller on basic bar features improve precision over the
# > primary CUSUM breakout model as its probability threshold tightens?*

# %%
meta = labeling.triple_barrier(close, side.index, vol, t1, pt_sl=(1, 1), side=side)
X = features.bar_features(db).reindex(meta.index).assign(side=meta["side"])
ok = X.notna().all(axis=1)
X, y, t1_meta = X[ok], meta.loc[ok, "label"], meta.loc[ok, "t1"]
compare_prediction(my_prediction, 100 * y.mean(), "%")
print(f"primary precision (share of profitable bets): {y.mean():.3f} over {len(y)} bets")

rf = RandomForestClassifier(n_estimators=300, max_features=1, min_weight_fraction_leaf=0.05,
                            class_weight="balanced_subsample", n_jobs=-1, random_state=0)
pkf = cv.PurgedKFold(n_splits=5, t1=t1_meta, embargo_pct=0.01)
proba = pd.Series(np.nan, index=y.index)
for train, test in pkf.split(X):
    proba.iloc[test] = rf.fit(X.iloc[train], y.iloc[train]).predict_proba(X.iloc[test])[:, 1]
print(classification_report(y, proba > 0.5, digits=3))

thresholds = np.linspace(0.4, 0.6, 21)
taken = [(proba > q).mean() for q in thresholds]
prec = [y[proba > q].mean() if (proba > q).any() else np.nan for q in thresholds]
fig, ax = plt.subplots()
ax.plot(thresholds, prec, marker=".", label="precision of bets taken")
ax.axhline(y.mean(), color="0.5", ls="--", label="primary alone")
ax2 = ax.twinx(); ax2.plot(thresholds, taken, color="orange", label="share of bets taken"); ax2.set_ylim(0, 1)
ax.set_xlabel("secondary-model threshold"); ax.legend(loc="upper left"); ax2.legend(loc="upper right")

# %% [markdown]
# - **Candid assessment.** On naive trailing bar features, the secondary forest barely differs from a coin flip.
# - Precision fails to climb cleanly above the dashed primary baseline as bets are filtered out.
# - That is the honest, expected result on a liquid perpetual market (see also the 31-symbol-month panel in notebook `03x_bars_and_labels`).
# - Better labelling structures the problem cleanly, but does not substitute for informative features (notebooks `05`, `08`, `17`–`19`).
# - Tuning hyperparameters until this curve looks good is how backtest overfitting begins (notebook `11x`).
#
# ### 6.5 Summary of findings
#
# | Research question | Evidence in Section 6 outputs | Verdict |
# |---|---|---|
# | **RQ 3.1** Fixed-horizon regime drift | Daily area chart shows `0` share swinging strongly across quiet vs active days | **Supported (H1)** |
# | **RQ 3.2** Triple-barrier touch structure | `pt`/`sl`/`t1` crosstab & single-event path cleanly enforce first-touch exits | **Supported (H1)** |
# | **RQ 3.3** Meta-labelling precision lift | Secondary RF precision stays near primary base rate across thresholds | **Supported (H2 — no free edge)** |
#
# * **6.2–6.3** Volatility-scaled triple barriers fix regime drift and path blindness in fixed-horizon labels
#   (**RQ 3.1**, **RQ 3.2**).
# * **6.4** Meta-labelling requires predictive features to lift precision; on basic bar features alone, honest purged
#   CV confirms no tradable filter edge (**RQ 3.3**).
#
# ## 7 · Future research and exercises
#
# 1. **Asymmetric barriers & trend vs. mean-reversion primaries (AFML Ex 3.4, Ex 3.5).** Repeat meta-labelling with
#    (a) a moving-average crossover trend primary and `pt_sl=(1, 2)`, and (b) a Bollinger-band mean-reversion primary
#    with `pt_sl=(0, 2)` (no profit cap, stop-loss + expiry only). Compare accuracy, precision, recall, and $F_1$
#    before vs. after meta-labelling under purged CV.
# 2. **Vertical-barrier zero labelling (AFML Ex 3.3).** Modify `triple_barrier` so events expiring at `t1` receive label
#    `0` instead of `sign(ret)`. How does class balance change across `pt_sl=(1, 1)` vs. `(2, 2)`?
# 3. **Rare-label dropping (AFML §3.9, Ex 3.2).** With wide barriers `pt_sl=(3, 3)`, most events expire at `t1`. Apply
#    `labeling.drop_rare_labels` (`Snippet 3.8`) and examine what information is discarded.
# 4. **Mean-reversion symmetry check.** Flip the CUSUM primary side to `-side`. Is primary precision the exact
#    complement $1 - p_{\text{cont}}$? Explain why `ret == 0` or vertical-barrier touches break exact symmetry.
# 5. **Fixed horizon versus triple barrier.** Train the same purged-CV forest on both label sets over the exact same
#    CUSUM events and compare out-of-sample log-loss (and compare with the 31-month panel in `03x_bars_and_labels`).
