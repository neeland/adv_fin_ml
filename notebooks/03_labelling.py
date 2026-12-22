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
# Most financial ML pipelines label observations with a **fixed horizon**: take the $h$-bar return and assign $+1$,
# $-1$, or $0$ against a constant threshold $\tau$. AFML Chapter 3 argues that fixed-horizon labels fail on two
# practical counts: a constant $\tau$ drifts with the volatility regime, and evaluating only the terminal bar ignores
# the **path** (a trade that would have hit its stop-loss halfway through gets labelled a win if it later recovers).
#
# AFML introduces **triple-barrier labelling** to encode realistic exit rules and **meta-labelling** to decouple
# *which side to bet* from *whether and how much to bet*. This notebook tests both on real DOGE/USDT dollar bars:
# **Section 2** derives the barrier equations and compares all three schemes; **Section 3** defines our hypotheses and
# research questions; **Section 4** lays out the triple-barrier algorithm; **Section 5** builds events, checks your
# implementation, and asks for a prediction; **Section 6** compares the label types, sweeps the barrier width, and gives
# an honest assessment of meta-labelling; **Section 7** has two runnable exercises and more to explore.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Ch. 3, §3.1–3.9, Snippets 3.1–3.8 · Audible PDF pp. 26–34).** Companion slides:
# > [ORIE 5256 Lecture 3/10 — Data Analysis](https://ssrn.com/abstract=3257419) ·
# > Video: [*Meta-Labeling* (2026)](https://youtu.be/XkchUyk6eOI).
#
# ## 2 · Background
# Consider an event opened at time $t_0$ with price $p_{t_0}$ and trailing volatility scale $\sigma_{t_0}$
# (Snippet 3.1, §3.3). AFML §3.2 highlights two fatal flaws of **fixed-time horizon** labelling: pairing static
# thresholds $\tau$ with changing volatility (in a quiet hour almost no move reaches a threshold chosen for a busy one,
# so nearly every label is `0`), and ignoring the **path** inside the horizon (a trade can end in profit after a loss
# that would have closed it).
#
# 1. **Fixed-horizon label (§3.2)** with horizon $h$ and constant dead-zone $\tau$:
#
# $$y_i^{\text{FH}} = \begin{cases} +1 & r_{t_0, t_0+h} > \tau \\ -1 & r_{t_0, t_0+h} < -\tau \\ 0 & |r_{t_0, t_0+h}| \le \tau. \end{cases} \tag{2.1}$$
#
# 2. **How wide should a barrier be?** `ewm_vol` measures the volatility $\sigma_{t_0}$ of **one bar**, but the trade may
#    stay open for $H$ bars. If bar returns are uncorrelated with equal variance, then
#
# $$\begin{aligned}
# r_{t_0, t_0+H} &\approx \sum_{j=1}^{H} r_{t_0+j}, \tag{2.2a} \\
# \mathbb{V}[r_{t_0, t_0+H}] &\approx \sum_{j=1}^{H} \mathbb{V}[r_{t_0+j}] = H\,\sigma_{t_0}^2, \tag{2.2b} \\
# s_{t_0} &= \sigma_{t_0}\sqrt{H}. \tag{2.2c}
# \end{aligned}$$
#
#    So the natural yardstick for a barrier with an $H$-bar expiry is $s_{t_0}$, not $\sigma_{t_0}$. The book pairs a *daily*
#    volatility with a *one-day* expiry, so its units already match. Ours have to be matched by hand.
#
# 3. **Triple-barrier first touch (§3.4–3.5, Snippets 3.2–3.5)** over path returns $r(t) = p_t / p_{t_0} - 1$ for
#    $t \in [t_0, t_1^{\max}]$ with profit-take and stop-loss multipliers $(\pi, \varsigma)$:
#
# $$t_{\text{pt}} = \min\{t : r(t) \ge \pi s_{t_0}\}, \qquad t_{\text{sl}} = \min\{t : r(t) \le -\varsigma s_{t_0}\}, \qquad t_1 = \min(t_{\text{pt}}, t_{\text{sl}}, t_1^{\max}). \tag{2.3}$$
#
#    Notice an essential symmetry rule (§3.5): without an exogenous primary side, profit-taking and stop-loss are
#    indistinguishable, so barriers must be **symmetric** ($\pi = \varsigma$, e.g. `[1, 1, 1]` with vertical expiry).
#    Only once a primary model provides the side can barriers become asymmetric (e.g. `[1, 2, 1]` or `[0, 1, 1]`).
#
# 4. **Directional versus meta-label (§3.6–3.7, Snippets 3.6–3.7):** without a primary side,
#    $y_i = \operatorname{sign}(r(t_1))$ (AFML's default on vertical touches; Exercise 3.3 tests setting vertical
#    touches to `0`). When a **primary model** already supplies a side $s_i \in \{-1, +1\}$, compute the signed path
#    return $s_i \cdot r(t)$ and set the binary **meta-label**:
#
# $$y_i^{\text{meta}} = \mathbf{1}\!\left[s_i \cdot r(t_1) > 0\right] \in \{0, 1\}, \qquad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}. \tag{2.4}$$
#
# > **A note on when meta-labelling lifts $F_1$ (AFML §3.6–3.8).** A primary model (a CUSUM breakout, an economic thesis, a
# > portfolio manager's call) proposes bets. The secondary model only decides *whether to act, and how large*. It can
# > sit on top of a rule you can explain, and it cannot invent a side of its own. But a better $F_1$ is not automatic. A
# > primary that takes *every* bet has recall 1. If its precision is $p$, a filter with precision $q$ and recall $r$ wins
# > only when
# > $$\begin{aligned}
# > \frac{2qr}{q + r} &> \frac{2p}{1 + p} \tag{2.5a} \\
# > \iff \quad \frac{1}{q} + \frac{1}{r} &< \frac{1}{p} + 1. \tag{2.5b}
# > \end{aligned}$$
# > The gain in precision has to outweigh the good bets thrown away. Try it with $p = 0.5$, so that the right-hand side is
# > 3. A filter that keeps half of the good bets has $1/r = 2$ and cannot win even if it is never wrong ($1/q = 1$).
#
# > **A note on rare labels (AFML §3.9, Snippet 3.8).** When wide barriers leave a minority class under ~5% of events,
# > `labeling.drop_rare_labels` (`dropLabels`) removes the rarest class, recomputes the shares, and repeats. It never goes
# > below two classes, because with one class there is nothing left to learn.
#
# | Labelling scheme (AFML Ch. 3) | Path-dependent? | Volatility-scaled? | Output meaning |
# |---|---|---|---|
# | **Fixed horizon (§3.2, eq. 2.1)** | No | No | Terminal sign outside $\pm\tau$ (drifts with regime) |
# | **Triple barrier (§3.4–3.5, eq. 2.3)** | Yes | Yes | First barrier touched (`pt`, `sl`, or `t1` expiry); symmetric when side unknown |
# | **Meta-labelling (§3.6–3.8, eq. 2.4)** | Yes | Yes | Binary $1/0$: act/pass & bet size on top of a primary side model |
#
# ## 3 · Hypotheses and research questions
# ### 3.1 Hypotheses
# * **H1.** With a constant threshold $\tau$, the share of fixed-horizon labels equal to `0` falls as volatility rises, so
#   the label partly records the volatility regime. Scaling the threshold by volatility removes most of that drift.
# * **H2.** Even with only basic bar features, a secondary random forest picks better bets than the CUSUM primary model
#   does alone.
#
# ### 3.2 Research questions
# * **RQ 3.1** How does the share of `0` labels change from quiet to volatile markets, on time bars and on dollar bars?
# * **RQ 3.2** How does the barrier width decide which of `pt`, `sl` and `t1` ends a trade, and when does the path matter
#   for the label?
# * **RQ 3.3** Under purged 5-fold CV, does the forest rank good bets above bad ones, and does filtering improve
#   precision or $F_1$?
#
# **Falsification criteria:** sort bars into five equal groups by $\hat\sigma_t$. **H1** is falsified for a bar type if the
# `0` share under constant $\tau$ is not lower in the wildest fifth than in the quietest, or if scaling does not at least
# halve the range (largest minus smallest share). **H2** is falsified unless the out-of-sample AUC is more than two
# standard errors above 0.5. RQ 3.2 describes a trade-off and has no pass mark.
#
# > **These criteria were rewritten after a review of this month's results.** The earlier ones judged a daily chart by eye,
# > and said meta-labelling "may fail" to help, which no result could contradict. Knowing the data when you write a test
# > makes it weaker, so treat the verdicts as descriptions of these samples, and rerun them on other months.
#
# ## 4 · Proposed method
# ```text
# Algorithm 1 · Triple-barrier labelling (afml.labeling.triple_barrier)
# Input: close prices, event times t_events, target s_t0 = sigma_t0 * sqrt(H), vertical barrier t1,
#        pt_sl=(pi, varsigma), optional side
# 1. For each event t0 in t_events:
#      Slice path p[t0 : t1[t0]] and compute signed returns r_path = (p / p[t0] - 1) * side_0.
# 2. Find first index where r_path >= pi * target[t0] (pt) and first where r_path <= -varsigma * target[t0] (sl).
# 3. Set exit time t_touch = min(t_pt, t_sl, t1[t0]), barrier in {'pt', 'sl', 't1'}, ret = r_path[t_touch].
# 4. Set label = 1 if ret > 0 else 0 (meta-labelling) or sign(ret) (directional).
# ```
#
# ## 5 · Experimental method
# ### 5.1 Dollar bars, volatility scale, and CUSUM events
# We build about 6,000 dollar bars, estimate volatility from past bars, and take signed CUSUM events at $1.5\,\hat\sigma_t$.
# Every trade expires after $H = 20$ bars, so the barrier unit is $\hat\sigma_t\sqrt{20}$ (equation 2.2c).
#
# The full month has a missing day hidden inside one dollar bar (`02a_bars`). Its return is left out of the volatility
# and of the CUSUM sums, as in `02b_event_sampling`. A label whose life spans that bar would record a jump nobody could
# have traded, so we drop it, and Section 6.4 keeps that return out of the features too. The smoke sample has no such bar. We also take no events from the first 100 bars, which only
# warm up the volatility estimate: a barrier built from two or three returns can be almost zero wide.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from afml import bars, cv, data, features, filters, labeling
from afml.lab import check, compare_prediction, setup

setup()
trades = data.load_trades()
db = bars.dollar_bars(trades, trades["dollar"].sum() / 6000)
close = db["close"]
gap = bars.spans_silence(db)  # bars whose return covers more than 1h without a trade
H = 20  # the most bars a trade may last
vol = labeling.ewm_vol(close, span=100, skip=gap)
target = vol * np.sqrt(H)
side = filters.cusum_filter(close, 1.5 * vol, return_side=True, skip=gap)  # events + primary side (from 02b)
side = side[side.index >= close.index[100]]
t1 = labeling.vertical_barrier(side.index, close, n_bars=H).dropna()
spans_gap = labeling.crosses(t1, gap)
t1 = t1[~spans_gap]
side = side[t1.index]
print(f"{len(db):,} dollar bars, {len(side):,} CUSUM events ({spans_gap.sum()} more dropped because they span missing data)")

# %% [markdown]
# ### 5.2 ✏️ Your turn: triple barrier
# Implement `my_triple_barrier(close, t_events, target, t1, pt_sl)` (Algorithm 1, with no `side`). Return a DataFrame
# indexed by event start with columns `t1` (first touch time), `ret`, `barrier` (`'pt'`, `'sl'`, or `'t1'`), and
# `label`. The check uses 200 events, and all three barriers occur among them.
#
# * **Hint 1.** Do one event first, with a plain loop over its bars. Print the path of returns and point at the touch.
# * **Hint 2.** `np.argmax(mask)` gives the position of the first `True`. What does it give for a mask that has no `True`?
# * **Hint 3.** Which return and which label belong to a trade that touched neither horizontal barrier?

# %%
def my_triple_barrier(close, t_events, target, t1, pt_sl=(1.0, 1.0)) -> pd.DataFrame:
    raise NotImplementedError  # ✏️ your code here


check(my_triple_barrier, labeling.triple_barrier, close, side.index[:200], target, t1, (1.0, 1.0))

# %% [markdown]
# ### 5.3 🧭 Predict first
# Take the naive **primary model**: bet in the direction of every $1.5\hat\sigma$ CUSUM break, with symmetric barriers at
# $\pm 1$ target and a 20-bar expiry. What **percentage** of those bets will finish profitable (`label == 1`)?

# %%
my_prediction = None  # ✏️ e.g. 55

# %% [markdown]
# ## 6 · Findings and discussion
# ### 6.1 Interpreting results
# Sections 6.2 and 6.3 look at labels only: no model is involved. In 6.4 every probability is out of sample, from
# **purged 5-fold CV** (`PurgedKFold`, 1% embargo; explained in notebook `07_purged_cv`), so overlapping 20-bar labels
# cannot leak from training into test folds.
#
# ### 6.2 A constant threshold records the volatility regime, above all on time bars
# > *RQ 3.1 How does the share of `0` labels change from quiet to volatile markets, on time bars and on dollar bars?*
#
# Both panels use the same 20-bar horizon and about the same number of bars. The constant $\tau$ is the median of
# $\hat\sigma_t\sqrt{20}$, and the scaled one is $\hat\sigma_t\sqrt{20}$ itself.

# %%
seconds = (trades.index[-1] - trades.index[0]).total_seconds()
clock = bars.time_bars(trades, f"{int(seconds / 6000)}s")


def zero_share_by_volatility(b: pd.DataFrame) -> pd.DataFrame:
    """Share of 20-bar returns inside ±τ, for each fifth of bars sorted by volatility."""
    px, missing = b["close"], bars.spans_silence(b)
    end = labeling.vertical_barrier(px.index, px, n_bars=H).dropna()
    end = end[~labeling.crosses(end, missing)]
    scaled = (labeling.ewm_vol(px, span=100, skip=missing) * np.sqrt(H)).reindex(end.index)
    constant = scaled.median()
    size = (px.shift(-H) / px - 1).abs().reindex(end.index)
    fifth = pd.qcut(scaled, 5, labels=["quietest", "2", "3", "4", "wildest"])
    return pd.DataFrame({"constant τ": size <= constant, "scaled τ": size <= scaled}).groupby(fifth, observed=True).mean()


zero = {"time bars": zero_share_by_volatility(clock), "dollar bars": zero_share_by_volatility(db)}
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
for a, (name, z) in zip(ax, zero.items()):
    z.plot(ax=a, marker="o", color=["crimson", "tab:blue"], title=name, xlabel="fifth of bars, sorted by σ̂_t")
ax[0].set_ylim(0, 1); ax[0].set_ylabel("share of labels equal to 0")
plt.tight_layout()
pd.concat({k: z.agg(lambda s: s.max() - s.min()) for k, z in zero.items()}, axis=1).T.rename_axis("range across fifths").round(3)

# %% [markdown]
# On **time bars** the red line drops steeply. The same rule that calls most moves "nothing" in a quiet market calls far
# fewer of them that in a wild one, so a model can score well on these labels just by recognising volatility. Scaling
# the threshold flattens the line.
#
# On **dollar bars** the red line still falls, but much less. Bars that close after a fixed amount of trading have
# already evened out part of the volatility, so scaling has less left to repair. Whether it halves the range there
# depends on the sample: read the table.
#
# ### 6.3 The barrier width decides what kind of label you get
# > *RQ 3.2 How does the barrier width decide which of `pt`, `sl` and `t1` ends a trade, and when does the path matter for
# > the label?*
#
# Set both barriers at $\pm m$ targets and vary $m$. The black line counts the labels that differ from the plain sign of
# the 20-bar return: the cases in which the *path* changed the answer.

# %%
final_sign = np.sign(close.reindex(t1.to_numpy()).to_numpy() / close.reindex(t1.index).to_numpy() - 1)
sweep = {}
for m in (0.25, 0.5, 1.0, 1.5, 2.0):
    lab = labeling.triple_barrier(close, side.index, target, t1, pt_sl=(m, m))
    held = close.index.get_indexer(lab["t1"]) - close.index.get_indexer(lab.index)
    sweep[m] = {b: (lab["barrier"] == b).mean() for b in ("pt", "t1", "sl")} | {
        "path changed the label": (lab["label"] != final_sign).mean(), "median bars held": np.median(held)}
sweep = pd.DataFrame(sweep).T.rename_axis("barrier width m")

ax = (100 * sweep[["pt", "t1", "sl"]]).plot.bar(stacked=True, rot=0, color=["seagreen", "0.8", "crimson"], width=0.7)
ax.plot(range(len(sweep)), 100 * sweep["path changed the label"], color="black", marker="o", label="path changed the label")
ax.set_ylabel("% of events"); ax.set_title("what ends the trade, by barrier width (20-bar expiry)")
ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
sweep.round(3)

# %% [markdown]
# This is the real choice in the triple-barrier method:
# * **Narrow barriers** are almost always touched, early. The label depends heavily on the path, and expiry hardly
#   matters. A barrier only a bar or so wide mostly measures the noise of the next few prices.
# * **Wide barriers** are rarely touched. Nearly every trade expires, and the label turns back into the sign of the 20-bar
#   return: the fixed-horizon label we wanted to improve on.
# * **At $m = 1$** all three outcomes are common, which is why the rest of the notebook uses it. At $m = 0.5$ the path
#   matters more. Neither is "correct": match the width to the exits you would really use.
#
# An earlier version of this notebook set the barriers one *bar's* volatility wide with a 20-bar expiry, close to the
# left end of this chart. Expiry almost never happened, and the lesson was lost.
#
# Next, one event whose path matters: it hits a barrier first, and at expiry the return has the opposite sign.

# %%
tb = labeling.triple_barrier(close, side.index, target, t1, pt_sl=(1, 1))
display(pd.crosstab(tb["barrier"], tb["label"], margins=True))
turned = tb.index[(tb["label"].to_numpy() * final_sign) < 0]
ev = turned[0] if len(turned) else tb.index[len(tb) // 2]
i0, i1, touch = (close.index.get_loc(t) for t in (ev, t1[ev], tb.loc[ev, "t1"]))
around = np.arange(max(i0 - 10, 0), min(i1 + 5, len(close)))
p0, s = close.iloc[i0], target[ev]

fig, ax = plt.subplots()
ax.plot(around - i0, close.iloc[around], color="0.3", marker=".")
ax.hlines([p0 * (1 + s), p0, p0 * (1 - s)], 0, H, colors=["seagreen", "0.7", "crimson"], linestyles=["--", ":", "--"])
ax.axvline(0, color="0.6"); ax.axvline(H, color="0.6", ls=":")
ax.axvline(touch - i0, color="orange", lw=2, label="first touch")
ax.set_xlabel("dollar bars after the event"); ax.legend()
ax.set_title(f"touched '{tb.loc[ev, 'barrier']}' first → label {tb.loc[ev, 'label']:+d}, but the 20-bar return is "
             f"{100 * (close.iloc[i1] / p0 - 1):+.2f}%")

fifth = pd.qcut(vol.reindex(tb.index), 5, labels=["quietest", "2", "3", "4", "wildest"])
print("share of trades that expire, by volatility at entry:")
(tb["barrier"] == "t1").groupby(fifth, observed=True).mean().round(2).to_frame("expired").T

# %% [markdown]
# * In the cross-table, `pt` always means `+1` and `sl` always means `-1`. Only the expired trades (`t1`) can go either way.
# * Volatility scaling does **not** make the outcomes identical in every regime. The last line shows that trades opened in
#   the quietest fifth expire less often than those opened in the wildest. One likely reason: volatility tends to drift
#   back to its average, so after a quiet spell the barriers are a little too narrow, and after a wild one a little too wide.
# * These labels look at bar *closes* only. A price that touches a barrier inside a bar and comes back is not seen. A real
#   stop-loss order would have filled (exercise 5 in Section 7.3).
#
# ### 6.4 On basic bar features, meta-labelling shows no reliable skill
# > *RQ 3.3 Under purged 5-fold CV, does the forest rank good bets above bad ones, and does filtering improve precision or
# > $F_1$?*

# %%
meta = labeling.triple_barrier(close, side.index, target, t1, pt_sl=(1, 1), side=side)
X = features.bar_features(db, skip=gap).reindex(meta.index).assign(side=meta["side"])
ok = X.notna().all(axis=1)
X, y, t1_meta = X[ok], meta.loc[ok, "label"], meta.loc[ok, "t1"]
compare_prediction(my_prediction, 100 * y.mean(), "%")

rf = RandomForestClassifier(n_estimators=300, max_features=1, min_weight_fraction_leaf=0.05,
                            class_weight="balanced_subsample", n_jobs=-1, random_state=0)
pkf = cv.PurgedKFold(n_splits=5, t1=t1_meta, embargo_pct=0.01)
proba = pd.Series(np.nan, index=y.index)
for train, test in pkf.split(X):
    proba.iloc[test] = rf.fit(X.iloc[train], y.iloc[train]).predict_proba(X.iloc[test])[:, 1]

auc, good, bad = roc_auc_score(y, proba), (y == 1).sum(), (y == 0).sum()
se = np.sqrt((good + bad + 1) / (12 * good * bad))  # standard error of the AUC when there is no skill
print(f"{len(y):,} bets · out-of-sample AUC {auc:.3f} = 0.5 {(auc - 0.5) / se:+.1f} standard errors")
scores = {}
for name, act in {"primary alone (every bet)": np.ones(len(y), bool), "after the forest (p > 0.5)": proba > 0.5}.items():
    precision, recall, f1, _ = precision_recall_fscore_support(y, act, average="binary")
    scores[name] = {"bets": int(np.sum(act)), "precision": precision, "recall": recall, "F1": f1}
pd.DataFrame(scores).T.round(3)

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ConfusionMatrixDisplay.from_predictions(y, (proba > 0.5).astype(int), ax=ax[0], cmap="Blues", colorbar=False,
                                        im_kw={"vmin": 0, "vmax": len(y) / 2}, text_kw={"color": "black"},
                                        display_labels=["lost", "won"])
ax[0].set(xlabel="forest says", ylabel="what the bet did", title="confusion matrix at p > 0.5"); ax[0].grid(False)
ax[0].set_xticklabels(["pass", "act"])
fpr, tpr, _ = roc_curve(y, proba)
ax[1].plot(fpr, tpr, color="tab:blue", label=f"forest, AUC {auc:.3f}")
ax[1].plot([0, 1], [0, 1], color="0.5", ls="--", label="coin flip")
ax[1].set(xlabel="share of losing bets taken", ylabel="share of winning bets taken", title="ROC curve"); ax[1].legend()

q = np.linspace(0.3, 0.7, 41)
n_taken = np.array([(proba > x).sum() for x in q])
q, n_taken = q[n_taken >= 50], n_taken[n_taken >= 50]  # fewer than 50 bets say nothing
prec = [y[proba > x].mean() for x in q]
band = 1.96 * np.sqrt(y.mean() * (1 - y.mean()) / n_taken)
ax[2].fill_between(q, y.mean() - band, y.mean() + band, color="0.85", label="95% luck band")
ax[2].axhline(y.mean(), color="0.5", ls="--", label="primary alone")
ax[2].plot(q, prec, color="tab:blue", marker=".", ms=4, label="bets taken")
ax[2].set(xlabel="act when p is above", ylabel="precision", title="precision as the filter tightens (≥ 50 bets)")
ax[2].legend(fontsize=8)
plt.tight_layout()

# %% [markdown]
# **Candid assessment.**
# * The AUC is the cleanest test, because it needs no threshold. It is not two standard errors above 0.5 in either sample,
#   so H2 is not supported. The standard error treats bets as independent. Ours overlap, so the true uncertainty is
#   larger, which makes the case for skill weaker still. This does not prove that there is *no* skill: a small edge would
#   be invisible with this many bets.
# * **The filter lowers $F_1$.** The primary takes every bet, so its recall is 1. The forest throws away many winners and
#   gains little or no precision in return, which is the losing side of condition (2.5b).
# * The grey band shows the spread that luck alone would give around the primary's precision for that number of bets. If you
#   scan many thresholds, some point may come near its edge or cross it. That is not a discovery.
#
# This is an ordinary result for a liquid market. Better labels ask a better question, but they cannot put information
# into the features (notebooks `05`, `08`, `17`–`19`). Tuning the forest until this curve looks good is how backtest
# overfitting begins (notebook `11x`). `03x_bars_and_labels` asks the money question on 31 symbol-months.
#
# ### 6.5 Summary of findings
#
# | Research question | Evidence in Section 6 outputs | Verdict |
# |---|---|---|
# | **RQ 3.1** Fixed-horizon regime drift | The share of `0` labels falls steeply with volatility on time bars and mildly on dollar bars | **Supported on time bars (H1)**; weaker on dollar bars, where scaling has less to repair |
# | **RQ 3.2** Barrier width | Narrow: path decides. Wide: expiry decides. At one $\hat\sigma\sqrt{H}$ all three barriers matter | **A trade-off, not a verdict** |
# | **RQ 3.3** Meta-labelling skill | AUC not more than two standard errors above 0.5, and a lower $F_1$ than taking every bet | **Not supported (H2)** |
#
# * **6.2** Constant thresholds mix the volatility regime into the label. Dollar bars and scaled thresholds are two
#   remedies for the same problem (**RQ 3.1**).
# * **6.3** Measure a barrier over the same horizon as the expiry. Then choose its width on purpose (**RQ 3.2**).
# * **6.4** Meta-labelling needs features that know something. Report $F_1$ against the primary that takes every bet, not
#   on its own (**RQ 3.3**).
#
# ## 7 · Future research and exercises
# ### 7.1 ✏️ Eight ways to close a trade
# Each of the three barriers can be switched on or off, which makes eight settings `[pt, sl, t1]`. Before you code, write
# down for each one how a trade can end, and which settings can leave a losing trade open forever.
#
# Then write `my_barrier_settings(close, t_events, target, t1)`. Return one row per setting, with an index like
# `"[1,0,1]"`, running from `"[1,1,1]"` to `"[0,0,0]"` with the last switch changing fastest. Columns: the shares `pt`, `sl`,
# `t1` and `open`, and `median bars held` for the trades that ended. You may call `labeling.triple_barrier`: a multiplier
# of 0 switches a horizontal barrier off, `t1=None` switches expiry off, and trades that never end are marked `open`.
#
# * **Hint 1.** Which setting is the fixed-horizon label in disguise? Use it to test your code: its labels must equal the
#   sign of the 20-bar return.
# * **Hint 2.** Be careful with "bars held" when nothing ended. What is the median of an empty list?

# %%
def my_barrier_settings(close, t_events, target, t1) -> pd.DataFrame:
    raise NotImplementedError  # ✏️ your code here


check(my_barrier_settings, labeling.barrier_settings, close, side.index[::4], target, t1)

# %% [markdown]
# ### 7.2 ✏️ Zero at expiry (adapted from AFML Ex 3.3)
# An expired trade that ends slightly up gets the same label as one that hit its profit target. Write a version of your
# function that gives every expired trade the label `0`, and leaves all other labels alone. Then compare the class shares
# at $m = 0.5$, $1$ and $2$. For which width would you use three classes, and for which would you call
# `labeling.drop_rare_labels`?
#
# * **Hint.** Which column already tells you why the trade ended?

# %%
def my_zero_at_expiry(close, t_events, target, t1, pt_sl=(1.0, 1.0)) -> pd.DataFrame:
    raise NotImplementedError  # ✏️ your code here


def reference_zero_at_expiry(close, t_events, target, t1, pt_sl=(1.0, 1.0)):
    return labeling.triple_barrier(close, t_events, target, t1, pt_sl, zero_at_expiry=True)


for m in (0.5, 1, 2):
    check(my_zero_at_expiry, reference_zero_at_expiry, close, side.index[:400], target, t1, (m, m))

# %% [markdown]
# ### 7.3 More to explore
# 1. **Two other primary models (adapted from AFML Ex 3.4–3.5).** Build one side from a moving-average crossover and one
#    from the return into a Bollinger band. A bet starts on the bar where the signal *changes*, not on every bar it holds.
#    With a side you may use unequal barriers: try a stop twice as far as the target for the trend rule, and no profit
#    target for the reversal rule. Prove that changing a price 50 bars later moves no earlier event. Then compare
#    precision, recall and $F_1$ before and after the forest. Expect few events, and widen your error bars to match.
# 2. **What does dropping a rare class cost?** Make a wide-barrier, zero-at-expiry label set in which `drop_rare_labels`
#    removes something. Which trades disappear, and would you have wanted to know about them?
# 3. **Turn the primary around.** Bet against every CUSUM break instead. Is the new precision exactly one minus the old?
#    Find the events that break the symmetry.
# 4. **Fixed horizon versus triple barrier.** Train the same purged forest on both label sets for the same events and
#    compare out-of-sample log-loss. Is a lower log-loss a better trading label, or an easier question?
# 5. **Inside the bar.** Use each bar's `high` and `low` to find touches that the closes miss. How many labels change? What
#    do you do when one bar touches both barriers?
# 6. **What does luck look like?** Refit the forest on labels shifted in time by a random number of events, 40 times. A shift
#    breaks the link with the features but keeps the overlap between neighbouring labels. How wide is the spread of AUC,
#    compared with the standard error printed in 6.4? Use the same number of trees for the real and the shifted labels.
#    And why would rerunning the *real* labels with ten random seeds tell you nothing new about skill?
