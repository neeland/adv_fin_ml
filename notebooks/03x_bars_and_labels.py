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
# # 03x · Do better bars and labels make money?
#
# **Frontier experiment for AFML chapters 2–3 (Bars, CUSUM sampling and triple-barrier labelling)**
# *(uses the purged cross-validation of chapter 7)*
#
# ## 1 · Introduction
# Chapters 2 and 3 of López de Prado argue that standard clock-time bars and fixed-horizon signs are the wrong inputs
# to a financial classifier: **dollar bars** equalise market activity, **CUSUM filters** sample structural moves, and
# **triple-barrier labelling** aligns labels with path-dependent profit-taking and stop-loss rules. Two recent papers
# run that exact recipe on Binance cryptocurrency data and arrive at opposing conclusions:
#
# * [*Algorithmic crypto trading using information-driven bars, triple barrier labeling and deep learning*](https://doi.org/10.1186/s40854-025-00866-w)
#   (Grądzki et al., 2025):
#   > "CUSUM-filtered data with Triple Barrier labeling outperforms traditional time bars and next-bar prediction,
#   > achieving consistently positive trading performance even after accounting for transaction costs"
# * [*Bar construction, triple-barrier labelling and robust machine-learning prediction in cryptocurrency futures*](https://doi.org/10.1080/23322039.2026.2749158)
#   (Pindza & Mashele, 2026):
#   > "These findings provide no basis for deployment."
#
# This notebook arbitrates between those two claims on real Binance perpetual futures trades under one fixed model,
# one feature set, and one leakage-safe validation scheme: **Section 2** defines the four sampling/labelling arms and
# evaluation metrics; **Section 3** formalises the competing hypotheses and research questions; **Section 4** details
# the experimental protocol and cost model; **Sections 5–6** present findings on one month and across the frozen
# 31-symbol-month panel; **Section 7** lists follow-up research exercises.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Snippets 3.1–3.8 · Audible PDF pp. 26–34).** Companion slides:
# > [ORIE 5256 Lecture 3/10 — Data Analysis](https://ssrn.com/abstract=3257419) ·
# > Video: [*Meta-Labeling* (2026)](https://youtu.be/XkchUyk6eOI).
#
# ## 2 · Background
# Comparing bar types and labelling schemes with raw accuracy is misleading: changing the labelling horizon or bar
# clock alters both **class balance** and **return magnitude**. We therefore track two scale-comparable quantities
# evaluated out of sample via **purged 5-fold cross-validation** (`PurgedKFold`, 1% embargo):
#
# 1. **Training-majority baseline:** let $m_{\text{train}} = \operatorname{mode}(y_{\text{train}})$ be the most common
#    label in each training fold.
# 2. **Classifier edge over majority:**
#
# $$\text{edge} = \frac{1}{n}\sum_{i=1}^{n}\mathbf{1}[\hat y_i = y_i] - \frac{1}{n}\sum_{i=1}^{n}\mathbf{1}[y_i = m_{\text{train}}]. \tag{2.1}$$
#
#    A positive edge is not yet skill. If the training majority happens to be the wrong guess in the test folds, the
#    baseline falls below one half, and a model that is right less than half the time can still "beat" it. So always
#    read edge next to accuracy and the baseline.
#
# 3. **Gross and net return per bet** (for realised entry-to-exit return $r_i$ and one-way taker fee $c = 5\text{ bps}$):
#
# $$\text{gross} = \mathbb{E}[\hat y_i\, r_i], \qquad \text{net} = \mathbb{E}[\hat y_i\, r_i] - 2c. \tag{2.2}$$
#
# > **A note on AFML Chapters 2–3 mechanics and costs.** AFML §2.3 & §3.2–3.5 designed dollar bars, CUSUM event
# > sampling, and triple-barrier labelling to reduce heteroskedasticity and encode path-dependent stops — and AFML
# > §3.6–3.7 separates *side* prediction from *meta-labelling* (filtering a high-recall primary rule to lift precision
# > and $F_1$). Here we test the raw directional pipeline without a separate alpha source: every bet pays $2c = 10\text{ bps}$
# > round trip at Binance's base USDT perpetual taker tier, so a small positive directional edge still loses money if
# > the typical move $|r_i|$ is close to or smaller than $10\text{ bps}$.
#
# We progress step by step from the textbook setup to the full AFML chapter 2–3 pipeline:
#
# | Arm | Bar clock | Event sampler | Label scheme | Horizon |
# |---|---|---|---|---|
# | **time bars, next bar** | Equal seconds (`n_bars=3000`) | Every bar | Sign of next-bar return | 1 bar |
# | **time bars, triple barrier** | Equal seconds (`n_bars=3000`) | Every bar | Volatility-scaled triple barrier | 20 bars |
# | **dollar bars, triple barrier** | Equal USDT volume (`n_bars=3000`) | Every bar | Volatility-scaled triple barrier | 20 bars |
# | **CUSUM events, triple barrier** | Equal USDT volume (`n_bars=3000`) | Symmetric CUSUM ($2\sigma$) | Volatility-scaled triple barrier | 20 bars |
#
# ## 3 · Hypotheses and research questions
# ### 3.1 Hypotheses
# * **H1** (*Grądzki et al., 2025*): CUSUM event sampling paired with triple-barrier labelling outperforms time bars
#   with next-bar labels and achieves positive net return per bet after 10 bps round-trip taker fees.
# * **H2** (*Pindza & Mashele, 2026*): Across all four bar/labelling arms, out-of-sample skill over the majority class
#   is tiny and no arm delivers positive net return after fees.
#
# ### 3.2 Research questions
# * **RQ 3.1** Does the **CUSUM + triple-barrier** arm achieve positive net return per bet after taker fees, and does
#   it outperform **time bars + next-bar**?
# * **RQ 3.2** Does **any** of the four arms produce an out-of-sample net return interval strictly above zero, or do
#   all arms fail to clear transaction costs?
#
# **Falsification rules** (frozen in `research/claims.yml` before the sweep):
# * **H1** (`ch03-cusum-triple-barrier-wins`) is **supported** if both 95% calendar-month cluster intervals lie above
#   zero (`cusum_tb_net_bps > 0` and `cusum_tb_net_bps - time_next_net_bps > 0`), **mixed** if only one does, and
#   **not supported** if neither does.
# * **H2** (`ch03-no-basis-for-deployment`) is **supported** if no arm's 95% interval for net return per bet lies
#   above zero.
#
# ## 4 · Method
# ### 4.1 Data, features, and purged CV protocol
# Every arm computes the same bar features (`afml.features.bar_features`), fits a 200-tree random forest
# (`min_samples_leaf=20`, `max_features=3`), and evaluates predictions via purged 5-fold CV with a 1% embargo so
# overlapping label spans (`t1`) never leak across train/test boundaries. The features at a bar use only that bar and
# earlier ones. The bar *size* does not: it is the month's total volume (or length) divided by 3,000, which a live
# system could not know.
#
# ### 4.2 Missing data
# The default month has no trades on 29 October 2022, and one bar's return covers that whole day. `labelling_arms` leaves
# such a return (more than an hour without a trade) out of the features, the volatility estimate and the CUSUM sums, and
# drops every label that lives through it.
#
# > **A note on what changed.** Until December 2026 this step was missing. On the default month, adding it moved the gross
# > return of some arms by many basis points, although it touches only a few labels and the features just after the gap.
# > That is a warning about how little one month's average can bear. **The results in
# > Sections 5 and 6 both use the corrected code.**
#
# The table counts the labels lost to the gap, and those that ended exactly at the entry price. The latter have no
# direction, so the forest does not train on them and `accuracy` does not grade them. But you only learn afterwards
# that a bet ended flat. A real one would still have been placed and paid the fee, so they stay in the returns per bet.

# %%
# %matplotlib inline
import numpy as np
import pandas as pd

from afml import data, experiments, weights
from afml.lab import check, compare_prediction, setup

setup()
trades = data.load_trades()
arms = experiments.labelling_arms(trades)
pd.DataFrame(
    {name: {"rows": len(d), "share up": (d["label"] > 0).sum() / (d["label"] != 0).sum(),
            "typical |move| (bps)": 1e4 * d["ret"].abs().median(),
            "dropped: spans gap": d.attrs["gap_labels"], "kept, zero return": d.attrs["zero_labels"]}
     for name, d in arms.items()}
).T.round(3)

# %% [markdown]
# Compare the round-trip taker fee (10 bps) with the typical move magnitude in each arm above.
#
# ### 🧭 Predict first
# After 10 bps round-trip fees, what will the **CUSUM + triple-barrier** arm earn per bet on this month, in bps?
# Write a number before running the next cell.

# %%
my_prediction = None  # ✏️ e.g. 3.0

# %% [markdown]
# ## 5 · Findings on one month
# > *RQ 3.1 & RQ 3.2 on the single loaded month (before and after 10 bps round-trip taker fees).*

# %%
scores = pd.DataFrame({name: experiments.score_arm(d) for name, d in arms.items()}).T
scores.insert(2, "baseline", scores["accuracy"] - scores["edge"])
for name, d in arms.items():  # overlapping bets are not independent: count each by its share of unshared life (ch. 4)
    n_eff = weights.average_uniqueness(d.index.union(pd.DatetimeIndex(d["t1"])), d["t1"]).sum()
    scores.loc[name, "rough std error (bps)"] = 1e4 * d["ret"].std() / np.sqrt(n_eff)
compare_prediction(my_prediction, scores.loc["CUSUM events, triple barrier", "net_bps"], " bps")
ax = scores[["gross_bps", "net_bps"]].plot.barh(title="per bet: before and after fees (bps), purged 5-fold CV")
ax.axvline(0, color="k", lw=1)
scores.round(3)

# %% [markdown]
# Read `accuracy`, `baseline` and `edge` together. A large `edge` with an accuracy around one half means that the baseline
# was poor, not that the model was good. Then compare `net_bps` with the last column, a rough standard error that allows
# for overlapping bets. No arm has a net return more than two standard errors above zero. On the full month one arm does
# end above zero, by much less than its own uncertainty: seen alone, it would look like a discovery. One month gives a
# single draw per arm, so do not rank the arms from it.
#
# ### ✏️ Your turn: edge over the majority class
# Implement `my_edge(y_test, y_pred, y_train)` from equation (2.1): test accuracy minus the accuracy of always
# predicting the most common *training* label. (Why must the majority class come from `y_train`, never `y_test`?)

# %%
def my_edge(y_test, y_pred, y_train) -> float:
    raise NotImplementedError  # ✏️ your code here


def reference_edge(y_test, y_pred, y_train) -> float:
    return np.mean(y_test == y_pred) - np.mean(y_test == pd.Series(y_train).mode()[0])


y = arms["dollar bars, triple barrier"]["label"].to_numpy()
half = len(y) // 2
check(my_edge, reference_edge, y[half:], np.sign(np.sin(np.arange(len(y) - half) + 1)), y[:half])

# %% [markdown]
# ## 6 · Findings beyond one month
# ### 6.1 Interpreting the panel
# The frozen panel (`research/results/03x.csv`) runs all four arms on 31 symbol-months across 6 Binance perpetuals
# and 23 calendar months. All 95% confidence intervals resample whole calendar months (`afml.stats.cluster_ci`) so
# cross-coin correlation within the same calendar month does not narrow the intervals artificially.
#
# > **This panel was rerun after three corrections.** The first version had three faults. (1) Five of the 31 symbol-months,
# > all from 2026-10 (1000BONK, 1000SHIB, DOGE, SOL and WIF), contain a full day without trades, which was treated as a
# > market move. (2) The embargo of the purged cross-validation sat inside the purged zone, so it removed too little; that
# > one touched every month. (3) Bets that ended exactly at the entry price were left out of the returns, although they
# > would have paid the fee. The decision rules were written before the first run and did not change. Individual months
# > moved by several basis points; the averages moved far less, and both verdicts are the same.

# %%
panel = experiments.panel("03x")
keys = {"time_next": "time bars, next bar", "time_tb": "time bars, triple barrier",
        "dollar_tb": "dollar bars, triple barrier", "cusum_tb": "CUSUM events, triple barrier"}
panel["cusum_minus_textbook"] = panel["cusum_tb_net_bps"] - panel["time_next_net_bps"]
print(f"{len(panel)} symbol-months, {panel['symbol'].nunique()} symbols, {panel['month'].nunique()} calendar months")
for k, label in keys.items():
    pos = (panel[f"{k}_net_bps"] > 0).sum()
    print(f"{label:<30}: net > 0 in {pos:>2}/{len(panel)} months "
          f"(range {panel[f'{k}_net_bps'].min():+.2f} to {panel[f'{k}_net_bps'].max():+.2f} bps)")
display(experiments.summarise(panel, [f"{k}_edge" for k in keys]).round(4))
display(experiments.summarise(
    panel, [f"{k}_gross_bps" for k in keys] + [f"{k}_net_bps" for k in keys] + ["cusum_minus_textbook"]
).round(2))
panel[panel["cusum_tb_net_bps"] > 0][["symbol", "month", "time_next_net_bps", "cusum_tb_net_bps"]].round(2)

# %% [markdown]
# ### 6.2 CUSUM + triple barrier neither clears taker fees nor reliably beats time bars + next bar
# > *RQ 3.1 Does the CUSUM + triple-barrier arm achieve positive net return per bet after taker fees, and does it
# > outperform time bars + next-bar?*
#
# Neither condition of **H1** holds on the frozen panel. The **CUSUM + triple-barrier** arm averages **−9.03 bps** net per
# bet (95% CI `[−12.86, −6.12]` bps), strictly below zero; its gross return before fees is only **+0.97 bps**
# (`[−2.86, +3.88]` bps), an order of magnitude too small to cover 10 bps round-trip taker fees. Comparing it head to
# head against **time bars + next-bar** yields a difference of **+0.47 bps** (`[−3.19, +3.26]` bps, positive in 55% of
# symbol-months) — statistically indistinguishable from zero.
#
# **Nuance and disagreeing cases.** The CUSUM arm does post positive net returns in **3/31 (10%)** symbol-months
# (peaking at `+12.11 bps` on `1000BONKUSDT 2026-06` and `+8.07 bps` on `WIFUSDT 2024-01`), showing why single-asset
# or single-month studies can look promising by luck. Also note how our setup differs from Grądzki et al. (2025): we
# hold features and model fixed (a 200-tree random forest on basic bar features under purged 5-fold CV and 10 bps
# taker fees) rather than deep networks or maker-fee execution.
#
# ### 6.3 No bar or labelling scheme delivers deployable net returns after costs
# > *RQ 3.2 Does any of the four arms produce an out-of-sample net return interval strictly above zero, or do all
# > arms fail to clear transaction costs?*
#
# Every arm's 95% confidence interval for net return per bet lies **strictly below zero**:
# `time_next` **−9.49 bps** (`[−9.84, −9.14]`, 0/31 positive), `time_tb` **−6.74 bps** (`[−9.62, −3.49]`, 5/31
# positive), `dollar_tb` **−8.65 bps** (`[−11.63, −6.11]`, 4/31 positive), and `cusum_tb` **−9.03 bps**
# (`[−12.86, −6.12]`, 3/31 positive). Mean accuracy edge over the training majority class never exceeds 1.02
# percentage points (`0.0001` to `0.0102`).
#
# Interestingly, before costs, **time bars + triple barrier** achieves the highest mean gross return at **+3.26 bps**
# (`[+0.38, +6.51]` bps) and **time bars + next bar** shows a tiny but consistent gross edge (**+0.51 bps**,
# `[+0.16, +0.86]` bps; accuracy edge `0.0102`, `[0.0045, 0.0170]`). Neither survives taker fees, supporting **H2**
# (*Pindza & Mashele, 2026*): changing bars and labels alone does not manufacture tradable alpha.
#
# ### 6.4 Summary of findings (corrected sweep)
#
# | Research question | Claim (`research/claims.yml`) | Panel evidence (31 symbol-months, 95% CI) | Verdict |
# |---|---|---|---|
# | **RQ 3.1** CUSUM+TB net > 0 and > time+next | `ch03-cusum-triple-barrier-wins` | Net `−9.03 [−12.86, −6.12]`; diff `+0.47 [−3.19, +3.26]` | **Not supported** |
# | **RQ 3.2** No arm has net return CI > 0 | `ch03-no-basis-for-deployment` | Best arm `time_tb` is `−6.74 [−9.62, −3.49]` bps | **Supported** |
#
# * **6.2** Under a fixed random forest and 10 bps taker fees, CUSUM + triple barrier loses 9.03 bps per bet and does
#   not beat time bars + next bar (**RQ 3.1**).
# * **6.3** All four bar/labelling arms have net-return confidence intervals entirely below zero, leaving no basis for
#   deployment on basic bar features alone (**RQ 3.2**).
#
# ## 7 · Future research and exercises
# 1. **Break-even fee.** From the gross returns in Section 6, what one-way fee would make each arm break even? Compare
#    that threshold against Binance VIP maker fees or rebates.
# 2. **Horizon-matched next-bar baseline.** The four arms differ in holding period (1 bar vs up to 20 bars). Give
#    fixed-horizon time-bar prediction a 20-bar holding period and re-compare against triple barrier.
# 3. **Meta-labelling & asymmetric barriers (AFML §3.6–3.7, Ex 3.4, Ex 3.5).** Pair a trend-following (MA crossover)
#    or mean-reversion (Bollinger) primary side with asymmetric barriers (`pt_sl=(1, 2)` or `(0, 2)`) and train the
#    forest purely as a binary `{0, 1}` meta-labeller. Does lifting precision at lower trade frequency clear 10 bps?
# 4. **Dropping rare labels & vertical zeros (AFML §3.9, Ex 3.2, Ex 3.3).** Test setting vertical-barrier touches to
#    `0` and applying `labeling.drop_rare_labels` across the four arms.
# 5. **Statistical power of the panel.** Using the cross-month spread of `cusum_tb_net_bps` above, how many independent
#    calendar months would you need to distinguish a genuine `+2 bps` net edge from zero at 95% confidence?
