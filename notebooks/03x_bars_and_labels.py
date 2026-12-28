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
#
# - Chapters 2 and 3 of López de Prado argue that standard clock-time bars and fixed-horizon signs are the wrong inputs to a financial classifier.
# - **dollar bars** equalise market activity; **CUSUM filters** sample structural moves; **triple-barrier labelling** aligns labels with path-dependent profit-taking and stop-loss rules.
# - Two recent papers run that exact recipe on Binance cryptocurrency data and arrive at opposing conclusions:
#
# * [*Algorithmic crypto trading using information-driven bars, triple barrier labeling and deep learning*](https://doi.org/10.1186/s40854-025-00866-w)
#   (Grądzki et al., 2025):
#   > "CUSUM-filtered data with Triple Barrier labeling outperforms traditional time bars and next-bar prediction,
#   > achieving consistently positive trading performance even after accounting for transaction costs"
# * [*Bar construction, triple-barrier labelling and robust machine-learning prediction in cryptocurrency futures*](https://doi.org/10.1080/23322039.2026.2749158)
#   (Pindza & Mashele, 2026):
#   > "These findings provide no basis for deployment."
#
# - This notebook arbitrates between those two claims on real Binance perpetual futures trades under one fixed model, one feature set, and one leakage-safe validation scheme.
# - **Section 2** defines the four sampling/labelling arms and evaluation metrics.
# - **Section 3** formalises the competing hypotheses and research questions.
# - **Section 4** details the experimental protocol and cost model.
# - **Sections 5–6** present findings on one month and across the frozen 31-symbol-month panel.
# - **Section 7** lists follow-up research exercises.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Snippets 3.1–3.8 · Audible PDF pp. 26–34).** Companion slides:
# > [ORIE 5256 Lecture 3/10 — Data Analysis](https://ssrn.com/abstract=3257419) ·
# > Video: [*Meta-Labeling* (2026)](https://youtu.be/XkchUyk6eOI).
#
# ## 2 · Background
#
# - Comparing bar types and labelling schemes with raw accuracy is misleading.
# - Changing the labelling horizon or bar clock alters both **class balance** and **return magnitude**.
# - Therefore track two scale-comparable quantities evaluated strictly out of sample via **purged 5-fold cross-validation** (`PurgedKFold`, 1% embargo):
#
# 1. **Training-majority baseline:** let $m_{\text{train}} = \operatorname{mode}(y_{\text{train}})$ be the most common
#    label in each training fold.
# 2. **Classifier edge over majority:**
#
# $$\text{edge} = \frac{1}{n}\sum_{i=1}^{n}\mathbf{1}[\hat y_i = y_i] - \frac{1}{n}\sum_{i=1}^{n}\mathbf{1}[y_i = m_{\text{train}}]. \tag{2.1}$$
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
#
# ### 3.1 Hypotheses
#
# * **H1** (*Grądzki et al., 2025*): CUSUM event sampling paired with triple-barrier labelling outperforms time bars
#   with next-bar labels and achieves positive net return per bet after 10 bps round-trip taker fees.
# * **H2** (*Pindza & Mashele, 2026*): Across all four bar/labelling arms, out-of-sample skill over the majority class
#   is tiny and no arm delivers positive net return after fees.
#
# ### 3.2 Research questions
#
# * **RQ 3.1** Does the **CUSUM + triple-barrier** arm achieve positive net return per bet after taker fees, and does
#   it outperform **time bars + next-bar**?
# * **RQ 3.2** Does **any** of the four arms produce an out-of-sample net return interval strictly above zero, or do
#   all arms fail to clear transaction costs?
#
# - **Falsification rules** (frozen in `research/claims.yml` before the sweep):
# - **H1** (`ch03-cusum-triple-barrier-wins`) is **supported** if both 95% calendar-month cluster intervals lie above zero (`cusum_tb_net_bps > 0` and `cusum_tb_net_bps - time_next_net_bps > 0`).
# - **H1** is **mixed** if only one does.
# - **H1** is **not supported** if neither does.
# - **H2** (`ch03-no-basis-for-deployment`) is **supported** if no arm's 95% interval for net return per bet lies above zero.
#
# ## 4 · Method
#
# ### 4.1 Data, features, and purged CV protocol
#
# - Every arm computes the same leak-free bar features (`afml.features.bar_features`).
# - Fits a 200-tree random forest (`min_samples_leaf=20`, `max_features=3`).
# - Evaluates predictions via purged 5-fold CV with a 1% embargo so overlapping label spans (`t1`) never leak across train/test boundaries.

# %%
# %matplotlib inline
import numpy as np
import pandas as pd

from afml import data, experiments
from afml.lab import check, compare_prediction, setup

setup()
trades = data.load_trades()
arms = experiments.labelling_arms(trades)
pd.DataFrame(
    {name: {"rows": len(d), "share up": (d["label"] > 0).mean(),
            "typical |move| (bps)": 1e4 * d["ret"].abs().median()}
     for name, d in arms.items()}
).T.round(3)

# %% [markdown]
# Compare the round-trip taker fee (10 bps) with the typical move magnitude in each arm above.
#
# ### 🧭 Predict first
#
# After 10 bps round-trip fees, what will the **CUSUM + triple-barrier** arm earn per bet on this month, in bps?
# Write a number before running the next cell.

# %%
my_prediction = None  # ✏️ e.g. 3.0

# %% [markdown]
# ## 5 · Findings on one month
#
# > *RQ 3.1 & RQ 3.2 on the single loaded month (before and after 10 bps round-trip taker fees).*

# %%
scores = pd.DataFrame({name: experiments.score_arm(d) for name, d in arms.items()}).T
compare_prediction(my_prediction, scores.loc["CUSUM events, triple barrier", "net_bps"], " bps")
ax = scores[["gross_bps", "net_bps"]].plot.barh(title="per bet: before and after fees (bps), purged 5-fold CV")
ax.axvline(0, color="k", lw=1)
scores.round(3)

# %% [markdown]
# Inspect both `edge` and the gap between `gross_bps` and `net_bps` above. One month provides only a single draw per
# arm, and individual bet returns are far noisier than their mean — do not rank the arms from one month alone.
#
# ### ✏️ Your turn: edge over the majority class
#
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
#
# ### 6.1 Interpreting the panel
#
# - Frozen panel: `research/results/03x.csv`.
# - Runs all four arms on 31 symbol-months.
# - Covers 6 Binance perpetuals and 23 calendar months.
# - All 95% confidence intervals resample whole calendar months (`afml.stats.cluster_ci`).
# - This prevents cross-coin correlation within the same calendar month from narrowing the intervals artificially.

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
#
# > *RQ 3.1 Does the CUSUM + triple-barrier arm achieve positive net return per bet after taker fees, and does it
# > outperform time bars + next-bar?*
#
# Neither condition of **H1** holds on this panel. The **CUSUM + triple-barrier** arm averages **−9.08 bps** net per
# bet (95% CI `[−12.75, −6.35]` bps), strictly below zero; its gross return before fees is only **+0.92 bps**
# (`[−2.75, +3.65]` bps), an order of magnitude too small to cover 10 bps round-trip taker fees. Comparing it head to
# head against **time bars + next-bar** yields a difference of **+0.41 bps** (`[−3.23, +3.09]` bps, positive in 48% of
# symbol-months) — statistically indistinguishable from zero.
#
# - **Nuance and disagreeing cases.** CUSUM arm posts positive net returns in **5/31 (16%)** symbol-months.
# - Peaks at `+11.04 bps` on `1000BONKUSDT 2026-06` and `+5.19 bps` on `1000SHIBUSDT 2024-01`.
# - Single-asset or single-month studies can look promising by luck.
# - Setup differs from Grądzki et al. (2025): features and model held fixed.
# - Fixed setup: a 200-tree random forest on basic bar features under purged 5-fold CV and 10 bps taker fees, rather than deep networks or maker-fee execution.
#
# ### 6.3 No bar or labelling scheme delivers deployable net returns after costs
#
# > *RQ 3.2 Does any of the four arms produce an out-of-sample net return interval strictly above zero, or do all
# > arms fail to clear transaction costs?*
#
# - Every arm's 95% confidence interval for net return per bet lies **strictly below zero**.
# - `time_next` **−9.49 bps** (`[−9.74, −9.20]`, 0/31 positive).
# - `time_tb` **−6.59 bps** (`[−9.62, −3.06]`, 5/31 positive).
# - `dollar_tb` **−8.52 bps** (`[−11.57, −5.96]`, 5/31 positive).
# - `cusum_tb` **−9.08 bps** (`[−12.75, −6.35]`, 5/31 positive).
# - Mean accuracy edge over the training majority class never exceeds 1.14 percentage points (`0.0017` to `0.0114`).
#
# - Before costs, **time bars + triple barrier** achieves the highest mean gross return at **+3.41 bps** (`[+0.38, +6.94]` bps).
# - **time bars + next bar** shows a tiny but consistent gross edge (**+0.51 bps**, `[+0.26, +0.80]` bps; accuracy edge `0.0089`, `[0.0034, 0.0154]`).
# - Neither survives taker fees.
# - This supports **H2** (*Pindza & Mashele, 2026*): changing bars and labels alone does not manufacture tradable alpha.
#
# ### 6.4 Summary of findings
#
# | Research question | Claim (`research/claims.yml`) | Panel evidence (31 symbol-months, 95% CI) | Verdict |
# |---|---|---|---|
# | **RQ 3.1** CUSUM+TB net > 0 and > time+next | `ch03-cusum-triple-barrier-wins` | Net `−9.08 [−12.75, −6.35]`; diff `+0.41 [−3.23, +3.09]` | **Not supported** |
# | **RQ 3.2** No arm has net return CI > 0 | `ch03-no-basis-for-deployment` | Best arm `time_tb` is `−6.59 [−9.62, −3.06]` bps | **Supported** |
#
# * **6.2** Under a fixed random forest and 10 bps taker fees, CUSUM + triple barrier loses 9.08 bps per bet and does
#   not beat time bars + next bar (**RQ 3.1**).
# * **6.3** All four bar/labelling arms have net-return confidence intervals entirely below zero, leaving no basis for
#   deployment on basic bar features alone (**RQ 3.2**).
#
# ## 7 · Future research and exercises
#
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
