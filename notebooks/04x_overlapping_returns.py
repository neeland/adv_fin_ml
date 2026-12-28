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
# # 04x · Overlapping returns manufacture momentum
#
# **Frontier experiment for AFML chapter 4 (Sample weights)**
#
# ## 1 · Introduction
#
# - Chapter 4 of López de Prado argues **overlapping labels** are not independent observations, so a sample of $n$ rows carries far fewer than $n$ independent draws.
# - In time-series momentum studies, that assumption is routinely violated: every bar contributes a row whose target spans the next $L$ bars.
# - [*How Overlapping Returns Inflate Measured Time Series Momentum*](https://doi.org/10.3390/jrfm19010046) (Ahn et al., 2026) tests what happens when overlap is removed:
#
# > "the monotonic look-back profile becomes weaker and less systematic when non-overlapping returns are used"
#
# - Notebook follows an empirical-report structure to test that claim on real cryptocurrency perpetual trades.
# - **Section 2** derives why overlap breaks the naive $t$-statistic and introduces two remedies.
# - **Section 3** states our falsifiable hypothesis and research questions.
# - **Section 4** sets up the data and a distribution-preserving placebo.
# - **Sections 5–6** report findings on the default month and across a frozen 31-symbol-month panel.
# - **Section 7** outlines open extensions.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Snippets 4.1–4.11 · Audible PDF pp. 35–45).** Companion slides:
# > [ORIE 5256 Lecture 3/10 — Data Analysis](https://ssrn.com/abstract=3257419) ·
# > Overview: [Uniqueness Weighting & Sequential Bootstrap](https://quantresearch.org/Innovations.htm).
#
# ## 2 · Background
#
# Let $r_1, \dots, r_T$ be dollar-bar log-returns. To test time-series momentum at **look-back** $L$, define the
# cumulative log-price $C_t = \sum_{j=1}^{t} r_j$ and construct paired past and future $L$-bar returns at step size $s$:
#
# 1. **Past window return:** $x_t = C_t - C_{t-L} = \sum_{j=t-L+1}^{t} r_j$.
# 2. **Future window return:** $y_t = C_{t+L} - C_t = \sum_{j=t+1}^{t+L} r_j$.
# 3. **Sample correlation** $\hat\rho = \operatorname{Corr}(x_t, y_t)$ across $n$ rows sampled at stride $s$.
# 4. **Naive Student $t$-statistic:**
#
# $$t_{\text{naive}} = \hat\rho\sqrt{\frac{n - 2}{1 - \hat\rho^2}}. \tag{2.1}$$
#
# - Equation (2.1) assumes the $n$ pairs $(x_t, y_t)$ are mutually independent.
# - When $s = 1$, consecutive rows share $L - 1$ of their $L$ bars in both $x_t$ and $y_t$.
# - $\operatorname{Var}(\hat\rho)$ is far larger than $(n-2)^{-1}$.
# - $|t_{\text{naive}}|$ is mechanically inflated even when $r_t$ is pure i.i.d. noise.
#
# > **A note on AFML Chapter 4's "overlap" and effective sample size (§4.2–4.5).** Two rows overlap whenever their
# > return windows share at least one underlying bar — AFML §4.2 likens this to spilling blood from each patient tube
# > into neighbouring tubes. Even when bar returns are strictly i.i.d., bar concurrency reaches $c_t \approx L$,
# > average uniqueness falls to $\bar u_i = \frac{1}{L}\sum_t c_t^{-1} \approx 1/L$, and $n$ rows hold only
# > $n_{\text{eff}} = \sum_i \bar u_i \approx n / L$ independent pieces of information — inflating naive $t$-statistics
# > on the order of $\sqrt{L}$.
#
# Two remedies follow directly from Chapter 4:
#
# | Method | Stride $s$ | Effective sample size | Trade-off |
# |---|---|---|---|
# | **Overlapping (naive)** | $1$ | Assumes $n$ (wrong when $L > 1$) | Maximum power illusion; severe false-alarm inflation |
# | **Disjoint** | $L$ | $n_{\text{dis}} \approx T / L$ | Exact independence under i.i.d. returns; discards starting phases |
# | **Uniqueness-corrected** | $1$ | $n_{\text{eff}} = \bar u\, n \approx n / L$ | Keeps all phases; $t_{\text{corr}} = t_{\text{naive}} / \sqrt{L}$ is conservative |
#
# ## 3 · Hypotheses and research questions
#
# ### 3.1 Hypothesis
#
# * **H1.** Overlapping return windows manufacture spurious time-series momentum as the look-back $L$ grows, and
#   removing overlap eliminates the excess false-alarm rate while sharply reducing measured $|t|$ on real returns.
#
# ### 3.2 Research questions
#
# * **RQ 3.1** On shuffled returns with no serial memory, how often does the overlapping test raise a false alarm
#   ($|t| > 1.96$) at look-back $L = 48$ compared with the disjoint and uniqueness-corrected tests?
# * **RQ 3.2** On real cryptocurrency dollar-bar returns at $L = 48$, does measured $|t|$ fall when overlapping rows
#   are replaced by disjoint rows?
#
# - **Falsification rule** (frozen in `research/claims.yml` before running the panel sweep).
# - **H1** is supported if, at $L = 48$, the 95% calendar-month cluster bootstrap interval for the overlapping false-alarm rate lies above 10%.
# - Support also requires the disjoint false-alarm interval lies below 10%, and the interval for $|t_{\text{over}}| - |t_{\text{dis}}|$ on real returns lies above zero.
# - **H1** is falsified if the overlapping test stays near its nominal 5% false-alarm rate or if real $|t|$ fails to decline when overlap is removed.
#
# ## 4 · Method
#
# ### 4.1 Data and bar construction
#
# We sample dollar bars (`n_bars=3000`, scale-free threshold `dollar.sum() / 3000`) from cleaned Binance perpetual
# aggregated trades and evaluate look-backs $L \in \{1, 3, 6, 12, 24, 48\}$.

# %%
# %matplotlib inline
import pandas as pd

from afml import data, experiments, weights
from afml.lab import check, compare_prediction, setup

setup()
trades = data.load_trades()
r = experiments.bar_returns(trades)
print(f"{len(r):,} dollar-bar returns")

# %% [markdown]
# ### 4.2 A distribution-preserving placebo
#
# - Randomly permute the observed bar returns $r$ to isolate the effect of overlap from fat tails or skew.
# - Every extreme move survives, but serial order is destroyed.
# - There is **no momentum to find**.
# - A calibrated 5% test should raise a false alarm ($|t| > 1.96$) in about 5% of shuffles regardless of $L$.
#
# ### 🧭 Predict first
#
# Look-back 48, one row per bar (`step=1`), shuffled returns. In what **percentage** of shuffles will $|t| > 1.96$?

# %%
my_prediction = None  # ✏️ e.g. 5

# %% [markdown]
# ## 5 · Findings on one month
#
# > *RQ 3.1 On shuffled returns with no serial memory, how often does the overlapping test raise a false alarm
# > compared with the disjoint and uniqueness-corrected tests?*

# %%
table = experiments.overlap_table(r)
compare_prediction(my_prediction, 100 * table.loc[48, "false alarms overlapping"], "%")
fa = table.filter(like="false alarms")
ax = fa.rename(columns=lambda c: c.replace("false alarms ", "")).plot(
    marker="o", title="false alarms on returns with no memory"
)
ax.axhline(0.05, color="k", ls="--", lw=1)
ax.set_xlabel("look-back (bars)")
fa.round(2)

# %% [markdown]
# Check how the uniqueness-corrected factor relates directly to Chapter 4's **average uniqueness** $\bar u$: a target
# spanning $L$ bars, sampled once per bar, has $\bar u \approx 1/L$:

# %%
index = pd.date_range("2024-01-01", periods=len(r), freq="1min")
for L in (3, 12, 48):
    spans = pd.Series(index[L - 1:], index=index[: len(index) - L + 1])
    print(f"L={L:>2}: average uniqueness {weights.average_uniqueness(index, spans).mean():.4f}, 1/L = {1 / L:.4f}")

# %% [markdown]
# - The uniqueness-corrected test is cautious: its false-alarm rate sits below the dashed 5% line.
# - Rows separated by $k < L$ bars share only a triangular fraction $(1 - k/L)$ of each window.
# - Scaling by $\sqrt{1/L}$ slightly over-corrects compared with the exact overlapping variance (exercise 1).
#
# > *RQ 3.2 On real cryptocurrency dollar-bar returns, does measured $|t|$ survive when rows no longer overlap?*

# %%
t = table[["t overlapping", "t disjoint", "t corrected"]].abs()
ax = t.plot(marker="o", title="|t| of momentum or reversal on the real order")
ax.axhline(1.96, color="k", ls="--", lw=1)
ax.set_xlabel("look-back (bars)")
t.round(2)

# %% [markdown]
# Wherever the overlapping curve crosses 1.96 while the disjoint and corrected curves stay below it, an apparent
# momentum or reversal finding is an artefact of reusing the same bars $L$ times.
#
# ### ✏️ Your turn: the overlapping $t$-statistic
#
# Implement `my_momentum_tstat(r, lookback, step)` returning only $t$ from equation (2.1). Use a cumulative sum so
# both windows are a single vectorised subtraction; `step=1` overlaps and `step=lookback` is disjoint.

# %%
def my_momentum_tstat(r, lookback, step=1) -> float:
    raise NotImplementedError  # ✏️ your code here


def reference_tstat(r, lookback, step=1) -> float:
    return experiments.momentum_tstat(r, lookback, step)[0]


check(my_momentum_tstat, reference_tstat, r, 12, 12)

# %% [markdown]
# ## 6 · Findings beyond one month
#
# ### 6.1 Interpreting the panel
#
# - Frozen panel (`research/results/04x.csv`) repeats the full table across 31 symbol-months.
# - Panel spans 6 Binance perpetuals and 23 calendar months (`scripts/sweep.py`).
# - Because crypto assets co-move within a month, all 95% confidence intervals resample **whole calendar months** (`afml.stats.cluster_ci`).

# %%
panel = experiments.panel("04x")
panel["abs_t_drop_48"] = panel["abs_t_over_48"] - panel["abs_t_dis_48"]
print(f"{len(panel)} symbol-months, {panel['symbol'].nunique()} symbols, {panel['month'].nunique()} calendar months")
for name, col in (("overlapping", "abs_t_over_48"), ("disjoint", "abs_t_dis_48"), ("corrected", "abs_t_corr_48")):
    hits = (panel[col] > 1.96).sum()
    print(f"real |t| > 1.96 at L=48 ({name:>11}): {hits:>2}/{len(panel)} ({hits / len(panel):.1%})")
inversions = panel[panel["abs_t_drop_48"] < 0][["symbol", "month", "abs_t_over_48", "abs_t_dis_48", "abs_t_drop_48"]]
print(f"cases where disjoint |t| > overlapping |t| at L=48: {len(inversions)}/{len(panel)} "
      f"(max disjoint |t| among them = {inversions['abs_t_dis_48'].max():.2f})")
L = list(experiments.LOOKBACKS)
profile = pd.DataFrame(
    {name: [panel[f"abs_t_{key}_{k}"].mean() for k in L]
     for name, key in (("overlapping", "over"), ("disjoint", "dis"), ("corrected", "corr"))},
    index=L,
)
ax = profile.plot(marker="o", title="mean |t| on real returns, all 31 symbol-months")
ax.axhline(1.96, color="k", ls="--", lw=1)
ax.set_xlabel("look-back (bars)")
experiments.summarise(
    panel,
    ["fa_over_48", "fa_dis_48", "fa_corr_48", "abs_t_over_48", "abs_t_dis_48", "abs_t_corr_48", "abs_t_drop_48"],
).round(3)

# %% [markdown]
# ### 6.2 Overlapping returns inflate false alarms on noise from 4.5% to 73.9%
#
# > *RQ 3.1 On shuffled returns with no serial memory, how often does the overlapping test raise a false alarm
# > ($|t| > 1.96$) at look-back $L = 48$ compared with the disjoint and uniqueness-corrected tests?*
#
# - At $L = 48$, overlapping test falsely discovers momentum in **73.9%** of pure-noise shuffles (95% CI `[72.2%, 75.5%]`), far above both nominal 5% level and pre-committed 10% decision boundary.
# - Switching to disjoint rows restores calibration immediately: disjoint false-alarm rate is **4.5%** (`[3.9%, 5.2%]`).
# - Scaling overlapping $t$-statistic by $\sqrt{1/L}$ suppresses false alarms further to **1.8%** (`[1.3%, 2.2%]`).
# - Confirms $1/\sqrt{L}$ rule is safe against Type I error at cost of conservatism.
#
# ### 6.3 Real-return momentum $|t|$ collapses once overlap is removed
#
# > *RQ 3.2 On real cryptocurrency dollar-bar returns at $L = 48$, does measured $|t|$ fall when overlapping rows
# > are replaced by disjoint rows?*
#
# - Across all 31 symbol-months, mean $|t|$ at $L = 48$ drops from **3.653** (`[2.719, 4.523]`) under overlap to **0.775** (`[0.567, 0.945]`) when disjoint.
# - Mean drop is **+2.879** (`[1.985, 3.769]`), positive in 87.1% of symbol-months.
# - Apparent significance rate ($|t| > 1.96$) plunges from **19/31 (61.3%)** under overlap to **2/31 (6.5%)** when disjoint (virtually indistinguishable from the 5% null rate).
# - Under the uniqueness correction, apparent significance rate is **0/31 (0.0%)**.
#
# - **Nuance and disagreeing cases.** In **4/31** symbol-months (`abs_t_drop_48 < 0`), the disjoint $|t|$ slightly exceeds the overlapping $|t|$.
# - Inspection shows why this does not contradict **H1**: every one of those four cases has a small noise-level statistic (maximum disjoint $|t| = 1.53 < 1.96$).
# - Sampling phase noise in the 60-window disjoint cut happened to exceed a near-zero overlapping correlation.
#
# ### 6.4 Summary of findings
#
# Our findings against the frozen decision rule (`ch04-overlap-inflates-momentum` in `research/claims.yml`) are:
#
# | Research question | Panel evidence (31 symbol-months, 95% cluster CI) | Verdict |
# |---|---|---|
# | **RQ 3.1** False alarms on shuffled returns ($L=48$) | Overlapping `73.9% [72.2%, 75.5%]` (>10%); disjoint `4.5% [3.9%, 5.2%]` (<10%) | **Supported** |
# | **RQ 3.2** Real $|t|$ drop when disjoint ($L=48$) | `3.653 → 0.775`, drop `+2.879 [1.985, 3.769]`; `|t|>1.96` falls `61.3% → 6.5%` | **Supported** |
#
# * **6.2** Overlapping windows inflate the 5% test's false-alarm rate to 73.9% on shuffled returns, whereas disjoint
#   sampling restores nominal 4.5% calibration (**RQ 3.1**).
# * **6.3** Removing overlap collapses mean real $|t|$ at $L = 48$ from 3.65 to 0.77 and reduces apparent detections
#   from 19/31 to 2/31 (**RQ 3.2**).
# * **Overall claim verdict (`research/claims.yml`):** **Supported** on this 31-symbol-month crypto perpetual panel.
#
# ## 7 · Future research and exercises
#
# 1. **Exact overlap correction.** Derive the effective sample size when both $x_t$ and $y_t$ overlap using Bartlett's
#    formula $n_{\text{eff}} = n / \sum_k \rho_x(k)\rho_y(k)$ with triangular autocorrelations. Does its false-alarm
#    rate land closer to 5% than the conservative $1/\sqrt{L}$ rule?
# 2. **Newey–West HAC errors.** Replace the uniqueness correction with Newey–West standard errors using $L - 1$ lags.
#    In finite samples ($T = 3000$), at what $L$ does HAC still over-reject on shuffled returns?
# 3. **Power under a true signal.** Inject a true AR(1) coefficient of $0.05$ into the shuffled bar returns. At equal
#    empirical false-alarm rate (5%), which test — disjoint, uniqueness-corrected, or exact-Bartlett — detects it most
#    often?
# 4. **Link to AFML Chapters 4 & 6 (Ex 4.2, Ex 4.3).** On overlapping $L = 48$ labels, verify the strong AR(1)
#    autocorrelation of average uniqueness $\bar u_i$ itself (Ex 4.2) and connect this exact overlap illusion to
#    random-forest out-of-bag accuracy inflation in notebook `06_ensembles` (Ex 4.3).
