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
# # 14x · Sharpe ratio inference under autocorrelation, fat tails, and multiple testing
#
# **Frontier experiment for AFML chapter 14 (Backtest statistics: PSR, MinTRL, DSR, power, and Bayesian FDR)**
#
# ## 1 · Introduction
# Chapter 14 of López de Prado introduced the **Probabilistic Sharpe Ratio (PSR)** and **Deflated Sharpe Ratio (DSR)**
# to correct Sharpe ratio inference for skewness, kurtosis, and multiple testing. Eight years later, López de Prado,
# Lipton & Zoonekynd published a comprehensive update on [quantresearch.org](https://quantresearch.org/):
# [*Sharpe Ratio Inference: A New Standard for Decision Making and Reporting*](https://doi.org/10.3905/jpm.2026.1.837)
# (Journal of Portfolio Management, 52(6), 2026; SSRN 5520741), diagnosing five recurring mistakes — chief among them:
#
# > "biased inference caused by wrongly assuming independent and identically distributed Normal returns"
#
# alongside ignoring **minimum track record length (MinTRL)**, **statistical power ($1 - \beta$)**, **effective trial
# count ($N_{\text{eff}}$)**, and **Bayesian False Discovery Rate (oFDR)**.
#
# This notebook implements and tests the 2026 standard on real Binance perpetual futures trades: **Section 2** derives
# the jointly non-Normal and AR(1) autocorrelated Sharpe variance formula, MinTRL, power, and Bayesian oFDR;
# **Section 3** defines our hypotheses, research questions, and frozen falsification rule; **Section 4** builds a
# zero-skill AR(1) bootstrap placebo from real crypto return tails; **Sections 5–6** report findings on one month and
# across all 31 symbol-months; **Section 7** outlines open extensions.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Ch. 14 §14.2–14.9, Snippets 14.1–14.5, Table 14.1 · Audible PDF pp. 120–130).** Companion slides:
# > [ORIE 5256 Lecture 6/10 — Backtesting II](https://ssrn.com/abstract=3261943) ·
# > [Sharpe Ratio Inference Seminar (2026)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5950754) ·
# > YouTube lectures: [*How to Use the Sharpe Ratio: 5 Mistakes* (2026)](https://youtu.be/c2oMeVytj2c) ·
# > [*Sharpe Ratio Inference Primer* (2026)](https://youtu.be/unhTZMpOtqc) ·
# > [*The Variance of the Sharpe Ratio* (2026)](https://youtu.be/F4WxiiDai1U) ·
# > [*The Deflated Sharpe Ratio* (2026)](https://youtu.be/jPI1oo_Ss5U) ·
# > [*The False Discovery Rate in Finance* (2026)](https://www.youtube.com/watch?v=Nw1GsVKN9hc) ·
# > Official code: [`lopezdeprado/FDR-in-Finance`](https://github.com/lopezdeprado/FDR-in-Finance),
# > [`PSR.py.txt`](https://quantresearch.org/PSR.py.txt), [`DSR.py.txt`](https://quantresearch.org/DSR.py.txt) ·
# > Companion paper: [*The Deflated Sharpe Ratio: A Unified Framework* (JPM 2026)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7198158).
#
# ## 2 · Background
# Let $r_1, \dots, r_T$ be a stationary return stream with per-observation Sharpe ratio $\widehat{SR} = \bar r / s_r$,
# skewness $\gamma_3$, non-excess kurtosis $\gamma_4$, and lag-1 autocorrelation $\rho \in (-1, 1)$.
#
# 1. **Asymptotic variance under AR(1) serial correlation and non-Normality:** let $z_t = (r_t - \mu)/\sigma$ be
#    standardised returns with skewness $\gamma_3 = \mathbb{E}[z_t^3]$, raw kurtosis $\gamma_4 = \mathbb{E}[z_t^4]$,
#    and stationary AR(1) dependence $z_t = \rho z_{t-1} + \sqrt{1 - \rho^2}\,\varepsilon_t$. Applying the delta method
#    to the influence function $\psi_t = z_t - \tfrac{1}{2}SR\,(z_t^2 - 1)$ in (2.1a), writing the long-run variance
#    as lag-0 variance plus twice the autocovariance sum in (2.1b), inserting the geometric sums
#    $\sum_{k=1}^{\infty}\rho^k = \rho/(1-\rho)$ and $\sum_{k=1}^{\infty}\rho^{2k} = \rho^2/(1-\rho^2)$ in (2.1c),
#    and collecting terms gives $\mathbb{V}[\widehat{SR}] \approx v(\rho)/(T - 1)$ in (2.1d):
#
# $$\begin{aligned}
# \psi_t &= z_t - \frac{SR}{2}\bigl(z_t^2 - 1\bigr), \tag{2.1a} \\
# v(\rho) &= \mathbb{V}[\psi_t] + 2\sum_{k=1}^{\infty}\operatorname{Cov}(\psi_t,\, \psi_{t-k}) \tag{2.1b} \\
# &= \left(1 + \frac{2\rho}{1 - \rho}\right)
#    - \left(1 + \frac{\rho}{1 - \rho} + \frac{\rho^2}{1 - \rho^2}\right)\gamma_3\,\widehat{SR}
#    + \left(1 + \frac{2\rho^2}{1 - \rho^2}\right)\frac{\gamma_4 - 1}{4}\,\widehat{SR}^2 \tag{2.1c} \\
# &= \frac{1 + \rho}{1 - \rho}
#    - \frac{1 + \rho + \rho^2}{1 - \rho^2}\,\gamma_3\,\widehat{SR}
#    + \frac{1 + \rho^2}{1 - \rho^2}\,\frac{\gamma_4 - 1}{4}\,\widehat{SR}^2. \tag{2.1d}
# \end{aligned}$$
#
#    Setting $\rho = 0$ in (2.1d) recovers Bailey & López de Prado (2012) (`quantresearch.org/PSR.py.txt`, AFML §14.7.2);
#    setting $\gamma_3 = 0, \gamma_4 = 3, \rho = 0$ recovers the naive i.i.d. Normal factor $1 + \tfrac{1}{2}\widehat{SR}^2$.
# 2. **Probabilistic Sharpe Ratio (PSR) and Minimum Track Record Length (MinTRL):**
#
# $$\operatorname{PSR}(SR^*) = \Phi\!\left(\frac{(\widehat{SR} - SR^*)\sqrt{T - 1}}{\sqrt{v(\rho)}}\right), \qquad
# \operatorname{MinTRL}(\alpha) = 1 + v(\rho)\!\left(\frac{Z_{1-\alpha}}{\widehat{SR} - SR^*}\right)^2. \tag{2.2}$$
#
# 3. **Effective number of independent trials ($N_{\text{eff}}$):** for $N$ candidate return streams with correlation
#    matrix $\mathbf{C} = [\rho_{ij}]$, the sign-invariant participation ratio
#
# $$N_{\text{eff}} = \frac{\bigl(\operatorname{tr}\mathbf{C}\bigr)^2}{\operatorname{tr}(\mathbf{C}^2)} = \frac{N^2}{\sum_{i,j}\rho_{ij}^2} \in [1, N] \tag{2.3}$$
#
#    counts identical or exact sign-flipped strategies as $1$ trial and mutually uncorrelated strategies as $N$.
# 4. **Bayesian oFDR and search-adjusted FDR (`github.com/lopezdeprado/FDR-in-Finance`):** a single $p$-value
#    $p = 1 - \operatorname{PSR}(0)$ is **not** $\mathbb{P}[H_0 \mid \text{data}]$. With trial-level null prior
#    $\pi_0 = 1 - \pi_1$, Type I error $\alpha$ (or observed $p$), Type II error $\beta$ (power $1 - \beta$), and
#    $K$ independent search trials, we obtain familywise Type I error $\alpha_K$ in (2.4a), familywise Type II error
#    $\beta_K$ in (2.4b), null-family prior $\pi_{0,K}$ in (2.4c), and **search-adjusted FDR** in (2.4d) (which
#    reduces identically to single-trial Bayesian oFDR at $K = 1$):
#
# $$\begin{aligned}
# \alpha_K &= 1 - (1 - \alpha)^K, \tag{2.4a} \\
# \beta_K &= \frac{\bigl[\pi_0(1 - \alpha) + (1 - \pi_0)\beta\bigr]^K - \bigl[\pi_0(1 - \alpha)\bigr]^K}{1 - \pi_0^K}, \tag{2.4b} \\
# \pi_{0,K} &= \pi_0^K, \tag{2.4c} \\
# \operatorname{FDR}_{\text{search}}(K) &= \mathbb{P}[H_0 \mid \text{reject}]
#   = \frac{\alpha_K\,\pi_{0,K}}{\alpha_K\,\pi_{0,K} + (1 - \beta_K)(1 - \pi_{0,K})}. \tag{2.4d}
# \end{aligned}$$
#
# > **A note on why $p = 0.05$ can still mean $> 50\%$ false discoveries — and search-adjusted FDR (`lopezdeprado/FDR-in-Finance`).**
# > If only $\pi_1 = 5\%$ of candidate rules have real skill and a test has power $1 - \beta = 0.85$, equation (2.4)
# > gives $\text{oFDR} = (0.05 \times 0.95) / (0.05 \times 0.95 + 0.85 \times 0.05) \approx \mathbf{52.8\%}$ — more than
# > half of strategies clearing a naive 5% hurdle are still noise! Worse still, López de Prado's official 2026 GitHub
# > repository [`lopezdeprado/FDR-in-Finance`](https://github.com/lopezdeprado/FDR-in-Finance) proves **identification
# > failure** (`code_table_1.py`): a $K = 10$ search over 95% nulls and a $K = 1$ no-search world with 15% nulls produce
# > nearly indistinguishable published upper tails above $c = 1.96$. Accounting for $K$ trials requires the
# > **search-adjusted FDR** (`afml.stats.search_adjusted_fdr`, `code_table_2.py`) with familywise error
# > $\alpha_K = 1 - (1 - \alpha)^K$ and null-family prior $\pi_0^K$.
#
# > **A note on AFML Chapter 14's full reporting suite (§14.2–14.8, Snippets 14.1–14.5, Table 14.1).** Sharpe-ratio
# > efficiency (§14.7) is only one of **seven** backtest-statistics families in AFML §14.2: (1) general characteristics
# > (counting **bets** ending on flatten/flip rather than raw trades, Snippets 14.1–14.2), (2) TWRR performance (§14.4),
# > (3) **runs & HHI concentration** ($h^+, h^-, h^{[t]} \in [0, 1]$, Snippet 14.3, flagging single-event outlier luck)
# > alongside **95th-percentile Drawdown & Time under Water** (Snippet 14.4), (4) implementation shortfall (§14.6),
# > (5) efficiency (non-annualised SR, PSR with raw kurtosis $\gamma_4$, DSR + **Marcos's Third Law**, Snippet 14.5),
# > (6) classification scores (§14.8, **Table 14.1** warning that predicting all-1s inflates $F_1$ whenever positives
# > outnumber negatives — flip labels so negatives are the majority before using $F_1$), and (7) disjoint-partition
# > risk attribution (§14.9). *(Note: MinBTL comes from Bailey et al. 2014 / `quantresearch.org`, complementing AFML Ch. 11 & 14.)*
#
# | Estimator / Diagnostic | Accounts for skew & kurtosis? | Accounts for AR(1) $\rho$? | Accounts for search / prior? |
# |---|---|---|---|
# | **Naive i.i.d. Normal PSR** | No ($\gamma_3=0, \gamma_4=3$) | No ($\rho = 0$) | No |
# | **AFML-2018 i.i.d. PSR** (`PSR.py.txt`) | Yes | No ($\rho = 0$) | No |
# | **2026 AR(1)+non-Normal PSR** (eq. 2.1–2.2) | Yes | Yes | No |
# | **DSR ($N_{\text{eff}}$) & Bayesian oFDR** (eq. 2.3–2.4) | Yes | Yes | **Yes** |
#
# ## 3 · Hypotheses and research questions
# ### 3.1 Hypothesis
# * **H1.** Violating the i.i.d. Normal assumption inflates 5% Sharpe-test false alarms on autocorrelated non-Normal
#   returns, while the 2026 AR(1)+non-Normal PSR restores 5% calibration and materially shifts single-test PSR on real
#   crypto strategy searches.
#
# ### 3.2 Research questions
# * **RQ 3.1** On zero-skill AR(1) ($\rho = 0.5$) resamples of real crypto dollar-bar returns, what 5% false-alarm
#   rates do naive i.i.d. Normal PSR, AFML-2018 i.i.d. PSR, and 2026 AR(1)+non-Normal PSR produce?
# * **RQ 3.2** On real 48-rule gross searches over Binance perpetual dollar bars, how much does the AR(1)+non-Normal
#   adjustment move `PSR` (`|psr_naive - psr_ar1|`) and `MinTRL`, compared with multiple testing (`DSR`, $N_{\text{eff}}$)
#   and Bayesian `oFDR`?
#
# **Falsification rule** (frozen in `research/claims.yml` before running the sweep): **H1**
# (`ch14-sharpe-inference-pitfalls`) is **supported** if at $\rho = 0.5$ the naive i.i.d. Normal 5% false-alarm
# interval lies above 10%, the AR(1) non-Normal PSR interval lies below 10%, **and** on real 48-rule gross winners
# `|psr_naive - psr_ar1|` has a 95% cluster interval above `0.02`; **mixed** if the placebo calibration holds without
# the `> 0.02` real-winner shift; and **not supported** if placebo calibration fails.
#
# ## 4 · Method
# ### 4.1 Real crypto tails + AR(1) zero-skill placebo
# On 3,000 scale-free dollar bars per month, we demean the real log-returns (`r0 = r - r.mean()`, preserving real
# skewness and heavy tails with true $SR = 0$), bootstrap with replacement, and pass through a stationary AR(1) filter
# across $\rho \in \{0.0, 0.25, 0.5, 0.75\}$. Where a day of trades is missing, the one return across it counts as zero.

# %%
# %matplotlib inline
import pandas as pd

from afml import data, experiments, stats
from afml.lab import check, compare_prediction, setup

setup()
trades = data.load_trades()
close = experiments.bar_close(trades)  # 3,000 dollar bars, without the step across missing data
r = experiments.bar_returns(trades)
print(f"{len(r):,} dollar-bar returns, skew = {pd.Series(r).skew():.2f}, kurtosis = {pd.Series(r).kurt() + 3:.1f}")

# %% [markdown]
# ### 🧭 Predict first
# Take 200 zero-skill AR(1) return streams ($\rho = 0.5$) bootstrapped from this month's real crypto return tails. In
# what **percentage** of streams will the naive 5% i.i.d. Normal Sharpe test (`PSR > 0.95`) raise a false alarm?

# %%
my_prediction = None  # ✏️ e.g. 5

# %% [markdown]
# ## 5 · Findings on one month
# > *RQ 3.1 On zero-skill AR(1) streams driven by real crypto return tails, how do false alarms scale with $\rho$?*

# %%
placebo = experiments.sharpe_inference_placebo(r)
compare_prediction(my_prediction, 100 * placebo.loc[0.5, "false alarms naive normal"], "%")
ax = placebo.plot(marker="o", title="5% Sharpe test false alarms on zero-skill AR(1) crypto returns")
ax.axhline(0.05, color="k", ls="--", lw=1)
ax.set_ylabel("false-alarm rate (PSR > 0.95)")
placebo.round(3)

# %% [markdown]
# Notice how both the naive Gaussian test and the AFML-2018 i.i.d. PSR climb sharply above the dashed 5% line as
# $\rho$ rises, because at $SR = 0$ the higher-moment terms vanish while $(1+\rho)/(1-\rho)$ triples variance already
# at $\rho = 0.5$ and hits $7\times$ at $\rho = 0.75$. Only the 2026 AR(1)+non-Normal PSR tracks the 5% line across
# every $\rho$.
#
# > *RQ 3.2 Full 2026 inference dashboard on the winning gross rule from this month's 48-rule search:*

# %%
trials = experiments.rule_search(close, fee=0.0)
sr = trials.apply(stats.sharpe)
best = trials[sr.idxmax()]
n_eff = stats.effective_trials(trials)
psr_ar1 = stats.psr(best, autocorr=True)
pwr = stats.sharpe_power(best, sr_alt=0.05, alpha=0.05, autocorr=True)
pd.Series({
    "winning rule": sr.idxmax(),
    "per-bar Sharpe": sr.max(),
    "lag-1 autocorr ρ": stats.lag1_autocorr(best),
    "PSR (naive normal)": stats.psr(best, normal=True),
    "PSR (AFML 2018 iid)": stats.psr(best),
    "PSR (2026 AR1 + moments)": psr_ar1,
    "MinTRL (bars, 95% conf)": stats.min_trl(best, autocorr=True),
    "effective trials N_eff (of 48)": n_eff,
    "DSR (raw 48 trials)": stats.dsr(best, sr),
    "DSR (2026 AR1 + N_eff)": stats.dsr(best, sr, autocorr=True, n_eff=n_eff),
    "power at SR1 = 0.05": pwr,
    "Bayesian oFDR (π1 = 5%, single trial)": stats.bayesian_fdr(1.0 - psr_ar1, pwr, prior_true=0.05),
    "search-adjusted FDR (π1 = 5%, K = N_eff)": stats.search_adjusted_fdr(
        1.0 - psr_ar1, pwr, prior_true=0.05, n_trials=n_eff
    ),
})

# %% [markdown]
# ### ✏️ Your turn: Minimum Track Record Length (`min_trl`)
# Implement `my_min_trl(returns, benchmark, alpha)` from equation (2.2) (using the non-Normal i.i.d. variance
# `stats.sharpe_var(returns)` and returning `np.inf` whenever `sharpe(returns) <= benchmark`). Compare against
# `stats.min_trl` (matching `quantresearch.org/PSR.py.txt`).

# %%
def my_min_trl(returns, benchmark: float = 0.0, alpha: float = 0.05) -> float:
    raise NotImplementedError  # ✏️ your code here


check(my_min_trl, stats.min_trl, best, 0.0, 0.05)

# %% [markdown]
# ## 6 · Findings beyond one month
# ### 6.1 Interpreting the panel
# The frozen panel (`research/results/14x.csv`) runs both the 200-draw AR(1) bootstrap placebo ($\rho \in \{0, 0.5\}$)
# and the 48-rule gross-search inference dashboard across all 31 symbol-months (6 Binance perpetuals, 23 calendar
# months), reporting 95% calendar-month cluster bootstrap intervals (`afml.stats.cluster_ci`).

# %%
panel = experiments.panel("14x")
print(f"{len(panel)} symbol-months, {panel['symbol'].nunique()} symbols, {panel['month'].nunique()} calendar months")
print(f"real gross winners with PSR > 0.95: naive {(panel['psr_naive'] > 0.95).sum()}/{len(panel)}, "
      f"AR(1) {(panel['psr_ar1'] > 0.95).sum()}/{len(panel)}")
print(f"real gross winners with DSR > 0.95: raw 48 trials {(panel['dsr_raw'] > 0.95).sum()}/{len(panel)}, "
      f"AR(1)+N_eff {(panel['dsr_ar1_neff'] > 0.95).sum()}/{len(panel)}")
print(f"Bayesian oFDR > 50% (π1 = 5%, SR1 = 0.05): {(panel['ofdr_005'] > 0.50).sum()}/{len(panel)} "
      f"({(panel['ofdr_005'] > 0.50).mean():.1%})")
print(f"N_eff range across 48 rules: {panel['n_eff'].min():.2f} to {panel['n_eff'].max():.2f} "
      f"(median {panel['n_eff'].median():.2f}); max |psr_naive - psr_ar1| = {panel['psr_abs_diff'].max():.4f}")

ax = panel[["fa_naive_50", "fa_iid_50", "fa_ar1_50"]].rename(
    columns={"fa_naive_50": "naive normal", "fa_iid_50": "AFML-2018 iid PSR", "fa_ar1_50": "2026 AR(1) PSR"}
).plot.box(title="5% false-alarm rate at ρ = 0.5 across 31 symbol-months")
ax.axhline(0.05, color="k", ls="--", lw=1)

display(experiments.summarise(
    panel,
    ["fa_naive_00", "fa_ar1_00", "fa_naive_50", "fa_iid_50", "fa_ar1_50",
     "best_sharpe", "best_rho1", "best_kurt", "psr_naive", "psr_ar1", "psr_abs_diff",
     "min_trl_naive", "min_trl_ar1", "n_eff", "dsr_raw", "dsr_ar1_neff", "power_005", "ofdr_005"],
).round(4))

# %% [markdown]
# ### 6.2 On autocorrelated crypto returns ($\rho = 0.5$), AR(1) PSR slashes false alarms from 18.3% back to 5.2%
# > *RQ 3.1 On zero-skill AR(1) ($\rho = 0.5$) resamples of real crypto dollar-bar returns, what 5% false-alarm rates
# > do naive i.i.d. Normal PSR, AFML-2018 i.i.d. PSR, and 2026 AR(1)+non-Normal PSR produce?*
#
# The placebo calibration result is clean and decisive. At $\rho = 0.5$, the naive i.i.d. Normal test over-rejects at
# **18.3%** (`95% CI [17.1%, 19.2%]`, well above 10%) and AFML-2018 i.i.d. PSR is virtually identical at **18.2%**
# (`[17.1%, 19.2%]`). Switching to the 2026 AR(1)+non-Normal variance formula restores calibration straight back to
# **5.2%** (`[4.5%, 5.8%]`, strictly below 10% and right on the nominal 5% rate). At $\rho = 0$, all three tests sit
# near 5.7%–5.8%, confirming that serial correlation is the dominant driver of false-positive inflation near the null.
#
# ### 6.3 On liquid crypto bar searches, single-test PSR barely moves — multiple testing and Bayesian oFDR dominate
# > *RQ 3.2 On real 48-rule gross searches over Binance perpetual dollar bars, how much does the AR(1)+non-Normal
# > adjustment move `PSR` (`|psr_naive - psr_ar1|`) and `MinTRL`, compared with multiple testing (`DSR`, $N_{\text{eff}}$)
# > and Bayesian `oFDR`?*
#
# **Candid nuance and why the verdict is `mixed`.** Across our 31 real symbol-months, the third pre-committed
# condition (`|psr_naive - psr_ar1| > 0.02`) is **not** met: `psr_abs_diff` averages just **0.0032** (`[0.0021, 0.0049]`,
# maximum `0.0152`), and `min_trl_ar1` (`2,922` bars) sits close to `min_trl_naive` (`2,875` bars). Why? Even though
# kurtosis is huge (`best_kurt = 26.4`), per-bar Sharpe is small (`best_sharpe = 0.0347`, so $SR^2 \approx 0.0012$)
# and liquid Binance perpetual rules exhibit very little lag-1 return autocorrelation (`best_rho1 = 0.0154`) — unlike
# smoothed monthly hedge-fund or illiquid private-asset returns where $\rho \in [0.2, 0.6]$ and monthly $SR \sim 0.3$.
#
# By contrast, the *other* two pillars of López de Prado, Lipton & Zoonekynd (2026) transform the conclusion completely:
# * **Effective trials & DSR:** the 48 correlated rules collapse to just **$N_{\text{eff}} = 3.63$** (`[3.40, 3.82]`)
#   effective independent trials; raw 48-trial DSR averages `0.405` (`0/31` pass `> 0.95`), and even adjusting down to
#   $N_{\text{eff}} = 3.63$ yields mean `dsr_ar1_neff = 0.821` (`[0.798, 0.844]`, passing `> 0.95` in only **2/31**
#   months versus **18/31** under single-test `PSR > 0.95`).
# * **Bayesian oFDR:** even when single-test `PSR > 0.95` triggers in **18/31** months with healthy power (`0.854`),
#   the posterior false-discovery probability under a 5% prior averages **43.1%** (`[36.6%, 50.5%]`) and exceeds **50%**
#   in **14/31 (45.2%)** symbol-months!
#
# ### 6.4 Summary of findings
#
# | Research question | Panel evidence (31 symbol-months, 95% cluster CI) | Verdict |
# |---|---|---|
# | **RQ 3.1** AR(1) $\rho=0.5$ false-alarm calibration | Naive `18.3% [17.1%, 19.2%]` → AR(1) PSR `5.2% [4.5%, 5.8%]` | **Supported** |
# | **RQ 3.2** Real 48-rule winner shift (`|psr_naive - psr_ar1| > 0.02`) | Mean `0.0032 [0.0021, 0.0049]` (tiny $\hat\rho = 0.015$); `oFDR = 43.1%`, `N_eff = 3.63` | **Not supported (small $\hat\rho$)** |
#
# * **6.2** Ignoring serial correlation at $\rho = 0.5$ inflates 5% Sharpe false alarms 3.6× to 18.3%, and the 2026
#   closed-form AR(1)+non-Normal PSR restores 5.2% calibration (**RQ 3.1**).
# * **6.3** On liquid dollar-bar rule searches, serial correlation is too small to shift single-test PSR by `> 0.02`,
#   making multiple-testing deflation (`DSR` with $N_{\text{eff}}$) and Bayesian `oFDR` the decisive safeguards (**RQ 3.2**).
# * **Overall claim verdict (`ch14-sharpe-inference-pitfalls` in `research/claims.yml`):** **Mixed** on liquid Binance
#   perpetuals — the AR(1) calibration fix works exactly as derived, while real-data distortion here is driven more by
#   multiple testing and low base rates than by lag-1 return smoothing.
#
# ## 7 · Future research and exercises
# 1. **Full Chapter 14 backtest tear-sheet (AFML Ex 14.2, Ex 14.3, Snippets 14.3–14.4).** On the winning rule `best`,
#    compute positive/negative HHI return concentration ($h^+, h^-$), monthly bet-time HHI ($h^{[t]}$), and 95th-percentile
#    Drawdown and Time under Water. Does a high Sharpe hide concentrated outlier luck?
# 2. **Analytical PSR/DSR drills (AFML Ex 14.5, Ex 14.6).** Compute PSR for a 2-year monthly strategy ($T=24$,
#    $\widehat{SR}=0.456$) under Gaussian moments ($\gamma_3=0, \gamma_4=3$) vs. heavy left-skewed tails
#    ($\gamma_3=-2.448, \gamma_4=10.164$, Ex 14.5); then compute PSR and DSR ($N=100, V=0.5$) for a 5-year daily
#    strategy with annualised $SR=2.5, \gamma_3=-3, \gamma_4=10$ (Ex 14.6 — remember to de-annualise SR first!).
# 3. **High-autocorrelation strategies & prior sensitivity of oFDR.** Construct an overlapping 20-bar return stream
#    (like notebook `04x` or a smoothed monthly fund) where $\hat\rho > 0.5$ to see how many times longer `MinTRL`
#    becomes; and plot `bayesian_fdr(0.05, power=0.85, prior_true=pi)` for $\pi_1 \in [0.01, 0.50]$.
# 4. **Location-scale DSR & MinBTL.** Implement `DSR-LS` (López de Prado & Porcu, JPM 2026) adding the variance of the
#    maximum of $N_{\text{eff}}$ trials, and plot `stats.min_btl(n_trials, target_sharpe=1.0)` for $N \in [10, 10^4]$.
