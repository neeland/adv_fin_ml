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
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Ch. 14, Snippets 14.1–14.5 · Audible PDF pp. 120–130).** Companion slides:
# > [ORIE 5256 Lecture 6/10 — Backtesting II](https://ssrn.com/abstract=3261943) ·
# > [Sharpe Ratio Inference Seminar (2026)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5950754) ·
# > Videos: [*How to Use the Sharpe Ratio* (2026)](https://youtu.be/c2oMeVytj2c) ·
# > [*The Variance of the Sharpe Ratio* (2026)](https://youtu.be/F4WxiiDai1U) ·
# > [*The Deflated Sharpe Ratio* (2026)](https://youtu.be/jPI1oo_Ss5U) ·
# > Official code: [`PSR.py.txt`](https://quantresearch.org/PSR.py.txt), [`DSR.py.txt`](https://quantresearch.org/DSR.py.txt) ·
# > Companion paper: [*The Deflated Sharpe Ratio: A Unified Framework* (JPM 2026)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7198158).
#
# ## 2 · Background
# Let $r_1, \dots, r_T$ be a stationary return stream with per-observation Sharpe ratio $\widehat{SR} = \bar r / s_r$,
# skewness $\gamma_3$, non-excess kurtosis $\gamma_4$, and lag-1 autocorrelation $\rho \in (-1, 1)$.
#
# 1. **Asymptotic variance under AR(1) serial correlation and non-Normality:** applying the delta method to
#    $\psi_t = z_t - \tfrac{SR}{2}(z_t^2 - 1)$ for stationary AR(1) $z_t = \rho z_{t-1} + \sqrt{1 - \rho^2}\,\varepsilon_t$
#    and summing geometric autocovariance series $\sum_{k=1}^\infty \rho^k$ and $\sum_{k=1}^\infty \rho^{2k}$ yields
#    $\operatorname{Var}(\widehat{SR}) \approx v(\rho) / (T - 1)$ with
#
# $$v(\rho) = \frac{1 + \rho}{1 - \rho} - \frac{1 + \rho + \rho^2}{1 - \rho^2}\,\gamma_3\,\widehat{SR} + \frac{1 + \rho^2}{1 - \rho^2}\,\frac{\gamma_4 - 1}{4}\,\widehat{SR}^2. \tag{2.1}$$
#
#    Setting $\rho = 0$ recovers Bailey & López de Prado (2012) (`quantresearch.org/PSR.py.txt`, AFML 14.7.2); setting
#    $\gamma_3 = 0, \gamma_4 = 3, \rho = 0$ recovers the naive i.i.d. Normal variance $1 + \tfrac{1}{2}\widehat{SR}^2$.
# 2. **Probabilistic Sharpe Ratio (PSR) and Minimum Track Record Length (MinTRL):**
#
# $$\text{PSR}(SR^*) = \Phi\!\left(\frac{(\widehat{SR} - SR^*)\sqrt{T - 1}}{\sqrt{v(\rho)}}\right), \qquad
# \text{MinTRL}(\alpha) = 1 + v(\rho)\left(\frac{Z_{1-\alpha}}{\widehat{SR} - SR^*}\right)^2. \tag{2.2}$$
#
# 3. **Effective number of independent trials ($N_{\text{eff}}$):** for a matrix of $N$ candidate return streams with
#    correlation matrix $C = [\rho_{ij}]$, the sign-invariant participation ratio
#
# $$N_{\text{eff}} = \frac{(\operatorname{tr} C)^2}{\operatorname{tr}(C^2)} = \frac{N^2}{\sum_{i,j}\rho_{ij}^2} \in [1, N] \tag{2.3}$$
#
#    counts identical or exact sign-flipped strategies as $1$ trial and uncorrelated strategies as $N$.
# 4. **Statistical power ($1 - \beta$) and Bayesian observed False Discovery Rate (oFDR):** a single $p$-value
#    $p = 1 - \text{PSR}(0)$ is **not** $P(H_0 \mid \text{data})$. With prior probability $\pi_1$ that a strategy is
#    genuine and test power $1 - \beta$ against an alternative $SR_1$:
#
# $$\text{oFDR} = P(H_0 \mid \text{observed } p) = \frac{p\,(1 - \pi_1)}{p\,(1 - \pi_1) + (1 - \beta)\,\pi_1}. \tag{2.4}$$
#
# > **A note on why $p = 0.05$ can still mean $> 50\%$ false discoveries.** If only $\pi_1 = 5\%$ of candidate rules
# > have real skill and a test has power $1 - \beta = 0.85$, equation (2.4) gives
# > $\text{oFDR} = (0.05 \times 0.95) / (0.05 \times 0.95 + 0.85 \times 0.05) \approx \mathbf{52.8\%}$ — more than half
# > of strategies clearing a naive 5% hurdle are still noise!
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
# across $\rho \in \{0.0, 0.25, 0.5, 0.75\}$.

# %%
# %matplotlib inline
import pandas as pd

from afml import bars, data, experiments, stats
from afml.lab import check, compare_prediction, setup

setup()
trades = data.load_trades()
close = bars.dollar_bars(trades, trades["dollar"].sum() / 3000)["close"]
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
    "Bayesian oFDR (π1 = 5%)": stats.bayesian_fdr(1.0 - psr_ar1, pwr, prior_true=0.05),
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
# condition (`|psr_naive - psr_ar1| > 0.02`) is **not** met: `psr_abs_diff` averages just **0.0033** (`[0.0021, 0.0049]`,
# maximum `0.0152`), and `min_trl_ar1` (`2,942` bars) sits close to `min_trl_naive` (`2,895` bars). Why? Even though
# kurtosis is huge (`best_kurt = 26.5`), per-bar Sharpe is small (`best_sharpe = 0.0345`, so $SR^2 \approx 0.0012$)
# and liquid Binance perpetual rules exhibit very little lag-1 return autocorrelation (`best_rho1 = 0.0155`) — unlike
# smoothed monthly hedge-fund or illiquid private-asset returns where $\rho \in [0.2, 0.6]$ and monthly $SR \sim 0.3$.
#
# By contrast, the *other* two pillars of López de Prado, Lipton & Zoonekynd (2026) transform the conclusion completely:
# * **Effective trials & DSR:** the 48 correlated rules collapse to just **$N_{\text{eff}} = 3.63$** (`[3.40, 3.82]`)
#   effective independent trials; raw 48-trial DSR averages `0.406` (`0/31` pass `> 0.95`), and even adjusting down to
#   $N_{\text{eff}} = 3.63$ yields mean `dsr_ar1_neff = 0.820` (`[0.797, 0.843]`, passing `> 0.95` in only **2/31**
#   months versus **18/31** under single-test `PSR > 0.95`).
# * **Bayesian oFDR:** even when single-test `PSR > 0.95` triggers in **18/31** months with healthy power (`0.854`),
#   the posterior false-discovery probability under a 5% prior averages **43.5%** (`[37.0%, 50.5%]`) and exceeds **50%**
#   in **16/31 (51.6%)** symbol-months!
#
# ### 6.4 Summary of findings
#
# | Research question | Panel evidence (31 symbol-months, 95% cluster CI) | Verdict |
# |---|---|---|
# | **RQ 3.1** AR(1) $\rho=0.5$ false-alarm calibration | Naive `18.3% [17.1%, 19.2%]` → AR(1) PSR `5.2% [4.5%, 5.8%]` | **Supported** |
# | **RQ 3.2** Real 48-rule winner shift (`|psr_naive - psr_ar1| > 0.02`) | Mean `0.0033 [0.0021, 0.0049]` (tiny $\hat\rho = 0.016$); `oFDR = 43.5%`, `N_eff = 3.63` | **Not supported (small $\hat\rho$)** |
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
# 1. **High-autocorrelation strategies.** Construct an overlapping 20-bar return stream (like notebook `04x` or an
#    illiquid smoothed monthly fund) where $\hat\rho > 0.5$ and recompute `psr_naive`, `psr_ar1`, and `min_trl_ar1`.
#    How many times longer does `MinTRL` become?
# 2. **Prior sensitivity of oFDR.** Plot `bayesian_fdr(0.05, power=0.85, prior_true=pi)` for $\pi_1 \in [0.01, 0.50]$.
#    How small a $p$-value is required to keep `oFDR < 10%` when $\pi_1 = 0.05$?
# 3. **Location-scale DSR (López de Prado & Porcu 2026).** Implement `DSR-LS` from `doi:10.3905/jpm.2026.070`, adding
#    the variance of the maximum of $N_{\text{eff}}$ trials alongside its expected value, and compare against `dsr_ar1_neff`.
# 4. **Minimum Backtest Length (`stats.min_btl`).** Using `stats.min_btl(n_trials, target_sharpe=1.0)`, plot how many
#    years of daily backtest history are required to avoid overfitting as $N$ grows from $10$ to $10{,}000$ trials.
