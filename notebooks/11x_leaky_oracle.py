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
# # 11x · The oracle that passes every test
#
# **Frontier experiment for AFML chapters 11, 12 and 14 (Backtest dangers, CSCV/PBO and backtest statistics)**
#
# ## 1 · Introduction
# Chapters 11, 12 and 14 of López de Prado build the canonical statistical defence against **selection bias under
# multiple testing**: try enough strategy variants and one will look remarkable by chance, so you must deflate its
# Sharpe ratio (**DSR**) and measure its **probability of backtest overfitting (PBO)**. Yet statistical guards inspect
# only the return matrix — never the code that produced it.
# [*What survives honest evaluation? Leakage-safe, search-aware assessment of LLM-driven trading strategy discovery*](https://arxiv.org/abs/2608.27734)
# (Gençay, 2026) highlights the blind spot:
#
# > "a deliberately leaky oracle posting a Sharpe ratio of 35 survives Deflated Sharpe and
# > probability-of-backtest-overfitting testing completely"
#
# This notebook tests that blind spot on real Binance perpetual dollar bars by injecting the simplest real-world
# pandas bug (one missing `.shift(1)`) into an otherwise honest 48-rule search: **Section 2** derives PSR, DSR, and
# PBO step by step; **Section 3** defines our hypothesis, research questions, and frozen decision rule; **Section 4**
# constructs the honest search and the single-bar leak; **Sections 5–6** present findings on one month and across all
# 31 symbol-months; **Section 7** outlines code-level leakage audits and exercises.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Ch. 11 §11.2–11.6, Snippet 11.1; Ch. 12 §12.2–12.5 · Audible PDF pp. 94–99).** Companion slides:
# > [ORIE 5256 Lecture 5/10 — Backtesting I](https://ssrn.com/abstract=3257497) ·
# > [Lecture 6/10 — Backtesting II](https://ssrn.com/abstract=3261943) ·
# > Official code: [`lopezdeprado/FDR-in-Finance`](https://github.com/lopezdeprado/FDR-in-Finance),
# > [`PSR.py.txt`](https://quantresearch.org/PSR.py.txt), [`DSR.py.txt`](https://quantresearch.org/DSR.py.txt),
# > [`CSCV_1.py.txt`](https://quantresearch.org/CSCV_1.py.txt) ·
# > YouTube lectures: [*The False Discovery Rate in Finance* (2026)](https://www.youtube.com/watch?v=Nw1GsVKN9hc) ·
# > [*Why Are Most Published Investment Factors False?* (2026)](https://youtu.be/jILpfM5e6RI) ·
# > [*How Easy Is It to Overfit a Backtest?* (2014)](https://youtu.be/7REU98IjHAw) ·
# > [*Illegitimate Science* (Wharton 2015)](https://youtu.be/KKduDAbZ4Uk) ·
# > 2026 papers: [*Being Honest in Backtest Reporting*](https://ssrn.com/abstract=3232452) ·
# > [*The Deflated Sharpe Ratio* (JPM 2026)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7198158).
#
# ## 2 · Background
# All Sharpe ratios here are **per bar** ($\widehat{SR} = \bar r / s_r$ with `ddof=1`), matching the sample length $T$.
# Accounting for non-normality and multiple trials proceeds in three steps:
#
# 1. **Probabilistic Sharpe Ratio (PSR, AFML 14.7.2):** the probability that true $SR$ exceeds a benchmark $SR^*$,
#    adjusting for sample skewness $\gamma_3$ and non-excess kurtosis $\gamma_4$ ($\gamma_4 = 3$ for a Gaussian):
#
# $$PSR(SR^*) = \Phi\!\left(\frac{(\widehat{SR} - SR^*)\sqrt{T - 1}}{\sqrt{1 - \gamma_3\,\widehat{SR} + \frac{\gamma_4 - 1}{4}\widehat{SR}^2}}\right). \tag{2.1}$$
#
# 2. **Expected maximum Sharpe under luck (False Strategy Theorem, AFML 14.7.3):** across $N$ trials with
#    cross-sectional standard deviation $\sigma_{SR}$ and Euler–Mascheroni constant $\gamma \approx 0.5772$:
#
# $$SR^*_{\text{luck}} \approx \sigma_{SR}\left[(1 - \gamma)\,\Phi^{-1}\!\left(1 - \frac{1}{N}\right) + \gamma\,\Phi^{-1}\!\left(1 - \frac{1}{Ne}\right)\right]. \tag{2.2}$$
#
# 3. **Deflated Sharpe Ratio (DSR):** evaluate equation (2.1) at $SR^* = SR^*_{\text{luck}}$.
# 4. **Probability of Backtest Overfitting (PBO, AFML §11.6) & Combinatorial Purged CV (CPCV, AFML §12.4):**
#    In CSCV (§11.6), split the $T \times N$ trial return matrix $M$ into an even number $S$ of contiguous blocks (here
#    $S = 10$, giving $\binom{10}{5} = 252$ half-sample splits $c \in C_S$). On each split, find the in-sample winner
#    $n^*$ on $J$, locate its out-of-sample relative rank $\bar\omega_c \in (0, 1)$ on $\bar J$, form the rank logit
#    $\lambda_c = \ln(\bar\omega_c / (1 - \bar\omega_c))$, and integrate the empirical logit density below zero:
#
# $$\text{PBO} = \phi = \int_{-\infty}^{0} f(\lambda)\,d\lambda = P(\bar\omega_c \le 0.5). \tag{2.3}$$
#
#    Complementarily, **CPCV (§12.4)** partitions $T$ observations into $N$ sequential groups and tests all
#    $\binom{N}{k}$ splits of $k$ test groups (with purging and embargo), stitching forecasts into
#    $\varphi[N, k] = \frac{k}{N}\binom{N}{k} = \binom{N-1}{k-1}$ complete backtest paths (eliminating walk-forward's
#    single-path overfitting and warm-up loss $\frac{T+3t_0}{4T}$, §12.2.1) and cutting path-mean Sharpe variance to
#    $\sigma^2[\bar y] = \sigma^2(\bar\rho + \frac{1-\bar\rho}{\varphi})$ (§12.5).
#
# > **A note on AFML's Seven Sins (§11.2), Marcos's Second Law (Snippet 11.1), and what return-matrix statistics cannot see.**
# > AFML §11.2 catalogues Luo et al.'s **Seven Sins of Quantitative Investing**: (1) survivorship bias, (2) **look-ahead
# > bias** (release lags, backfills, same-bar close fills — Ex 11.1–11.2), (3) ex-post storytelling, (4) data mining &
# > snooping, (5) transaction costs, (6) outliers, and (7) shorting/borrow constraints. **Marcos's Second Law** (§11.5,
# > Snippet 11.1) warns never to research under the influence of a backtest. Crucially, DSR and PBO defend specifically
# > against **Sin #4 (data snooping across $N$ trials)** — they inspect only the return matrix $M$. **Sin #2
# > (look-ahead bias)** succeeds in *every* block — in sample and out of sample alike — so to any return-only statistic
# > it looks indistinguishable from genuine, rock-solid alpha.
#
# | Diagnostic | What it inspects | Catches multiple-testing luck? | Catches look-ahead leakage? |
# |---|---|---|---|
# | **PSR** ($SR^* = 0$) | Single strategy return series | No | No |
# | **DSR** ($SR^* = SR^*_{\text{luck}}$) | Winner + cross-trial $\sigma_{SR}, N$ | Yes | No |
# | **PBO (CSCV)** | All $N$ return columns across 252 splits | Yes | No |
# | **Delay / future-perturbation audit** | Strategy code on shifted/altered future | N/A | **Yes** |
#
# ## 3 · Hypotheses and research questions
# ### 3.1 Hypothesis
# * **H1.** Standard overfitting defences (**DSR** and **PBO**) successfully reject spurious winners from an honest
#   48-rule search, yet fail completely to flag a single-bar look-ahead bug (`delay=0`), which only collapses under a
#   code-level delay check.
#
# ### 3.2 Research questions
# * **RQ 3.1** How often does a single-bar leaky oracle (`delay=0`) win the 49-trial search and simultaneously pass
#   both `DSR > 0.95` and `PBO < 0.05` across symbol-months, compared with honest 48-rule searches?
# * **RQ 3.2** What happens to the oracle's Sharpe ratio as soon as the signal is delayed by one bar (`delay=1`)?
#
# **Falsification rule** (frozen in `research/claims.yml` before the sweep): **H1** (`ch11-leaky-oracle-passes`) is
# **supported** if the leaky winner achieves `DSR > 0.95` and `PBO < 0.05` in at least 90% of symbol-months, **mixed**
# if only one of the two holds in ≥ 90%, and **not supported** otherwise.
#
# ## 4 · Method
# ### 4.1 Honest 48-rule search
# On 3,000 dollar bars per month, we build 48 honest rules (`delay=1`: position formed at bar $t$ earns bar $t+1$):
# trend or reversal, 6 look-backs $k \in \{1, 2, 5, 10, 20, 50\}$, and 4 holding windows $h \in \{1, 5, 20, 50\}$,
# scored both before and after Binance's 5 bps per-side taker fee. A month with a day of missing trades has one return that
# covers the whole day. Nobody could have seen it as one bar, so it counts as zero.

# %%
# %matplotlib inline
import pandas as pd

from afml import data, experiments, stats
from afml.lab import check, compare_prediction, setup

setup()
trades = data.load_trades()
close = experiments.bar_close(trades)  # 3,000 dollar bars, without the step across missing data
trials = {"after fees": experiments.rule_search(close), "before fees": experiments.rule_search(close, fee=0)}
pd.DataFrame({name: experiments.judge(t) for name, t in trials.items()}).T

# %%
sr = trials["before fees"].apply(stats.sharpe)
ax = sr.plot.hist(bins=20, title="Sharpe per bar of 48 honest rules, before fees")
ax.axvline(stats.expected_max_sharpe(sr), color="crimson", ls="--", label="best expected from luck")
ax.axvline(sr.max(), color="seagreen", label="best found")
ax.legend();

# %% [markdown]
# Compare `psr` and `dsr` in the table above: `psr` evaluates the winner as if it were the only rule ever tested;
# `dsr` charges for having searched 48 rules.
#
# ### 4.2 Injecting one off-by-one bug (`delay=0`)
# Now add a 49th trial identical to `trend 1, hold 1` after fees, except `delay=0`: in pandas, one missing `.shift(1)`
# lets the position earn the return of the very bar that generated its signal.
#
# ### 🧭 Predict first
# The search now holds 49 trials (48 honest after fees + 1 leaky oracle). What **DSR** (between 0 and 1) will the
# winning rule receive?

# %%
my_prediction = None  # ✏️ between 0 and 1

# %% [markdown]
# ## 5 · Findings on one month
# > *RQ 3.1 & RQ 3.2 on the single loaded month: how DSR and PBO judge the leaky winner, and what a delay audit reveals.*

# %%
leaky = trials["after fees"].assign(oracle=experiments.rule_returns(close, 1, 1, 1, delay=0))
verdict = experiments.judge(leaky)
compare_prediction(my_prediction, verdict["dsr"])
pd.Series(verdict)

# %% [markdown]
# Notice `luck` alongside `dsr` and `pbo`: the oracle's huge Sharpe inflates the cross-trial spread $\sigma_{SR}$,
# raising `luck`, yet the oracle still clears it effortlessly and posts zero PBO across all 252 CSCV splits because
# look-ahead bias works equally well in every block.
#
# Now run the **code-level delay audit** (shifting the signal by $d \in \{0, 1, 2, 3\}$ bars):

# %%
pd.Series(
    {f"delay {d}": stats.sharpe(experiments.rule_returns(close, 1, 1, 1, delay=d)) for d in range(4)},
    name="Sharpe per bar",
).round(3)

# %% [markdown]
# A genuine economic edge decays gradually over several bars. An edge that evaporates — or flips sharply negative
# once taker fees are paid — after a single-bar shift is a look-ahead bug until proven otherwise.
#
# ### ✏️ Your turn: the Probabilistic Sharpe Ratio
# Implement `my_psr(returns, benchmark)` from equation (2.1), with per-bar `SR` using `ddof=1`, skewness $\gamma_3$,
# and *non-excess* kurtosis $\gamma_4$ (`fisher=False`).

# %%
def my_psr(returns, benchmark=0.0) -> float:
    raise NotImplementedError  # ✏️ your code here


check(my_psr, stats.psr, trials["before fees"].iloc[:, 0], 0.01)

# %% [markdown]
# ## 6 · Findings beyond one month
# ### 6.1 Interpreting the panel
# The frozen panel (`research/results/11x.csv`) repeats all three searches (`gross` before fees, `honest` after fees,
# and `leaky` after fees + oracle) on 31 symbol-months (6 symbols, 23 calendar months), with 95% calendar-month
# cluster bootstrap intervals.

# %%
panel = experiments.panel("11x")
print(f"{len(panel)} symbol-months, {panel['symbol'].nunique()} symbols, {panel['month'].nunique()} calendar months")
print(f"oracle is the winner: {int(panel['oracle_wins'].sum())}/{len(panel)} ({panel['oracle_wins'].mean():.0%})")
for kind in ("gross", "honest", "leaky"):
    d, b = (panel[f"{kind}_dsr"] > 0.95), (panel[f"{kind}_pbo"] < 0.05)
    print(f"{kind:>6} winner: DSR > 0.95 in {d.sum():>2}/{len(panel)} ({d.mean():>4.0%}), "
          f"PBO < 0.05 in {b.sum():>2}/{len(panel)} ({b.mean():>4.0%}), "
          f"both in {(d & b).sum():>2}/{len(panel)} ({(d & b).mean():>4.0%})")
print(f"leaky ranges: min DSR = {panel['leaky_dsr'].min():.6f}, max PBO = {panel['leaky_pbo'].max():.3f}")
display(experiments.summarise(
    panel,
    ["gross_dsr", "honest_dsr", "leaky_dsr", "gross_pbo", "honest_pbo", "leaky_pbo",
     "leaky_sharpe", "oracle_fixed_sharpe"],
).round(3))
panel[panel["honest_pbo"] < 0.05][["symbol", "month", "honest_sharpe", "honest_dsr", "honest_pbo"]].round(4)

# %% [markdown]
# ### 6.2 The leaky oracle passes both DSR and PBO in 31/31 (100%) symbol-months
# > *RQ 3.1 How often does a single-bar leaky oracle (`delay=0`) win the 49-trial search and simultaneously pass both
# > `DSR > 0.95` and `PBO < 0.05` across symbol-months, compared with honest 48-rule searches?*
#
# The leaky oracle wins the 49-trial search in **31/31 (100%)** symbol-months and passes **both** overfitting tests in
# **31/31 (100%)** symbol-months — clearing the pre-committed 90% threshold with zero exceptions. Across the entire
# panel, its minimum DSR is **0.999936** (mean `1.000`, CI `[1.000, 1.000]`) and its maximum PBO is **0.000** (mean
# `0.000`, CI `[0.000, 0.000]`).
#
# By contrast, DSR and PBO do their intended job on the 48 honest rules: **0/31 (0%)** honest net-of-fee winners and
# **0/31 (0%)** gross winners pass `DSR > 0.95` (mean `honest_dsr = 0.020`, CI `[0.009, 0.034]`; mean
# `gross_dsr = 0.405`, CI `[0.366, 0.446]`).
#
# **Nuance and disagreeing cases.** PBO alone shows a single false pass on an honest search (**1/31 = 3%**,
# `SOLUSDT 2026-04`, `honest_pbo = 0.0119`), yet DSR catches it immediately (`honest_dsr = 0.0000`,
# `honest_sharpe = 0.0130`): one low-turnover rule consistently beat 47 noisier fee-burning rules across blocks
# without clearing statistical luck. Using DSR and PBO together eliminates honest false passes (**0/31**), while
# remaining 100% blind to look-ahead leakage (**31/31**).
#
# ### 6.3 Fixing the one-bar delay turns the oracle from Sharpe +1.047 to −0.121
# > *RQ 3.2 What happens to the oracle's Sharpe ratio as soon as the signal is delayed by one bar (`delay=1`)?*
#
# With `delay=0`, the oracle posts a mean per-bar Sharpe of **+1.047** (95% CI `[+0.984, +1.096]`, positive in 100%
# of months). Shifting its signal by a single bar (`delay=1`) immediately collapses its Sharpe to **−0.121**
# (`[−0.141, −0.099]`, positive in **0%** of months). A one-line execution-delay check detects the bug in 31/31 months
# where both DSR and PBO failed completely.
#
# ### 6.4 Summary of findings
#
# | Research question | Panel evidence (31 symbol-months, 95% cluster CI) | Verdict |
# |---|---|---|
# | **RQ 3.1** Leaky oracle passes `DSR > 0.95` & `PBO < 0.05` (≥ 90%) | **31/31 (100%)** (`min DSR 0.9999`, `max PBO 0.000`); honest `0/31` | **Supported** |
# | **RQ 3.2** One-bar delay collapses the oracle's Sharpe | `leaky_sharpe = +1.047 [0.984, 1.096]` → `fixed = −0.121 [−0.141, −0.099]` | **Supported** |
#
# * **6.2** DSR and PBO reject all 31 honest searches (`0/31` pass both) yet pass the single-bar look-ahead oracle
#   in **31/31 (100%)** symbol-months (**RQ 3.1**).
# * **6.3** Shifting the signal by one bar immediately exposes the leak in every month, flipping mean Sharpe from
#   `+1.047` to `−0.121` (**RQ 3.2**).
# * **Overall claim verdict (`ch11-leaky-oracle-passes` in `research/claims.yml`):** **Supported**.
#
# ## 7 · Future research and exercises
# 1. **Diagnosing the Seven Sins & walk-backward symmetry (AFML Ex 11.1, Ex 11.2, Ex 12.1).** Why does trading at the
#    same bar close used to compute the signal (Ex 11.2) correspond directly to `delay=0` here? Reverse the time order
#    of `close` and rerun a walk-forward momentum rule (Ex 12.1): what does a sharp forward-vs-reversed Sharpe flip
#    expose about single-path walk-forward backtests?
# 2. **CPCV path design (AFML §12.4, Ex 12.4).** Find valid $(N, k)$ pairs producing $\varphi[N, k] = \binom{N-1}{k-1} = 1{,}000$
#    complete backtest paths (comparing $k=2$ where $N = \varphi + 1$ vs. larger $k$), and check how many `PurgedKFold`
#    fits each choice requires.
# 3. **Effective number of trials (AFML §14.7 & notebook `14x`).** The 48 honest rules are strongly correlated with one
#    another. Deflate with `stats.effective_trials(trials)` ($N_{\text{eff}} < 48$) — see notebook `14x_sharpe_inference`
#    for the 31-month panel answer.
# 4. **A subtler leak & automated causality guard.** Blend $p\%$ of the `delay=0` oracle into an honest rule to find
#    the minimum $p$ that still clears DSR and PBO, then turn *"perturb future prices $t > t_0$ and verify past signals
#    $t \le t_0$ do not change"* into a unit test `assert_causal(signal_fn, bars)` over `afml.features.bar_features`.
