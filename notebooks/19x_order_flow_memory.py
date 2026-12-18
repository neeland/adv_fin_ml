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
# # 19x · One number for order flow, volume and volatility?
#
# **Frontier experiment for AFML chapter 19 (Microstructural features)**
#
# ## 1 · Introduction
# Chapter 19 of López de Prado extracts information from **signed order flow**: institutional meta-orders are sliced
# into streams of smaller child trades, so buy trades follow buys and cumulative signed flow exhibits long memory.
# [*A unified theory of order flow, market impact, and volatility*](https://arxiv.org/abs/2601.23172)
# (Muhle-Karbe et al., 2026) proposes a single scaling exponent $H_0$ governing signed order flow that simultaneously
# pins down the roughness of trading volume and volatility:
#
# > "The analysis of signed order flow data yields an estimate $H_0 \approx 3/4$."
#
# Unlike equity studies that must infer aggressor direction via the tick rule, Binance perpetual `aggTrades` record the
# **exact aggressor side** (`is_buyer_maker`). This notebook tests both parts of that unified scaling law on real
# crypto perpetual trades: **Section 2** derives the two-part structure function and scaling predictions; **Section 3**
# formalises our hypothesis, research questions, and frozen falsification rule; **Section 4** builds the minute flow
# series and identification placebo; **Sections 5–6** report single-month and 31-symbol-month panel results;
# **Section 7** outlines open diagnostics.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Ch. 19 §19.2–19.7, Snippets 19.1–19.2 · Audible PDF pp. 180–186).** Companion slides:
# > [ORIE 5256 Lecture 8/10 — Useful Financial Features](https://ssrn.com/abstract=3270269) ·
# > [*Market Microstructure in the Age of ML*](https://ssrn.com/abstract=3193702) ·
# > Code & PDF: [`OEH.py.txt`](https://quantresearch.org/OEH.py.txt) · [`VPIN.pdf`](https://quantresearch.org/VPIN.pdf) ·
# > YouTube lectures: [*Optimal Execution Horizon* (2026)](https://youtu.be/GtmYvs2G6K8) ·
# > [*Microstructure of the Flash Crash (VPIN)*](https://youtu.be/IngpJ18AhWU) ·
# > [*VPIN Flow Toxicity & Liquidity Crashes*](https://youtu.be/0vPMZXGHMpc) ·
# > [*What Is High Frequency Trading?*](https://youtu.be/FGHbddeUBuQ) ·
# > Paper: [*Microstructure in the Machine Age* (RFS 2021)](https://ssrn.com/abstract=3345183).
#
# ## 2 · Background
# Let $q_t = \sum_{i \in \text{min } t} \text{side}_i \cdot \text{dollar}_i$ be the **signed dollar flow** in minute
# $t$ and $X_t = \sum_{s \le t} q_s$ its cumulative process. Suppose $X_t$ is the sum of an uncorrelated noise flow
# (random walk, scaling as $\Delta$) and a persistent meta-order component with Hurst exponent $H_0 > \tfrac{1}{2}$:
#
# 1. **Two-part structure function:**
#
# $$m(\Delta) = \mathbb{E}\!\left[(X_{t+\Delta} - X_t)^2\right] = a\,\Delta + b\,\Delta^{2H_0}, \qquad a, b \ge 0. \tag{2.1}$$
#
# 2. **Normalised curve** $m(\Delta)/\Delta = a + b\,\Delta^{2H_0 - 1}$: a pure random walk is **flat**, persistence
#    slopes **upward**, and mean reversion slopes **downward**.
# 3. **Unified scaling predictions** (*Muhle-Karbe et al., 2026*):
#
# $$H_{\text{volume}} = H_0 - \frac{1}{2}, \qquad H_{\text{volatility}} = 2H_0 - \frac{3}{2}. \tag{2.2}$$
#
# Notice the knife-edge sensitivity in equation (2.2): at $H_0 = 0.75$, the theory predicts $H_{\text{volume}} = 0.25$
# and $H_{\text{volatility}} = 0$ (logarithmic / near-zero rough volatility); whenever $H_0 < 0.75$, the formula
# $2H_0 - \tfrac{3}{2}$ turns **negative**.
#
# > **A note on estimator identification.** Fitting equation (2.1) by non-negative least squares (`mixed_hurst`) is
# > **unidentified when $b = 0$**: on a pure random walk (shuffled flow), any $H_0$ fits equally well with $b \approx 0$,
# > so the optimiser outputs an arbitrary number (often near $0.8$–$0.9$). An $H_0$ estimate is therefore only
# > interpretable **after** the plain log–log slope (`roughness.hurst`) proves that the real flow is more persistent
# > than shuffled flow.
#
# > **A note on AFML Chapter 19's three generations of microstructure features (§19.2–19.7).** Our experiment sits
# > directly inside AFML §19.6.5 (*Serial Correlation of Signed Order Flow*: Toth et al. 2011 show persistence below a
# > few hours stems overwhelmingly from **order splitting**, not herding). AFML organises the broader microstructure
# > literature into three generations:
# > * **1st gen — price sequences (§19.3):** Tick Rule (+ 5 derived transforms: Kalman $\mathbb{E}_t[b_{t+1}]$, structural
# >   breaks, entropy, Wald–Wolfowitz runs, FFD of $\sum b_t$), **Roll spread** $c = \sqrt{\max(0, -\operatorname{Cov}[\Delta p_t, \Delta p_{t-1}])}$,
# >   Parkinson/Beckers High–Low vol, and **Corwin–Schultz spread / Becker–Parkinson vol** (Snippets 19.1–19.2, vital in OTC/bond markets).
# > * **2nd gen — strategic trade models (§19.4):** **Kyle's $\lambda$** ($\Delta p_t = \lambda\, b_t V_t + \varepsilon_t$,
# >   equilibrium $\lambda = \frac{1}{2}\sqrt{\Sigma_0/\sigma_u^2}$), **Amihud's $\lambda$** ($|\Delta\ln\tilde p_\tau| \propto \sum p_t V_t$),
# >   and **Hasbrouck's $\lambda$** ($\Delta\ln\tilde p_\tau \propto \sum b_t\sqrt{p_t V_t}$). AFML emphasises passing
# >   regression **$t$-values** rather than raw $\hat\lambda$ point estimates into ML models.
# > * **3rd gen — sequential trade & behavioral footprints (§19.5–19.7):** EKOP **PIN**, **VPIN**
# >   ($\widehat{\text{VPIN}} = \frac{1}{nV}\sum_{\tau=1}^n |V_\tau^B - V_\tau^S|$ on volume bars), round-size GUI vs.
# >   silicon order sizes (§19.6.1), four predatory HFT archetypes (quote stuffers, danglers, liquidity squeezers, pack
# >   hunters, §19.6.2), TWAP first-5-second minute spikes (§19.6.3), and **microstructural information**
# >   $\varphi_\tau = F[-L_\tau]$ measured via market-maker cross-entropy failure (§19.7).
#
# | Quantity | Definition | What it tests |
# |---|---|---|
# | **Plain slope** (`plain`) | Log–log slope of $m(\Delta)$ over $\Delta \in \{1, 2, \dots, 256\}$ min | Identification guard: beats 20 shuffles $\Rightarrow$ `persistent = 1` |
# | **Two-part $H_0$** (`H0`, `H0_count`) | NNLS fit of $a\Delta + b\Delta^{2H_0}$ on signed dollars / signed count | Persistent exponent once `persistent = 1` |
# | **Volume & vol gaps** | Measured $H$ minus eq. (2.2) prediction | Whether one $H_0$ quantitatively unifies volume and volatility |
#
# ## 3 · Hypotheses and research questions
# ### 3.1 Hypothesis
# * **H1.** Signed dollar order flow on Binance perpetuals is genuinely persistent with $H_0 \approx 0.75$, and the
#   scaling relation $H_{\text{volatility}} = 2H_0 - \tfrac{3}{2}$ matches the measured Hurst exponent of 5-minute
#   log realised variance.
#
# ### 3.2 Research questions
# * **RQ 3.1** Is cumulative signed dollar flow genuinely persistent relative to shuffled flow, and does its two-part
#   exponent $H_0$ centre near $3/4$ (and how does it compare with signed trade count $H_{0,\text{count}}$)?
# * **RQ 3.2** Does $2H_0 - \tfrac{3}{2}$ match measured volatility roughness $H_{\text{volatility}}$ (and does
#   $H_0 - \tfrac{1}{2}$ match volume roughness $H_{\text{volume}}$)?
#
# **Falsification rule** (frozen in `research/claims.yml` before the sweep): **H1** (`ch19-flow-persistence`) is
# **supported** if the 95% calendar-month cluster interval for `H0` (signed dollars) covers `0.75` **and** the interval
# for `H_volatility - (2*H0 - 1.5)` covers `0`; **mixed** if only one of the two holds; and **not supported** if
# neither holds.
#
# ## 4 · Method
# ### 4.1 Minute-level signed flow
# We aggregate cleaned trades onto a complete 1-minute UTC grid (filling silent minutes with `0.0`), tracking both
# signed dollar volume (`side * dollar`) and signed trade count (`side`), and evaluate structure functions over lags
# $\Delta \in \{1, 2, 4, 8, 16, 32, 64, 128, 256\}$ minutes.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from afml import data, experiments, roughness
from afml.lab import check, compare_prediction, setup

setup()
trades = data.load_trades()
flow = experiments.minute_flow(trades)
(flow["signed"].cumsum() / 1e6).plot(lw=0.8, title="cumulative signed flow (million USDT)")

# %% [markdown]
# ### 🧭 Predict first
# Estimate $H_0$ from signed **dollars** per minute on this month using the two-part fit (equation 2.1). A random walk
# has $H = 0.50$; the paper's benchmark is $0.75$. What is your number?

# %%
my_prediction = None  # ✏️ between 0.5 and 1

# %% [markdown]
# ## 5 · Findings on one month
# > *RQ 3.1 & RQ 3.2 on the single loaded month: normalised structure functions for signed dollars, signed trade count,
# > and shuffled flow, followed by the estimator identification diagnostic.*

# %%
result = experiments.run_19x(trades)
compare_prediction(my_prediction, result["H0"])
lags = np.array(experiments.FLOW_LAGS)
rng = np.random.default_rng(0)
fig, ax = plt.subplots()
for name, x in (("signed dollars", flow["signed"]), ("signed trade count", flow["n_signed"]),
                ("signed dollars, shuffled", rng.permutation(flow["signed"]))):
    m = roughness.structure_function(np.cumsum(np.asarray(x)), lags) / lags
    ax.loglog(lags, m / m[0], marker="o", label=name)
ax.set_xlabel("Δ (minutes)")
ax.set_ylabel("m(Δ)/Δ, relative to 1 minute")
ax.legend()
pd.Series(result).round(3)

# %% [markdown]
# On this normalised plot a random walk is **flat** (the shuffled placebo), while persistent order flow slopes
# **upward**. Notice also how signed dollars and signed trade count can diverge: counting trades weights every fill
# equally, whereas a handful of whale trades or liquidation cascades dominate signed dollars.
#
# ### Can this estimator say "no"? (Identification placebo)
# Look at `H0_shuffled` in the series above: running the two-part fit on *shuffled* flow — which has zero memory —
# does **not** return `0.5`. Comparing 20 shuffles under the two-part fit versus the plain log–log slope shows why
# `persistent` (plain slope beating all 20 shuffles) is an indispensable gate:

# %%
shuffles = [np.cumsum(rng.permutation(flow["signed"])) for _ in range(20)]
fig, ax = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
for a, (name, f) in zip(ax, (("two-part fit", roughness.mixed_hurst), ("plain slope", roughness.hurst))):
    a.hist([f(x, experiments.FLOW_LAGS) for x in shuffles], bins=np.arange(0.4, 1.01, 0.04), color="0.6",
           label="20 shuffles")
    a.axvline(f(flow["signed"].cumsum(), experiments.FLOW_LAGS), color="crimson", label="real flow")
    a.set_title(name)
    a.legend()

# %% [markdown]
# ### ✏️ Your turn: the structure function
# Implement `my_structure_function(x, lags)`: return the array of mean squared lag differences
# $m(\Delta) = \text{mean}((x_{t+\Delta} - x_t)^2)$ for each lag in `lags`, ignoring pairs with a missing value.

# %%
def my_structure_function(x, lags) -> np.ndarray:
    raise NotImplementedError  # ✏️ your code here


check(my_structure_function, roughness.structure_function, flow["signed"].cumsum(), [1, 4, 16])

# %% [markdown]
# ## 6 · Findings beyond one month
# ### 6.1 Interpreting the panel
# The frozen panel (`research/results/19x.csv`) estimates $H_0$, $H_{0,\text{count}}$, the identification guard
# (`persistent`), and both scaling predictions from equation (2.2) across 31 symbol-months (6 symbols, 23 calendar
# months), with 95% calendar-month cluster bootstrap intervals.

# %%
panel = experiments.panel("19x")
panel["volume_gap"] = panel["H_volume"] - panel["H_volume_predicted"]
panel["volatility_gap"] = panel["H_volatility"] - panel["H_volatility_predicted"]
print(f"{len(panel)} symbol-months, {panel['symbol'].nunique()} symbols, {panel['month'].nunique()} calendar months")
print(f"dollar flow persistent (plain > max of 20 shuffles): "
      f"{int(panel['persistent'].sum())}/{len(panel)} ({panel['persistent'].mean():.1%})")
print(f"months with H0 >= 0.75: {(panel['H0'] >= 0.75).sum()}/{len(panel)} ({(panel['H0'] >= 0.75).mean():.1%})")
ax = panel[["H0", "H0_count", "H0_shuffled"]].plot.hist(bins=25, alpha=0.6, title="H by symbol-month")
ax.axvline(0.75, color="k", ls="--")
display(experiments.summarise(
    panel,
    ["H0", "H0_count", "H0_shuffled", "plain", "plain_shuffled",
     "H_volume", "H_volume_predicted", "volume_gap",
     "H_volatility", "H_volatility_predicted", "volatility_gap"],
).round(3))
display(panel.groupby("symbol")[["H0", "H0_count", "H_volume", "H_volatility", "volatility_gap"]].mean().round(3))
panel[panel["persistent"] == 0][["symbol", "month", "H0", "H0_count", "plain", "plain_shuffled"]].round(3)

# %% [markdown]
# ### 6.2 Signed dollar flow is genuinely persistent (30/31), but its $H_0$ sits at 0.633 — below 3/4
# > *RQ 3.1 Is cumulative signed dollar flow genuinely persistent relative to shuffled flow, and does its two-part
# > exponent $H_0$ centre near $3/4$ (and how does it compare with signed trade count $H_{0,\text{count}}$)?*
#
# First, order-flow persistence itself is unambiguous: the plain log–log slope clears all 20 shuffles in
# **30/31 (96.8%)** symbol-months (`plain = 0.567 [0.556, 0.576]` vs `plain_shuffled = 0.515 [0.510, 0.520]`; only
# `DOGEUSDT 2022-02` misses the 20-shuffle bar at `0.560` vs `0.549`). That proves the two-part fit is measuring real
# memory rather than the unidentified noise artefact (`H0_shuffled = 0.893 [0.869, 0.915]`).
#
# However, the quantitative claim $H_0 \approx 0.75$ fails on signed dollars: mean `H0` is **0.633** (95% CI
# `[0.602, 0.670]`), well below `0.75`, reaching `≥ 0.75` in only **5/31 (16.1%)** symbol-months.
#
# **Nuance: dollars versus trade count.** Compare `H0` (`0.633`) with `H0_count` (**0.827**, CI `[0.796, 0.853]`):
# signed **trade count** is consistently *more* persistent than $3/4$ across every single symbol (symbol means
# `0.735` to `0.854`), whereas signed **dollars** are consistently *less* persistent (symbol means `0.540` to `0.707`).
# On crypto perpetuals, heavy-tailed whale fills and liquidation prints add large, short-lived variance bursts to
# dollar flow that pull its exponent downward relative to order-splitting in trade counts — and the paper's $0.75$
# benchmark sits right in between the two definitions.
#
# ### 6.3 The volatility relation $2H_0 - 3/2$ fails, while the volume relation $H_0 - 1/2$ holds
# > *RQ 3.2 Does $2H_0 - \tfrac{3}{2}$ match measured volatility roughness $H_{\text{volatility}}$ (and does
# > $H_0 - \tfrac{1}{2}$ match volume roughness $H_{\text{volume}}$)?*
#
# Because signed-dollar $H_0 = 0.633 < 0.75$, the predicted volatility exponent $2H_0 - \tfrac{3}{2}$ turns strongly
# **negative** at **−0.235** (`[−0.296, −0.160]`), whereas measured volatility roughness is **+0.093**
# (`[0.086, 0.102]`). The resulting `volatility_gap` is **+0.328** (`[+0.255, +0.390]`, positive in 93.5% of months),
# far from zero. Note two confounding factors linking back to earlier notebooks: (a) notebook `05x` showed that
# measured `H_volatility ≈ 0.093` is heavily contaminated by realised-variance estimation noise, and (b) had we used
# `H0_count = 0.827`, $2H_{0,\text{count}} - 1.5 \approx +0.154$ would lie much closer to `0.093`.
#
# Remarkably, the companion **volume scaling** prediction does agree with the data: measured `H_volume` is **0.114**
# (`[0.107, 0.123]`) versus predicted `H0 - 0.5 = 0.133` (`[0.102, 0.170]`), giving `volume_gap = −0.019`
# (`[−0.055, +0.014]`, covering zero!).
#
# ### 6.4 Summary of findings
#
# | Research question | Panel evidence (31 symbol-months, 95% cluster CI) | Verdict |
# |---|---|---|
# | **RQ 3.1** Signed-dollar $H_0$ covers `0.75` | Persistent in `30/31`, yet `H0 = 0.633 [0.602, 0.670]` (`H0_count = 0.827`) | **Not supported** |
# | **RQ 3.2** `H_volatility - (2*H0 - 1.5)` covers `0` | `volatility_gap = +0.328 [+0.255, +0.390]` (`volume_gap = −0.019 [−0.055, +0.014]`) | **Not supported** |
#
# * **6.2** Signed dollar order flow is genuinely persistent (`30/31` months), but heavy-tailed trade sizes pull its
#   two-part $H_0$ to `0.633` — below `0.75` — whereas signed trade count sits above it at `0.827` (**RQ 3.1**).
# * **6.3** The volatility relation $2H_0 - \tfrac{3}{2}$ misses measured volatility roughness by `+0.328` on signed
#   dollars, even though the volume relation $H_0 - \tfrac{1}{2}$ matches within noise (**RQ 3.2**).
# * **Overall claim verdict (`ch19-flow-persistence` in `research/claims.yml`):** **Not supported** on signed dollar
#   flow in this crypto perpetual panel (neither pre-committed interval holds).
#
# ## 7 · Future research and exercises
# 1. **1st & 2nd gen liquidity suite (AFML Ex 19.2, Ex 19.4–19.7).** On DOGE/USDT dollar bars, estimate **Roll's spread**,
#    **Corwin–Schultz spread** (`Snippet 19.1`), and **Kyle / Amihud / Hasbrouck's $\lambda$** (extracting both $\hat\lambda$
#    and its regression $t$-value, §19.4). Also regress next-minute return $r_{t+1}$ on $q_t$ to separate contemporaneous
#    price impact from return predictability.
# 2. **True side vs. tick rule & VPIN toxicity (AFML Ex 19.1, Ex 19.8, Ex 19.12).** Rebuild `minute_flow` using
#    `bars.tick_rule` instead of Binance's exact `side` (`Ex 19.1`, `Ex 19.12`), and compute volume-bar **VPIN** across
#    the October 2022 DOGE pump (`Ex 19.8`).
# 3. **TWAP execution footprints & whale winsorising (AFML §19.6.1, §19.6.3, Ex 19.9, Ex 19.11).** Run a 95% KS test
#    comparing trade volume in the first 5 seconds of each minute against all other seconds (`Ex 19.11`), and cap
#    individual trade dollar sizes at the 99.9th percentile to see if signed-dollar $H_0$ moves from `0.633` toward `0.75`
#    or `H0_count = 0.827`.
# 4. **Cross-notebook synthesis (`05x` + `19x`).** Notebook `05x` demonstrated that measured `H_volatility` is biased
#    downward by finite-sample estimation error. Which side of `volatility_gap` does that contaminate, and in which
#    direction would correcting it move the gap?
