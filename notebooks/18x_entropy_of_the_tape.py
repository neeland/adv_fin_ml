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
# # 18x · How random is the tape?
#
# **Frontier experiment for AFML chapter 18 (Entropy features)**
#
# ## 1 · Introduction
# Chapter 18 of López de Prado uses **Shannon entropy** to quantify how much exploitable structure sits inside a
# stream of price changes: a maximally random tape is indistinguishable from a fair coin ($1$ bit per binary move),
# whereas predictable patterns compress below $1$ bit.
# [*Price predictability at ultra-high frequency: Entropy-based randomness test*](https://arxiv.org/abs/2312.16637)
# (Shternshis & Marmi, 2023) studies how that structure behaves as trades are aggregated:
#
# > "the degree of randomness grows with the increase of aggregation level in transaction time"
#
# This notebook tests whether trade-by-trade order vanishes under transaction-time aggregation on real Binance
# perpetual ticks, and inspects the microstructural mechanisms driving any fine-scale predictability: **Section 2**
# derives the plug-in entropy rate and its small-sample bias correction; **Section 3** defines our hypothesis and
# research questions; **Section 4** sets up equal-length transaction-time sampling and a shuffle baseline;
# **Sections 5–6** present findings on one month and across all 31 symbol-months; **Section 7** suggests extensions.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Ch. 18 §18.2–18.8, Snippets 18.1–18.4 · Audible PDF pp. 167–179).** Companion slides:
# > [ORIE 5256 Lecture 8/10 — Useful Financial Features](https://ssrn.com/abstract=3270269) ·
# > [*Statistical Association: Information-Theoretic Codependence* (2020)](https://ssrn.com/abstract=3512994) ·
# > Paper: [*Microstructure in the Machine Age* (RFS 2021)](https://ssrn.com/abstract=3345183).
#
# ## 2 · Background
# Encode non-zero tick price changes as a binary message $m_1, \dots, m_n \in \{0, 1\}$ (`1` = up-move, `0` = down-move;
# zero changes dropped, AFML 18.5.1). Measuring serial order proceeds in three steps:
#
# 1. **Non-overlapping $w$-bit words:** partition $\mathbf{m} = (m_1, \dots, m_n)$ into $N_w = \lfloor n / w \rfloor$
#    consecutive words of length $w = 4$ (alphabet size $|\mathcal{A}| = 2^4 = 16$) with empirical word frequencies
#    $\hat p(u)$.
# 2. **Plug-in (maximum-likelihood) entropy rate** (AFML §18.3, Snippet 18.1) in bits per symbol, related directly to
#    the Kullback–Leibler divergence $D_{\mathbb{KL}}(\hat p \| u_{\text{unif}}) = w - \mathbb{H}(\hat p)$ against the
#    uniform fair-coin distribution:
#
# $$\begin{aligned}
# \widehat{\mathbb{H}}_w(\mathbf{m}) &= -\frac{1}{w}\sum_{u \in \{0,1\}^w} \hat p(u)\,\log_2 \hat p(u) \tag{2.1a} \\
# &= 1 - \frac{1}{w}\,D_{\mathbb{KL}}\!\bigl(\hat p \,\big\|\, \operatorname{Unif}(\{0,1\}^w)\bigr). \tag{2.1b}
# \end{aligned}$$
#
# 3. **Shuffle-corrected predictability:** because $\widehat{\mathbb{H}}_w$ is biased **downward** in finite samples
#    and also falls whenever up-moves outnumber down-moves (marginal drift), we subtract $\widehat{\mathbb{H}}_w(\mathbf{m})$
#    from the average entropy of 20 random permutations $\pi(\mathbf{m})$:
#
# $$\operatorname{predictability}(\mathbf{m}) = \mathbb{E}_{\pi}\!\left[\widehat{\mathbb{H}}_w\bigl(\pi(\mathbf{m})\bigr)\right] - \widehat{\mathbb{H}}_w(\mathbf{m}). \tag{2.2}$$
#
# > **A note on small-sample bias and drift.** Shuffling preserves both the exact message length $n$ and the exact
# > fraction of up-moves. In equation (2.2), finite-sample bias and marginal imbalance therefore cancel out, isolating
# > strictly the **bits per symbol explained by temporal order** ($0$ for i.i.d. draws).
#
# > **A note on AFML Chapter 18's broader entropy toolkit (§18.4–18.8, Snippets 18.2–18.4).** Alongside the plug-in
# > word estimator (Snippet 18.1), AFML develops the **Lempel–Ziv / Kontoyiannis longest-match estimator**
# > ($\tilde H_{n,k} = \frac{1}{k}\sum_i \frac{\log_2 n}{L_i^n}$, Snippets 18.3–18.4, avoiding the Doeblin condition),
# > with three practical caveats (§18.4): balance bias vs. variance via $N \approx n + (\log_2 n)^2$, pass an **even**
# > message length $N$ in expanding-window mode, and **reverse the string** (`konto(msg[::-1])`) so trailing bits
# > remain visible. AFML §18.5 contrasts three discretisations (**binary**, in-sample **quantile** with uniform codes,
# > and fixed-step **sigma** encoding that spikes on rare tails), §18.6 derives Gaussian differential entropy
# > $H = \frac{1}{2}\ln(2\pi e\sigma^2) \approx 1.42$ nats (note nats vs. discrete bits!), §18.7 links Shannon entropy
# > to the generalised mean $N_q[p]$ as $q \to 1$, and §18.8 applies entropy to **market efficiency**, **Meucci
# > portfolio concentration** (PCA risk shares), and **VPIN adverse selection** (persistent imbalance causes adverse
# > selection only when order flow is *unpredictable* / high-entropy to market makers).
#
# We pair predictability with the **reversal share** $P(m_t \ne m_{t-1})$ to tell *why* order exists:
#
# | Quantity | Fair coin value | Above coin / below coin meaning |
# |---|---|---|
# | **Naive $\hat H_w(m)$** | $1.0$ (as $N_w \to \infty$) | Confounds temporal order, marginal drift, and finite-$N_w$ bias |
# | **Predictability** (eq. 2.2) | $0.0$ bits/symbol | Strictly positive whenever serial order makes words non-i.i.d. |
# | **Reversal share** $P(m_t \ne m_{t-1})$ | $0.50$ | **$> 0.50$**: bid–ask bounce · **$< 0.50$**: same-direction order-book sweeps |
#
# ## 3 · Hypotheses and research questions
# ### 3.1 Hypothesis
# * **H1.** Price-sign predictability is genuinely positive at the single-trade level ($k = 1$) and decays towards
#   zero as prices are sampled every $k \in \{1, 4, 16, 64, 256\}$ trades in transaction time.
#
# ### 3.2 Research questions
# * **RQ 3.1** Does shuffle-corrected predictability fall from single-trade sampling ($k = 1$) to coarse
#   transaction-time aggregation ($k = 256$)?
# * **RQ 3.2** What microstructural mechanism creates the fine-scale predictability at $k = 1$ — bid–ask bounce
#   (reversals $> 0.5$) or multi-level sweeps (reversals $< 0.5$) — and does it vary across assets?
#
# **Falsification rule** (frozen in `research/claims.yml` before the sweep): **H1**
# (`ch18-randomness-grows-with-aggregation`) is **supported** if the 95% calendar-month cluster bootstrap interval for
# `pred_1 - pred_256` lies strictly above zero, and **not supported** otherwise.
#
# ## 4 · Method
# ### 4.1 Equal-length transaction-time sampling and finite-sample bias check
# We subsample trade prices at every $k \in \{1, 4, 16, 64, 256\}$ trades, encode non-zero price signs, and match the
# symbol count across all five levels to the coarsest level's length (taken across 20 evenly spaced contiguous chunks)
# so sample size cannot confound the aggregation curve. First verify the finite-sample downward bias of $\hat H_4$ on
# a true fair coin:

# %%
# %matplotlib inline
import numpy as np

from afml import data, entropy, experiments
from afml.lab import check, compare_prediction, setup

setup()
trades = data.load_trades()
msg = entropy.encode_signs(trades["price"])
print(f"{len(trades):,} trades, {len(msg):,} price changes, {msg.mean():.1%} of them up")
print(
    "bias: entropy of a fair coin, 5 words vs 5,000 words:",
    [round(np.mean([entropy.block_entropy(np.random.default_rng(s).integers(0, 2, 4 * n)) for s in range(20)]), 3)
     for n in (5, 5000)],
)

# %% [markdown]
# ### 🧭 Predict first
# Sample the price at **every trade** ($k = 1$) and keep only non-zero price changes. What **percentage** of price
# changes reverse the direction of the previous change? (A fair coin gives 50.)

# %%
my_prediction = None  # ✏️ e.g. 50

# %% [markdown]
# ## 5 · Findings on one month
# > *RQ 3.1 & RQ 3.2 on the single loaded month: predictability and reversal share across aggregation levels
# > $k \in \{1, 4, 16, 64, 256\}$.*

# %%
table = experiments.predictability_by_level(trades)
compare_prediction(my_prediction, 100 * table.loc[1, "reversal share"], "%")
ax = table["predictability"].plot(marker="o", logx=True, title="bits per symbol explained by order")
ax.axhline(0, color="k", lw=1)
ax.set_xlabel("trades per sample")
table.round(4)

# %% [markdown]
# Read the `predictability` and `reversal share` columns together:
# * **Reversals above 0.50 (bid–ask bounce):** alternating buys at the ask and sells at the bid make the last-trade
#   price hop back and forth across the spread.
# * **Reversals below 0.50 (sweeps):** aggressive orders walking through multiple book levels print bursts of
#   same-direction price changes within milliseconds.
#
# Both create genuine short-horizon entropy drops, and neither is easy to monetise: capturing bounce requires resting
# passively inside the spread (queue risk and adverse selection), while sweeps complete before a taker can react.
#
# ### ✏️ Your turn: plug-in block entropy
# Implement `my_block_entropy(msg, w)` from equation (2.1) in bits **per symbol**, using non-overlapping words of
# length `w` and dropping any incomplete trailing symbols.

# %%
def my_block_entropy(msg, w=4) -> float:
    raise NotImplementedError  # ✏️ your code here


check(my_block_entropy, entropy.block_entropy, msg[:100_000])

# %% [markdown]
# ## 6 · Findings beyond one month
# ### 6.1 Interpreting the panel
# The frozen panel (`research/results/18x.csv`) computes equal-length predictability, reversal share, and Spearman
# rank correlation against aggregation level across 31 symbol-months (6 symbols, 23 calendar months), with 95%
# calendar-month cluster bootstrap intervals.

# %%
panel = experiments.panel("18x")
panel["fine_minus_coarse"] = panel["pred_1"] - panel["pred_256"]
print(f"{len(panel)} symbol-months, {panel['symbol'].nunique()} symbols, {panel['month'].nunique()} calendar months")
print(f"pred_1 > pred_256: {(panel['fine_minus_coarse'] > 0).sum()}/{len(panel)} "
      f"({(panel['fine_minus_coarse'] > 0).mean():.0%})")
bounce = (panel["flip_1"] > 0.5).sum()
sweeps = (panel["flip_1"] < 0.5).sum()
print(f"at k=1: bid-ask bounce (flip_1 > 0.5) in {bounce}/{len(panel)} months, "
      f"sweeps (flip_1 < 0.5) in {sweeps}/{len(panel)} months")
ax = panel.groupby("symbol")[[f"pred_{k}" for k in experiments.LEVELS]].mean().T.set_axis(
    list(experiments.LEVELS)
).plot(marker="o", logx=True, title="predictability by symbol (mean over months)")
ax.set_xlabel("trades per sample")
display(experiments.summarise(
    panel,
    [f"pred_{k}" for k in experiments.LEVELS] + ["fine_minus_coarse", "flip_1", "flip_256", "rank_corr"],
).round(4))
panel.groupby("symbol")[["pred_1", "pred_256", "flip_1", "flip_256"]].mean().round(4)

# %% [markdown]
# ### 6.2 Predictability decays monotonically to near-zero by every 256th trade in 31/31 symbol-months
# > *RQ 3.1 Does shuffle-corrected predictability fall from single-trade sampling ($k = 1$) to coarse transaction-time
# > aggregation ($k = 256$)?*
#
# Yes, across **31/31 (100%)** symbol-months. Mean predictability falls steeply from **0.0789 bits/symbol** (95% CI
# `[0.0520, 0.1121]`) at $k = 1$, to **0.0136** at $k = 4$, **0.0011** at $k = 16$, and **0.0002** (`[0.0001, 0.0003]`)
# at $k = 256$. The difference `fine_minus_coarse` averages **+0.0787 bits/symbol** (`[0.0519, 0.1119]`), strictly
# above zero in every month, with a mean Spearman rank correlation of **−0.8903** (`[−0.9286, −0.8517]`). By 256
# trades, sign predictability is effectively zero across every asset.
#
# ### 6.3 Fine-scale predictability is split evenly between bid–ask bounce (17/31) and sweeps (14/31)
# > *RQ 3.2 What microstructural mechanism creates the fine-scale predictability at $k = 1$ — bid–ask bounce or
# > multi-level sweeps — and does it vary across assets?*
#
# **Nuance and cross-asset contrast.** Looking only at the pooled mean reversal share (`flip_1 = 0.5587`, CI
# `[0.4961, 0.6150]`) hides a striking regime split across symbols:
# * **Bid–ask bounce (`flip_1 > 0.5`) in 17/31 months:** most extreme in `SOLUSDT`, where four out of five price
#   changes reverse (`flip_1 = 0.7999`) and single-trade predictability reaches **0.2358 bits/symbol** (followed by
#   `DOGEUSDT` at `flip_1 = 0.5918` and `WIFUSDT` at `0.5544`).
# * **Order-book sweeps (`flip_1 < 0.5`) in 14/31 months:** dominant in tick-granular meme contracts like
#   `1000BONKUSDT` (`flip_1 = 0.3901`, `pred_1 = 0.0542`) and `1000SHIBUSDT` (`flip_1 = 0.4642`, `pred_1 = 0.0311`),
#   while `1000PEPEUSDT` sits nearly neutral (`flip_1 = 0.5179`, `pred_1 = 0.0054`).
#
# Despite those opposite microstructural regimes at $k = 1$, both converge to a fair coin by $k = 256$
# (`flip_256 = 0.4979`, CI `[0.4950, 0.5003]`).
#
# ### 6.4 Summary of findings
#
# | Research question | Panel evidence (31 symbol-months, 95% cluster CI) | Verdict |
# |---|---|---|
# | **RQ 3.1** Predictability decays from $k=1$ to $k=256$ | `pred_1 - pred_256 = +0.0787 [0.0519, 0.1119]` (31/31 > 0; rank corr `−0.890`) | **Supported** |
# | **RQ 3.2** Bounce vs sweep mechanism at $k=1$ | Split `17/31` bounce (e.g. SOL `0.80`) vs `14/31` sweeps (e.g. BONK `0.39`); all converge to `0.498` at $k=256$ | **Characterised** |
#
# * **6.2** Transaction-time aggregation eliminates sign predictability from `0.0789` to `0.0002` bits/symbol across
#   all 31 symbol-months (**RQ 3.1**).
# * **6.3** Ultra-high-frequency predictability reflects opposite microstructure effects across contracts (bid–ask
#   bounce vs sweeps), both disappearing within 256 trades (**RQ 3.2**).
# * **Overall claim verdict (`ch18-randomness-grows-with-aggregation` in `research/claims.yml`):** **Supported**.
#
# ## 7 · Future research and exercises
# 1. **Kontoyiannis LZ estimator & encoding comparison (AFML §18.4–18.5, Ex 18.1, Ex 18.2).** Implement the
#    Kontoyiannis match-length estimator (`Snippets 18.3–18.4`, reversing the message for trailing-bit sensitivity)
#    and compare plug-in vs. Kontoyiannis ($n=100$) across **binary**, **10-letter quantile**, and **$1\sigma$ sigma**
#    encodings on dollar bars (Ex 18.1), plus consecutive sign-agreement blocks (Ex 18.2).
# 2. **Gaussian vs. AR(1) benchmark (AFML §18.6, Ex 18.3, Ex 18.4).** Draw 1,000 $\mathcal{N}(0, 1)$ samples and an
#    AR(1) series $y_t = 0.5 y_{t-1} + x_t$, encode into 8 quantiles, and compare plug-in vs. Kontoyiannis ($n=10, 100$)
#    — verify both how serial memory depresses entropy and the nats-vs-bits distinction around $1.42$.
# 3. **Removing bid–ask bounce.** Restrict the tape to buyer-initiated trades only (`side == 1`) before encoding
#    price signs. How much of `SOLUSDT`'s `0.236`-bit predictability survives once bounce is stripped out?
# 4. **Meucci portfolio concentration & VPIN adverse selection (AFML §18.8.3–18.8.4, Ex 18.5).** Compute rolling
#    1-hour entropy alongside realised volatility, and compute Meucci's PC-risk-share entropy
#    $H_{\text{conc}} = 1 - \frac{1}{N}\exp(-\sum_i \theta_i \ln\theta_i)$ across a multi-coin crypto basket.
