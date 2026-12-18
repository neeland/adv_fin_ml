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
# # 01 · The quant production chain, and the data it starts from
#
# **AFML Chapter 1 (§1.1–1.3: Financial Machine Learning as a Distinct Subject) & Chapter 2 (§2.1–2.2: Essential Types of Financial Data)**
#
# ## 1 · Introduction
# López de Prado's opening thesis (§1.1–1.2) is organisational rather than algorithmic: financial machine learning
# routinely fails under the **Sisyphus paradigm** (§1.2.1) — putting individual quants in silos to act as data
# engineer, feature analyst, modeller, and backtester at once, judged on a single Sharpe ratio. Even if a few silos
# beat the market, they cannot pay for the failed silos and the pressure to ship guarantees overfit strategies.
# AFML replaces silos with the **meta-strategy paradigm** (§1.2.2) — an industrial **production chain** (§1.3.1,
# inspired by Ernest Lawrence's laboratory) built to extract abundant *microscopic alpha* rather than scarce
# *macroscopic alpha*:
#
# | Station (AFML §1.3.1) | Deliverable | Repo notebooks |
# |---|---|---|
# | **Data curators (§1.3.1.1)** | Clean, audited, well-structured trade and bar tables | **`01_data`**, `02a_bars`, `02b_event_sampling` |
# | **Feature analysts (§1.3.1.2)** | Reusable signal library: labels, weights, FFD, feature importance | `03_labelling`, `04_sample_weights`, `05_fractional_differentiation`, `08` |
# | **Strategists (§1.3.1.3)** | White-box economic theories, ensembles, purged CV, tuning, bet sizing | `06_ensembles`, `07_purged_cv`, `09`, `10` |
# | **Backtesters (§1.3.1.4)** | Trial tracking, CPCV/PBO, synthetic tests, PSR/DSR (reports *only* to management) | `11x`, `14x`, `11–15` |
# | **Deployment & oversight (§1.3.1.5–1.3.1.6)** | HPC scaling, *cursus honorum* (embargo → paper → live → decommission), features | `16–19`, `18x`, `19x` |
#
# Because E-mini S&P 500 tick files are proprietary, this course uses their closest free high-frequency analogue:
# **Binance DOGE/USDT perpetual futures aggregated trades** (`Obliviongt/binance-futures-aggtrades`), defaulting to
# **October 2022** — three quiet weeks followed by a rapid doubling on Twitter-takeover news, embedding a real regime
# shift inside one file. This notebook performs the **data curator's audit**: **Section 2** situates our tape within
# AFML's four financial data categories (§2.2), defines aggregated trades and the tick rule; **Section 3** states our
# hypotheses and research questions; **Section 4** outlines the audit and aggressor-inference algorithms; **Section 5**
# loads the raw tape, verifies your tick-rule implementation, and asks for a prediction; **Section 6** presents the
# audit findings, tick-rule accuracy, and burst distributions; **Section 7** sets follow-up data-curation and AFML
# Chapter 1 exercises.
#
# > **From [quantresearch.org](https://quantresearch.org/) & AFML (Ch. 1 & §2.1–2.2, Tables 1.1–1.2, Table 2.1 · Audible PDF pp. 11–14).** Companion slides:
# > [Lecture 1/10 — Pitfalls of Econometric Analysis](https://ssrn.com/abstract=3270329) ·
# > [Lecture 2/10 — Financial Applications of ML](https://ssrn.com/abstract=3257415) ·
# > [Lecture 10/10 — 7 Reasons Most ML Funds Fail](https://ssrn.com/abstract=3447398) ·
# > YouTube lectures: [*Strategy Assembly Line* (2026)](https://youtu.be/LvYEBUTEGS8) ·
# > [*The 7 Reasons Most ML Funds Fail* (QuantCon 2018 Keynote)](https://youtu.be/BRUlSm4gdQ4) ·
# > [*Ten Financial Applications of ML* (EXDC 2019 Keynote)](https://youtu.be/3gxx0QBuznI) ·
# > [*Cornell ORIE 5256 Intro*](https://youtu.be/UQSWzkqLp0U) ·
# > Paper: [*Escaping the Sisyphean Trap* (2021)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3916692).
#
# ## 2 · Background
# Before touching models, AFML §2.2 (**Table 2.1**) classifies all financial data into **four essential types**, each
# carrying distinct traps for machine learning:
#
# | Data type (AFML §2.2) | Examples | Primary curator traps |
# |---|---|---|
# | **Fundamental (§2.2.1)** | Accounting statements, macro releases | **Release lag** (indexed to period-end ~1.5 months before publication!), **backfilling**, and **revisions** |
# | **Market (§2.2.2)** | FIX messages, L1–L3 order books, trade tapes | Huge volume (>10 TB/day), duplicate/tied timestamps, execution footprints (TWAP, round lots) |
# | **Analytics (§2.2.3)** | Analyst estimates, credit ratings, vendor sentiment | Pre-digested and widely shared; expensive and biased by vendor methodology |
# | **Alternative (§2.2.4)** | Satellite, sensors, web/social/business-process exhaust | Primary & early, but costly, sparse, privacy-sensitive, and hard to normalise ("useful data annoys IT") |
#
# Our dataset is pure **market data** (§2.2.2). An **aggregated trade** (`aggTrade`) records a single taker order filled
# at one price level, potentially matching multiple resting limit orders (`first_trade_id` through `last_trade_id`).
# Unlike equity consolidated tapes, Binance publishes the **true aggressor side** via `is_buyer_maker`:
#
# 1. **True aggressor sign $b_t^{\text{true}}$:**
#
# $$b_t^{\text{true}} = \begin{cases} -1 & \text{if } \texttt{is\_buyer\_maker}_t = \text{True} \text{ (seller crossed the spread)} \\ +1 & \text{if } \texttt{is\_buyer\_maker}_t = \text{False} \text{ (buyer crossed the spread).} \end{cases} \tag{2.1}$$
#
# 2. **Tick-rule approximation $\hat b_t$** (used throughout AFML when true aggressor flags are unavailable):
#
# $$\hat b_t = \begin{cases} \operatorname{sign}(p_t - p_{t-1}) & \text{if } p_t \neq p_{t-1} \\ \hat b_{t-1} & \text{if } p_t = p_{t-1}, \end{cases} \qquad \hat b_0 = +1. \tag{2.2}$$
#
# 3. **Robust tick-return scale** (used to flag jumps without being blinded by zero-return ticks): let
#    $r_t = \log(p_t / p_{t-1})$ and restrict to non-zero moves $M = \{r_t : r_t \neq 0\}$:
#
# $$\hat\sigma_{\text{MAD}} = 1.4826 \cdot \operatorname{median}_{r \in M}\!\left(|r|\right). \tag{2.3}$$
#
# > **A note on why zero ticks break ordinary MAD.** Most consecutive trades print at the same price ($r_t = 0$). Taking
# > a median absolute deviation over *all* ticks yields $\hat\sigma_{\text{MAD}} = 0$, which would falsely flag every
# > single price change as an infinite-sigma jump.
#
# | Defect checked by `data.audit` | Detection criterion | Downstream risk if ignored |
# |---|---|---|
# | **Duplicate / missing `agg_trade_id`** | Repeated ids or $\Delta \text{id} > 1$ | Double-counted volume or silent exchange outage holes |
# | **Out-of-order / shared milliseconds** | $\Delta t < 0$ or $\Delta t = 0$ | Broken `.reindex()` / `.join()` on non-unique time indices |
# | **Silences $> 1\text{ min}$** | $\Delta t > 60\,000\text{ ms}$ | Multi-hour or multi-day gaps masked inside a single bar return |
# | **Tick jumps & whale prints** | $|r_t| > 8\hat\sigma_{\text{MAD}}$ or $q_t > 100\,Q_{0.99}$ | Fat-finger prints, cascades, or missing-day jumps dominating statistics |
#
# ## 3 · Hypotheses and research questions
# ### 3.1 Hypotheses
# * **H1.** Raw exchange perpetual trade files contain structural defects (non-unique millisecond timestamps, gaps,
#   and multi-order-of-magnitude size dispersion) that invalidate naive time-indexed or equal-tick assumptions.
# * **H2.** The classical **tick rule** (equation 2.2) approximates true aggressor direction accurately on price-moving
#   trades but degrades systematically when prices remain unchanged and signs are carried forward.
#
# ### 3.2 Research questions
# * **RQ 3.1** Which concrete data defects appear in the raw trade tape, and how severe are timestamp collisions and
#   silences?
# * **RQ 3.2** How accurately does the tick rule recover Binance's true aggressor side overall, on price-changing
#   trades, and on unchanged-price trades?
# * **RQ 3.3** Across how many orders of magnitude do trade fill counts and USDT notional sizes vary?
#
# **Falsification criteria:** **H1** is falsified if millisecond timestamps are unique, no gaps exceed 1 minute, and
# trade sizes cluster tightly around a single scale. **H2** is falsified if tick-rule accuracy on unchanged-price trades
# matches or exceeds accuracy on price-changing trades.
#
# ## 4 · Proposed method
# Minimal, auditable curation separates **inspection** from **transformation**:
#
# ```text
# Algorithm 1 · Audit, clean, and infer aggressor side
# 1. standardise(raw)       -> unify column names/types across published schemas
# 2. audit(raw)             -> count duplicate/missing ids, time collisions, silences, jumps, whales
# 3. clean(raw)             -> deduplicate agg_trade_id, sort by (transact_time, agg_trade_id),
#                              drop qty <= 0, map is_buyer_maker -> side in {-1, +1}, dollar = price * qty
# 4. tick_rule(price)       -> sign(diff(price)), forward-fill zeros from initial +1
# ```
#
# > **A note on minimal cleaning.** Outliers and jumps are intentionally **left in** `data.clean`: deciding whether a
# > liquidation cascade is signal or bad data is a modelling decision, never a silent preprocessing deletion.
#
# ## 5 · Experimental method
# ### 5.1 Data loading and raw inspection
# Load the published parquet file (`DOGEUSDT 2022-10` in full mode; 300k rows of `DOGEUSDT 2023-09` in `AFML_SMOKE=1`
# test mode) and clean it into the tick table used by all downstream notebooks.

# %%
# %matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from afml import bars, data
from afml.lab import check, compare_prediction, setup

setup()
raw = data.load_raw()
trades = data.clean(raw)
print(f"{len(raw):,} raw rows → {len(trades):,} cleaned trades"
      + ("  (smoke mode: small sample)" if data.smoke() else ""))
raw.head()

# %% [markdown]
# ### 5.2 ✏️ Your turn: implement the tick rule
# Write `my_tick_rule(price)` implementing equation (2.2) and returning an array of `±1` (`+1` for the first trade).
# Run `check` against the reference `bars.tick_rule` on the first 100,000 trades.

# %%
def my_tick_rule(price: pd.Series) -> np.ndarray:
    raise NotImplementedError  # ✏️ your code here


check(my_tick_rule, bars.tick_rule, trades["price"].iloc[:100_000])

# %% [markdown]
# ### 5.3 🧭 Predict first
# Binance records the exact aggressor side (`trades["side"]`). Across **all** trades in this sample, what **percentage**
# of trades will the tick rule classify correctly? (A random coin gives 50%.)

# %%
my_prediction = None  # ✏️ e.g. 75

# %% [markdown]
# ## 6 · Findings and discussion
# ### 6.1 Interpreting results
# Examine the audit counts alongside their share of total rows: a single outage (`count = 1`) can distort returns far
# more severely than millions of shared-millisecond timestamps. Note that the full default month (`DOGEUSDT 2022-10`)
# spans the October 2022 pump and a full missing day (`2022-10-29`), whereas smoke mode inspects a shorter quiet slice.
#
# ### 6.2 Raw trade tapes exhibit high millisecond collisions, silences, and structural gaps
# > *RQ 3.1 Which concrete data defects appear in the raw trade tape, and how severe are timestamp collisions and
# > silences?*

# %%
report = data.audit(raw)
display(report)
when, how_long = report.attrs["largest_silence"]
print(f"Largest silence: {how_long} starting {when}")

# %%
per_hour = trades["price"].resample("1h").size()
fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 5))
trades["price"].resample("1h").last().plot(ax=ax[0], title="DOGE/USDT perpetual, hourly last price")
per_hour.plot(ax=ax[1], title="trades per hour (zero = no data)")
for a in ax:
    for t in per_hour.index[per_hour == 0]:
        a.axvspan(t, t + pd.Timedelta("1h"), color="crimson", alpha=0.15, lw=0)
plt.tight_layout()

# %% [markdown]
# Inspect three headline defects in the audit table and hourly chart:
# * **Shared milliseconds:** a large fraction of trades share an identical millisecond timestamp with the previous
#   trade, so `trades.index` is **not unique**. Never `.reindex()` or `.join()` raw ticks on timestamp alone.
# * **Missing ids and largest silence:** on the full default month (`DOGEUSDT 2022-10`), `agg_trade_id` skips millions
#   of records and the clock jumps over an entire missing day (**29 October 2022**, right in the middle of the pump,
#   shaded in crimson above). Any bar, label, or backtest spanning an unaudited hole is silently wrong.
# * **Tick jumps and whale sizes:** robust-sigma outliers mix genuine liquidation sweeps with data gaps — which is why
#   auditing precedes bar construction in notebook `02a_bars`.
#
# ### 6.3 The tick rule is accurate on price changes but degrades when prices stay flat
# > *RQ 3.2 How accurately does the tick rule recover Binance's true aggressor side overall, on price-changing trades,
# > and on unchanged-price trades?*

# %%
b_hat = bars.tick_rule(trades["price"])
moved = np.r_[True, np.diff(trades["price"].to_numpy()) != 0]
acc = pd.DataFrame({
    "share of trades": [moved.mean(), (~moved).mean(), 1.0],
    "tick rule accuracy": [(b_hat == trades["side"])[moved].mean(),
                           (b_hat == trades["side"])[~moved].mean(),
                           (b_hat == trades["side"]).mean()],
}, index=["price changed", "price unchanged (sign carried)", "all"])
compare_prediction(my_prediction, 100 * acc.loc["all", "tick rule accuracy"], "%")
acc.round(4)

# %% [markdown]
# Compare the first two rows of `acc`: whenever the price actually ticks up or down, the tick rule recovers the true
# aggressor with very high accuracy; when the price does not change and the previous sign is carried forward (which
# accounts for the majority of trades!), accuracy drops visibly because an opposing market order can hit the same best
# bid/ask without moving the price. Later notebooks expose `side="tick_rule"` versus `side="true"` so you can measure
# what that approximation error costs downstream.
#
# ### 6.4 Trade sizes and fill bursts span many orders of magnitude
# > *RQ 3.3 Across how many orders of magnitude do trade fill counts and USDT notional sizes vary?*

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
trades["n_fills"].clip(upper=50).plot.hist(bins=50, ax=ax[0], log=True, title="exchange fills per aggregated trade")
trades["dollar"].clip(lower=1).pipe(np.log10).plot.hist(bins=80, ax=ax[1], log=True, title="log10 USDT per trade")
plt.tight_layout()
trades.describe().T

# %% [markdown]
# Both `n_fills` and `dollar` exhibit extreme right tails spanning many orders of magnitude: treating a tiny retail
# fill and a multi-hundred-thousand-USDT liquidation as identical "one tick" events destroys economic equivalence.
# That motivates volume and dollar bars in notebook `02a_bars`.
#
# ### 6.5 Summary of findings
#
# | Research question | Evidence in Section 6 outputs | Verdict |
# |---|---|---|
# | **RQ 3.1** Raw data defects & timestamp uniqueness | Non-zero same-millisecond share, jumps, whales (plus missing 2022-10-29 on full month) | **Supported (H1)** |
# | **RQ 3.2** Tick-rule accuracy: moving vs unchanged prices | High accuracy on `price changed`, lower on `price unchanged (sign carried)` | **Supported (H2)** |
# | **RQ 3.3** Dispersion of fills and USDT sizes | Heavy right tails across many orders of magnitude in `trades.describe()` | **Supported (H1)** |
#
# * **6.2** The raw exchange tape violates unique-timestamp and continuous-clock assumptions, making pre-modelling
#   audits mandatory (**RQ 3.1**).
# * **6.3** The tick rule is a strong proxy on price-moving trades but loses accuracy on unchanged-price ticks, which
#   form most of the tape (**RQ 3.2**).
# * **6.4** Extreme size dispersion explains why counting raw trades mixes incomparable economic events (**RQ 3.3**).
#
# ## 7 · Future research and exercises
# 1. **Repair the hole.** Binance publishes daily files at
#    `https://data.binance.vision/data/futures/um/daily/aggTrades/DOGEUSDT/DOGEUSDT-aggTrades-2022-10-29.zip`.
#    Download it, verify that its `agg_trade_id` bounds stitch seamlessly onto the two sides of the gap, write
#    `data.patch_gap(...)`, and check how notebook `02a_bars`'s statistics change.
# 2. **Millisecond crowding.** What is the largest number of aggregated trades printed inside a single millisecond?
#    What would a 1 ms time bar look like during that burst?
# 3. **Cross-market audit.** Load `data.load_trades("BTCUSDT", "2022-11")` (the FTX collapse, ~0.7 GB) and rerun
#    `data.audit`. Which defects are universal to Binance perpetuals, and which were specific to DOGE?
# 4. **Governance & false discoveries (AFML Ex 1.2, Ex 1.7).** Suppose a published journal strategy with annualised
#    Sharpe $> 2$ at 95% confidence is independently replicated on the same history — why does AFML §1.3.1.4 argue it
#    is still likely a false discovery, and how does the production chain's separation between *backtesters* and
#    *feature analysts* prevent researchers from implicitly leaking backtest outcomes?
# 5. **Econometrics vs. ML & the "black-box" critique (AFML Ex 1.5, Ex 1.6).** Explain AFML §1.1's distinction between
#    using ML to *discover* nonlinear candidate features vs. demanding a white-box economic theory from strategists
#    (§1.3.1.3) before capital is deployed.
