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
# | **Alternative (§2.2.4)** | Satellite, sensors, web/social/business-process exhaust | Primary & early, but costly, sparse, privacy-sensitive, and hard to store and normalise |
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
# | **Silences $> 1\text{ min}$** | $\Delta t > 60\,000\text{ ms}$ | A gap of hours or days hidden inside a single bar and its return |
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
# 4. tick_rule(price)       -> equation (2.2)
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
#
# * **Hint 1.** Work out the first ten signs by hand on `trades["price"].iloc[:10]`. Which rows cannot be decided from
#   that row and the one before it alone?
# * **Hint 2.** A run of equal prices can be thousands of trades long. Where does the sign of its last trade come from?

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
# Read each audit count next to its share of all rows, but do not rank defects by count. One outage is a count of 1, and
# it can distort returns more than millions of shared timestamps. The full default month (`DOGEUSDT 2022-10`) covers the
# October 2022 pump and has one whole day missing (`2022-10-29`). Smoke mode reads a few quiet days of another month,
# with no gap, so its audit shows zeros where the full month does not.
#
# ### 6.2 Shared milliseconds are common; the worst defect is one missing day in the full month
# > *RQ 3.1 Which concrete data defects appear in the raw trade tape, and how severe are timestamp collisions and
# > silences?*

# %%
report = data.audit(raw)
display(report)
when, how_long = report.attrs["largest_silence"]
print(f"Largest silence: {how_long} starting {when}")

# %% [markdown]
# Two checks can find a hole: the clock (a long silence) and the exchange's own numbering (skipped ids). They use
# different columns, so agreement between them is strong evidence. List every place where the ids skip, with the time
# on each side:

# %%
tape = raw.drop_duplicates("agg_trade_id").sort_values("agg_trade_id")
ids, at = tape["agg_trade_id"].to_numpy(), pd.to_datetime(tape["transact_time"].to_numpy(), unit="ms", utc=True)
skip = np.flatnonzero(np.diff(ids) > 1)
holes = pd.DataFrame({"last trade before": at[skip], "first trade after": at[skip + 1],
                      "ids missing": ids[skip + 1] - ids[skip] - 1})
print(f"{len(holes)} place(s) where trade ids skip" + ("" if len(holes) else ": the numbering has no hole here"))
holes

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
# Three defects to look for in the audit table and the hourly chart:
# * **Shared milliseconds:** thousands of trades carry the same millisecond timestamp as the trade before them
#   (the share is far larger in the busy month), so `trades.index` is **not unique**. Never `.reindex()` or `.join()` raw ticks on timestamp alone.
# * **Missing ids and the largest silence:** on the full month every missing id belongs to a single hole, and it is the
#   same hole the clock shows: **29 October 2022**, in the middle of the pump, shaded in crimson above. The day happened
#   on the exchange. It is missing from the file. Any bar, label or backtest that spans it is silently wrong, and
#   notebooks `02a_bars`, `02b_event_sampling` and `03_labelling` each show what that does. The smoke sample has no hole.
# * **Tick jumps:** these mix real sweeps through the order book with the step across a data gap. A size-only rule cannot
#   tell them apart. The whale check compares each trade with 100 times the 99th percentile, a very high bar: a count of
#   zero there does not mean that sizes are even (see Section 6.4).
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
# aggressor with very high accuracy. When the price does not change and the last sign is carried forward, accuracy drops,
# because the quotes can move between the two trades: the price that a buyer paid a moment ago as the ask can be the
# price a seller now receives as the bid.
# Then read the `share of trades` column. How much of the tape falls in the weaker row depends on the month: it is far
# larger in the quiet smoke sample than in the full month with its pump. A single overall accuracy hides that, so
# never carry one month's figure over to another. Later notebooks offer `side="tick_rule"` and `side="true"`, so you can
# measure what the error costs downstream.
#
# ### 6.4 Trade sizes span about six orders of magnitude
# > *RQ 3.3 Across how many orders of magnitude do trade fill counts and USDT notional sizes vary?*

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
trades["n_fills"].clip(upper=50).plot.hist(bins=50, ax=ax[0], log=True, title="exchange fills per aggregated trade (last bar: 50 or more)")
trades["dollar"].clip(lower=1).pipe(np.log10).plot.hist(bins=80, ax=ax[1], log=True, title="log10 USDT per trade (first bar: 1 or less)")
plt.tight_layout()
trades.describe().T

# %% [markdown]
# Both columns have long right tails (the vertical axes are logarithmic). Fills per trade run from one to a few hundred.
# USDT per trade runs from about a dollar to over a million. Counting each of those as "one tick" says that a pocket-money
# order and a million-dollar sweep carry the same information. That is the case for the volume and dollar bars of
# notebook `02a_bars`.
#
# ### 6.5 Summary of findings
#
# | Research question | Evidence in Section 6 outputs | Verdict |
# |---|---|---|
# | **RQ 3.1** Raw data defects & timestamp uniqueness | Many trades share a millisecond; on the full month a day-long silence and an id hole agree on a missing 2022-10-29 | **Supported (H1)** |
# | **RQ 3.2** Tick-rule accuracy: moving vs unchanged prices | High accuracy on `price changed`, lower on `price unchanged (sign carried)` | **Supported (H2)** |
# | **RQ 3.3** Dispersion of fills and USDT sizes | Long right tails in both histograms; compare `min`, `50%` and `max` in the table | **Supported (H1)** |
#
# * **6.2** Timestamps in the raw tape are not unique, and on the full month the clock is not continuous either. Audit
#   before you build anything (**RQ 3.1**).
# * **6.3** The tick rule is a strong proxy on price-moving trades and weaker on unchanged prices. How much that matters
#   depends on the month's share of unchanged prices (**RQ 3.2**).
# * **6.4** Extreme size dispersion explains why counting raw trades mixes incomparable economic events (**RQ 3.3**).
#
# ## 7 · Future research and exercises
# 1. **Repair the hole.** Binance publishes daily files at
#    `https://data.binance.vision/data/futures/um/daily/aggTrades/DOGEUSDT/DOGEUSDT-aggTrades-2022-10-29.zip`.
#    Download it and use the `holes` table above to prove that it fits: which first and last `agg_trade_id` must it
#    have? Write `patch_gap(...)`, then rerun notebook `02a_bars` and see which of its lessons still need a gap filter.
# 2. **Millisecond crowding.** What is the largest number of aggregated trades printed inside a single millisecond?
#    What would a 1 ms time bar look like during that burst?
# 3. **Cross-market audit.** Load `data.load_trades("BTCUSDT", "2022-11")` (the FTX collapse, ~0.7 GB) and rerun
#    `data.audit`. Which defects are universal to Binance perpetuals, and which were specific to DOGE?
# 4. **Many researchers, one history (adapted from AFML Ch. 1).** Ten teams each test one hundred strategies on the same
#    ten years of prices, and one team publishes a winner that passes a 95% test. A second team repeats the winner on the
#    same ten years and gets the same result. How much new evidence is that? Which station of the production chain should
#    know how many strategies were tried, and which stations should not see the backtest results?
# 5. **When is a black box acceptable? (adapted from AFML Ch. 1).** Take one feature from this notebook, such as the tick
#    rule's error rate. Write down one way to use machine learning to *discover* that it matters, and one economic story
#    that would explain *why*. Which of the two would you want before risking money, and why?
