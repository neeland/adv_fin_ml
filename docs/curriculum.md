# Curriculum

One notebook per idea, in book order. Every notebook is **theory in a few equations → the method on real data →
✏️ implement it yourself → checked against `src/afml` → exercises**. Chapter numbers refer to López de Prado,
*Advances in Financial Machine Learning* (Wiley, 2018). Notes followed: Robert Martin's [summary](https://reasonabledeviations.com/notes/adv_fin_ml/) and Marcos López de
Prado's primary lectures, code, videos, and post-2018 papers mapped in [`quantresearch.md`](quantresearch.md).

Status: ✅ built and tested · 🟡 planned (ask an agent to build it with [`AGENTS.md`](../AGENTS.md))

## Setup

| # | Notebook | Ch. | Concepts | You implement | Status |
|---|---|---|---|---|---|
| 00 | `00_data_setup` | — | archive URL plan, parallel checksum-verified downloads, chunked zip → parquet, upload/download S3, Colab | (exercise) | ✅ |

## Part 1 · Data analysis

| # | Notebook | Ch. | Audible PDF | Concepts | You implement | Status |
|---|---|---|---|---|---|---|
| 01 | `01_data` | 1, 2.1–2.2 | pp. 11–14 | production chain, Sisyphus vs meta-strategy, four data types, data audit, tick rule vs true side | `tick_rule` | ✅ |
| 02a | `02a_bars` | 2.3–2.4 | pp. 14–22 | time/tick/volume/dollar bars, imbalance & run bars, multi-product series (ETF trick, PCA weights, futures roll) | `dollar_bars` | ✅ |
| 02b | `02b_event_sampling` | 2.5 | pp. 23–25 | downsampling vs event sampling, symmetric CUSUM filter (Snippet 2.4), volatility-scaled thresholds | `cusum_filter` | ✅ |
| 03 | `03_labelling` | 3 | pp. 26–34 | fixed horizon, triple barrier (Snippets 3.1–3.8), meta-labelling, precision/recall of a primary model | `triple_barrier` | ✅ |
| 04 | `04_sample_weights` | 4 | pp. 35–45 | concurrency, average uniqueness, sequential bootstrap (Snippets 4.1–4.11), return attribution, time decay | `num_concurrent`, `average_uniqueness`, `sequential_bootstrap` | ✅ |
| 05 | `05_fractional_differentiation` | 5 | pp. 46–56 | (1−B)^d, FFD (Snippets 5.1–5.4), minimum d passing ADF | `ffd_weights`, `frac_diff_ffd` | ✅ |

## Part 2 · Modelling

| # | Notebook | Ch. | Audible PDF | Concepts | You implement | Status |
|---|---|---|---|---|---|---|
| 06 | `06_ensembles` | 6 | pp. 56–61 | bias/variance, bagging with correlated learners (Snippets 6.1–6.2), OOB inflation, `max_samples = ū` | (experiment) | ✅ |
| 07 | `07_purged_cv` | 7 | pp. 62–67 | leakage, purged k-fold, embargo, weighted scoring (Snippets 7.1–7.4, Sec. 7.5 sklearn bug) | `PurgedKFold.split` | ✅ |
| 08 | `08_feature_importance` | 8 | pp. 68–78 | MDI, MDA, SFI (Snippets 8.2–8.10), substitution effects, PCA eigen-importance vs MDI, Marcos' 1st Law | `mda` | 🟡 |
| 09 | `09_hyperparameters` | 9 | pp. 79–85 | grid/randomised search with purged CV (Snippets 9.1–9.4), log-uniform priors, neg log-loss vs accuracy | `log_uniform` | 🟡 |

## Part 3 · Backtesting

| # | Notebook | Ch. | Audible PDF | Concepts | You implement | Status |
|---|---|---|---|---|---|---|
| 10 | `10_bet_sizing` | 10 | pp. 86–93 | sizing from predicted probabilities (Snippets 10.1–10.4), averaging active bets, discretisation, dynamic sizes | `bet_size` | 🟡 |
| 11 | `11_backtest_dangers` | 11 | pp. 94–95 | the seven sins, selection bias under multiple trials, MinBTL, Marcos' 2nd Law (Snippet 11.1) | trial simulator | 🟡 |
| 12 | `12_cpcv` | 12 | pp. 96–99 | walk-forward vs CV vs combinatorial purged CV, backtest paths, Sharpe distribution, PBO | `CombinatorialPurgedKFold` | 🟡 |
| 13 | `13_synthetic_backtests` | 13 | pp. 100–119 | Ornstein–Uhlenbeck fit, optimal trading rules on simulated paths (Snippets 13.1–13.2) | OU grid search | 🟡 |
| 14 | `14_backtest_statistics` | 14 | pp. 120–130 | HHI of returns, drawdown / time under water (Snippets 14.1–14.5), PSR, MinTRL, DSR, Marcos' 3rd Law | `psr`, `dsr`, `min_trl` | 🟡 |
| 15 | `15_strategy_risk` | 15 | pp. 130–135 | precision vs bet frequency vs Sharpe (Snippets 15.1–15.5), probability of strategy failure | `implied_precision` | 🟡 |
| 16 | `16_hrp` | 16 | pp. 136–150 | hierarchical risk parity (Snippets 16.1–16.5) vs inverse-variance vs Markowitz, out of sample | `hrp` | 🟡 |

## Part 4 · Useful financial features

| # | Notebook | Ch. | Audible PDF | Concepts | You implement | Status |
|---|---|---|---|---|---|---|
| 17 | `17_structural_breaks` | 17 | pp. 156–166 | Chu–Stinchcombe–White CUSUM, Chow-type DF, SADF (Snippets 17.1–17.4) on the October 2022 pump | `sadf` | 🟡 |
| 18 | `18_entropy` | 18 | pp. 167–179 | Shannon, plug-in, Lempel–Ziv / Kontoyiannis (Snippets 18.1–18.4); binary / quantile / sigma encoding | `lempel_ziv` | 🟡 |
| 19 | `19_microstructure` | 19 | pp. 180–186 | Roll, Corwin–Schultz (Snippets 19.1–19.2), Kyle's λ, Amihud's λ, VPIN with **true** vs tick-rule sides | `vpin`, `kyle_lambda` | 🟡 |

Chapters 20–22 (Audible PDF pp. 187–218: multiprocessing, quantum computing, HPC) are indexed in
[`research/book_index.yml`](../research/book_index.yml) and summarised in the Marp wiki (`wiki/afml/`). Where a
notebook is slow, its exercises ask you to vectorise or parallelise it instead, and large sweeps run on `gpu-swarm`.

## Frontier experiments

One claim from a recent paper, tested on the default month and then on a panel of symbol-months. Verdicts are in
[`frontier.md`](frontier.md).

| Notebook | Ch. | Concepts | You implement | Status |
|---|---|---|---|---|
| `03x_bars_and_labels` | 2, 3, 7 | four sampling/labelling arms, edge over the majority class, fees | `edge` | ✅ |
| `04x_overlapping_returns` | 4 | placebo by shuffling, false-alarm rate, uniqueness as effective sample size | `momentum_tstat` | ✅ |
| `05x_rough_volatility` | 5 | Hurst exponent, measurement error, simulated twin | `hurst` | ✅ |
| `11x_leaky_oracle` | 11, 12, 14 | PSR, DSR, PBO, leakage audit | `psr` | ✅ |
| `14x_sharpe_inference` | 14 | AR(1)+non-Normal PSR, MinTRL, MinBTL, power, Bayesian oFDR, $N_{\text{eff}}$ | `min_trl` | ✅ |
| `18x_entropy_of_the_tape` | 18 | plug-in entropy, small-sample bias, bid–ask bounce | `block_entropy` | ✅ |
| `19x_order_flow_memory` | 19 | long memory of signed flow, structure functions | `structure_function` | ✅ |

## Data used

| Dataset | Where | Used for |
|---|---|---|
| DOGEUSDT perpetual aggTrades, 2022-10 (9.7M trades, 204 MB) | HF `Obliviongt/binance-futures-aggtrades` | default for every notebook: three quiet weeks, then a doubling. **29 Oct 2022 is missing** (`01_data` teaches you to find it) |
| DOGEUSDT 2023-09, first 300k trades | same | smoke mode (`AFML_SMOKE=1`), used by the tests |
| BTC, ETH, SOL, DOGE, WIF, PEPE, SHIB, BONK perpetuals | same | cross-asset work: 08 (importance across a universe), 16 (HRP), exercises |
| 31 symbol-months of the same dataset (`research/panel.csv`) | same | the sweep behind every `x` notebook. Files come in **three schemas**, one with no header (and sometimes an embedded CSV header row); `data.standardise` handles them |
| Missing day 2022-10-29 | `data.binance.vision` daily archive | exercise in `01_data` |
| South African data and research | JSE, SARB, Stats SA, National Treasury, SARS, Luno, VALR, ASSA; SA papers (see the FaxMachine book shelf › Data for practice) | local-market and macro features; the SA market is small and concentrated, so start with one index or 20–50 shares |
