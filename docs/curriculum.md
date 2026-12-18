# Curriculum

One notebook per idea, in book order. Every notebook is **theory in a few equations → the method on real data →
✏️ implement it yourself → checked against `src/afml` → exercises**. Chapter numbers refer to López de Prado,
*Advances in Financial Machine Learning* (Wiley, 2018). Notes followed: Robert Martin's
[summary](https://reasonabledeviations.com/notes/adv_fin_ml/).

Status: ✅ built and tested · 🟡 planned (ask an agent to build it with [`AGENTS.md`](../AGENTS.md))

## Part 1 · Data analysis

| # | Notebook | Ch. | Concepts | You implement | Status |
|---|---|---|---|---|---|
| 00 | `00_data` | 1, 2.1–2.2 | production chain, data audit, aggregated trades, tick rule vs true side | `tick_rule` | ✅ |
| 01 | `01_bars` | 2.3–2.4 | time/tick/volume/dollar bars, imbalance & run bars and their instability, ETF trick (exercise) | `dollar_bars` | ✅ |
| 02 | `02_event_sampling` | 2.5 | symmetric CUSUM filter, volatility-scaled thresholds | `cusum_filter` | ✅ |
| 03 | `03_labelling` | 3 | fixed horizon, triple barrier, meta-labelling, precision/recall of a primary model | `triple_barrier` | ✅ |
| 04 | `04_sample_weights` | 4 | concurrency, average uniqueness, sequential bootstrap, return attribution, time decay | `num_concurrent`, `average_uniqueness`, `sequential_bootstrap` | ✅ |
| 05 | `05_fractional_differentiation` | 5 | (1−B)^d, FFD, minimum d passing ADF | `ffd_weights`, `frac_diff_ffd` | ✅ |

## Part 2 · Modelling

| # | Notebook | Ch. | Concepts | You implement | Status |
|---|---|---|---|---|---|
| 06 | `06_ensembles` | 6 | bias/variance, bagging with correlated learners, OOB inflation, `max_samples = ū` | (experiment) | ✅ |
| 07 | `07_purged_cv` | 7 | leakage, purged k-fold, embargo, weighted scoring | `PurgedKFold.split` | ✅ |
| 08 | `08_feature_importance` | 8 | MDI, MDA, SFI, substitution effects, PCA eigen-importance vs MDI (weighted Kendall τ), importance across many assets | `mda` | 🟡 |
| 09 | `09_hyperparameters` | 9 | grid/randomised search with purged CV, log-uniform priors, neg log-loss vs accuracy | `log_uniform` | 🟡 |

## Part 3 · Backtesting

| # | Notebook | Ch. | Concepts | You implement | Status |
|---|---|---|---|---|---|
| 10 | `10_bet_sizing` | 10 | sizing from predicted probabilities, averaging active bets, discretisation, dynamic sizes and limit prices | `bet_size` | 🟡 |
| 11 | `11_backtest_dangers` | 11 | the seven sins, selection bias under multiple trials (simulate it) | trial simulator | 🟡 |
| 12 | `12_cpcv` | 12 | walk-forward vs CV vs combinatorial purged CV, backtest paths, Sharpe distribution | `CombinatorialPurgedKFold` | 🟡 |
| 13 | `13_synthetic_backtests` | 13 | Ornstein–Uhlenbeck fit, optimal trading rules on simulated paths | OU grid search | 🟡 |
| 14 | `14_backtest_statistics` | 14 | HHI of returns, drawdown / time under water, PSR, DSR | `psr`, `dsr` | 🟡 |
| 15 | `15_strategy_risk` | 15 | precision vs bet frequency vs Sharpe, probability of strategy failure | `implied_precision` | 🟡 |
| 16 | `16_hrp` | 16 | hierarchical risk parity vs inverse-variance vs Markowitz, out of sample (8 crypto perpetuals) | `hrp` | 🟡 |

## Part 4 · Useful financial features

| # | Notebook | Ch. | Concepts | You implement | Status |
|---|---|---|---|---|---|
| 17 | `17_structural_breaks` | 17 | Chu–Stinchcombe–White CUSUM, Chow-type DF, SADF on the October 2022 pump | `sadf` | 🟡 |
| 18 | `18_entropy` | 18 | Shannon, plug-in, Lempel–Ziv; binary / quantile / sigma encoding; entropy of order flow | `lempel_ziv` | 🟡 |
| 19 | `19_microstructure` | 19 | Roll, Corwin–Schultz, Kyle's λ, Amihud's λ, VPIN with **true** vs tick-rule sides | `vpin`, `kyle_lambda` | 🟡 |

Chapters 20–22 (multiprocessing, quantum computing, HPC) are out of scope. Where a notebook is slow, its exercises
ask you to vectorise or parallelise it instead.

## Frontier experiments

One claim from a recent paper, tested on the default month and then on a panel of symbol-months. Verdicts are in
[`frontier.md`](frontier.md).

| Notebook | Ch. | Concepts | You implement | Status |
|---|---|---|---|---|
| `03x_bars_and_labels` | 2, 3, 7 | four sampling/labelling arms, edge over the majority class, fees | `edge` | ✅ |
| `04x_overlapping_returns` | 4 | placebo by shuffling, false-alarm rate, uniqueness as effective sample size | `momentum_tstat` | ✅ |
| `05x_rough_volatility` | 5 | Hurst exponent, measurement error, simulated twin | `hurst` | ✅ |
| `11x_leaky_oracle` | 11, 12, 14 | PSR, DSR, PBO, leakage audit | `psr` | ✅ |
| `18x_entropy_of_the_tape` | 18 | plug-in entropy, small-sample bias, bid–ask bounce | `block_entropy` | ✅ |
| `19x_order_flow_memory` | 19 | long memory of signed flow, structure functions | `structure_function` | ✅ |

## Data used

| Dataset | Where | Used for |
|---|---|---|
| DOGEUSDT perpetual aggTrades, 2022-10 (9.7M trades, 204 MB) | HF `Obliviongt/binance-futures-aggtrades` | default for every notebook: three quiet weeks, then a doubling. **29 Oct 2022 is missing** (00 teaches you to find it) |
| DOGEUSDT 2023-09, first 300k trades | same | smoke mode (`AFML_SMOKE=1`), used by the tests |
| BTC, ETH, SOL, DOGE, WIF, PEPE, SHIB, BONK perpetuals | same | cross-asset work: 08 (importance across a universe), 16 (HRP), exercises |
| 31 symbol-months of the same dataset (`research/panel.csv`) | same | the sweep behind every `x` notebook. Files come in **three schemas**, one with no header (and sometimes an embedded CSV header row); `data.standardise` handles them |
| Missing day 2022-10-29 | `data.binance.vision` daily archive | exercise in 00 |
