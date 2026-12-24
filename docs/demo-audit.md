# AFML Proof — demo audit

**Verdict: ❌ fail** · AFML Proof 0.2.0 · 2026-12-24

- **returns:** DOGE/USDT perpetual 2022-10, best of 48 rules (trend 50, hold 5), net of 10 bps fees
- **source:** afml.data.load_trades → 3,000 dollar bars → afml.experiments.rule_search
- **trials:** 48 rules (trend/reversal × 6 look-backs × 4 holds)
- **Returns:** 3000 observations, per-observation Sharpe 0.0235 (≈ 0.37 annualised at 252 periods/year)
- **Trials declared:** 48 · trial Sharpe dispersion 0.0229 principal
- **Autocorrelation (lag-1):** -0.010 · **skew** 27.179 · **excess kurtosis** 1176.09

## Headline numbers

| Test | Value | Meaning | Reference |
|---|---|---|---|
| PSR | 0.965 | P[true Sharpe > 0], adjusted for skew, kurtosis, AR(1) | AFML 14.7.2; Bailey & López de Prado (2012), SSRN 1821643 |
| DSR | 0.015 | P[true Sharpe > best Sharpe luck would give after the search] | AFML 14.7.3; Bailey & López de Prado (2014), SSRN 2460551 |
| MinTRL | 2,488 obs | observations needed to trust Sharpe > 0 at 95% | Bailey & López de Prado (2012), SSRN 1821643 |
| MinBTL | 5 obs | sample size below which the search alone can reach this Sharpe | AFML 11.5; Bailey et al. (2014), SSRN 2308659 |
| PBO | 0.42 | share of splits where the in-sample winner is below median out of sample | AFML 11.6, 12; Bailey et al. (2017), SSRN 2326253 |

## Why this verdict

- DSR 0.015 < 0.95: not distinguishable from the best of 48 skill-less tries (expected max Sharpe 0.052 per observation)
- PBO 0.42 ≤ 0.5: the in-sample winner stays above the median out of sample more often than not

## What this does not say

A pass says the track record is unlikely given the number of trials declared. It is not a forecast, not investment advice, and it is only as honest as the trial count: an undeclared search deflates nothing. Count every parameter, rule, feature and dataset you tried openly (AFML 11.5, 14.7).
