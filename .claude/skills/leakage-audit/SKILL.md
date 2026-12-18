---
name: leakage-audit
description: Audit a financial ML pipeline, notebook or backtest in this AFML repo (or the learner's own code) for information leakage and backtest overfitting - look-ahead in features, labels, sampling thresholds, cross-validation and execution timing - and explain each finding with a timeline picture and a test that proves it. Use when asked to review a strategy, backtest, feature or CV setup, "is this leaking", "why is my Sharpe so high", or before trusting any result.
argument-hint: <file, notebook or function>
---

# Leakage audit

Goal: for every number a result depends on, know exactly which bars it could see. A leak is not
proved by reading code; it is proved by a test that changes the answer.
Read `AGENTS.md`. Notebook `11x_leaky_oracle` is the worked example: a one-bar look-ahead passes
DSR and PBO in 31/31 months and dies the moment the signal is delayed by one bar.

## 1. Draw the timeline first

For one observation, write down the time of: the raw data it uses, the feature, the decision,
the trade (entry), the label's end (t1). Every arrow must point forward. Draw it in the reply.

## 2. The checklist (AFML ch. 7, 11, 12 and this repo's audit)

| # | Leak | Where to look | Proof that it matters |
|---|---|---|---|
| 1 | **Same-bar execution** | signal computed on bar t's close, traded at bar t's close | delay the signal by one bar (`delay=1`); a real edge survives |
| 2 | **Centred or forward windows** | `rolling(center=True)`, `shift(-k)`, `bfill`, `interpolate` | recompute with data truncated at t; the feature must not change |
| 3 | **Full-sample thresholds** | bar sizes from `total.sum() / n_bars`, z-scores with full-sample mean/sd, vol targets | fit the threshold on the past only (expanding) and compare |
| 4 | **Overlapping labels in CV** | `KFold`, `cross_val_score`, shuffled splits | `cv.PurgedKFold` with an embargo; compare scores (notebook 07) |
| 5 | **Embargo in the wrong place** | embargo counted from the fold end, inside the purge | gap test: first training label after a fold sits horizon + embargo bars later |
| 6 | **Selection without deflation** | the best of N rules reported alone | `stats.dsr` with the true N; `stats.pbo` across all N columns |
| 7 | **Survivorship and listing** | symbols chosen by today's universe | build the universe as of each date |
| 8 | **Costs** | gross Sharpe reported as tradable | 10 bps round trip taker fees (the repo default) |
| 9 | **Feature selection on all data** | MDI/MDA/SFI computed before the split | redo it inside each training fold |
| 10 | **Hyper-parameters tuned on the test folds** | grid search scored on the same CV used for the result | nested purged CV |

Row 3 is a deliberate design choice in a few lessons here (bar thresholds set from the month's
own total): name it when you see it, but it is mild and documented, not a bug.

## 3. For each finding

- One line: what leaks, from where to where, by how many bars.
- The timeline picture.
- A test that changes the answer: delay, truncate, re-split. Run it and report both numbers.
- Severity: **flatters the result** (fix before trusting it) or **mild / documented**.
- If the learner wrote the code, do not fix it for them: point to the row and ask what the test
  would show (the `check-my-work` ladder applies).

## 4. Overfitting is not leakage

DSR and PBO answer "was the best of many trials lucky?". They do not see look-ahead at all
(11x). A clean audit needs both: this checklist, then deflation.
