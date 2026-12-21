---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Wiki · 1 · Course Map & Production Chain"
footer: "adv_fin_ml · AFML Learning Wiki · built 2026-12-21 from frozen 31-month sweeps"
style: |
  section { font-family: Inter, ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif;
    color: #191919; background: #ffffff; padding: 48px 64px; font-size: 24px; }
  section h1 { color: #191919; font-size: 44px; font-weight: 750; letter-spacing: -0.02em;
    margin: 0 0 16px; }
  section h2 { font-size: 32px; font-weight: 700; letter-spacing: -0.01em; margin: 0 0 14px; }
  section.lead { justify-content: center; }
  section.lead h1 { font-size: 54px; }
  section .kicker { font-size: 16px; text-transform: uppercase; letter-spacing: .12em;
    color: #257de0; font-weight: 700; margin-bottom: 6px; }
  section p, section li { line-height: 1.42; }
  section small, section .note { color: #666666; font-size: 17px; }
  section code { font-size: .84em; background: #f3f5f8; padding: 1px 6px; border-radius: 4px; }
  section table { font-size: 15.5px; border-collapse: collapse; width: 100%; }
  section th, section td { padding: 6px 10px; }
  section th { text-align: left; border-bottom: 2px solid #c2c2c2; background: none; }
  section td { border-bottom: 1px solid #e7e7e7; background: none; }
  section blockquote { border-left: 4px solid #257de0; color: #191919; font-size: 20px;
    margin: 10px 0; padding: 4px 16px; background: #f8fafd; }
  .tiles { display: flex; gap: 16px; margin: 16px 0; }
  .tile { flex: 1; border: 1.5px solid #e7e7e7; border-radius: 12px; padding: 16px 18px; }
  .tile b { display: block; font-size: 38px; font-weight: 750; letter-spacing: -0.02em; }
  .tile span { color: #666666; font-size: 16px; }
  .cols { display: flex; gap: 28px; align-items: flex-start; }
  .cols > div { flex: 1; }
  .ok { color: #006c10; font-weight: 700; }
  .bad { color: #dc3c3d; font-weight: 700; }
  .mix { color: #b56500; font-weight: 700; }
  .pill { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 14px;
    font-weight: 700; }
  .pill-ok { background: #e8f5e9; color: #006c10; }
  .pill-bad { background: #fdecea; color: #dc3c3d; }
  .pill-mix { background: #fff4e0; color: #b56500; }
  .pill-open { background: #eef2f7; color: #4a5568; }
  section.text { padding: 34px 60px 44px; font-size: 19px; place-content: start; }
  section.text h2 { font-size: 29px; margin: 0 0 8px; }
  section.text .kicker { font-size: 13px; margin-bottom: 2px; }
  section.text p, section.text li { line-height: 1.38; }
  section.text p, section.text ul, section.text ol { margin: 0 0 9px; }
  section.text table { font-size: 16px; margin: 4px 0 10px; }
  section.text th, section.text td { padding: 4px 10px; }
  section.text blockquote { font-size: 18px; margin: 6px 0; }
  section.text pre { font-size: 15px; line-height: 1.34; margin: 4px 0 10px; padding: 10px 14px; }
  section.text .katex-display { margin: 8px 0; }
  section.text img { max-height: 235px; }
  section.dense { padding-top: 32px; font-size: 20px; }
  section.dense h2 { font-size: 28px; }
  section.dense table { font-size: 14px; }
  section.dense th, section.dense td { padding: 3px 10px; }
  section.dense img { max-height: 340px; }
  section img { max-height: 410px; display: block; margin: 8px auto; }
  footer { color: #9c9c9c; font-size: 13px; }
---

<!-- _class: lead -->
<div class="kicker">adv_fin_ml · learning wiki · 1 of 6</div>

# Advances in Financial Machine Learning

A code-first, real-data learning atlas for López de Prado (2018) — uniting notebooks, Audible companion PDF pointers, `quantresearch.org`, and 31-month empirical sweeps.

<div class="tiles">
  <div class="tile"><b>15</b><span>runnable notebooks</span></div>
  <div class="tile"><b>22</b><span>chapters indexed</span></div>
  <div class="tile"><b>31</b><span>symbol-months swept</span></div>
  <div class="tile"><b>9</b><span>verified paper claims</span></div>
</div>

---

<div class="kicker">Chapter 1 · Production Chain · Audible PDF pp. 11–12</div>

## Why lone-wolf quants fail — the strategy assembly line

AFML's first lesson is organisational: separate specialised stations instead of judging one researcher on one backtest.

| Station | Deliverable | Repo notebooks |
|---|---|---|
| **Data curators** | Audited tick tables, activity bars, CUSUM events | `01_data`, `02a_bars`, `02b_event_sampling` |
| **Feature analysts** | Path-dependent labels, uniqueness weights, FFD, importance | `03_labelling`, `04_sample_weights`, `05_fracdiff`, `08` |
| **Strategists** | Uniqueness-aware ensembles, purged CV, tuning, bet sizing | `06_ensembles`, `07_purged_cv`, `09`, `10` |
| **Backtesters** | CPCV/PBO, synthetic OU rules, PSR/DSR/MinTRL/oFDR | `11x_leaky_oracle`, `14x_sharpe_inference`, `11–15` |
| **Oversight & features** | HRP/NCO allocation, SADF breaks, entropy, VPIN/order flow | `16–19`, `18x`, `19x` |

<div class="note">Default real data: Binance DOGE/USDT perpetuals (Oct 2022, 9.7M trades, 2× Twitter-takeover pump, missing 2022-10-29).</div>

---

<div class="kicker">Core Principles · Chapters 8, 11, 14</div>

## Marcos's Three Laws of Backtesting

> **Law 1 (Ch. 8 · Marcos' First Law of Backtesting):** *"Backtesting is not a research tool. Feature importance is."*
> **Law 2 (Ch. 11 · Marcos' Second Law of Backtesting (Snippet 11.1)):** *"Backtesting while researching is like drinking and driving. Do not research under the influence of a backtest."*
> **Law 3 (Ch. 14 · Marcos' Third Law of Backtesting (Snippet 14.5)):** *"Every backtest result must be reported in conjunction with all the trials involved in its production."*

**How to study with this repo:**
1. **Listen / read** the chapter with its Audible companion PDF pages open.
2. **Open the notebook** (`01`–`07`, `03x`–`19x`), write your **🧭 Predict first** number before running the output cell, and implement **✏️ Your turn**.
3. **Drill with `socratic-tutor`:** ask an agent *"teach me chapter N"* to track mastery in `docs/mastery.md`.

---

<div class="kicker">Audible Companion PDF & Snippet Atlas · Chapters 1–10</div>

## Chapters 1–10 (Parts 1–2 + Bet Sizing)

| Ch. | Title | Audible PDF | Key Book Snippets |
|---|---|---|---|
| Ch. 1 | Financial Machine Learning as a Distinct Subject | pp. 11-12 | Tables 1.1-1.2 |
| Ch. 2 | Financial Data Structures | pp. 13-25 | Snippets 2.1-2.4 (PCA weights, futures roll, CUSUM) |
| Ch. 3 | Labeling | pp. 26-34 | Snippets 3.1-3.8 (EWM vol, triple barrier, meta-labeling, drop rare) |
| Ch. 4 | Sample Weights | pp. 35-45 | Snippets 4.1-4.11 (concurrency, uniqueness, sequential bootstrap, return attribution, time decay) |
| Ch. 5 | Fractionally Differentiated Features | pp. 46-56 | Snippets 5.1-5.4 (weights, expanding fracdiff, FFD, min d ADF) |
| Ch. 6 | Ensemble Methods | pp. 56-61 | Snippets 6.1-6.2 (bagging accuracy, three RF setups) |
| Ch. 7 | Cross-Validation in Finance | pp. 62-67 | Snippets 7.1-7.4 (purge, embargo, PurgedKFold, weighted cvScore) |
| Ch. 8 | Feature Importance | pp. 68-78 | Snippets 8.2-8.10 (MDI, MDA, SFI, PCA orthogonal features, weighted Kendall tau) |
| Ch. 9 | Hyper-Parameter Tuning with Cross-Validation | pp. 79-85 | Snippets 9.1-9.4 (Purged grid/random search, logUniform, sample-weight pipeline) |
| Ch. 10 | Bet Sizing | pp. 86-93 | Snippets 10.1-10.4 (probability->size, averaging active bets, discretization, dynamic sizing) |

---

<div class="kicker">Audible Companion PDF & Snippet Atlas · Chapters 11–16</div>

## Chapters 11–16 (Part 3)

| Ch. | Title | Audible PDF | Key Book Snippets |
|---|---|---|---|
| Ch. 11 | The Dangers of Backtesting | pp. 94-95 | Snippet 11.1 (Second Law), Eqs. 37-38, Figs. 11.1-11.2 |
| Ch. 12 | Backtesting through Cross-Validation | pp. 96-99 | Eqs. 39-44, Figs. 12.1-12.2 (CPCV paths & PBO) |
| Ch. 13 | Backtesting on Synthetic Data | pp. 100-119 | Snippets 13.1-13.2 (OU optimal trading rule mesh), Figs. 13.1-13.25 |
| Ch. 14 | Backtest Statistics | pp. 120-130 | Snippets 14.1-14.5 (bet timing, holding period, HHI, DD/TuW, Third Law) |
| Ch. 15 | Understanding Strategy Risk | pp. 130-135 | Snippets 15.1-15.5 (target Sharpe, SymPy, implied precision/frequency, strategy failure) |
| Ch. 16 | Machine Learning Asset Allocation | pp. 136-150 | Snippets 16.1-16.5 (clustering, quasi-diagonalization, recursive bisection, HRP MC) |

---

<div class="kicker">Audible Companion PDF & Snippet Atlas · Chapters 17–22</div>

## Chapters 17–22 (Parts 4–5)

| Ch. | Title | Audible PDF | Key Book Snippets |
|---|---|---|---|
| Ch. 17 | Structural Breaks | pp. 156-166 | Snippets 17.1-17.4 (SADF inner loop, getXY, lagDF, ADF fit) |
| Ch. 18 | Entropy Features | pp. 167-179 | Snippets 18.1-18.4 (plug-in, LZ library, Kontoyiannis match length, Gao estimators) |
| Ch. 19 | Microstructural Features | pp. 180-186 | Snippets 19.1-19.2 (Corwin-Schultz spread & high-low volatility) |
| Ch. 20 | Multiprocessing and Vectorization | pp. 187-200 | Snippets 20.1-20.14 (vectorization, linParts, nestedParts, mpPandasObj) |
| Ch. 21 | Brute Force and Quantum Computers | pp. 201-206 | Snippets 21.1-21.7 (integer partitions, static/dynamic trajectory optimization) |
| Ch. 22 | High-Performance Computational Intelligence and Forecasting Technologies | pp. 207-218 | HPC architecture case studies |
