---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Wiki · 5 · Parts 4–5: Features & HPC (Ch. 17–22)"
footer: "adv_fin_ml · AFML Learning Wiki · built 2026-12-22 from frozen 31-month sweeps"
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
<div class="kicker">adv_fin_ml · learning wiki · 5 of 6</div>

# Parts 4 & 5 · Features & HPC

**Chapters 17–22** · Structural Breaks (SADF), Entropy Features, Three Generations of Microstructure, and High-Performance Computing.

<div class="note">Frontier notebooks: <code>18x_entropy_of_the_tape</code> · <code>19x_order_flow_memory</code> · Distributed sweeps: <code>scripts/sweep.py</code> + <code>gpu-swarm</code></div>

---

<div class="kicker">Chapter 17 · Structural Breaks · Audible PDF pp. 156–166</div>

## Detecting explosive regimes before models break

- **Problem:** Standard regressions assume stable parameters, yet DOGE 2022-10 doubles in 72 hours.
- **CUSUM & Chow-type tests:** detect mean/slope shifts once a candidate break date is tested.
- **SADF / GSADF (Snippets 17.1–17.4):** compute the supremum of backward-expanding Augmented Dickey–Fuller statistics to catch **explosive bubbles** ($\delta > 0$ in $\Delta y_t = \alpha + \beta y_{t-1} + \dots$) in real time.

> **Connection to Chapter 5:** Notebook `05_fractional_differentiation` warned that a single ADF statistic can be fooled across a structural break — SADF tracks the break directly.

---

<div class="kicker">Chapter 18 · Entropy Features · Audible PDF pp. 167–179 · Frontier 18x</div>

## The tape is predictable trade by trade — and random by 256 trades

- **Plug-in entropy** (Snippet 18.1) is biased downward in small samples; subtract from 20 shuffled copies at equal symbol length (`afml.entropy.predictability`).

![18x · Shuffle-corrected predictability (bits/symbol) by transaction-time aggregation](../html/img/18x.svg)

**Panel verdict (`18x`):** `ch18-randomness-grows-with-aggregation` <span class="pill pill-ok">supported</span> — `pred_1 − pred_256 = +0.0787 [+0.0519, +0.1119]` bits/symbol (**31/31 > 0**, rank corr `-0.89`). Microstructure splits **17/31 bid–ask bounce** (SOL `flip_1 = 0.80`) vs **14/31 sweeps** (BONK `0.39`).

---

<div class="kicker">Chapter 19 · Microstructural Features · Audible PDF pp. 180–186 · Frontier 19x</div>

## Order-flow memory: dollars vs trade counts

- **Three generations:** (1) Tick rule, Roll, Corwin–Schultz (Snippets 19.1–19.2); (2) Kyle's $\lambda$, Amihud's $\lambda$, Hasbrouck's $\lambda$ (as *t*-values); (3) PIN, **VPIN** (`VPIN.pdf`), order-splitting persistence (§19.6.5), and microstructural info $\varphi_\tau$.

![19x · Order-flow H0 and unified scaling predictions (31 symbol-months, 95% CI)](../html/img/19x.svg)

**Panel verdict (`19x`):** `ch19-flow-persistence` <span class="pill pill-bad">not supported</span> — dollar flow IS persistent (**30/31**), yet whale bursts pull `H0` down to `0.633 [0.602, 0.670]` (vs `H0_count = 0.827`), turning $2H_0 - 1.5$ negative (`-0.235` vs measured `0.093`). Volume scaling $H_0 - 0.5$ matches within CI!

---

<div class="kicker">Chapters 20–22 · HPC & Distributed Sweeps · Audible PDF pp. 187–218</div>

## From `mpPandasObj` to `gpu-swarm`

| AFML Part 5 concept | Book snippets | Modern equivalent in `adv_fin_ml` |
|---|---|---|
| **Vectorise first** (Ch. 20.2) | Snippets 20.1–20.2 | NumPy cumulative sums (`bars.dollar_bars`, `momentum_tstat`, `scipy.signal.lfilter`) |
| **Atoms & molecules** (Ch. 20.4–20.5) | Snippets 20.5–20.13 (`linParts`, `nestedParts`) | Symbol-month work items in `research/panel.csv` (31 items) |
| **Cluster / remote execution** (Ch. 22) | HPC recipes | `scripts/sweep.py` + `gpu-swarm` (free local workers or Kaggle; resumable queue) |
| **Quantum / combinatorial** (Ch. 21) | Snippets 21.1–21.7 | Dynamic integer trajectory optimisation (reference indexed in `book_index.yml`) |
