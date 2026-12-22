---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 1 · Financial Machine Learning as a Distinct Subject"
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
<div class="kicker">Preamble · Chapter 1 Summary · Audible PDF pp. 11-12</div>

# Ch. 1 · Financial Machine Learning as a Distinct Subject

Financial ML projects fail primarily from organisational silos (the Sisyphus paradigm), not algorithms — replace lone-wolf quants with a specialised research factory.

<div class="tiles">
  <div class="tile"><b>6</b><span>assembly-line stations</span></div>
  <div class="tile"><b>10</b><span>core pitfalls (Table 1.2)</span></div>
  <div class="tile"><b>8</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §1.1–1.6 · Tables 1.1–1.2 · Notebooks: <code>01_data</code> ✅</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <b>Chapter 1 of 22</b> · <a href="ch02-financial-data-structures.html">Ch. 2 →</a></div>

---

<div class="kicker">Ch. 1 · Core Theory & Equations · §1.1–1.6 · Tables 1.1–1.2</div>

## Sisyphus silos vs. the Meta-Strategy assembly line

AFML §1.2–1.3 separates specialised stations so researchers do not overfit a single backtest:

| Station (§1.3.1) | Responsibility | Repo notebooks |
|---|---|---|
| **Data curators (§1.3.1.1)** | Audit, clean, and structure tick/bar/alternative feeds | `01_data`, `02a_bars`, `02b_event_sampling` |
| **Feature analysts (§1.3.1.2)** | Reusable signal library (labels, weights, FFD, importance) | `03`, `04`, `05`, `08` |
| **Strategists (§1.3.1.3)** | White-box economic theories explaining *who loses and why* | `06`, `07`, `09`, `10` |
| **Backtesters (§1.3.1.4)** | Track trial count & PBO/DSR; report *only* to management | `11x`, `14x`, `11–15` |
| **Deployment & oversight (§1.3.1.5–6)** | HPC scaling & concave lifecycle (*cursus honorum*) | `16–19`, `18x`, `19x`, Ch. 20–22 |

- **Macroscopic vs. microscopic alpha:** simple econometric regressions mined out macroscopic gold; ML extracts abundant microscopic alpha — then strategists form testable economic theories.


---

<div class="kicker">Ch. 1 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 11-12</div>

## Ten common pitfalls & governance rules (Table 1.2)

- **Why silos fail (§1.2.1):** putting 50 PhDs in isolated silos guarantees either crowded low-Sharpe factors or selection-biased false positives; even 5 winners cannot carry 50 salaries.
- **Backtest overfitting as finance's "P vs. NP" (§1.6):** short series, low SNR, and no controlled lab make flexible ML hazardous; knowingly overfitting is scientific fraud (§1.3.2.6).
- **Concave allocation lifecycle (§1.3.1.6):** Embargo → Paper trading → Graduation (small size) → Re-allocation (grow with live proof) → Decommission as alpha decays.
- **Quantamental centaur (§1.1, §1.6):** human + ML beats either alone; ML discovers non-linear features ("Kepler") to guide white-box theory ("Newton").

> **Repo link (`01_data`):** We begin at Station 1 (Data Curators), auditing 9.7M Binance DOGE/USDT perpetual trades and discovering an entire missing day (`2022-10-29`) and ~25% shared-millisecond timestamps.


---

<div class="kicker">Ch. 1 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 1)

**Selected AFML Chapter 1 Exercises:**
- **Ex 1.2 & 1.7:** Why is an independently replicated journal strategy with annualised Sharpe $> 2$ at 95% confidence still likely a false discovery, and how does separating backtesters from researchers fix it?
- **Ex 1.5 & 1.6:** Contrast classical linear econometrics with ML, and address the paradox of dismissing ML as a "black box" while trusting discretionary PMs.
- **Ex 1.1 & 1.8:** Examine cultural obstacles in discretionary-to-quantamental transitions and how auditable algorithms reduce advisor conflicts of interest.

**Action loop:** run `notebooks/01_data.ipynb` → verify `my_tick_rule` → ask *"quiz me on chapter 1"*.

- **YouTube:** [Advances in Financial Machine Learning…](https://youtu.be/LvYEBUTEGS8) · [Cornell ORIE 5256 Course Introduction (2020)](https://youtu.be/UQSWzkqLp0U) · [The 7 Reasons Most Machine Learning Funds…](https://youtu.be/BRUlSm4gdQ4)
- **Slides:** [ORIE 5256 Lecture 1/10: The Pitfalls of…](https://ssrn.com/abstract=3270329) · [ORIE 5256 Lecture 2/10: Financial…](https://ssrn.com/abstract=3257415) · [ORIE 5256 Lecture 10/10: The 7 Reasons Most…](https://ssrn.com/abstract=3447398)

<div class="note"><a href="index.html">← Wiki Index</a> · <b>Chapter 1 of 22</b> · <a href="ch02-financial-data-structures.html">Ch. 2 →</a></div>
