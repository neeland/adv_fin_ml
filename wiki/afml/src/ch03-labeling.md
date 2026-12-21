---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 3 · Labeling"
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
<div class="kicker">Part 1 · Data Analysis · Chapter 3 Summary · Audible PDF pp. 26-34</div>

# Ch. 3 · Labeling

Replace path-blind fixed-horizon labels with volatility-scaled triple barriers, and decouple bet direction from bet sizing via meta-labelling.

<div class="tiles">
  <div class="tile"><b>8</b><span>barrier configs [pt,sl,t1]</span></div>
  <div class="tile"><b>F1</b><span>precision/recall lever</span></div>
  <div class="tile"><b>5</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §3.1–3.9 · Snippets 3.1–3.8 · Notebooks: <code>03_labelling</code> · <code>03x_bars_and_labels</code> ✅</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch02-financial-data-structures.html">← Ch. 2</a> · <b>Chapter 3 of 22</b> · <a href="ch04-sample-weights.html">Ch. 4 →</a></div>

---

<div class="kicker">Ch. 3 · Core Theory & Equations · §3.1–3.9 · Snippets 3.1–3.8</div>

## Triple-barrier exits & meta-labelling

- **Why fixed-horizon fails (§3.2):** constant $\tau$ drifts across volatility regimes (collapsing quiet bars to `0`) and ignores intra-horizon stop-outs or margin calls.
- **Triple barrier (§3.3–3.5, Snippets 3.1–3.5):** dynamic volatility $\sigma_{t_0}$ (EWM std), horizontal rails $+\pi\sigma_{t_0}$ (`pt`), $-\varsigma\sigma_{t_0}$ (`sl`), and vertical expiry $t_1^{\max}$:
  $$t_1 = \min\!\big(t_{\text{pt}},\; t_{\text{sl}},\; t_1^{\max}\big), \qquad r_i = \frac{p_{t_1}}{p_{t_0}} - 1.$$
  Without a primary side, barriers must be **symmetric** ($\pi = \varsigma$); only with an exogenous side can barriers be asymmetric (e.g., `[1, 2, 1]` or `[0, 1, 1]`).
- **Meta-labelling (§3.6–3.8, Snippets 3.6–3.7):** given high-recall primary side $s_i \in \{-1, +1\}$, secondary ML learns binary $y_i = \mathbf{1}[s_i r_i > 0]$ to filter false positives, lift **precision & $F_1$**, and size bets (enabling the **Quantamental Way**).


---

<div class="kicker">Ch. 3 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 26-34</div>

## Pitfalls & 31-month empirical check (`03x`)

- **Rare classes (§3.9, Snippet 3.8):** `dropLabels` removes classes below `minPct` while keeping $\ge 2$ classes; watch `sklearn` issue `#8566`.
- **Honest 31-month panel (`03x`, 10 bps taker fees):**

![03x · Net return per bet after 10 bps taker fees (31 symbol-months, 95% CI)](../html/img/03x.svg)

**Verdicts:** `ch03-cusum-triple-barrier-wins` <span class="pill pill-bad">not supported</span> · `ch03-no-basis-for-deployment` <span class="pill pill-ok">supported</span> (`cusum_tb − time_next = +0.41 [-3.23, +3.09]` bps). Better bars/labels structure the task cleanly, but basic bar features do not manufacture alpha.


---

<div class="kicker">Ch. 3 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 3)

**Selected AFML Chapter 3 Exercises:**
- **Ex 3.1–3.3:** Run CUSUM + daily-vol triple barriers (`ptSl=[1,1]`), apply `dropLabels` (Snippet 3.8), and test labelling vertical-barrier touches as `0` vs. `sign(ret)`.
- **Ex 3.4 & 3.5:** Pair a trend-following MA primary (`ptSl=[1,2]`) and a Bollinger mean-reversion primary (`ptSl=[0,2]`) with a random-forest meta-labeller and compare precision, recall, and $F_1$ before vs. after.

**Action loop:** run `03_labelling` and `03x_bars_and_labels` → implement `triple_barrier` and `edge`.

- **YouTube:** [Meta-Labeling (2026)](https://youtu.be/XkchUyk6eOI)
- **Slides:** [ORIE 5256 Lecture 3/10: Data Analysis](https://ssrn.com/abstract=3257419)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch02-financial-data-structures.html">← Ch. 2</a> · <b>Chapter 3 of 22</b> · <a href="ch04-sample-weights.html">Ch. 4 →</a></div>
