---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 10 · Bet Sizing"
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
<div class="kicker">Part 3 · Backtesting · Chapter 10 Summary · Audible PDF pp. 86-93</div>

# Ch. 10 · Bet Sizing

Getting direction right is worthless if poor sizing forces deleveraging on path drawdowns; convert calibrated probabilities into averaged, discretised, and dynamic limit-priced sizes.

<div class="tiles">
  <div class="tile"><b>2Z[z]−1</b><span>probability → size</span></div>
  <div class="tile"><b>4</b><span>book code snippets</span></div>
  <div class="tile"><b>7</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §10.1–10.6 · Snippets 10.1–10.4 · Notebooks: <code>10_bet_sizing</code> 🟡</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch09-hyperparameter-tuning.html">← Ch. 9</a> · <b>Chapter 10 of 22</b> · <a href="ch11-dangers-of-backtesting.html">Ch. 11 →</a></div>

---

<div class="kicker">Ch. 10 · Core Theory & Equations · §10.1–10.6 · Snippets 10.1–10.4</div>

## From calibrated probabilities to dynamic limit sizes

- **Concurrency sizing (§10.2):** from net active bets $c_t = c_{t,l} - c_{t,s}$, size via 2-Gaussian EF3M CDF or budgeting $m_t = c_{t,l}/\bar c_l - c_{t,s}/\bar c_s$.
- **Probability $\to z \to$ size (§10.3, Snippet 10.1):** for $\|X\| \ge 2$ classes with $\tilde p = \max_i p_i$ on predicted label $x$:
  $$z = \frac{\tilde p - 1/\|X\|}{\sqrt{\tilde p(1 - \tilde p)}}, \qquad m = x\big(2Z[z] - 1\big) \in [-1, 1].$$
- **Averaging & discretisation (§10.4–10.5, Snippets 10.2–10.3):** average $m$ across all concurrently active spans $[t_{i,0}, t_{i,1}]$, then step-round $\bar m = \operatorname{round}[m/d]\,d$ to cut churn.
- **Dynamic sigmoid sizing & breakeven limit price (§10.6, Snippet 10.4):** for divergence $x = f_i - p_t$:
  $$m[\omega, x] = \frac{x}{\sqrt{\omega + x^2}}, \qquad \tilde q_t = \operatorname{Int}\!\big[m[\omega, f_i - p_t]\,Q\big], \qquad L[f_i, \omega, m] = f_i - m\sqrt{\frac{\omega}{1 - m^2}}.$$


---

<div class="kicker">Ch. 10 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 86-93</div>

## Poker vs. chess, cash reserves & turnover control

- **Poker vs. chess analogy (§10.1):** on price path $[1, 0.5, 1.25]$, sizing $[0.5, 1, 0]$ earns $+0.5$, whereas starting full and deleveraging on the dip $[1, 0.5, 0]$ *loses* $-0.125$ despite the identical correct forecast!
- **Cash-reserve discipline (§10.2):** never deploy 100% size on the first signal; keep dry powder to scale into stronger divergence.
- **Turnover suppression (§10.4–10.5):** overwriting active bets creates whipsaw fees; averaging concurrent bets and discretising step size $d$ keeps execution costs contained.
- **Power alternative (§10.6):** $m[\omega, x] = \operatorname{sgn}[x]|x|^\omega$ reaches exact $\pm 1$ and turns flat near $x = 0$ for $\omega > 1$.


---

<div class="kicker">Ch. 10 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 10)

**Selected AFML Chapter 10 Exercises:**
- **Ex 10.1 & 10.5:** Plot $m(\tilde p)$ for $\|X\| = 2,\dots,10$ classes and measure turnover reduction across discretisation steps $d \in \{0.01, 0.05, 0.10\}$.
- **Ex 10.2–10.4:** Simulate 10,000 probabilities $U[0.5, 1]$ with random holding spans $U[1, 25]$; compare active-bet averaging, budgeting, and 2-Gaussian EF3M sizing.
- **Ex 10.6 & 10.7:** Re-derive §10.6 dynamic limit-price formulas for the power sizing function $m[\omega, x] = \operatorname{sgn}[x]|x|^\omega$.

**Next build:** `notebooks/10_bet_sizing.py` (`bet_size`, `avg_active_signals`, `discrete_signal`, dynamic limit prices).

- **YouTube:** [Meta-Labeling (2026)](https://youtu.be/XkchUyk6eOI)
- **Slides:** [ORIE 5256 Lecture 5/10: Backtesting I](https://ssrn.com/abstract=3257497)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch09-hyperparameter-tuning.html">← Ch. 9</a> · <b>Chapter 10 of 22</b> · <a href="ch11-dangers-of-backtesting.html">Ch. 11 →</a></div>
