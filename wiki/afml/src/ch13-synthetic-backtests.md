---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 13 · Backtesting on Synthetic Data"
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
<div class="kicker">Part 3 · Backtesting · Chapter 13 Summary · Audible PDF pp. 100-119</div>

# Ch. 13 · Backtesting on Synthetic Data

Avoid historical overfitting altogether when tuning profit-taking and stop-loss corridors: calibrate a discrete Ornstein–Uhlenbeck process and find the Optimal Trading Rule (OTR) across 100,000 synthetic paths.

<div class="tiles">
  <div class="tile"><b>10<sup>5</sup></b><span>synthetic OU paths</span></div>
  <div class="tile"><b>20×20</b><span>(SL, PT) rule mesh</span></div>
  <div class="tile"><b>6</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §13.1–13.7 · Snippets 13.1–13.2 · Table 13.1 · Notebooks: <code>13_synthetic_backtests</code> 🟡</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch12-backtesting-through-cv.html">← Ch. 12</a> · <b>Chapter 13 of 22</b> · <a href="ch14-backtest-statistics.html">Ch. 14 →</a></div>

---

<div class="kicker">Ch. 13 · Core Theory & Equations · §13.1–13.7 · Snippets 13.1–13.2 · Table 13.1</div>

## Discrete O–U calibration & Optimal Trading Rules (OTR)

- **Discrete O–U process (§13.4):** with long-run equilibrium $E_0[P_{i,T_i}]$ and half-life $\tau = -\ln 2 / \ln\varphi$:
  $$P_{i,t} = (1 - \varphi)\,E_0[P_{i,T_i}] + \varphi P_{i,t-1} + \sigma\varepsilon_{i,t}, \qquad \varepsilon_{i,t} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1).$$
- **OLS calibration (§13.5.1):** pool $X = P_{i,t-1} - E_0$ and $Y = P_{i,t} - E_0$ to estimate $\hat\varphi = \frac{\operatorname{cov}[Y,X]}{\operatorname{cov}[X,X]}$ and $\hat\sigma = \sqrt{\operatorname{cov}[Y-\hat\varphi X, Y-\hat\varphi X]}$.
- **5-step OTR algorithm (Snippets 13.1–13.2):** (1) calibrate $(\hat\sigma, \hat\varphi)$; (2) form $20\times 20$ mesh $\Omega$ of stop-loss $\underline\pi < 0$ and profit-take $\bar\pi > 0$; (3) simulate $10^5$ paths (`maxHP = 100`); (4) compute non-annualised $SR_R$; (5) pick joint $(\underline\pi^*, \bar\pi^*)$ or constrained optimum given risk limit.


---

<div class="kicker">Ch. 13 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 100-119</div>

## Three equilibrium regimes & the random-walk detector

- **Scope (§13.2):** optimises the *exit corridor* for an already-opened position (execution problem), not joint entry+exit.
- **Three equilibrium heatmaps (§13.6, Table 13.1):**
  - **Zero equilibrium ($E_0 = 0$, market-maker):** short half-life ($\tau = 5$) favours tight PT + wide SL (`SR ≈ 3.2`, "asymmetric payoff dilemma"); tight SL + wide PT is worst.
  - **Positive equilibrium ($E_0 > 0$, position-taker):** strong rectangular OTR region (`SR ≈ 12` at $\tau=5$) collapses toward `0.32` as $\tau \to 100$.
  - **Negative equilibrium ($E_0 < 0$, stop-out unwind):** exact rotated photographic negative (`SR ≈ -12`).
- **Random-walk overfit detector:** as $\tau \to \infty$ ($\varphi \to 1$), the synthetic Sharpe heatmap goes **flat**, proving no OTR exists — whereas historical grid search blindly picks a noise spike!


---

<div class="kicker">Ch. 13 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 13)

**Selected AFML Chapter 13 Exercises:**
- **Ex 13.1:** Evaluate a client's short-covering rule (entry 100, PT = 90, SL = 105) under O–U vs. alternative dynamics.
- **Ex 13.2–13.4:** Calibrate O–U parameters and OTR heatmaps on dollar bars across assets (e.g., DOGE, BTC, ETH) and test regime stability across pre- vs. post-pump windows.
- **Ex 13.6:** Parallelise the $20 \times 20 \times 10^5$ simulation mesh (`Snippets 13.1–13.2`) using Ch. 20 multiprocessing.

**Next build:** `notebooks/13_synthetic_backtests.py` (using official `quantresearch.org/OTR.py.txt`).

- **Slides:** [ORIE 5256 Lecture 6/10: Backtesting II](https://ssrn.com/abstract=3261943)
- **Code:** [OTR.py.txt (Optimal Trading Rule on…](https://quantresearch.org/OTR.py.txt)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch12-backtesting-through-cv.html">← Ch. 12</a> · <b>Chapter 13 of 22</b> · <a href="ch14-backtest-statistics.html">Ch. 14 →</a></div>
