---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 11 · The Dangers of Backtesting"
footer: "adv_fin_ml · AFML Learning Wiki · built 2026-12-18 from frozen 31-month sweeps"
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
  section svg { max-height: 410px; display: block; margin: 8px auto; }
  footer { color: #9c9c9c; font-size: 13px; }
---
<!-- _class: lead -->
<div class="kicker">Part 3 · Backtesting · Chapter 11 Summary · Audible PDF pp. 94-95</div>

# Ch. 11 · The Dangers of Backtesting

Even a bug-free backtest is usually wrong because of selection bias under multiple testing; measure PBO via CSCV — and audit code separately for look-ahead bugs.

<div class="tiles">
  <div class="tile"><b>7</b><span>Sins of Quant Investing</span></div>
  <div class="tile"><b>Law 2</b><span>Snippet 11.1</span></div>
  <div class="tile"><b>31/31</b><span>leaky oracle passes (11x)</span></div>
</div>

<div class="note">Sections: §11.1–11.6 · Snippet 11.1 · Figs. 11.1–11.2 · Notebooks: <code>11x_leaky_oracle</code> ✅ · <code>11_backtest_dangers</code> 🟡</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch10-bet-sizing.html">← Ch. 10</a> · <b>Chapter 11 of 22</b> · <a href="ch12-backtesting-through-cv.html">Ch. 12 →</a></div>

---

<div class="kicker">Ch. 11 · Core Theory & Equations · §11.1–11.6 · Snippet 11.1 · Figs. 11.1–11.2</div>

## Seven Sins, Marcos's Second Law & CSCV / PBO (§11.6)

* **Seven Sins (§11.2, Luo et al. 2014):** (1) survivorship bias, (2) **look-ahead bias**, (3) ex-post storytelling, (4) **data mining / snooping**, (5) transaction costs, (6) outliers, (7) shorting/borrow limits.
* **Marcos's Second Law (§11.5, Snippet 11.1):** never research under the influence of a backtest; complete Ch. 1–10 first, model whole universes, bag, log every trial, and discard failed backtests cleanly.
* **CSCV / Probability of Backtest Overfitting (§11.6):** split $M \in \mathbb{R}^{T \times N}$ into an even number $S$ of contiguous blocks; across all $|C_S| = \binom{S}{S/2}$ half-sample splits, find IS winner $n^*$, its OOS relative rank $\bar\omega_c \in (0, 1)$, and logit $\lambda_c = \ln\frac{\bar\omega_c}{1-\bar\omega_c}$:
  $$\text{PBO} = \phi = \int_{-\infty}^{0} f(\lambda)\,d\lambda = \mathbb{P}(\bar\omega_c \le 0.5).$$


---

<div class="kicker">Ch. 11 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 94-95</div>

## Blind spot exposed on 31 symbol-months (`11x`)

Return-matrix tests (DSR, PBO) catch **Sin #4 (data snooping)**, never **Sin #2 (look-ahead bugs)**:

<svg viewBox="0 0 860 280" width="860" height="280" xmlns="http://www.w3.org/2000/svg" role="img"><text x="240" y="22" font-size="16" font-weight="700" fill="#191919">11x · DSR &amp; PBO across 31 symbol-months (leaky delay=0 passes 31/31!)</text><line x1="298.2" y1="32" x2="298.2" y2="248" stroke="#333" stroke-width="1.5" stroke-dasharray="4,3"/><text x="298.2" y="270" text-anchor="middle" font-size="13" fill="#666">0</text><text x="228" y="69.2" text-anchor="end" font-size="15" fill="#191919">Honest winner (DSR)</text><rect x="298.2" y="51.2" width="8.1" height="26.0" rx="4" fill="#257de0" opacity="0.82"/><line x1="301.8" y1="64.2" x2="312.2" y2="64.2" stroke="#191919" stroke-width="2"/><line x1="301.8" y1="59.2" x2="301.8" y2="69.2" stroke="#191919" stroke-width="2"/><line x1="312.2" y1="59.2" x2="312.2" y2="69.2" stroke="#191919" stroke-width="2"/><text x="320.2" y="69.2" font-size="14" font-weight="600" fill="#191919">0.0196</text><text x="228" y="121.8" text-anchor="end" font-size="15" fill="#191919">Gross winner (DSR)</text><rect x="298.2" y="103.8" width="168.7" height="26.0" rx="4" fill="#e67e22" opacity="0.82"/><line x1="450.7" y1="116.8" x2="484.0" y2="116.8" stroke="#191919" stroke-width="2"/><line x1="450.7" y1="111.8" x2="450.7" y2="121.8" stroke="#191919" stroke-width="2"/><line x1="484.0" y1="111.8" x2="484.0" y2="121.8" stroke="#191919" stroke-width="2"/><text x="492.0" y="121.8" font-size="14" font-weight="600" fill="#191919">0.406</text><text x="228" y="174.2" text-anchor="end" font-size="15" fill="#191919">Leaky oracle (DSR)</text><rect x="298.2" y="156.2" width="415.6" height="26.0" rx="4" fill="#dc3c3d" opacity="0.82"/><line x1="713.8" y1="169.2" x2="713.8" y2="169.2" stroke="#191919" stroke-width="2"/><line x1="713.8" y1="164.2" x2="713.8" y2="174.2" stroke="#191919" stroke-width="2"/><line x1="713.8" y1="164.2" x2="713.8" y2="174.2" stroke="#191919" stroke-width="2"/><text x="721.8" y="174.2" font-size="14" font-weight="600" fill="#191919">1</text><text x="228" y="226.8" text-anchor="end" font-size="15" fill="#191919">Leaky oracle (PBO)</text><rect x="298.2" y="208.8" width="2.0" height="26.0" rx="4" fill="#006c10" opacity="0.82"/><line x1="298.2" y1="221.8" x2="298.2" y2="221.8" stroke="#191919" stroke-width="2"/><line x1="298.2" y1="216.8" x2="298.2" y2="226.8" stroke="#191919" stroke-width="2"/><line x1="298.2" y1="216.8" x2="298.2" y2="226.8" stroke="#191919" stroke-width="2"/><text x="306.2" y="226.8" font-size="14" font-weight="600" fill="#191919">0</text></svg>

**Panel verdict (`11x`):** `ch11-leaky-oracle-passes` <span class="pill pill-ok">supported</span> — one missing `.shift(1)` (`delay=0`) passes `DSR > 0.95` and `PBO < 0.05` in **31/31 (100%)** months (`min DSR 0.9999`, `max PBO 0.000`), while honest searches pass `0/31`. Shifting 1 bar flips Sharpe `1.05 [0.98, 1.10] → -0.12 [-0.14, -0.10]`.


---

<div class="kicker">Ch. 11 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 11)

**Selected AFML Chapter 11 Exercises:**
* **Ex 11.1 & 11.2:** Diagnose the exact sin in (a) aligning seasonally adjusted employment data to its reference calendar month, and (b) filling trades at the same bar close used to compute the signal (`delay=0` in `11x`!).
* **Ex 11.3–11.5:** Diagnose spurious correlation (98.5% arcade revenue vs. CS PhDs), September seasonality mining, and Bloomberg P/E quartile survivorship/release-lag traps.

**Action loop:** run `notebooks/11x_leaky_oracle.ipynb` → implement `psr` and an automated `assert_causal` future-perturbation test.

* **YouTube:** [The False Discovery Rate in Finance (2026)](https://www.youtube.com/watch?v=Nw1GsVKN9hc) · [Why Are Most Published Investment Factors…](https://youtu.be/jILpfM5e6RI) · [The Reason Most Quantitative Investment…](https://youtu.be/4oBMvlQ_sxs)
* **Slides:** [ORIE 5256 Lecture 5/10: Backtesting I](https://ssrn.com/abstract=3257497) · [What is the False Discovery Rate in…](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6543458)
* **Code:** [lopezdeprado/FDR-in-Finance (official 2026…](https://github.com/lopezdeprado/FDR-in-Finance) · [CSCV_3.py.txt (seasonal strategy…](https://quantresearch.org/CSCV_3.py.txt)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch10-bet-sizing.html">← Ch. 10</a> · <b>Chapter 11 of 22</b> · <a href="ch12-backtesting-through-cv.html">Ch. 12 →</a></div>
