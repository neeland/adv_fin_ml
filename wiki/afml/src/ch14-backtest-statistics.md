---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 14 · Backtest Statistics"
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
<div class="kicker">Part 3 · Backtesting · Chapter 14 Summary · Audible PDF pp. 120-130</div>

# Ch. 14 · Backtest Statistics

Report every backtest across seven statistical families — bets, TWRR, HHI concentration, DD/TuW, PSR/DSR (with Marcos's Third Law), and 2026 AR(1)+non-Normal/oFDR Sharpe inference.

<div class="tiles">
  <div class="tile"><b>7</b><span>stat categories (§14.2)</span></div>
  <div class="tile"><b>Law 3</b><span>Snippet 14.5</span></div>
  <div class="tile"><b>18.3%→5.2%</b><span>AR(1) PSR fix (14x)</span></div>
</div>

<div class="note">Sections: §14.1–14.9 · Snippets 14.1–14.5 · Table 14.1 · Notebooks: <code>14x_sharpe_inference</code> ✅ · <code>14_backtest_statistics</code> 🟡</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch13-synthetic-backtests.html">← Ch. 13</a> · <b>Chapter 14 of 22</b> · <a href="ch15-strategy-risk.html">Ch. 15 →</a></div>

---

<div class="kicker">Ch. 14 · Core Theory & Equations · §14.1–14.9 · Snippets 14.1–14.5 · Table 14.1</div>

## HHI concentration, PSR/DSR & 2026 AR(1) inference

* **Bets & HHI concentration (§14.3, §14.5, Snippets 14.1–14.4):** count *bets* (ending on flatten/sign flip), not trades; compute $h^+, h^-, h^{[t]} \in [0, 1]$ (`getHHI`) and 95th-percentile **Drawdown & Time under Water**.
* **2026 AR(1)+non-Normal variance factor (`afml.stats`, JPM 2026; $\rho=0 \implies$ AFML §14.7.2 PSR):**
  $$v(\rho) = \frac{1+\rho}{1-\rho} - \frac{1+\rho+\rho^2}{1-\rho^2}\,\gamma_3\,\widehat{SR} + \frac{1+\rho^2}{1-\rho^2}\,\frac{\gamma_4 - 1}{4}\,\widehat{SR}^2, \qquad \text{MinTRL} = 1 + v(\rho)\!\left(\frac{Z_{1-\alpha}}{\widehat{SR}-SR^*}\right)^2.$$
* **DSR (§14.7.3, Marcos's Third Law Snippet 14.5) & search-adjusted FDR (`lopezdeprado/FDR-in-Finance`):** deflate against $SR^*_{\text{luck}}(N_{\text{eff}})$ and report posterior $\operatorname{FDR}_{\text{search}}(K) = \frac{\alpha_K \pi_0^K}{\alpha_K \pi_0^K + (1 - \beta_K)(1 - \pi_0^K)}$ ($\alpha_K = 1 - (1-\alpha)^K$; $K = 1 \implies$ Bayesian oFDR).


---

<div class="kicker">Ch. 14 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 120-130</div>

## Pitfalls & 31-month empirical check (`14x`)

* **Scale/kurtosis & $F_1$ traps (§14.7–14.8, Table 14.1):** evaluate PSR at **non-annualised** frequency with **raw** $\gamma_4$; flip binary labels so negatives are the majority before using $F_1$ (else all-1s inflates $F_1$).

<svg viewBox="0 0 860 280" width="860" height="280" xmlns="http://www.w3.org/2000/svg" role="img"><text x="240" y="22" font-size="16" font-weight="700" fill="#191919">14x · 5% false-alarm rate on zero-skill AR(1) crypto returns (31 symbol-months)</text><line x1="298.2" y1="32" x2="298.2" y2="248" stroke="#333" stroke-width="1.5" stroke-dasharray="4,3"/><text x="298.2" y="270" text-anchor="middle" font-size="13" fill="#666">0</text><text x="228" y="78.0" text-anchor="end" font-size="15" fill="#191919">Naive Normal (ρ=0.5)</text><rect x="298.2" y="60.0" width="395.0" height="26.0" rx="4" fill="#dc3c3d" opacity="0.82"/><line x1="668.5" y1="73.0" x2="713.8" y2="73.0" stroke="#191919" stroke-width="2"/><line x1="668.5" y1="68.0" x2="668.5" y2="78.0" stroke="#191919" stroke-width="2"/><line x1="713.8" y1="68.0" x2="713.8" y2="78.0" stroke="#191919" stroke-width="2"/><text x="721.8" y="78.0" font-size="14" font-weight="600" fill="#191919">18.3%</text><text x="228" y="148.0" text-anchor="end" font-size="15" fill="#191919">AFML-2018 iid PSR (ρ=0.5)</text><rect x="298.2" y="130.0" width="394.3" height="26.0" rx="4" fill="#e67e22" opacity="0.82"/><line x1="667.6" y1="143.0" x2="712.9" y2="143.0" stroke="#191919" stroke-width="2"/><line x1="667.6" y1="138.0" x2="667.6" y2="148.0" stroke="#191919" stroke-width="2"/><line x1="712.9" y1="138.0" x2="712.9" y2="148.0" stroke="#191919" stroke-width="2"/><text x="720.9" y="148.0" font-size="14" font-weight="600" fill="#191919">18.2%</text><text x="228" y="218.0" text-anchor="end" font-size="15" fill="#191919">2026 AR(1) PSR (ρ=0.5)</text><rect x="298.2" y="200.0" width="111.9" height="26.0" rx="4" fill="#006c10" opacity="0.82"/><line x1="395.0" y1="213.0" x2="423.6" y2="213.0" stroke="#191919" stroke-width="2"/><line x1="395.0" y1="208.0" x2="395.0" y2="218.0" stroke="#191919" stroke-width="2"/><line x1="423.6" y1="208.0" x2="423.6" y2="218.0" stroke="#191919" stroke-width="2"/><text x="431.6" y="218.0" font-size="14" font-weight="600" fill="#191919">5.18%</text></svg>

**Panel verdict (`14x`):** `ch14-sharpe-inference-pitfalls` <span class="pill pill-mix">mixed</span> — AR(1) PSR fixes $\rho=0.5$ false alarms (`18.3% → 5.2%`); on liquid crypto ($\hat\rho \approx 0.016$), **$N_{\text{eff}} = 3.63$ of 48** and **oFDR `43.5%`** (`>50%` in `16`/31 months) dominate.


---

<div class="kicker">Ch. 14 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 14)

**Selected AFML Chapter 14 Exercises:**
* **Ex 14.2 & 14.3:** Compute the full 12-metric tear-sheet ($h^+, h^-, h^{[t]}$, 95th-pct DD/TuW, annualised return/SR, IR, PSR, DSR) on dollar bars and on an even/odd-year long-short rule.
* **Ex 14.4–14.6:** Compute non-annualised SR, Gaussian vs. skewed/fat-tailed PSR ($\gamma_3=-2.448, \gamma_4=10.164$), and DSR ($N=100, V=0.5$) for a 5-year daily SR = 2.5 strategy.

**Action loop:** run `notebooks/14x_sharpe_inference.ipynb` → implement `min_trl` and audit `HHI` + `oFDR`.

* **YouTube:** [How to Use the Sharpe Ratio: Five Common…](https://youtu.be/c2oMeVytj2c) · [How to Use the Sharpe Ratio: Inference…](https://youtu.be/unhTZMpOtqc) · [The Deflated Sharpe Ratio (2026)](https://youtu.be/jPI1oo_Ss5U)
* **Slides:** [ORIE 5256 Lecture 6/10: Backtesting II](https://ssrn.com/abstract=3261943) · [Sharpe Ratio Inference: A New Standard for…](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5950754)
* **Code:** [lopezdeprado/FDR-in-Finance (official 2026…](https://github.com/lopezdeprado/FDR-in-Finance) · [PSR.py.txt (PSR & MinTRL)](https://quantresearch.org/PSR.py.txt) · [DSR.py.txt (expected max Sharpe & DSR)](https://quantresearch.org/DSR.py.txt)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch13-synthetic-backtests.html">← Ch. 13</a> · <b>Chapter 14 of 22</b> · <a href="ch15-strategy-risk.html">Ch. 15 →</a></div>
