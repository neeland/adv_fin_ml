---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 15 · Understanding Strategy Risk"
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
<div class="kicker">Part 3 · Backtesting · Chapter 15 Summary · Audible PDF pp. 130-135</div>

# Ch. 15 · Understanding Strategy Risk

Portfolio volatility does not measure the risk that a strategy fails its Sharpe target; map precision p, bet frequency n, and asymmetric payouts (π+, π−) directly into the probability of strategy failure.

<div class="tiles">
  <div class="tile"><b>5</b><span>book code snippets</span></div>
  <div class="tile"><b>p, n, π±</b><span>strategy risk levers</span></div>
  <div class="tile"><b>6</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §15.1–15.4 · Snippets 15.1–15.5 · Notebooks: <code>15_strategy_risk</code> 🟡</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch14-backtest-statistics.html">← Ch. 14</a> · <b>Chapter 15 of 22</b> · <a href="ch16-asset-allocation.html">Ch. 16 →</a></div>

---

<div class="kicker">Ch. 15 · Core Theory & Equations · §15.1–15.4 · Snippets 15.1–15.5</div>

## Symmetric & asymmetric Sharpe equations and failure risk

- **Symmetric payouts (§15.2, Snippet 15.1):** $n$ IID bets/yr paying $\pm\pi$ with precision $p$ ($\pi$ cancels!):
  $$\theta[p, n] = \frac{2p - 1}{2\sqrt{p(1 - p)}}\sqrt{n}, \qquad p = \frac{1}{2}\!\left(1 + \sqrt{1 - \frac{n}{n + \theta^2}}\right).$$
- **Asymmetric payouts (§15.3, Snippets 15.2–15.4):** outcomes $\pi_+ > \pi_-$ yield
  $$\theta[p, n, \pi_-, \pi_+] = \frac{(\pi_+ - \pi_-)p + \pi_-}{(\pi_+ - \pi_-)\sqrt{p(1-p)}}\sqrt{n},$$
  invertible analytically via quadratic formula for **implied precision** `binHR` and **implied frequency** `binFreq`.
- **Probability of strategy failure (§15.4, Snippet 15.5):** estimate $(\pi_-, \pi_+, n)$ (or 2-Gaussian EF3M mixture), bootstrap/approximate precision density $f[p]$ over $k$-year horizon, solve breakeven $p_{\theta^*}$, and compute $\mathbb{P}[p < p_{\theta^*}] = \int_0^{p_{\theta^*}} f[p]\,dp$.


---

<div class="kicker">Ch. 15 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 130-135</div>

## Asymmetric cliff-edges & CIO vs. CRO risk

- **Strategy risk $\ne$ portfolio risk (§15.1):** a low-volatility fund can still have a near-certain probability of missing its Sharpe hurdle.
- **Precision, not accuracy (§15.2):** passing on trades pays zero, so too-aggressive filtering shrinks $n$ and depresses $\theta$; conversely, HFT succeeds at $p \approx 0.5^+$ because $n$ is huge.
- **Asymmetric cliff-edge fragility (§15.3):** with $n = 260, \pi_- = -1\%, \pi_+ = +0.5\%$, precision $p = 0.72$ achieves $\theta = 2.0$, $p = 0.70$ drops to $\theta = 1.17$, and **$p = 0.67$ hits $\theta = 0$** — a 3 percentage-point regime slip wipes out all profits!
- **Complement to PSR (Ch. 14):** explicitly separates PM-controlled design knobs $\{\pi_-, \pi_+, n\}$ from market-determined precision $p$.


---

<div class="kicker">Ch. 15 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 15)

**Selected AFML Chapter 15 Exercises:**
- **Ex 15.1 & 15.2:** Diagnose a weekly $p = 0.60, \pm 2\%$ strategy targeting $\theta^* = 2$: compute ceteris-paribus thresholds and 1% sensitivities across $p, n, \pi_+, \pi_-$.
- **Ex 15.3–15.5:** Compare `PSR[1]` against `probFailure` (Snippet 15.5) on a 2-Gaussian mixture return process over 2 years of monthly bets.
- **Ex 15.6:** Infer implied precision ranges directly from Chapter 13 OTR heatmaps.

**Next build:** `notebooks/15_strategy_risk.py` (`implied_precision`, `implied_frequency`, `prob_failure`).

- **YouTube:** [Rethinking Portfolio Risk: A Taxonomy for…](https://youtu.be/vQQMe5GH1sM)
- **Slides:** [ORIE 5256 Lecture 6/10: Backtesting II](https://ssrn.com/abstract=3261943)
- **Code:** [EF3M.py.txt (Gaussian mixture & Probability…](https://quantresearch.org/EF3M.py.txt)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch14-backtest-statistics.html">← Ch. 14</a> · <b>Chapter 15 of 22</b> · <a href="ch16-asset-allocation.html">Ch. 16 →</a></div>
