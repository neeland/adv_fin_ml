---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 5 · Fractionally Differentiated Features"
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
<div class="kicker">Part 1 · Data Analysis · Chapter 5 Summary · Audible PDF pp. 46-56</div>

# Ch. 5 · Fractionally Differentiated Features

Integer differencing (d = 1) buys stationarity at the cost of complete memory loss; Fixed-Width Window Fracdiff (FFD) finds the minimum real d* < 1 passing ADF while preserving level memory.

<div class="tiles">
  <div class="tile"><b>(1−B)<sup>d</sup></b><span>binomial operator</span></div>
  <div class="tile"><b>&lt; 0.6</b><span>all 87 futures (Table 5.1)</span></div>
  <div class="tile"><b>6</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §5.1–5.7 · Snippets 5.1–5.4 · Table 5.1 · Notebooks: <code>05_fractional_differentiation</code> · <code>05x_rough_volatility</code> ✅</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch04-sample-weights.html">← Ch. 4</a> · <b>Chapter 5 of 22</b> · <a href="ch06-ensemble-methods.html">Ch. 6 →</a></div>

---

<div class="kicker">Ch. 5 · Core Theory & Equations · §5.1–5.7 · Snippets 5.1–5.4 · Table 5.1</div>

## Binomial weights & Fixed-Width Window Fracdiff (FFD)

* **Stationarity vs. memory dilemma (§5.2–5.3):** prices ($d=0$) have memory but drift; returns ($d=1$) are stationary but memoryless (possibly biasing academic finance toward EMH). Cointegration is scarce and fragile (§5.7).
* **Weight recursion (§5.4, Snippet 5.1):**
  $$(1 - B)^d = \sum_{k=0}^{\infty} w_k B^k, \qquad w_0 = 1, \qquad w_k = -w_{k-1}\frac{d - k + 1}{k}.$$
  For $d \in (0, 1)$, $-1 < w_k < 0\;\forall k \ge 1$ and $w_k \to 0^-$ algebraically; for $d \in (1, 2)$, $w_1 < -1$ and $w_k > 0\;\forall k \ge 2$.
* **FFD (§5.5.2, Snippet 5.3):** drop lags once $|w_k| < \tau$ (e.g., $10^{-5}$) so one constant causal kernel runs at every bar $t \ge K-1$ — eliminating the **negative drift** of expanding-window fracdiff (§5.5.1, Snippet 5.2).


---

<div class="kicker">Ch. 5 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 46-56</div>

## Benchmarks, ADF caveats & rough volatility (`05x`)

* **AFML Table 5.1 benchmark (§5.6):** across 87 global futures, $d=1$ over-differentiates *every contract*; E-mini S&P 500 passes 5% ADF (`-2.8623`) at **$d^* \approx 0.35$** with **0.995 correlation** to log-prices (vs. `0.03` for $d=1$).
* **Measurement-error caveat (`05x`, Cont & Das 2024):** additive noise in $\log RV_t$ makes smooth OU volatility ($H=0.5$) look rough ($d_{\text{mem}} = H - \tfrac{1}{2} \approx -0.4$):

<svg viewBox="0 0 860 280" width="860" height="280" xmlns="http://www.w3.org/2000/svg" role="img"><text x="240" y="22" font-size="16" font-weight="700" fill="#191919">05x · Hurst exponent H: smooth OU twin vs real 5-min realised variance (31 months)</text><line x1="298.2" y1="32" x2="298.2" y2="248" stroke="#333" stroke-width="1.5" stroke-dasharray="4,3"/><text x="298.2" y="270" text-anchor="middle" font-size="13" fill="#666">0</text><text x="228" y="78.0" text-anchor="end" font-size="15" fill="#191919">Twin: true spot (OU)</text><rect x="298.2" y="60.0" width="414.4" height="26.0" rx="4" fill="#257de0" opacity="0.82"/><line x1="711.6" y1="73.0" x2="713.8" y2="73.0" stroke="#191919" stroke-width="2"/><line x1="711.6" y1="68.0" x2="711.6" y2="78.0" stroke="#191919" stroke-width="2"/><line x1="713.8" y1="68.0" x2="713.8" y2="78.0" stroke="#191919" stroke-width="2"/><text x="721.8" y="78.0" font-size="14" font-weight="600" fill="#191919">0.486</text><text x="228" y="148.0" text-anchor="end" font-size="15" fill="#191919">Twin: realised (30 rets)</text><rect x="298.2" y="130.0" width="96.7" height="26.0" rx="4" fill="#e67e22" opacity="0.82"/><line x1="387.5" y1="143.0" x2="400.9" y2="143.0" stroke="#191919" stroke-width="2"/><line x1="387.5" y1="138.0" x2="387.5" y2="148.0" stroke="#191919" stroke-width="2"/><line x1="400.9" y1="138.0" x2="400.9" y2="148.0" stroke="#191919" stroke-width="2"/><text x="408.9" y="148.0" font-size="14" font-weight="600" fill="#191919">0.113</text><text x="228" y="218.0" text-anchor="end" font-size="15" fill="#191919">Real crypto data (RV)</text><rect x="298.2" y="200.0" width="79.4" height="26.0" rx="4" fill="#dc3c3d" opacity="0.82"/><line x1="371.3" y1="213.0" x2="385.1" y2="213.0" stroke="#191919" stroke-width="2"/><line x1="371.3" y1="208.0" x2="371.3" y2="218.0" stroke="#191919" stroke-width="2"/><line x1="385.1" y1="208.0" x2="385.1" y2="218.0" stroke="#191919" stroke-width="2"/><text x="393.1" y="218.0" font-size="14" font-weight="600" fill="#191919">0.0931</text></svg>

**Panel verdict (`05x`):** `ch05-roughness-is-an-artefact` <span class="pill pill-mix">mixed</span> (`H_realised = 0.113 [0.105, 0.121]`, `data − twin = -0.020 [-0.031, -0.007]`).


---

<div class="kicker">Ch. 5 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 5)

**Selected AFML Chapter 5 Exercises:**
* **Ex 5.1–5.3:** Test ADF on over-differentiated IID noise, build a shifted cumulative sinusoid, and compare sinusoidal $R^2$ preserved by FFD($d^*$) vs. $d = 1$.
* **Ex 5.4:** Test `fracDiff_FFD(fracDiff_FFD(series, d), -d)` and explain why truncation $\tau > 0$ breaks exact inversion.
* **Ex 5.5 & 5.6:** Test FFD($d^*$) for Engle–Granger cointegration and Jarque–Bera normality (memory retains skew/kurtosis), then feed FFD($d^*$) into the Ch. 2–4 pipeline.

**Action loop:** run `05_fractional_differentiation` and `05x_rough_volatility` → implement `ffd_weights`, `frac_diff_ffd`, `hurst`.

* **Slides:** [ORIE 5256 Lecture 3/10: Data Analysis](https://ssrn.com/abstract=3257419)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch04-sample-weights.html">← Ch. 4</a> · <b>Chapter 5 of 22</b> · <a href="ch06-ensemble-methods.html">Ch. 6 →</a></div>
