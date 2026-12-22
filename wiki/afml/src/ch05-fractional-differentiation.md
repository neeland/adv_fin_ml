---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 5 · Fractionally Differentiated Features"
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

- **Stationarity vs. memory dilemma (§5.2–5.3):** prices ($d=0$) have memory but drift; returns ($d=1$) are stationary but memoryless (possibly biasing academic finance toward EMH). Cointegration is scarce and fragile (§5.7).
- **Weight recursion (§5.4, Snippet 5.1):**
  $$(1 - B)^d = \sum_{k=0}^{\infty} w_k B^k, \qquad w_0 = 1, \qquad w_k = -w_{k-1}\frac{d - k + 1}{k}.$$
  For $d \in (0, 1)$, $-1 < w_k < 0\;\forall k \ge 1$ and $w_k \to 0^-$ algebraically; for $d \in (1, 2)$, $w_1 < -1$ and $w_k > 0\;\forall k \ge 2$.
- **FFD (§5.5.2, Snippet 5.3):** drop lags once $|w_k| < \tau$ (e.g., $10^{-5}$) so one constant causal kernel runs at every bar $t \ge K-1$ — eliminating the **negative drift** of expanding-window fracdiff (§5.5.1, Snippet 5.2).


---
<!-- _class: dense -->

<div class="kicker">Ch. 5 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 46-56</div>

## Benchmarks, ADF caveats & rough volatility (`05x`)

- **AFML Table 5.1 benchmark (§5.6):** across 87 global futures, $d=1$ over-differentiates *every contract*; E-mini S&P 500 passes 5% ADF (`-2.8623`) at **$d^* \approx 0.35$** with **0.995 correlation** to log-prices (vs. `0.03` for $d=1$).
- **Measurement-error caveat (`05x`, Cont & Das 2024):** additive noise in $\log RV_t$ makes smooth OU volatility ($H=0.5$) look rough ($d_{\text{mem}} = H - \tfrac{1}{2} \approx -0.4$):

![05x · Hurst exponent H: smooth OU twin vs real 5-min realised variance (31 months)](../html/img/05x.svg)

**Panel verdict (`05x`):** `ch05-roughness-is-an-artefact` <span class="pill pill-mix">mixed</span> (`H_realised = 0.113 [0.105, 0.121]`, `data − twin = -0.020 [-0.031, -0.007]`).


---

<div class="kicker">Ch. 5 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 5)

**Selected AFML Chapter 5 Exercises:**
- **Ex 5.1–5.3:** Test ADF on over-differentiated IID noise, build a shifted cumulative sinusoid, and compare sinusoidal $R^2$ preserved by FFD($d^*$) vs. $d = 1$.
- **Ex 5.4:** Test `fracDiff_FFD(fracDiff_FFD(series, d), -d)` and explain why truncation $\tau > 0$ breaks exact inversion.
- **Ex 5.5 & 5.6:** Test FFD($d^*$) for Engle–Granger cointegration and Jarque–Bera normality (memory retains skew/kurtosis), then feed FFD($d^*$) into the Ch. 2–4 pipeline.

**Action loop:** run `05_fractional_differentiation` and `05x_rough_volatility` → implement `ffd_weights`, `frac_diff_ffd`, `hurst`.

- **Slides:** [ORIE 5256 Lecture 3/10: Data Analysis](https://ssrn.com/abstract=3257419)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch04-sample-weights.html">← Ch. 4</a> · <b>Chapter 5 of 22</b> · <a href="ch06-ensemble-methods.html">Ch. 6 →</a></div>
