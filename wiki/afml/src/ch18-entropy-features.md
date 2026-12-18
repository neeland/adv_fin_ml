---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 18 · Entropy Features"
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
<div class="kicker">Part 4 · Useful Financial Features · Chapter 18 Summary · Audible PDF pp. 167-179</div>

# Ch. 18 · Entropy Features

Shannon, plug-in, and Kontoyiannis Lempel–Ziv entropy quantify market efficiency, adverse selection, and portfolio concentration — and reveal that fine-scale tape order disappears within 256 trades.

<div class="tiles">
  <div class="tile"><b>4</b><span>book code snippets</span></div>
  <div class="tile"><b>3</b><span>encoding schemes (§18.5)</span></div>
  <div class="tile"><b>31/31</b><span>decay confirmed (18x)</span></div>
</div>

<div class="note">Sections: §18.1–18.8 · Snippets 18.1–18.4 · Notebooks: <code>18x_entropy_of_the_tape</code> ✅ · <code>18_entropy</code> 🟡</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch17-structural-breaks.html">← Ch. 17</a> · <b>Chapter 18 of 22</b> · <a href="ch19-microstructural-features.html">Ch. 19 →</a></div>

---

<div class="kicker">Ch. 18 · Core Theory & Equations · §18.1–18.8 · Snippets 18.1–18.4</div>

## Plug-in, Kontoyiannis LZ, encodings & Gaussian benchmark

* **Plug-in MLE (§18.3, Snippet 18.1):** $\widehat{\mathbb{H}}_w = -\frac{1}{w}\sum_{y\in\mathcal{A}^w}\hat p_w(y)\log_2\hat p_w(y) = 1 - \frac{1}{w}D_{\mathbb{KL}}(\hat p_w \| \operatorname{Unif})$; subtract from 20 shuffles to cancel finite-sample bias and drift (`afml.entropy.predictability`).
* **Kontoyiannis LZ (§18.4, Snippets 18.3–18.4):** using longest prior match $L_i^n$, Doeblin-free reciprocal form:
  $$\tilde H_{n,k} = \frac{1}{k}\sum_{i=1}^k \frac{\log_2 n}{L_i^n}, \qquad \text{optimal window: } N \approx n + (\log_2 n)^2.$$
* **Encodings (§18.5):** *binary* (signs), *quantile* (in-sample uniform codes → higher mean entropy), *sigma* (fixed $\sigma$ bins → lower mean, spikes on rare extremes).
* **Gaussian differential entropy (§18.6):** $H = \frac{1}{2}\ln(2\pi e\sigma^2) \approx 1.42$ nats (note nats vs. discrete bits!). **Meucci concentration (§18.8.3):** $H_{\text{conc}} = 1 - \frac{1}{N}\exp(-\sum_i \theta_i \ln\theta_i)$ on PCA risk shares.


---

<div class="kicker">Ch. 18 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 167-179</div>

## Kontoyiannis caveats & 31-month empirical check (`18x`)

* **Three Kontoyiannis traps (§18.4):** (1) short strings are non-monotonic; (2) expanding mode needs **even** length $N$; (3) trailing bits can become invisible → reverse string `konto(msg[::-1])`. **Adverse selection (§18.8.4):** high VPIN $|OI_\tau|$ hurts market makers only when order flow is *high-entropy* (unpredictable).

<svg viewBox="0 0 860 280" width="860" height="280" xmlns="http://www.w3.org/2000/svg" role="img"><text x="240" y="22" font-size="16" font-weight="700" fill="#191919">18x · Shuffle-corrected predictability (bits/symbol) by transaction-time aggregation</text><line x1="298.2" y1="32" x2="298.2" y2="248" stroke="#333" stroke-width="1.5" stroke-dasharray="4,3"/><text x="298.2" y="270" text-anchor="middle" font-size="13" fill="#666">0</text><text x="228" y="64.0" text-anchor="end" font-size="15" fill="#191919">k = 1 trade</text><rect x="298.2" y="48.1" width="292.6" height="21.8" rx="4" fill="#257de0" opacity="0.82"/><line x1="491.0" y1="59.0" x2="713.8" y2="59.0" stroke="#191919" stroke-width="2"/><line x1="491.0" y1="54.0" x2="491.0" y2="64.0" stroke="#191919" stroke-width="2"/><line x1="713.8" y1="54.0" x2="713.8" y2="64.0" stroke="#191919" stroke-width="2"/><text x="721.8" y="64.0" font-size="14" font-weight="600" fill="#191919">0.0789</text><text x="228" y="106.0" text-anchor="end" font-size="15" fill="#191919">k = 4 trades</text><rect x="298.2" y="90.1" width="50.5" height="21.8" rx="4" fill="#257de0" opacity="0.82"/><line x1="329.3" y1="101.0" x2="374.4" y2="101.0" stroke="#191919" stroke-width="2"/><line x1="329.3" y1="96.0" x2="329.3" y2="106.0" stroke="#191919" stroke-width="2"/><line x1="374.4" y1="96.0" x2="374.4" y2="106.0" stroke="#191919" stroke-width="2"/><text x="382.4" y="106.0" font-size="14" font-weight="600" fill="#191919">0.0136</text><text x="228" y="148.0" text-anchor="end" font-size="15" fill="#191919">k = 16 trades</text><rect x="298.2" y="132.1" width="4.1" height="21.8" rx="4" fill="#6c8ebf" opacity="0.82"/><line x1="300.8" y1="143.0" x2="304.2" y2="143.0" stroke="#191919" stroke-width="2"/><line x1="300.8" y1="138.0" x2="300.8" y2="148.0" stroke="#191919" stroke-width="2"/><line x1="304.2" y1="138.0" x2="304.2" y2="148.0" stroke="#191919" stroke-width="2"/><text x="312.2" y="148.0" font-size="14" font-weight="600" fill="#191919">0.0011</text><text x="228" y="190.0" text-anchor="end" font-size="15" fill="#191919">k = 64 trades</text><rect x="298.2" y="174.1" width="2.0" height="21.8" rx="4" fill="#999999" opacity="0.82"/><line x1="298.3" y1="185.0" x2="299.4" y2="185.0" stroke="#191919" stroke-width="2"/><line x1="298.3" y1="180.0" x2="298.3" y2="190.0" stroke="#191919" stroke-width="2"/><line x1="299.4" y1="180.0" x2="299.4" y2="190.0" stroke="#191919" stroke-width="2"/><text x="307.4" y="190.0" font-size="14" font-weight="600" fill="#191919">0.000173</text><text x="228" y="232.0" text-anchor="end" font-size="15" fill="#191919">k = 256 trades</text><rect x="298.2" y="216.1" width="2.0" height="21.8" rx="4" fill="#999999" opacity="0.82"/><line x1="298.4" y1="227.0" x2="299.3" y2="227.0" stroke="#191919" stroke-width="2"/><line x1="298.4" y1="222.0" x2="298.4" y2="232.0" stroke="#191919" stroke-width="2"/><line x1="299.3" y1="222.0" x2="299.3" y2="232.0" stroke="#191919" stroke-width="2"/><text x="307.3" y="232.0" font-size="14" font-weight="600" fill="#191919">0.00017</text></svg>

**Panel verdict (`18x`):** `ch18-randomness-grows-with-aggregation` <span class="pill pill-ok">supported</span> (`pred_1 − pred_256 = +0.0787 [+0.0519, +0.1119]` bits/symbol, **31/31 > 0**; 17/31 bid–ask bounce vs. 14/31 sweeps).


---

<div class="kicker">Ch. 18 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 18)

**Selected AFML Chapter 18 Exercises:**
* **Ex 18.1 & 18.2:** Compare plug-in vs. Kontoyiannis ($n=100$) across binary, 10-letter quantile, and $1\sigma$ encodings on dollar bars, plus consecutive sign-agreement blocks.
* **Ex 18.3 & 18.4:** Benchmark 1,000 $\mathcal{N}(0, 1)$ draws vs. AR(1) $y_t = 0.5y_{t-1} + x_t$ in 8 quantiles under plug-in vs. Kontoyiannis ($n=10, 100$).
* **Ex 18.5:** Compute Meucci portfolio entropy across uniform vs. unequal PC risk-share schedules.

**Action loop:** run `notebooks/18x_entropy_of_the_tape.ipynb` → implement `block_entropy` and Kontoyiannis `konto(msg[::-1])`.

* **Slides:** [ORIE 5256 Lecture 8/10: Useful Financial…](https://ssrn.com/abstract=3270269) · [Statistical Association…](https://ssrn.com/abstract=3512994)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch17-structural-breaks.html">← Ch. 17</a> · <b>Chapter 18 of 22</b> · <a href="ch19-microstructural-features.html">Ch. 19 →</a></div>
