---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Wiki · 2 · Part 1: Data Analysis (Ch. 2–5)"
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
<div class="kicker">adv_fin_ml · learning wiki · 2 of 6</div>

# Part 1 · Data Analysis

**Chapters 2–5** · Bars, CUSUM Event Sampling, Triple-Barrier & Meta-Labelling, Sample Weights, and Fractional Differentiation.

<div class="note">Notebooks: <code>01_data</code> · <code>02a_bars</code> · <code>02b_event_sampling</code> · <code>03_labelling</code> · <code>04_sample_weights</code> · <code>05_fractional_differentiation</code> · Frontier: <code>03x</code>, <code>04x</code>, <code>05x</code></div>

---

<div class="kicker">Chapter 2 · Financial Data Structures · Audible PDF pp. 13–25</div>

## Audit first, sample by information, trigger on moves

<div class="cols"><div>

**Standard vs Information Bars (`02a_bars`):**
* **Time bars** oversample dead hours, undersample bursts.
* **Dollar bars** ($\sum p_t v_t \ge D$) stay invariant when price doubles.
* **Imbalance bars** ($|\sum b_t w_t| \ge \mathbb{E}_0[T]|\mathbb{E}_0[b_t w_t]|$) suffer **EWMA threshold feedback** — unclipped, they collapse to 1-tick bars on DOGE 2022-10. **Run bars** stay bounded.

</div><div>

**Symmetric CUSUM Filter (`02b_event_sampling`, Snippet 2.4):**
$$S^+_t = \max(0, S^+_{t-1} + r_t), \quad S^-_t = \min(0, S^-_{t-1} + r_t)$$
* Fires when $S^+_t > h_t$ or $S^-_t < -h_t$, then resets to $0$.
* Unlike Bollinger bands, hovering never triggers duplicate events.
* Scale $h_t = k\hat\sigma_t$ so quiet weeks are not starved.

</div></div>

> **Real-data trap (`01_data`):** 29 Oct 2022 is missing from DOGEUSDT 2022-10, ~25% of trades share a millisecond, and 7 panel files had an embedded CSV header row (`data.standardise`).

---

<div class="kicker">Chapter 3 · Labelling · Audible PDF pp. 26–34 · Frontier 03x</div>

## Triple-barrier & meta-labelling — honest 31-month test

* **Triple barrier** (Snippets 3.1–3.5): first touch of profit-take ($\pi\sigma$), stop-loss ($-\varsigma\sigma$), or vertical expiry ($t_1$) — eliminates fixed-horizon regime drift.
* **Meta-labelling** (Snippets 3.6–3.7): secondary classifier learns *whether* to bet and *size* given primary side.

<svg viewBox="0 0 860 280" width="860" height="280" xmlns="http://www.w3.org/2000/svg" role="img"><text x="240" y="22" font-size="16" font-weight="700" fill="#191919">03x · Net return per bet after 10 bps taker fees (31 symbol-months, 95% CI)</text><line x1="713.8" y1="32" x2="713.8" y2="248" stroke="#333" stroke-width="1.5" stroke-dasharray="4,3"/><text x="713.8" y="270" text-anchor="middle" font-size="13" fill="#666">0</text><text x="228" y="69.2" text-anchor="end" font-size="15" fill="#191919">time + next bar</text><rect x="404.5" y="51.2" width="309.3" height="26.0" rx="4" fill="#dc3c3d" opacity="0.82"/><line x1="396.5" y1="64.2" x2="414.1" y2="64.2" stroke="#191919" stroke-width="2"/><line x1="396.5" y1="59.2" x2="396.5" y2="69.2" stroke="#191919" stroke-width="2"/><line x1="414.1" y1="59.2" x2="414.1" y2="69.2" stroke="#191919" stroke-width="2"/><text x="721.8" y="69.2" font-size="14" font-weight="600" fill="#191919">-9.49 bps</text><text x="228" y="121.8" text-anchor="end" font-size="15" fill="#191919">time + triple barrier</text><rect x="499.2" y="103.8" width="214.7" height="26.0" rx="4" fill="#e67e22" opacity="0.82"/><line x1="400.3" y1="116.8" x2="614.2" y2="116.8" stroke="#191919" stroke-width="2"/><line x1="400.3" y1="111.8" x2="400.3" y2="121.8" stroke="#191919" stroke-width="2"/><line x1="614.2" y1="111.8" x2="614.2" y2="121.8" stroke="#191919" stroke-width="2"/><text x="721.8" y="121.8" font-size="14" font-weight="600" fill="#191919">-6.59 bps</text><text x="228" y="174.2" text-anchor="end" font-size="15" fill="#191919">dollar + triple barrier</text><rect x="436.0" y="156.2" width="277.8" height="26.0" rx="4" fill="#dc3c3d" opacity="0.82"/><line x1="336.7" y1="169.2" x2="519.4" y2="169.2" stroke="#191919" stroke-width="2"/><line x1="336.7" y1="164.2" x2="336.7" y2="174.2" stroke="#191919" stroke-width="2"/><line x1="519.4" y1="164.2" x2="519.4" y2="174.2" stroke="#191919" stroke-width="2"/><text x="721.8" y="174.2" font-size="14" font-weight="600" fill="#191919">-8.52 bps</text><text x="228" y="226.8" text-anchor="end" font-size="15" fill="#191919">CUSUM + triple barrier</text><rect x="418.0" y="208.8" width="295.9" height="26.0" rx="4" fill="#dc3c3d" opacity="0.82"/><line x1="298.2" y1="221.8" x2="506.8" y2="221.8" stroke="#191919" stroke-width="2"/><line x1="298.2" y1="216.8" x2="298.2" y2="226.8" stroke="#191919" stroke-width="2"/><line x1="506.8" y1="216.8" x2="506.8" y2="226.8" stroke="#191919" stroke-width="2"/><text x="721.8" y="226.8" font-size="14" font-weight="600" fill="#191919">-9.08 bps</text></svg>

**Panel verdicts (`03x`):** `ch03-cusum-triple-barrier-wins` <span class="pill pill-bad">not supported</span> · `ch03-no-basis-for-deployment` <span class="pill pill-ok">supported</span>. Better bars and labels structure the task cleanly, yet basic bar features never clear 10 bps taker fees (`cusum_tb − time_next = +0.41 bps [-3.23, +3.09]`).

---

<div class="kicker">Chapter 4 · Sample Weights · Audible PDF pp. 35–45 · Frontier 04x</div>

## Overlapping labels manufacture false momentum

* **Concurrency** $c_t = \sum_i \mathbf{1}_{t,i}$ and **average uniqueness** $\bar u_i = \frac{1}{T_i}\sum_t 1/c_t$ measure true independent sample size ($\sum \bar u_i \ll N$).
* **Sequential bootstrap** (Snippets 4.3–4.5) down-weights redundant draws; **return attribution** (4.10) & **cumulative-uniqueness time decay** (4.11) weight economic impact.

<svg viewBox="0 0 860 280" width="860" height="280" xmlns="http://www.w3.org/2000/svg" role="img"><text x="240" y="22" font-size="16" font-weight="700" fill="#191919">04x · 5% test false-alarm rate on shuffled noise at look-back L = 48</text><line x1="298.2" y1="32" x2="298.2" y2="248" stroke="#333" stroke-width="1.5" stroke-dasharray="4,3"/><text x="298.2" y="270" text-anchor="middle" font-size="13" fill="#666">0</text><text x="228" y="78.0" text-anchor="end" font-size="15" fill="#191919">Overlapping (step=1)</text><rect x="298.2" y="60.0" width="406.9" height="26.0" rx="4" fill="#dc3c3d" opacity="0.82"/><line x1="695.2" y1="73.0" x2="713.8" y2="73.0" stroke="#191919" stroke-width="2"/><line x1="695.2" y1="68.0" x2="695.2" y2="78.0" stroke="#191919" stroke-width="2"/><line x1="713.8" y1="68.0" x2="713.8" y2="78.0" stroke="#191919" stroke-width="2"/><text x="721.8" y="78.0" font-size="14" font-weight="600" fill="#191919">73.9%</text><text x="228" y="148.0" text-anchor="end" font-size="15" fill="#191919">Disjoint (step=48)</text><rect x="298.2" y="130.0" width="24.7" height="26.0" rx="4" fill="#006c10" opacity="0.82"/><line x1="319.6" y1="143.0" x2="326.5" y2="143.0" stroke="#191919" stroke-width="2"/><line x1="319.6" y1="138.0" x2="319.6" y2="148.0" stroke="#191919" stroke-width="2"/><line x1="326.5" y1="138.0" x2="326.5" y2="148.0" stroke="#191919" stroke-width="2"/><text x="334.5" y="148.0" font-size="14" font-weight="600" fill="#191919">4.48%</text><text x="228" y="218.0" text-anchor="end" font-size="15" fill="#191919">Uniqueness (t / √48)</text><rect x="298.2" y="200.0" width="9.9" height="26.0" rx="4" fill="#257de0" opacity="0.82"/><line x1="305.4" y1="213.0" x2="310.5" y2="213.0" stroke="#191919" stroke-width="2"/><line x1="305.4" y1="208.0" x2="305.4" y2="218.0" stroke="#191919" stroke-width="2"/><line x1="310.5" y1="208.0" x2="310.5" y2="218.0" stroke="#191919" stroke-width="2"/><text x="318.5" y="218.0" font-size="14" font-weight="600" fill="#191919">1.81%</text></svg>

**Panel verdict (`04x`):** `ch04-overlap-inflates-momentum` <span class="pill pill-ok">supported</span> — at $L=48$, real mean $|t|$ drops from `3.65 [2.72, 4.52]` to `0.77 [0.57, 0.95]` (`|t| > 1.96` plunges from `61%` to `6%`).

---

<div class="kicker">Chapter 5 · Fractional Differentiation · Audible PDF pp. 46–56 · Frontier 05x</div>

## Stationarity without amnesia — and rough-volatility error

* **FFD** (Snippets 5.1–5.4): $(1-B)^d = \sum w_k B^k$ with $w_k = -w_{k-1}\frac{d-k+1}{k}$, truncated at $|w_k| < \tau$. Pick smallest $d^* < 1$ passing 5% ADF while keeping high correlation with $\log p_t$.
* **Frontier `05x` (Cont & Das 2024):** does $\log RV_t = \log\sigma_t^2 + \varepsilon_t$ make *smooth* volatility ($H = 0.5$) look rough?

<svg viewBox="0 0 860 280" width="860" height="280" xmlns="http://www.w3.org/2000/svg" role="img"><text x="240" y="22" font-size="16" font-weight="700" fill="#191919">05x · Hurst exponent H: smooth OU twin vs real 5-min realised variance (31 months)</text><line x1="298.2" y1="32" x2="298.2" y2="248" stroke="#333" stroke-width="1.5" stroke-dasharray="4,3"/><text x="298.2" y="270" text-anchor="middle" font-size="13" fill="#666">0</text><text x="228" y="78.0" text-anchor="end" font-size="15" fill="#191919">Twin: true spot (OU)</text><rect x="298.2" y="60.0" width="414.4" height="26.0" rx="4" fill="#257de0" opacity="0.82"/><line x1="711.6" y1="73.0" x2="713.8" y2="73.0" stroke="#191919" stroke-width="2"/><line x1="711.6" y1="68.0" x2="711.6" y2="78.0" stroke="#191919" stroke-width="2"/><line x1="713.8" y1="68.0" x2="713.8" y2="78.0" stroke="#191919" stroke-width="2"/><text x="721.8" y="78.0" font-size="14" font-weight="600" fill="#191919">0.486</text><text x="228" y="148.0" text-anchor="end" font-size="15" fill="#191919">Twin: realised (30 rets)</text><rect x="298.2" y="130.0" width="96.7" height="26.0" rx="4" fill="#e67e22" opacity="0.82"/><line x1="387.5" y1="143.0" x2="400.9" y2="143.0" stroke="#191919" stroke-width="2"/><line x1="387.5" y1="138.0" x2="387.5" y2="148.0" stroke="#191919" stroke-width="2"/><line x1="400.9" y1="138.0" x2="400.9" y2="148.0" stroke="#191919" stroke-width="2"/><text x="408.9" y="148.0" font-size="14" font-weight="600" fill="#191919">0.113</text><text x="228" y="218.0" text-anchor="end" font-size="15" fill="#191919">Real crypto data (RV)</text><rect x="298.2" y="200.0" width="79.4" height="26.0" rx="4" fill="#dc3c3d" opacity="0.82"/><line x1="371.3" y1="213.0" x2="385.1" y2="213.0" stroke="#191919" stroke-width="2"/><line x1="371.3" y1="208.0" x2="371.3" y2="218.0" stroke="#191919" stroke-width="2"/><line x1="385.1" y1="208.0" x2="385.1" y2="218.0" stroke="#191919" stroke-width="2"/><text x="393.1" y="218.0" font-size="14" font-weight="600" fill="#191919">0.0931</text></svg>

**Panel verdict (`05x`):** `ch05-roughness-is-an-artefact` <span class="pill pill-mix">mixed</span> — estimation error creates nearly all apparent roughness (`H_realised = 0.113 [0.105, 0.121]`, 31/31 `< 0.4`), while real data is slightly rougher still (`data − twin = -0.020 [-0.031, -0.007]`).
