---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 19 · Microstructural Features"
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
<div class="kicker">Part 4 · Useful Financial Features · Chapter 19 Summary · Audible PDF pp. 180-186</div>

# Ch. 19 · Microstructural Features

Three generations of microstructure features — price spreads, strategic impact lambdas (as t-values), and sequential VPIN/order-flow toxicity — decode institutional footprints hidden in the tape.

<div class="tiles">
  <div class="tile"><b>3</b><span>feature generations</span></div>
  <div class="tile"><b>4</b><span>predatory HFT types</span></div>
  <div class="tile"><b>30/31</b><span>persistent flow (19x)</span></div>
</div>

<div class="note">Sections: §19.1–19.7 · Snippets 19.1–19.2 · Notebooks: <code>19x_order_flow_memory</code> ✅ · <code>19_microstructure</code> 🟡</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch18-entropy-features.html">← Ch. 18</a> · <b>Chapter 19 of 22</b> · <a href="ch20-multiprocessing-vectorization.html">Ch. 20 →</a></div>

---

<div class="kicker">Ch. 19 · Core Theory & Equations · §19.1–19.7 · Snippets 19.1–19.2</div>

## Three generations of microstructure features

* **1st Gen — Price sequences (§19.3):** Tick rule (+ 5 transforms: Kalman $\mathbb{E}_t[b_{t+1}]$, breaks, entropy, runs, FFD of $\sum b_t$); **Roll spread** $c = \sqrt{\max(0, -\operatorname{Cov}[\Delta p_t, \Delta p_{t-1}])}$; Parkinson/Beckers High–Low vol; **Corwin–Schultz spread & Becker–Parkinson vol** (Snippets 19.1–19.2, vital in OTC/bond markets).
* **2nd Gen — Strategic trade (§19.4, use regression *t-values*, not raw $\hat\lambda$!):**
  $$\text{Kyle: } \Delta p_t = \lambda(b_t V_t) + \varepsilon_t \;\Big(\lambda = \tfrac{1}{2}\sqrt{\Sigma_0/\sigma_u^2}\Big), \quad \text{Amihud: } |\Delta\ln\tilde p_\tau| \propto \sum p_t V_t, \quad \text{Hasbrouck: } \Delta\ln\tilde p_\tau \propto \sum b_t\sqrt{p_t V_t}.$$
* **3rd Gen — Sequential trade & footprints (§19.5–19.7):** EKOP **PIN**, volume-bar **VPIN** $= \frac{1}{nV}\sum |V_\tau^B - V_\tau^S|$, GUI round sizes, 4 predatory HFT types, TWAP first-5s spikes, and **microstructural info** $\varphi_\tau = F[-L_\tau]$.


---

<div class="kicker">Ch. 19 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 180-186</div>

## Order-splitting persistence & 31-month check (`19x`)

AFML §19.6.5 (Toth et al. 2011) notes sub-hour order-flow memory comes from **order splitting**, not herding. Testing Muhle-Karbe et al. (2026) ($H_0 \approx 3/4$) on exact Binance aggressor sides:

<svg viewBox="0 0 860 280" width="860" height="280" xmlns="http://www.w3.org/2000/svg" role="img"><text x="240" y="22" font-size="16" font-weight="700" fill="#191919">19x · Order-flow H0 and unified scaling predictions (31 symbol-months, 95% CI)</text><line x1="405.4" y1="32" x2="405.4" y2="248" stroke="#333" stroke-width="1.5" stroke-dasharray="4,3"/><text x="405.4" y="270" text-anchor="middle" font-size="13" fill="#666">0</text><text x="228" y="64.0" text-anchor="end" font-size="15" fill="#191919">Signed dollars H0</text><rect x="405.4" y="48.1" width="228.9" height="21.8" rx="4" fill="#dc3c3d" opacity="0.82"/><line x1="623.1" y1="59.0" x2="647.7" y2="59.0" stroke="#191919" stroke-width="2"/><line x1="623.1" y1="54.0" x2="623.1" y2="64.0" stroke="#191919" stroke-width="2"/><line x1="647.7" y1="54.0" x2="647.7" y2="64.0" stroke="#191919" stroke-width="2"/><text x="655.7" y="64.0" font-size="14" font-weight="600" fill="#191919">0.633</text><text x="228" y="106.0" text-anchor="end" font-size="15" fill="#191919">Signed trade count H0</text><rect x="405.4" y="90.1" width="299.2" height="21.8" rx="4" fill="#257de0" opacity="0.82"/><line x1="693.3" y1="101.0" x2="713.8" y2="101.0" stroke="#191919" stroke-width="2"/><line x1="693.3" y1="96.0" x2="693.3" y2="106.0" stroke="#191919" stroke-width="2"/><line x1="713.8" y1="96.0" x2="713.8" y2="106.0" stroke="#191919" stroke-width="2"/><text x="721.8" y="106.0" font-size="14" font-weight="600" fill="#191919">0.827</text><text x="228" y="148.0" text-anchor="end" font-size="15" fill="#191919">Volume H (measured)</text><rect x="405.4" y="132.1" width="41.2" height="21.8" rx="4" fill="#006c10" opacity="0.82"/><line x1="444.0" y1="143.0" x2="449.9" y2="143.0" stroke="#191919" stroke-width="2"/><line x1="444.0" y1="138.0" x2="444.0" y2="148.0" stroke="#191919" stroke-width="2"/><line x1="449.9" y1="138.0" x2="449.9" y2="148.0" stroke="#191919" stroke-width="2"/><text x="457.9" y="148.0" font-size="14" font-weight="600" fill="#191919">0.114</text><text x="228" y="190.0" text-anchor="end" font-size="15" fill="#191919">Vol H (measured)</text><rect x="405.4" y="174.1" width="33.7" height="21.8" rx="4" fill="#006c10" opacity="0.82"/><line x1="436.4" y1="185.0" x2="442.3" y2="185.0" stroke="#191919" stroke-width="2"/><line x1="436.4" y1="180.0" x2="436.4" y2="190.0" stroke="#191919" stroke-width="2"/><line x1="442.3" y1="180.0" x2="442.3" y2="190.0" stroke="#191919" stroke-width="2"/><text x="450.3" y="190.0" font-size="14" font-weight="600" fill="#191919">0.0931</text><text x="228" y="232.0" text-anchor="end" font-size="15" fill="#191919">Vol H (2·H0 − 1.5 pred)</text><rect x="320.6" y="216.1" width="84.8" height="21.8" rx="4" fill="#e67e22" opacity="0.82"/><line x1="298.2" y1="227.0" x2="347.5" y2="227.0" stroke="#191919" stroke-width="2"/><line x1="298.2" y1="222.0" x2="298.2" y2="232.0" stroke="#191919" stroke-width="2"/><line x1="347.5" y1="222.0" x2="347.5" y2="232.0" stroke="#191919" stroke-width="2"/><text x="413.4" y="232.0" font-size="14" font-weight="600" fill="#191919">-0.235</text></svg>

**Panel verdict (`19x`):** `ch19-flow-persistence` <span class="pill pill-bad">not supported</span> — dollar flow is persistent (**30/31**), yet whale bursts pull `H0 = 0.633 [0.602, 0.670]` (vs. `H0_count = 0.827`), flipping $2H_0 - 1.5$ negative (`-0.235` vs. `0.093`); volume scaling $H_0 - 0.5$ matches!


---

<div class="kicker">Ch. 19 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 19)

**Selected AFML Chapter 19 Exercises:**
* **Ex 19.1–19.4:** Benchmark tick rule against true aggressor side (`01_data`), fit Roll spread, compare Parkinson/Beckers High–Low vol vs. close-to-close std, and compute Corwin–Schultz spread (`Snippet 19.1`).
* **Ex 19.5–19.8:** Estimate Kyle, Hasbrouck, and Amihud $\lambda$ ($t$-values) on dollar bars, and compute volume-bar VPIN across a volatility event (DOGE Oct 2022 pump).
* **Ex 19.9–19.12:** KS-test order-size shifts and TWAP first-5s minute spikes, and test lag-1 serial correlation of signed volume (`19x`).

**Action loop:** run `notebooks/19x_order_flow_memory.ipynb` → implement `structure_function` and compare `side="true"` vs. `tick_rule`.

* **YouTube:** [Optimal Execution Horizon (2026)](https://youtu.be/GtmYvs2G6K8) · [The Microstructure of the Flash Crash…](https://youtu.be/IngpJ18AhWU) · [The VPIN Flow Toxicity Metric and Liquidity…](https://youtu.be/0vPMZXGHMpc)
* **Slides:** [ORIE 5256 Lecture 8/10: Useful Financial…](https://ssrn.com/abstract=3270269) · [Market Microstructure in the Age of Machine…](https://ssrn.com/abstract=3193702)
* **Code:** [OEH.py.txt (Optimal Execution Horizon)](https://quantresearch.org/OEH.py.txt)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch18-entropy-features.html">← Ch. 18</a> · <b>Chapter 19 of 22</b> · <a href="ch20-multiprocessing-vectorization.html">Ch. 20 →</a></div>
