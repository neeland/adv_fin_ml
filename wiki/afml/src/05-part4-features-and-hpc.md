---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Wiki · 5 · Parts 4–5: Features & HPC (Ch. 17–22)"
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
<div class="kicker">adv_fin_ml · learning wiki · 5 of 6</div>

# Parts 4 & 5 · Features & HPC

**Chapters 17–22** · Structural Breaks (SADF), Entropy Features, Three Generations of Microstructure, and High-Performance Computing.

<div class="note">Frontier notebooks: <code>18x_entropy_of_the_tape</code> · <code>19x_order_flow_memory</code> · Distributed sweeps: <code>scripts/sweep.py</code> + <code>gpu-swarm</code></div>

---

<div class="kicker">Chapter 17 · Structural Breaks · Audible PDF pp. 156–166</div>

## Detecting explosive regimes before models break

* **Problem:** Standard regressions assume stable parameters, yet DOGE 2022-10 doubles in 72 hours.
* **CUSUM & Chow-type tests:** detect mean/slope shifts once a candidate break date is tested.
* **SADF / GSADF (Snippets 17.1–17.4):** compute the supremum of backward-expanding Augmented Dickey–Fuller statistics to catch **explosive bubbles** ($\delta > 0$ in $\Delta y_t = \alpha + \beta y_{t-1} + \dots$) in real time.

> **Connection to Chapter 5:** Notebook `05_fractional_differentiation` warned that a single ADF statistic can be fooled across a structural break — SADF tracks the break directly.

---

<div class="kicker">Chapter 18 · Entropy Features · Audible PDF pp. 167–179 · Frontier 18x</div>

## The tape is predictable trade by trade — and random by 256 trades

* **Plug-in entropy** (Snippet 18.1) is biased downward in small samples; subtract from 20 shuffled copies at equal symbol length (`afml.entropy.predictability`).

<svg viewBox="0 0 860 280" width="860" height="280" xmlns="http://www.w3.org/2000/svg" role="img"><text x="240" y="22" font-size="16" font-weight="700" fill="#191919">18x · Shuffle-corrected predictability (bits/symbol) by transaction-time aggregation</text><line x1="298.2" y1="32" x2="298.2" y2="248" stroke="#333" stroke-width="1.5" stroke-dasharray="4,3"/><text x="298.2" y="270" text-anchor="middle" font-size="13" fill="#666">0</text><text x="228" y="64.0" text-anchor="end" font-size="15" fill="#191919">k = 1 trade</text><rect x="298.2" y="48.1" width="292.6" height="21.8" rx="4" fill="#257de0" opacity="0.82"/><line x1="491.0" y1="59.0" x2="713.8" y2="59.0" stroke="#191919" stroke-width="2"/><line x1="491.0" y1="54.0" x2="491.0" y2="64.0" stroke="#191919" stroke-width="2"/><line x1="713.8" y1="54.0" x2="713.8" y2="64.0" stroke="#191919" stroke-width="2"/><text x="721.8" y="64.0" font-size="14" font-weight="600" fill="#191919">0.0789</text><text x="228" y="106.0" text-anchor="end" font-size="15" fill="#191919">k = 4 trades</text><rect x="298.2" y="90.1" width="50.5" height="21.8" rx="4" fill="#257de0" opacity="0.82"/><line x1="329.3" y1="101.0" x2="374.4" y2="101.0" stroke="#191919" stroke-width="2"/><line x1="329.3" y1="96.0" x2="329.3" y2="106.0" stroke="#191919" stroke-width="2"/><line x1="374.4" y1="96.0" x2="374.4" y2="106.0" stroke="#191919" stroke-width="2"/><text x="382.4" y="106.0" font-size="14" font-weight="600" fill="#191919">0.0136</text><text x="228" y="148.0" text-anchor="end" font-size="15" fill="#191919">k = 16 trades</text><rect x="298.2" y="132.1" width="4.1" height="21.8" rx="4" fill="#6c8ebf" opacity="0.82"/><line x1="300.8" y1="143.0" x2="304.2" y2="143.0" stroke="#191919" stroke-width="2"/><line x1="300.8" y1="138.0" x2="300.8" y2="148.0" stroke="#191919" stroke-width="2"/><line x1="304.2" y1="138.0" x2="304.2" y2="148.0" stroke="#191919" stroke-width="2"/><text x="312.2" y="148.0" font-size="14" font-weight="600" fill="#191919">0.0011</text><text x="228" y="190.0" text-anchor="end" font-size="15" fill="#191919">k = 64 trades</text><rect x="298.2" y="174.1" width="2.0" height="21.8" rx="4" fill="#999999" opacity="0.82"/><line x1="298.3" y1="185.0" x2="299.4" y2="185.0" stroke="#191919" stroke-width="2"/><line x1="298.3" y1="180.0" x2="298.3" y2="190.0" stroke="#191919" stroke-width="2"/><line x1="299.4" y1="180.0" x2="299.4" y2="190.0" stroke="#191919" stroke-width="2"/><text x="307.4" y="190.0" font-size="14" font-weight="600" fill="#191919">0.000173</text><text x="228" y="232.0" text-anchor="end" font-size="15" fill="#191919">k = 256 trades</text><rect x="298.2" y="216.1" width="2.0" height="21.8" rx="4" fill="#999999" opacity="0.82"/><line x1="298.4" y1="227.0" x2="299.3" y2="227.0" stroke="#191919" stroke-width="2"/><line x1="298.4" y1="222.0" x2="298.4" y2="232.0" stroke="#191919" stroke-width="2"/><line x1="299.3" y1="222.0" x2="299.3" y2="232.0" stroke="#191919" stroke-width="2"/><text x="307.3" y="232.0" font-size="14" font-weight="600" fill="#191919">0.00017</text></svg>

**Panel verdict (`18x`):** `ch18-randomness-grows-with-aggregation` <span class="pill pill-ok">supported</span> — `pred_1 − pred_256 = +0.0787 [+0.0519, +0.1119]` bits/symbol (**31/31 > 0**, rank corr `-0.89`). Microstructure splits **17/31 bid–ask bounce** (SOL `flip_1 = 0.80`) vs **14/31 sweeps** (BONK `0.39`).

---

<div class="kicker">Chapter 19 · Microstructural Features · Audible PDF pp. 180–186 · Frontier 19x</div>

## Order-flow memory: dollars vs trade counts

* **Three generations:** (1) Tick rule, Roll, Corwin–Schultz (Snippets 19.1–19.2); (2) Kyle's $\lambda$, Amihud's $\lambda$, Hasbrouck's $\lambda$ (as *t*-values); (3) PIN, **VPIN** (`VPIN.pdf`), order-splitting persistence (§19.6.5), and microstructural info $\varphi_\tau$.

<svg viewBox="0 0 860 280" width="860" height="280" xmlns="http://www.w3.org/2000/svg" role="img"><text x="240" y="22" font-size="16" font-weight="700" fill="#191919">19x · Order-flow H0 and unified scaling predictions (31 symbol-months, 95% CI)</text><line x1="405.4" y1="32" x2="405.4" y2="248" stroke="#333" stroke-width="1.5" stroke-dasharray="4,3"/><text x="405.4" y="270" text-anchor="middle" font-size="13" fill="#666">0</text><text x="228" y="64.0" text-anchor="end" font-size="15" fill="#191919">Signed dollars H0</text><rect x="405.4" y="48.1" width="228.9" height="21.8" rx="4" fill="#dc3c3d" opacity="0.82"/><line x1="623.1" y1="59.0" x2="647.7" y2="59.0" stroke="#191919" stroke-width="2"/><line x1="623.1" y1="54.0" x2="623.1" y2="64.0" stroke="#191919" stroke-width="2"/><line x1="647.7" y1="54.0" x2="647.7" y2="64.0" stroke="#191919" stroke-width="2"/><text x="655.7" y="64.0" font-size="14" font-weight="600" fill="#191919">0.633</text><text x="228" y="106.0" text-anchor="end" font-size="15" fill="#191919">Signed trade count H0</text><rect x="405.4" y="90.1" width="299.2" height="21.8" rx="4" fill="#257de0" opacity="0.82"/><line x1="693.3" y1="101.0" x2="713.8" y2="101.0" stroke="#191919" stroke-width="2"/><line x1="693.3" y1="96.0" x2="693.3" y2="106.0" stroke="#191919" stroke-width="2"/><line x1="713.8" y1="96.0" x2="713.8" y2="106.0" stroke="#191919" stroke-width="2"/><text x="721.8" y="106.0" font-size="14" font-weight="600" fill="#191919">0.827</text><text x="228" y="148.0" text-anchor="end" font-size="15" fill="#191919">Volume H (measured)</text><rect x="405.4" y="132.1" width="41.2" height="21.8" rx="4" fill="#006c10" opacity="0.82"/><line x1="444.0" y1="143.0" x2="449.9" y2="143.0" stroke="#191919" stroke-width="2"/><line x1="444.0" y1="138.0" x2="444.0" y2="148.0" stroke="#191919" stroke-width="2"/><line x1="449.9" y1="138.0" x2="449.9" y2="148.0" stroke="#191919" stroke-width="2"/><text x="457.9" y="148.0" font-size="14" font-weight="600" fill="#191919">0.114</text><text x="228" y="190.0" text-anchor="end" font-size="15" fill="#191919">Vol H (measured)</text><rect x="405.4" y="174.1" width="33.7" height="21.8" rx="4" fill="#006c10" opacity="0.82"/><line x1="436.4" y1="185.0" x2="442.3" y2="185.0" stroke="#191919" stroke-width="2"/><line x1="436.4" y1="180.0" x2="436.4" y2="190.0" stroke="#191919" stroke-width="2"/><line x1="442.3" y1="180.0" x2="442.3" y2="190.0" stroke="#191919" stroke-width="2"/><text x="450.3" y="190.0" font-size="14" font-weight="600" fill="#191919">0.0931</text><text x="228" y="232.0" text-anchor="end" font-size="15" fill="#191919">Vol H (2·H0 − 1.5 pred)</text><rect x="320.6" y="216.1" width="84.8" height="21.8" rx="4" fill="#e67e22" opacity="0.82"/><line x1="298.2" y1="227.0" x2="347.5" y2="227.0" stroke="#191919" stroke-width="2"/><line x1="298.2" y1="222.0" x2="298.2" y2="232.0" stroke="#191919" stroke-width="2"/><line x1="347.5" y1="222.0" x2="347.5" y2="232.0" stroke="#191919" stroke-width="2"/><text x="413.4" y="232.0" font-size="14" font-weight="600" fill="#191919">-0.235</text></svg>

**Panel verdict (`19x`):** `ch19-flow-persistence` <span class="pill pill-bad">not supported</span> — dollar flow IS persistent (**30/31**), yet whale bursts pull `H0` down to `0.633 [0.602, 0.670]` (vs `H0_count = 0.827`), turning $2H_0 - 1.5$ negative (`-0.235` vs measured `0.093`). Volume scaling $H_0 - 0.5$ matches within CI!

---

<div class="kicker">Chapters 20–22 · HPC & Distributed Sweeps · Audible PDF pp. 187–218</div>

## From `mpPandasObj` to `gpu-swarm`

| AFML Part 5 concept | Book snippets | Modern equivalent in `adv_fin_ml` |
|---|---|---|
| **Vectorise first** (Ch. 20.2) | Snippets 20.1–20.2 | NumPy cumulative sums (`bars.dollar_bars`, `momentum_tstat`, `scipy.signal.lfilter`) |
| **Atoms & molecules** (Ch. 20.4–20.5) | Snippets 20.5–20.13 (`linParts`, `nestedParts`) | Symbol-month work items in `research/panel.csv` (31 items) |
| **Cluster / remote execution** (Ch. 22) | HPC recipes | `scripts/sweep.py` + `gpu-swarm` (free local workers or Kaggle; resumable queue) |
| **Quantum / combinatorial** (Ch. 21) | Snippets 21.1–21.7 | Dynamic integer trajectory optimisation (reference indexed in `book_index.yml`) |
