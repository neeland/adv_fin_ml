---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 2 · Financial Data Structures"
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
  section img { max-height: 410px; display: block; margin: 8px auto; }
  footer { color: #9c9c9c; font-size: 13px; }
---
<!-- _class: lead -->
<div class="kicker">Part 1 · Data Analysis · Chapter 2 Summary · Audible PDF pp. 13-25</div>

# Ch. 2 · Financial Data Structures

Replace arbitrary clock-time slices with activity/information clocks, handle multi-product rolls cleanly via the ETF trick, and sample structural events with CUSUM.

<div class="tiles">
  <div class="tile"><b>4</b><span>data categories (§2.2)</span></div>
  <div class="tile"><b>6</b><span>bar families (§2.3)</span></div>
  <div class="tile"><b>5</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §2.1–2.5 · Snippets 2.1–2.4 · Notebooks: <code>01_data</code> · <code>02a_bars</code> · <code>02b_event_sampling</code> ✅</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch01-financial-ml.html">← Ch. 1</a> · <b>Chapter 2 of 22</b> · <a href="ch03-labeling.html">Ch. 3 →</a></div>

---

<div class="kicker">Ch. 2 · Core Theory & Equations · §2.1–2.5 · Snippets 2.1–2.4</div>

## Information-driven bars, ETF trick & CUSUM

* **Four data types (§2.2, Table 2.1):** *Fundamental* (release lag ~1.5 mo, backfill, revisions), *Market* (>10 TB/day FIX), *Analytics*, *Alternative* (primary, costly, privacy-sensitive).
* **Imbalance bars (§2.3.2.1–2):** close at first $T^*$ where $|\theta_{T^*}| = |\sum_{t=1}^{T^*} b_t w_t| \ge \mathbb{E}_0[T]\,|\mathbb{E}_0[b_t w_t]|$. **Runs bars (§2.3.2.3–4)** track $\max\{\sum_{b_t=1} w_t,\; \sum_{b_t=-1} w_t\}$ without netting.
* **ETF trick & PCA weights (§2.4.1–2, Snippet 2.1):** virtual $1 basket $K_t = K_{t-1} + \sum_i h_{i,t-1}\varphi_{i,t}(\delta_{i,t}+d_{i,t})$ (keep rebalance cost $c_t$ *outside* $K_t$); PCA risk weights $\beta_n = \sigma\sqrt{R_n / \Lambda_{n,n}}$, $\omega = W\beta$.
* **Symmetric CUSUM filter (§2.5.2.1, Snippet 2.4):**
  $$S_t^+ = \max(0, S_{t-1}^+ + r_t), \quad S_t^- = \min(0, S_{t-1}^- + r_t), \quad \text{fire and reset when } \max(S_t^+, -S_t^-) \ge h_t.$$


---

<div class="kicker">Ch. 2 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 13-25</div>

## Key pitfalls & real DOGE/USDT diagnostics

* **Why clock time fails (§2.3.1.1):** oversamples quiet hours and undersamples bursts, injecting serial correlation, heteroskedasticity, and fat tails. **Dollar bars** stay invariant to 2× price swings and share buybacks.
* **Imbalance-bar instability (`02a_bars`):** AFML omits EWMA bounds on $\mathbb{E}_0[T]$; unclipped tick imbalance bars suffer positive-feedback collapse to 1-tick bars on DOGE 2022-10. **Run bars** stay bounded.
* **Futures roll traps (§2.4.3, Snippets 2.2–2.3):** use *rolled* prices for PnL but *raw* prices for position sizing/capital; use ratio-rolled $1 index (Snippet 2.3) when subtractive gaps turn prices negative.
* **CUSUM vs. Bollinger bands (§2.5.2.1, `02b_event_sampling`):** resetting $S_t^\pm \to 0$ prevents hover bursts; scale $h_t = k\hat\sigma_t$ so quiet days are not starved.


---

<div class="kicker">Ch. 2 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 2)

**Selected AFML Chapter 2 Exercises:**
* **Ex 2.1 & 2.2:** Compare weekly count stability, serial correlation, variance-of-variances, and Jarque–Bera normality across tick, volume, dollar, and dollar-imbalance bars (`02a_bars`).
* **Ex 2.3:** Compute §2.4.2 PCA weights on a two-asset pair (e.g. DOGE/ETH), build the ETF-trick spread, and test ADF stationarity.
* **Ex 2.4 & 2.5:** Contrast 5% Bollinger breakouts vs. signed-return CUSUM and absolute-return CUSUM on event counts and heteroskedasticity (`02b_event_sampling`).

**Action loop:** run `01_data`, `02a_bars`, `02b_event_sampling` → implement `tick_rule`, `dollar_bars`, `cusum_filter`.

* **YouTube:** [Rolling WTI Crude Oil Futures (AFML §2.4.3…](https://youtu.be/uNgQ92EEOrQ) · [Rolling Henry Hub Natural Gas Futures (AFML…](https://youtu.be/9v2mM4OSR_A) · [Trading Dynamics: WTI Crude Oil vs. RBOB…](https://youtu.be/yS_Ja1V8xFo)
* **Slides:** [ORIE 5256 Lecture 3/10: Data Analysis](https://ssrn.com/abstract=3257419)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch01-financial-ml.html">← Ch. 1</a> · <b>Chapter 2 of 22</b> · <a href="ch03-labeling.html">Ch. 3 →</a></div>
