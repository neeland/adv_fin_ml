---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 17 · Structural Breaks"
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
<div class="kicker">Part 4 · Useful Financial Features · Chapter 17 Summary · Audible PDF pp. 156-166</div>

# Ch. 17 · Structural Breaks

Regime shifts break static models and offer the richest alpha; detect mean shifts via CUSUM tests and explosive bubbles via backwards-expanding SADF, QADF, CADF, and martingale tests.

<div class="tiles">
  <div class="tile"><b>O(T³)</b><span>SADF compute wall</span></div>
  <div class="tile"><b>4</b><span>book code snippets</span></div>
  <div class="tile"><b>5</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §17.1–17.4 · Snippets 17.1–17.4 · Table 17.1 · Notebooks: <code>17_structural_breaks</code> 🟡</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch16-asset-allocation.html">← Ch. 16</a> · <b>Chapter 17 of 22</b> · <a href="ch18-entropy-features.html">Ch. 18 →</a></div>

---

<div class="kicker">Ch. 17 · Core Theory & Equations · §17.1–17.4 · Snippets 17.1–17.4 · Table 17.1</div>

## CUSUM break tests, Chow DF, SADF & SMT

- **CUSUM break tests (§17.3):** *Brown–Durbin–Evans* recursive OLS residuals ($\omega_t$); *Chu–Stinchcombe–White* levels test $S_{n,t} = \frac{y_t - y_n}{\hat\sigma_t\sqrt{t-n}}$ vs. $c_\alpha = \sqrt{4.6 + \ln(t-n)}$.
- **Chow-type DF (§17.4.1):** $\Delta y_t = \delta y_{t-1}\mathbf{1}[t \ge \tau^* T] + \varepsilon_t$; unknown break $\text{SDFC} = \sup_{\tau^*} (\hat\delta/\hat\sigma_{\hat\delta})$ (assumes a *single* break lasting to $T$).
- **SADF (§17.4.2, Snippets 17.1–17.4):** fit $\Delta y_t = \alpha + \beta y_{t-1} + \sum_{l=1}^L \gamma_l \Delta y_{t-l} + \varepsilon_t$ on **log-prices** over backwards-expanding windows $t_0 \in [1, t-\tau]$:
  $$\text{SADF}_t = \sup_{t_0 \in [1, t-\tau]} \left\{\frac{\hat\beta_{t_0, t}}{\hat\sigma_{\hat\beta_{t_0, t}}}\right\}, \qquad \text{SMT}_t = \sup_{t_0 \in [1, t-\tau]} \left\{\frac{|\hat\beta_{t_0, t}|}{\hat\sigma_{\hat\beta_{t_0, t}}\,(t - t_0)^\phi}\right\}.$$
  Steady ($\beta < 0$), Unit-root ($\beta = 0$), Explosive ($\beta > 0$). **QADF** ($q$-quantile) & **CADF** (tail mean) tame outlier spikes in $\sup$.


---

<div class="kicker">Ch. 17 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 156-166</div>

## Log-price necessity, outlier spikes & the $O(T^3)$ wall

- **Raw vs. log prices (§17.4.2.1):** running ADF on raw prices injects heteroskedasticity when return vol is level-invariant; log-prices make scaling shift only the intercept.
- **Single-bubble blindness (§17.4.1):** periodically collapsing bubbles look stationary to single-break Chow DF tests — backwards-expanding SADF catches multiple bubbles in real time.
- **Outlier bias in $\sup$ (§17.4.2.4–5):** one bad timestamp print spikes $\text{SADF}_t$; QADF and CADF measure bulk tail shift vs. isolated outliers.
- **Compute wall (§17.4.2.2, Table 17.1):** $\frac{1}{2}(T-\tau)(T-\tau+1)$ regressions cost **~242 PFLOPs** across 356k E-mini dollar bars → directly motivates Ch. 20 `nestedParts` parallelisation!

> **Repo link (`05_fractional_differentiation`):** DOGEUSDT 2022-10's Twitter-takeover pump is an ideal real-world SADF testbed.


---

<div class="kicker">Ch. 17 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 17)

**Selected AFML Chapter 17 Exercises:**
- **Ex 17.1:** Apply BDE and CSW CUSUM tests to dollar bars (e.g., DOGEUSDT 2022-10 pump).
- **Ex 17.2 & 17.3:** Compute SDFC, SADF, QADF, and CADF on dollar bars and classify Steady / Unit-Root / Explosive bars.
- **Ex 17.4 & 17.5:** Compare `SM-Poly1/2`, `SM-Exp`, and `SM-Power` across $\phi \in \{0.5, 1\}$, and check whether reciprocal prices $\{y_t^{-1}\}$ are needed to flag crashes.

**Next build:** `notebooks/17_structural_breaks.py` (`sadf`, `qadf`, `cadf` on DOGEUSDT 2022-10).

- **Slides:** [ORIE 5256 Lecture 8/10: Useful Financial…](https://ssrn.com/abstract=3270269)
- **Code:** [KCA_1.py.txt (Kinetic Component Analysis)](https://quantresearch.org/KCA_1.py.txt)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch16-asset-allocation.html">← Ch. 16</a> · <b>Chapter 17 of 22</b> · <a href="ch18-entropy-features.html">Ch. 18 →</a></div>
