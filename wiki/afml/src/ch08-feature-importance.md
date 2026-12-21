---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 8 · Feature Importance"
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
<div class="kicker">Part 2 · Modelling · Chapter 8 Summary · Audible PDF pp. 68-78</div>

# Ch. 8 · Feature Importance

Marcos's First Law: backtesting is not a research tool — out-of-sample feature importance (MDA, SFI, PCA-orthogonal checks, and stacking) is.

<div class="tiles">
  <div class="tile"><b>Law 1</b><span>Snippet 8.1</span></div>
  <div class="tile"><b>3</b><span>FI families (MDI/MDA/SFI)</span></div>
  <div class="tile"><b>5</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §8.1–8.6 · Snippets 8.1–8.10 · Notebooks: <code>08_feature_importance</code> 🟡</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch07-cross-validation.html">← Ch. 7</a> · <b>Chapter 8 of 22</b> · <a href="ch09-hyperparameter-tuning.html">Ch. 9 →</a></div>

---

<div class="kicker">Ch. 8 · Core Theory & Equations · §8.1–8.6 · Snippets 8.1–8.10</div>

## MDI, MDA, SFI, PCA orthogonality & stacking

| Method | Scope | Formula / mechanism | Blind spot |
|---|---|---|---|
| **MDI (§8.3.1, 8.2)** | In-sample, trees only | Mean impurity drop ($\sum_j \text{MDI}_j = 1$, noise $\approx 1/N$) | High-cardinality bias; splits credit across copies; flags pure noise |
| **MDA (§8.3.2, 8.3)** | OOS purged CV | $\text{MDA}_j = \frac{s_0 - s_j}{s_{\max} - s_j}$ after permuting col $j$ | Correlated copies can drive *both* features near zero |
| **SFI (§8.4.1, 8.4)** | OOS purged CV | Fit classifier on each single feature alone | Immune to substitution, but misses **joint / hierarchical interactions** |
| **PCA + Weighted $\tau$ (§8.4.2, 8.5–6)** | Orthogonalised $P=ZW$ | `scipy.stats.weightedtau` between FI on $P$ and $\text{pcRank}^{-1}$ | Removes *linear* substitution; high $\tau$ (~0.81) corroborates non-overfit |

- **Parallelised vs. Stacked FI (§8.5):** vertically stacking standardised cross-instrument datasets $(\tilde X_i, y_i)$ pools statistical power and avoids cross-asset rank dampening.


---

<div class="kicker">Ch. 8 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 68-78</div>

## Substitution effects, masking & Marcos's First Law

> **Marcos's First Law (Snippet 8.1):** *"Backtesting is not a research tool. Feature importance is."* Running ~20 backtest trials already guarantees a 5% false positive.

- **Substitution effects (ML multicollinearity):** redundant copies dilute MDI and can make MDA assign near-zero importance to *both* true drivers.
- **MDI masking trap (§8.3.1):** always set `max_features = int(1)` so every predictor gets split opportunities, and replace exact `0`s with `np.nan` before averaging across trees (`0` means *not sampled*, not *unimportant*).
- **Post-AFML upgrade (`quantresearch.org`):** **Clustered Feature Importance** (MDA over correlated clusters) and **Causal Factor Investing** (guarding against collider/confounder bias).


---

<div class="kicker">Ch. 8 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 8)

**Selected AFML Chapter 8 Exercises:**
- **Ex 8.1–8.3:** Compare MDI, MDA, and SFI agreement on PCA-orthogonalised features $\dot X$, test substitution on the union $[X, \dot X]$, and drop top-ranked features to measure rank stability.
- **Ex 8.4 & 8.5:** Contrast parallelised vs. stacked FI across 10 subsets, and rerun MDI without `max_features = int(1)` to observe masking directly.

**Next build:** `notebooks/08_feature_importance.py` (`afml.importance`: MDI, MDA, SFI, PCA weighted-$\tau$ check).

- **YouTube:** [Causal Factor Investing (2026)](https://youtu.be/1J5GKfcedE0) · [Causality in Factor Investing (with Vincent…](https://youtu.be/NHQ0Q30fAP4) · [Can AI Help Discover Causality in Finance?…](https://youtu.be/OxvFM6oBTMA)
- **Slides:** [ORIE 5256 Lecture 4/10: Modelling](https://ssrn.com/abstract=3257420) · [Clustered Feature Importance (2020)](https://ssrn.com/abstract=3517595) · [Interpretable Machine Learning: Shapley…](https://ssrn.com/abstract=3637020)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch07-cross-validation.html">← Ch. 7</a> · <b>Chapter 8 of 22</b> · <a href="ch09-hyperparameter-tuning.html">Ch. 9 →</a></div>
