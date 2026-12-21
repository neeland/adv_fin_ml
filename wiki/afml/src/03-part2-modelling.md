---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Wiki · 3 · Part 2: Modelling (Ch. 6–9)"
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
<div class="kicker">adv_fin_ml · learning wiki · 3 of 6</div>

# Part 2 · Modelling

**Chapters 6–9** · Correlated Ensembles, Purged K-Fold CV, Feature Importance (and Causal Factor Investing), and Leakage-Safe Hyper-Parameter Tuning.

<div class="note">Notebooks: <code>06_ensembles</code> · <code>07_purged_cv</code> · Planned: <code>08_feature_importance</code> · <code>09_hyperparameters</code></div>

---

<div class="kicker">Chapter 6 · Ensemble Methods · Audible PDF pp. 56–61</div>

## Why default random forests lie on overlapping labels

For $N$ bagged learners with variance $\bar\sigma^2$ and average pairwise correlation $\bar\rho$:

$$\mathbb{V}\!\left[\frac{1}{N}\sum_{i=1}^{N} \varphi_i\right] = \bar\sigma^2\!\left(\bar\rho + \frac{1 - \bar\rho}{N}\right) \xrightarrow{N\to\infty} \bar\rho\,\bar\sigma^2$$

| Failure mode | Mechanism | AFML Chapter 6 fix (`06_ensembles`, Snippet 6.2) |
|---|---|---|
| **Variance floor** | Overlapping labels make bags near-duplicates ($\bar\rho \to 1$) | Set `max_samples = u_bar` and `max_features = 1` |
| **OOB inflation** | Out-of-bag rows share return spans with in-bag neighbours | Never trust default OOB; validate with `PurgedKFold` |
| **Boosting overfit** | Boosting chases mislabelled noisy outliers | Prefer regularised bagging (`min_weight_fraction_leaf ≥ 0.05`) |

---

<div class="kicker">Chapter 7 · Cross-Validation in Finance · Audible PDF pp. 62–67</div>

## Never shuffle — purge overlaps and embargo trailing windows

<div class="cols"><div>

**Two-part boundary guard (`07_purged_cv`, Snippets 7.1–7.3):**
1. **Purge:** drop training label $j$ whenever $[t_{j,0}, t_{j,1}] \cap [t_{\text{lo}}, t_{\text{hi}}] \neq \emptyset$.
2. **Embargo:** drop training labels starting within fraction $h$ *after* each test fold to absorb trailing-feature look-backs.

</div><div>

**Sklearn bug caught in AFML Sec. 7.5 (Snippet 7.4):**
- `sklearn.model_selection.cross_val_score` passes `sample_weight` to `.fit()`, **not** to the test-fold scorer!
- `afml.cv.cv_score` weights both training and evaluation (`neg_log_loss` / `accuracy`).

</div></div>

> **Key takeaway (`07_purged_cv`):** Shuffled $k$-fold invents huge fake accuracy on 50-bar overlapping labels; chronological splits kill most of it, and purging + embargo makes the test defensible.

---

<div class="kicker">Chapters 8–9 · Feature Importance & Tuning · Audible PDF pp. 68–85</div>

## Marcos's First Law, substitution effects, and causality

| Method | Scope | Strength | Blind spot |
|---|---|---|---|
| **MDI** (Snippet 8.2) | In-sample tree splits | Fast, built-in | Biased to high-cardinality features; **splits importance** across correlated copies |
| **MDA** (Snippet 8.3) | Out-of-sample purged CV | Measures real generalisation drop | Still diluted by **substitution effects** unless clustered |
| **SFI** (Snippet 8.4) | Single-feature OOS | Immune to substitution | Misses feature interactions |
| **Clustered FI / Causal** | Post-AFML (`quantresearch.org`) | Groups collinear copies; guards against **collider/confounder bias** | Requires explicit causal graph (López de Prado & Zoonekynd, JPM 2026) |

- **Chapter 9 tuning (Snippets 9.1–9.4):** wrap `PurgedKFold` in `RandomizedSearchCV` with **log-uniform priors**, optimise **`neg_log_loss`** (calibrated probabilities, not thresholded accuracy), and count every trial toward DSR!
