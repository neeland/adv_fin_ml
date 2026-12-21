---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 6 · Ensemble Methods"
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
<div class="kicker">Part 2 · Modelling · Chapter 6 Summary · Audible PDF pp. 56-61</div>

# Ch. 6 · Ensemble Methods

Overlapping financial labels correlate trees and inflate random-forest OOB accuracy; cap bag draws to average uniqueness, enforce split diversity, and favour bagging over boosting.

<div class="tiles">
  <div class="tile"><b>3</b><span>error sources (§6.2)</span></div>
  <div class="tile"><b>5</b><span>RF remedies (§6.4)</span></div>
  <div class="tile"><b>5</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §6.1–6.7 · Snippets 6.1–6.2 · Notebooks: <code>06_ensembles</code> ✅</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch05-fractional-differentiation.html">← Ch. 5</a> · <b>Chapter 6 of 22</b> · <a href="ch07-cross-validation.html">Ch. 7 →</a></div>

---

<div class="kicker">Ch. 6 · Core Theory & Equations · §6.1–6.7 · Snippets 6.1–6.2</div>

## Bias–variance, correlated bagging & Condorcet accuracy

- **Error decomposition (§6.2):** $\mathbb{E}[(y - \hat f)^2] = \text{Bias}^2 + \text{Variance} + \sigma_\varepsilon^2$.
- **Variance floor under overlap (§6.3.1, Fig. 6.1):** for $N$ bagged learners with variance $\bar\sigma^2$ and average pairwise correlation $\bar\rho$:
  $$\mathbb{V}\!\left[\frac{1}{N}\sum_{i=1}^{N}\varphi_i\right] = \bar\sigma^2\!\left(\bar\rho + \frac{1 - \bar\rho}{N}\right) \xrightarrow{N\to\infty} \bar\rho\,\bar\sigma^2.$$
- **Condorcet Jury Theorem (§6.3.2, Snippet 6.1):** for $N$ independent $k$-class classifiers of accuracy $p$,
  $$\mathbb{P}\!\left[X > \frac{N}{k}\right] = 1 - \sum_{i=0}^{\lfloor N/k \rfloor}\binom{N}{i}p^i(1-p)^{N-i}.$$
  Ensemble accuracy beats $p$ whenever $p > 1/k$ and $N > p(1-p)(p-1/k)^{-2}$; bagging cures **variance**, never bias ($p < 1/k$).


---

<div class="kicker">Ch. 6 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 56-61</div>

## OOB inflation, 5 RF fixes & bagging vs. boosting

- **Two overlap failures (§6.3.3):** overlapping rows push $\bar\rho \to 1$ (killing variance reduction) and leak across in-bag / out-of-bag sets (**inflating OOB accuracy**). Also watch `sklearn` issue `#8933` on non-sequential OOB labels.
- **Five RF fixes (§6.4, Snippet 6.2):** (1) reduce `max_features`; (2) early stop via `min_weight_fraction_leaf = 0.05`; (3) `BaggingClassifier(DecisionTreeClassifier)` with `max_samples = u_bar`; (4) `BaggingClassifier(RF(n_estimators=1, bootstrap=False))` with `max_samples = u_bar`; (5) Ch. 4 sequential bootstrap + **PCA feature rotation** for shallower axis-aligned splits.
- **Bagging vs. boosting (§6.5–6.6):** boosting chases noisy financial outliers into overfitting; finance's low SNR favours parallel **bagging** — which also scales $O(n^3)$ learners like SVMs (§6.7).

> **Repo check (`06_ensembles`):** On 50-bar overlapping DOGE labels, default RF OOB accuracy overshoots purged CV dramatically; `max_samples = u_bar` + leaf regularisation collapses the gap.


---

<div class="kicker">Ch. 6 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 6)

**Selected AFML Chapter 6 Exercises:**
- **Ex 6.1 & 6.2:** Why does bagging sample *with* replacement, and on low-uniqueness labels does bagging overfit or merely lose effectiveness?
- **Ex 6.3 & 6.4:** Configure `BaggingClassifier` to replicate a Random Forest (Snippet 6.2) and analyse how tree count interacts with feature count and sample size.
- **Ex 6.5:** Compare default RF OOB accuracy directly against shuffled stratified $k$-fold CV (`07_purged_cv`).

**Action loop:** run `notebooks/06_ensembles.ipynb` → measure tree correlation $\bar\rho$ and compare boosting (`HistGradientBoostingClassifier`).

- **YouTube:** [Robust Cross-Section Studies in the…](https://youtu.be/vCsGzS9k0HI) · [Three Quant Lessons from COVID-19 (2020)](https://youtu.be/zQ_rL6DjWEU)
- **Slides:** [ORIE 5256 Lecture 4/10: Modelling](https://ssrn.com/abstract=3257420) · [Three Machine Learning Solutions to the…](https://ssrn.com/abstract=3588594)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch05-fractional-differentiation.html">← Ch. 5</a> · <b>Chapter 6 of 22</b> · <a href="ch07-cross-validation.html">Ch. 7 →</a></div>
