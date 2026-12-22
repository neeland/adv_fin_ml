---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 9 · Hyper-Parameter Tuning with Cross-Validation"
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
<div class="kicker">Part 2 · Modelling · Chapter 9 Summary · Audible PDF pp. 79-85</div>

# Ch. 9 · Hyper-Parameter Tuning with Cross-Validation

Tune hyperparameters strictly inside PurgedKFold using randomised log-uniform search, scoring with sample-weighted negative log-loss (or F1 for imbalanced meta-labels) — never raw accuracy.

<div class="tiles">
  <div class="tile"><b>LogU</b><span>scale-invariant prior</span></div>
  <div class="tile"><b>−L[Y,P]</b><span>calibrated scoring</span></div>
  <div class="tile"><b>6</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §9.1–9.4 · Snippets 9.1–9.4 · Notebooks: <code>09_hyperparameters</code> 🟡</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch08-feature-importance.html">← Ch. 8</a> · <b>Chapter 9 of 22</b> · <a href="ch10-bet-sizing.html">Ch. 10 →</a></div>

---

<div class="kicker">Ch. 9 · Core Theory & Equations · §9.1–9.4 · Snippets 9.1–9.4</div>

## Purged randomised search, log-uniform priors & log-loss

- **Purged tuning (`clfHyperFit`, Snippets 9.1, 9.3):** wrap `GridSearchCV` or `RandomizedSearchCV` around `PurgedKFold` (Ch. 7) with `sample_weight` and optional post-tuning bagging.
- **Log-Uniform distribution (§9.3.1, Snippet 9.4):** $x \sim \operatorname{LogUniform}(a, b) \iff \log x \sim U[\log a, \log b]$:
  $$F[x] = \frac{\log x - \log a}{\log b - \log a}, \qquad f[x] = \frac{1}{x \ln(b/a)} \quad (a \le x \le b).$$
- **Cross-entropy / negative log-loss (§9.4):**
  $$L[Y, P] = -\frac{1}{N}\sum_{n=0}^{N-1}\sum_{k=0}^{K-1} y_{n,k}\log p_{n,k}, \qquad \texttt{neg\_log\_loss} = -L[Y, P].$$
  Sample-weighted log-loss aligns directly with PnL ingredients: label = side, probability = bet size, sample weight = return magnitude.


---

<div class="kicker">Ch. 9 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 79-85</div>

## Uniform-grid traps, scoring pitfalls & sklearn workarounds

- **Why uniform sampling fails on scale parameters (§9.3.1):** drawing `C` or `gamma` from $U[0, 100]$ puts **99% of draws above 1**, starving $[0.01, 1]$ despite equal sensitivity across orders of magnitude.
- **Why accuracy misleads (§9.4):** accuracy ignores confidence — treating a disastrous 99%-confident miss identically to a 51% coin-flip miss.
- **Meta-labelling exception (§9.4):** under severe class imbalance, predicting all `0`s inflates both `accuracy` and `neg_log_loss` with zero recall → use `scoring='f1'` (noting $F_1$ depends on which label is positive).
- **Sklearn traps (§9.2–9.4):** `Pipeline.fit()` rejects bare `sample_weight` (fix: `MyPipeline`, Snippet 9.2); `cross_val_score` drops weights in `neg_log_loss` (issue `#9144` → use Ch. 7 `cvScore`). Count **every** tuning trial toward DSR!


---

<div class="kicker">Ch. 9 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 9)

**Selected AFML Chapter 9 Exercises:**
- **Ex 9.1 & 9.2:** Tune RBF SVC `(C, gamma)` on 10,000 synthetic rows via 10-fold $5\times 5$ grid search vs. 25-draw `logUniform(1e-2, 1e2)` randomised search under `neg_log_loss`.
- **Ex 9.3 & 9.4:** Compare in-sample Sharpe ratios from tuning with `neg_log_loss` versus `accuracy`.
- **Ex 9.5 & 9.6:** Why maximise $-L[Y, P]$ instead of $+L[Y, P]$, and when does accuracy fit a constant-bet-size strategy?

**Next build:** `notebooks/09_hyperparameters.py` (`log_uniform`, purged `RandomizedSearchCV`, calibration check).

- **Slides:** [ORIE 5256 Lecture 4/10: Modelling](https://ssrn.com/abstract=3257420) · [Overfitting: Causes and Solutions (2020)](https://ssrn.com/abstract=3544431)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch08-feature-importance.html">← Ch. 8</a> · <b>Chapter 9 of 22</b> · <a href="ch10-bet-sizing.html">Ch. 10 →</a></div>
