---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 7 · Cross-Validation in Finance"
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
<div class="kicker">Part 2 · Modelling · Chapter 7 Summary · Audible PDF pp. 62-67</div>

# Ch. 7 · Cross-Validation in Finance

Shuffled k-fold CV leaks overlapping labels across train and test; purge overlapping spans, apply an asymmetric post-test embargo, and fix sklearn's sample-weight scoring bug.

<div class="tiles">
  <div class="tile"><b>2</b><span>CV failure modes (§7.3)</span></div>
  <div class="tile"><b>2</b><span>sklearn bugs (§7.5)</span></div>
  <div class="tile"><b>5</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §7.1–7.5 · Snippets 7.1–7.4 · Notebooks: <code>07_purged_cv</code> ✅</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch06-ensemble-methods.html">← Ch. 6</a> · <b>Chapter 7 of 22</b> · <a href="ch08-feature-importance.html">Ch. 8 →</a></div>

---

<div class="kicker">Ch. 7 · Core Theory & Equations · §7.1–7.5 · Snippets 7.1–7.4</div>

## Purging, asymmetric embargo & `PurgedKFold`

- **Two ways financial CV fails (§7.3):** (1) *train/test leakage* when features and labels are **jointly** overlapping ($X_i \approx X_j$ AND $Y_i \approx Y_j$ — overlapping features alone do not leak if $Y$ is independent); (2) *repeated test reuse* causing selection bias (Ch. 11–14).
- **Purge condition (§7.4.1, Snippet 7.1):** for test fold spanning $[t_{\text{lo}}, t_{\text{hi}}]$, drop every training row $j$ with overlapping span:
  $$[t_{j,0}, t_{j,1}] \cap [t_{\text{lo}}, t_{\text{hi}}] \neq \emptyset \;\Longleftrightarrow\; (t_{j,0} \le t_{\text{hi}}) \land (t_{j,1} \ge t_{\text{lo}}).$$
- **Post-test embargo (§7.4.2, Snippet 7.2):** drop training rows in $[t_{\text{hi}}, t_{\text{hi}} + h]$ (typically $h \approx 0.01 T$). **Asymmetric:** never needed *before* the test fold because pre-test rows ending before $t_{\text{lo}}$ use zero test data.


---

<div class="kicker">Ch. 7 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 62-67</div>

## The $k 	o T$ diagnostic & two sklearn bugs (§7.5)

- **$k \to T$ leakage diagnostic (§7.4.1–7.4.2):** if leakage remains, CV accuracy keeps climbing as $k \to T$ (more leaky fold edges); under valid purging + embargo, score rises with $k$ then **plateaus** past $k^*$.
- **Two scikit-learn bugs (AFML §7.5, Snippet 7.4 `cvScore`):**
  1. `scikit-learn/issues/9144`: `cross_val_score` forwards `sample_weight` to `.fit()` but silently **drops** it when calling the test-fold metric (`log_loss`, `accuracy_score`).
  2. `scikit-learn/issues/6231`: `log_loss` breaks whenever a test fold omits a class unless `labels=clf.classes_` is passed explicitly.
- **Dual defence (§7.3):** pair `PurgedKFold` with regularisation (`max_samples = u_bar`) so models cannot exploit residual boundary correlations.

> **Repo check (`07_purged_cv`):** On identical 50-bar DOGE labels, shuffled 5-fold CV invents a huge accuracy illusion; chronological splits remove most of it and purging + 2% embargo closes the boundaries.


---

<div class="kicker">Ch. 7 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 7)

**Selected AFML Chapter 7 Exercises:**
- **Ex 7.1–7.3:** Explain why shuffling works on i.i.d. data yet breaks financial CV, and compare 10-fold shuffled, unshuffled, and purged + 1% embargo CV on the same Ch. 3 dataset.
- **Ex 7.4 & 7.5:** Identify the second CV failure mode (selection bias) and explain why running 1,000 configurations breaks even a 3-way train/validation/test split (`11x`, `14x`).

**Action loop:** run `notebooks/07_purged_cv.ipynb` → implement `PurgedKFold.split` → run the $k \to T$ sweep.

- **Slides:** [ORIE 5256 Lecture 4/10: Modelling](https://ssrn.com/abstract=3257420) · [Overfitting: Causes and Solutions (2020)](https://ssrn.com/abstract=3544431)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch06-ensemble-methods.html">← Ch. 6</a> · <b>Chapter 7 of 22</b> · <a href="ch08-feature-importance.html">Ch. 8 →</a></div>
