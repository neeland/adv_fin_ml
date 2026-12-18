---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 4 · Sample Weights"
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
<div class="kicker">Part 1 · Data Analysis · Chapter 4 Summary · Audible PDF pp. 35-45</div>

# Ch. 4 · Sample Weights

Overlapping financial labels violate IID assumptions; weight by uniqueness and return attribution, decay by cumulative uniqueness, and sample with sequential bootstrap.

<div class="tiles">
  <div class="tile"><b>11</b><span>book code snippets</span></div>
  <div class="tile"><b>0.6→0.7</b><span>AFML MC uniqueness lift</span></div>
  <div class="tile"><b>7</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §4.1–4.8 · Snippets 4.1–4.11 · Notebooks: <code>04_sample_weights</code> · <code>04x_overlapping_returns</code> ✅</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch03-labeling.html">← Ch. 3</a> · <b>Chapter 4 of 22</b> · <a href="ch05-fractional-differentiation.html">Ch. 5 →</a></div>

---

<div class="kicker">Ch. 4 · Core Theory & Equations · §4.1–4.8 · Snippets 4.1–4.11</div>

## Concurrency, uniqueness, sequential bootstrap & decay

* **Concurrency & average uniqueness (§4.3–4.4, Snippets 4.1–4.2):** with indicator $\mathbf{1}_{t,i} \in \{0,1\}$,
  $$c_t = \sum_{i=1}^I \mathbf{1}_{t,i}, \qquad \bar u_i = \frac{1}{T_i}\sum_{t=t_{i,0}}^{t_{i,1}} \frac{1}{c_t} \in (0, 1].$$
* **Sequential bootstrap (§4.5, Snippets 4.3–4.5):** update draw probability $\delta_j^{(m)} \propto \bar u_j^{(m)}$ dynamically against already-drawn labels $\varphi^{(m-1)}$ to avoid oversampling overlaps (under $K \ll I$ blocks, standard bootstrap hits $(1 - e^{-I/K})K$).
* **Return attribution (§4.6, Snippet 4.10):** $\tilde w_i = |\sum_t r_{t-1,t}/c_t|$, normalised to $\sum w_i = I$.
* **Time decay (§4.7, Snippet 4.11):** linear $d[x] = \max\{0, a+bx\}$ over **cumulative uniqueness** $x \in (0, \sum \bar u_i]$; setting $c \in (-1, 0)$ zeroes the oldest $|c|$ share of unique info.


---

<div class="kicker">Ch. 4 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 35-45</div>

## Pitfalls & 31-month overlap inflation (`04x`)

* **Safe `t1` usage (§4.4):** using `t1` in training weights is *not* look-ahead leakage (never used as features or at test time). **Neutral-label trap (§4.6):** return attribution breaks on `0` labels; drop them. Watch `sklearn` issue `#4324` on class weights (§4.8).

<svg viewBox="0 0 860 280" width="860" height="280" xmlns="http://www.w3.org/2000/svg" role="img"><text x="240" y="22" font-size="16" font-weight="700" fill="#191919">04x · 5% test false-alarm rate on shuffled noise at look-back L = 48</text><line x1="298.2" y1="32" x2="298.2" y2="248" stroke="#333" stroke-width="1.5" stroke-dasharray="4,3"/><text x="298.2" y="270" text-anchor="middle" font-size="13" fill="#666">0</text><text x="228" y="78.0" text-anchor="end" font-size="15" fill="#191919">Overlapping (step=1)</text><rect x="298.2" y="60.0" width="406.9" height="26.0" rx="4" fill="#dc3c3d" opacity="0.82"/><line x1="695.2" y1="73.0" x2="713.8" y2="73.0" stroke="#191919" stroke-width="2"/><line x1="695.2" y1="68.0" x2="695.2" y2="78.0" stroke="#191919" stroke-width="2"/><line x1="713.8" y1="68.0" x2="713.8" y2="78.0" stroke="#191919" stroke-width="2"/><text x="721.8" y="78.0" font-size="14" font-weight="600" fill="#191919">73.9%</text><text x="228" y="148.0" text-anchor="end" font-size="15" fill="#191919">Disjoint (step=48)</text><rect x="298.2" y="130.0" width="24.7" height="26.0" rx="4" fill="#006c10" opacity="0.82"/><line x1="319.6" y1="143.0" x2="326.5" y2="143.0" stroke="#191919" stroke-width="2"/><line x1="319.6" y1="138.0" x2="319.6" y2="148.0" stroke="#191919" stroke-width="2"/><line x1="326.5" y1="138.0" x2="326.5" y2="148.0" stroke="#191919" stroke-width="2"/><text x="334.5" y="148.0" font-size="14" font-weight="600" fill="#191919">4.48%</text><text x="228" y="218.0" text-anchor="end" font-size="15" fill="#191919">Uniqueness (t / √48)</text><rect x="298.2" y="200.0" width="9.9" height="26.0" rx="4" fill="#257de0" opacity="0.82"/><line x1="305.4" y1="213.0" x2="310.5" y2="213.0" stroke="#191919" stroke-width="2"/><line x1="305.4" y1="208.0" x2="305.4" y2="218.0" stroke="#191919" stroke-width="2"/><line x1="310.5" y1="208.0" x2="310.5" y2="218.0" stroke="#191919" stroke-width="2"/><text x="318.5" y="218.0" font-size="14" font-weight="600" fill="#191919">1.81%</text></svg>

**Panel verdict (`04x`):** `ch04-overlap-inflates-momentum` <span class="pill pill-ok">supported</span> — at $L=48$, real mean $|t|$ collapses from `3.65 [2.72, 4.52]` to `0.77 [0.57, 0.95]` (`|t| > 1.96` drops `61% → 6%`).


---

<div class="kicker">Ch. 4 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 4)

**Selected AFML Chapter 4 Exercises:**
* **Ex 4.1 & 4.2:** Plot bar concurrency $c_t$ against EWM return volatility and measure the AR(1) serial correlation of average uniqueness $\bar u_i$.
* **Ex 4.3–4.5:** Compare RF OOB vs. unshuffled CV on low-uniqueness data, implement exponential time decay over cumulative uniqueness, and test balanced class weights on imbalanced meta-labels.
* **Ex 4.6 & 4.7:** Compute exact draw-3 sequential bootstrap probabilities $\delta^{(3)}$ by hand on the §4.5.3 toy matrix.

**Action loop:** run `04_sample_weights` and `04x_overlapping_returns` → implement `num_concurrent`, `average_uniqueness`, `sequential_bootstrap`.

* **Slides:** [ORIE 5256 Lecture 3/10: Data Analysis](https://ssrn.com/abstract=3257419)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch03-labeling.html">← Ch. 3</a> · <b>Chapter 4 of 22</b> · <a href="ch05-fractional-differentiation.html">Ch. 5 →</a></div>
