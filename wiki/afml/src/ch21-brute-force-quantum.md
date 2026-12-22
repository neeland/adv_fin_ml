---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 21 · Brute Force and Quantum Computers"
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
<div class="kicker">Part 5 · High-Performance Computing · Chapter 21 Summary · Audible PDF pp. 201-206</div>

# Ch. 21 · Brute Force and Quantum Computers

Multi-horizon portfolio trajectories with non-continuous transaction costs and time-varying forecasts are non-convex and NP-hard — integer enumeration solves small instances and maps directly onto quantum annealers.

<div class="tiles">
  <div class="tile"><b>7</b><span>book code snippets</span></div>
  <div class="tile"><b>|Ω|<sup>H</sup></b><span>trajectory space size</span></div>
  <div class="tile"><b>5</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §21.1–21.6 · Snippets 21.1–21.7 · Notebooks: Reference indexed (<code>book_index.yml</code>)</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch20-multiprocessing-vectorization.html">← Ch. 20</a> · <b>Chapter 21 of 22</b> · <a href="ch22-hpc-forecasting.html">Ch. 22 →</a></div>

---

<div class="kicker">Ch. 21 · Core Theory & Equations · §21.1–21.6 · Snippets 21.1–21.7</div>

## Dynamic multi-horizon Sharpe & pigeonhole enumeration

- **Global dynamic trajectory problem (§21.3–21.4):** over $H$ horizons with time-varying $(\mu_h, V_h)$ and non-continuous impact costs $\tau_h[\omega] = \sum_n c_{n,h}\sqrt{|\omega_{n,h} - \omega_{n,h-1}|}$:
  $$\max_{\omega \in \Phi}\; SR[\omega] = \frac{\sum_{h=1}^{H}\big(\omega_h'\mu_h - \tau_h[\omega]\big)}{\sqrt{\sum_{h=1}^{H}\omega_h' V_h \omega_h}}.$$
- **Why convex optimisers fail (§21.2–21.4):** three simultaneous violations — non-IID $(\mu_h, V_h)$, non-continuous path-dependent $\tau_h[\omega]$, and non-convex global Sharpe ratio.
- **Integer discretisation (§21.5, Snippets 21.1–21.3):** ordered allocations $x_1 + \dots + x_N = K$ give $|p_{K,N}| = \binom{K+N-1}{N-1}$ pigeonhole compositions (`pigeonHole`), signed across $\{-1,1\}^N$ into static set $\Omega$, and chained over $H$ horizons into $|\Phi| = |\Omega|^H$ trajectories (`dynOpt`) — zero matrix inversion!


---

<div class="kicker">Ch. 21 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 201-206</div>

## Myopic static trap, NP-hardness & quantum superposition

- **Static myopic trap (§21.6, Snippets 21.4–21.7):** chaining local static Markowitz optima (`statOpt`) ignores cross-horizon turnover drag and underperforms the global dynamic trajectory (`dynOpt`).
- **Combinatorial explosion (§21.2, §21.5):** $|\Phi| = |\Omega|^H$ scales like the Travelling Salesman Problem — digital computers must inspect trajectories sequentially.
- **Quantum computing connection (§21.1–21.2):** qubits exploit linear superposition to represent combinatorial trajectory spaces simultaneously, motivating **Rosenberg et al. (2016)** solving dynamic trading trajectories on a **quantum annealer** without Garleanu & Pedersen's (2012) IID Gaussian assumptions.
- **Link to Ch. 16:** `rndMatWithRank` (Snippet 21.4) also demonstrates how rank-deficient covariance matrices drive Markowitz's curse.


---

<div class="kicker">Ch. 21 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 21)

**Selected AFML Chapter 21 Exercises:**
- **Ex 21.1:** Prove the ordered composition count $|p_{K,N}| = \binom{K+N-1}{N-1}$ via a pigeonhole / stars-and-bars argument.
- **Ex 21.2:** Generate fixed-rank random matrices (`rank = 1, 5, 10` on $1000 \times 10$) to inspect covariance eigenvalues and connect rank deficiency to Ch. 16.
- **Ex 21.3–21.5:** Benchmark `size=3` vs. `size=4`, estimate the largest problem solvable in 1 year after Ch. 20 parallelisation, and identify the (unrealistic) conditions where static myopic equals global dynamic optimality.

- **YouTube:** [Financial Quantum Computing (Exponential…](https://youtu.be/kU7vk9jmQC8)
- **Slides:** [ORIE 5256 Lecture 9/10: High-Performance…](https://ssrn.com/abstract=3270316)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch20-multiprocessing-vectorization.html">← Ch. 20</a> · <b>Chapter 21 of 22</b> · <a href="ch22-hpc-forecasting.html">Ch. 22 →</a></div>
