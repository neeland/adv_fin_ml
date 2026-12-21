---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 20 · Multiprocessing and Vectorization"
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
<div class="kicker">Part 5 · High-Performance Computing · Chapter 20 Summary · Audible PDF pp. 187-200</div>

# Ch. 20 · Multiprocessing and Vectorization

Vectorise first in C/NumPy, defeat Python's GIL via multiprocessing over atoms and molecules, balance O(N²) loops with nested triangular partitions, and reduce large outputs on the fly.

<div class="tiles">
  <div class="tile"><b>14</b><span>book code snippets</span></div>
  <div class="tile"><b>3</b><span>parallelism levels</span></div>
  <div class="tile"><b>6</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §20.1–20.6 · Snippets 20.1–20.14 · Notebooks: <code>scripts/sweep.py</code> + <code>src/afml/</code> ✅</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch19-microstructural-features.html">← Ch. 19</a> · <b>Chapter 20 of 22</b> · <a href="ch21-brute-force-quantum.html">Ch. 21 →</a></div>

---

<div class="kicker">Ch. 20 · Core Theory & Equations · §20.1–20.6 · Snippets 20.1–20.14</div>

## Atoms, molecules, `nestedParts` & streaming reduction

- **Three parallelism levels (§20.2–20.3):** (1) vectorised C/NumPy array ops (Snippets 20.1–20.2), (2) multi-core `multiprocessing` (defeating Python's GIL, which caps multithreading at 1 core), (3) multi-node HPC (Ch. 22).
- **Atoms & molecules (§20.4):** *atoms* = indivisible tasks; *molecules* = batches dispatched asynchronously via `mpPandasObj` (Snippets 20.7–20.10). Use `linParts` (Snippet 20.5) for equal-cost work.
- **Nested triangular partitions (`nestedParts`, §20.4.2, Snippet 20.6):** for $O(N^2)$ lower-triangular loops (SADF, covariance), equal-work row boundaries solve $\frac{r_m(r_m+1)}{2} - \frac{r_{m-1}(r_{m-1}+1)}{2} = \frac{N(N+1)}{2M}$:
  $$r_m = \frac{-1 + \sqrt{1 + 4\left(r_{m-1}^2 + r_{m-1} + \dfrac{N(N+1)}{M}\right)}}{2}.$$
- **On-the-fly reduction (`processJobsRedux`, Snippets 20.12–20.14):** stream-reduce worker outputs (e.g., out-of-core PCA $P_M = \sum_b Z_b W_{b,M}$) so RAM never overflows.


---

<div class="kicker">Ch. 20 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 187-200</div>

## Stragglers, Heisenbugs & pickle hooks

- **Straggler imbalance (§20.4.2):** linear row splits on triangular tasks leave early cores idle while the last core runs alone; fix with `nestedParts` and `mpBatches > 1` (smaller molecules, front-loading heavy tasks).
- **Heisenbugs (§20.5 Note 1):** concurrency bugs change behaviour under a debugger → always validate logic with `numThreads = 1` (`processJobs_`, Snippet 20.8) before fanning out.
- **Unpicklable bound methods (§20.5.4, Snippet 20.11):** register custom `copyreg` pickle/unpickle hooks so Python `multiprocessing` can ship class methods.
- **Repo mapping:** `bars.dollar_bars` and `experiments.momentum_tstat` vectorise first with NumPy `cumsum`; 31-month sweeps fan out as symbol-month molecules via `scripts/sweep.py` + `gpu-swarm`.


---

<div class="kicker">Ch. 20 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 20)

**Selected AFML Chapter 20 Exercises:**
- **Ex 20.1 & 20.2:** Benchmark un-vectorised vs. vectorised Cartesian products (`Snippets 20.1–20.2`) with `timeit` and list AFML algorithms that benefit directly.
- **Ex 20.3 & 20.4:** Modify double-barrier search (`Snippet 20.4`) to use two-nested triangular molecules and benchmark speedups.
- **Ex 20.5 & 20.6:** Refactor barrier search with `mpPandasObj` and extend `mpPandasObj` for `upperTriang=True` partitions.

**Repo practice:** vectorise `afml.weights.sequential_bootstrap` (exercise in `04_sample_weights`) and inspect `scripts/sweep.py`.

- **Slides:** [ORIE 5256 Lecture 9/10: High-Performance…](https://ssrn.com/abstract=3270316)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch19-microstructural-features.html">← Ch. 19</a> · <b>Chapter 20 of 22</b> · <a href="ch21-brute-force-quantum.html">Ch. 21 →</a></div>
