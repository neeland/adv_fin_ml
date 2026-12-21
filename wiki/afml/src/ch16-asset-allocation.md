---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 16 · Machine Learning Asset Allocation"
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
<div class="kicker">Part 3 · Backtesting · Chapter 16 Summary · Audible PDF pp. 136-150</div>

# Ch. 16 · Machine Learning Asset Allocation

Inverting noisy, correlated covariance matrices triggers Markowitz's curse; Hierarchical Risk Parity (HRP) allocates via tree clustering, quasi-diagonalisation, and recursive bisection — with zero matrix inversion.

<div class="tiles">
  <div class="tile"><b>3</b><span>HRP stages (16.1–16.3)</span></div>
  <div class="tile"><b>+31.3%</b><span>HRP OOS Sharpe vs CLA</span></div>
  <div class="tile"><b>5</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §16.1–16.8 · App. 16.A · Snippets 16.1–16.5 · Notebooks: <code>16_hrp</code> 🟡</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch15-strategy-risk.html">← Ch. 15</a> · <b>Chapter 16 of 22</b> · <a href="ch17-structural-breaks.html">Ch. 17 →</a></div>

---

<div class="kicker">Ch. 16 · Core Theory & Equations · §16.1–16.8 · App. 16.A · Snippets 16.1–16.5</div>

## Markowitz's curse & the 3-stage HRP algorithm

- **Markowitz's curse (§16.3):** adding correlated assets spikes covariance condition number $\kappa = |\lambda_{\max}/\lambda_{\min}|$ and explodes inversion errors; estimating non-singular $V$ requires $\ge \frac{1}{2}N(N+1)$ IID obs. A tree replaces $\frac{1}{2}N(N-1)$ edges with $N - 1$.
- **Stage 1 — Tree Clustering (§16.4.1, Snippet 16.1):** metric $d_{i,j} = \sqrt{\tfrac{1}{2}(1 - \rho_{i,j})}$, matrix distance $\tilde d_{i,j} = \sqrt{\sum_n (d_{n,i} - d_{n,j})^2}$, single-linkage clustering.
- **Stage 2 — Quasi-Diagonalisation (§16.4.2, Snippet 16.2):** reorder rows/cols of $V$ along dendrogram leaves so large covariances hug the diagonal (no basis change).
- **Stage 3 — Recursive Bisection (§16.4.3, Snippet 16.3):** split ordered subset $L_i = L_i^{(1)} \cup L_i^{(2)}$, compute bottom-up IVP cluster variances $\tilde V_i^{(j)}$, and rescale weights by $\alpha_i = 1 - \frac{\tilde V_i^{(1)}}{\tilde V_i^{(1)} + \tilde V_i^{(2)}}$.


---

<div class="kicker">Ch. 16 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 136-150</div>

## OOS Monte Carlo proof & post-AFML upgrades

- **CLA's three failures (§16.2, Table 16.1):** extreme concentration (92.7% in top-5 holdings, 3 zero weights even at modest $\kappa = 150.9$), high turnover, and poor OOS variance.
- **AFML 10,000-run Monte Carlo (§16.6, Snippets 16.4–16.5):**
  - **HRP:** $\sigma^2 = \mathbf{0.0671}$ (lowest variance, works even on singular $V$!)
  - **IVP:** $\sigma^2 = 0.0928$ (`+38.2%` higher variance — ignores correlations during systemic shocks)
  - **CLA:** $\sigma^2 = 0.1157$ (`+72.5%` higher variance — even though min-variance is CLA's own objective!)
- **2019–2025 `quantresearch.org` upgrades:** **NCO** (Nested Clustered Optimization, `skfolio`/`Riskfolio-Lib`) and analytical variance proof (Antonov, Lipton & López de Prado, *Risk* 2025).


---

<div class="kicker">Ch. 16 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 16)

**Selected AFML Chapter 16 Exercises:**
- **Ex 16.1 & 16.2:** Downsample strategy PnL streams to bet frequency and compare HRP, CLA, and IVP weights on a multi-coin Binance perpetual basket.
- **Ex 16.3:** Randomly perturb eigenvalues $\tilde\Lambda_{n,n} = \Lambda_{n,n}\varepsilon_n$ ($\varepsilon_n \sim U[0,1]$) to test allocator weight stability.
- **Ex 16.4 & 16.5:** Extend HRP to dollar-neutral portfolios ($\sum w_n = 0, |w_n| \le 1$) and incorporate expected-return views.

**Next build:** `notebooks/16_hrp.py` (benchmarked against `quantresearch.org/HRP.py.txt` and `skfolio`).

- **YouTube:** [Beyond Markowitz: HRP, NCO and MCOS (2026)](https://youtu.be/M5slyq7w9mw) · [Machine Learning for Portfolio Construction…](https://youtu.be/Dor6umkfBt8) · [Machine Learning for Asset Managers (2020…](https://youtu.be/EufRYULIkvA)
- **Slides:** [ORIE 5256 Lecture 7/10: Machine Learning…](https://ssrn.com/abstract=3266136) · [Machine Learning Asset Allocation: NCO…](https://ssrn.com/abstract=3469964)
- **Code:** [HRP.py.txt (Hierarchical Risk Parity)](https://quantresearch.org/HRP.py.txt) · [HRP_MC.py.txt (HRP vs CLA Monte Carlo)](https://quantresearch.org/HRP_MC.py.txt) · [CLA.py.txt (Critical Line Algorithm)](https://quantresearch.org/CLA.py.txt)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch15-strategy-risk.html">← Ch. 15</a> · <b>Chapter 16 of 22</b> · <a href="ch17-structural-breaks.html">Ch. 17 →</a></div>
