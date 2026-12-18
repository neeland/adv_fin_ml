---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Wiki · 4 · Part 3: Backtesting & Allocation (Ch. 10–16)"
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
<div class="kicker">adv_fin_ml · learning wiki · 4 of 6</div>

# Part 3 · Backtesting & Allocation

**Chapters 10–16** · Bet Sizing, Backtest Overfitting, CPCV/PBO, Synthetic OU Rules, the 2026 Sharpe Inference Standard, Strategy Risk, and HRP/NCO.

<div class="note">Frontier notebooks: <code>11x_leaky_oracle</code> · <code>14x_sharpe_inference</code> · Official scripts: <code>PSR.py</code>, <code>DSR.py</code>, <code>CSCV_1.py</code>, <code>OTR.py</code>, <code>HRP.py</code></div>

---

<div class="kicker">Chapters 10–13 · Bet Sizing, Seven Sins, CPCV & Synthetic Data · PDF pp. 86–119</div>

## Three ways to backtest — and how selection bias breaks them

| Backtest paradigm | Method | Core limitation |
|---|---|---|
| **Walk-forward** | Single historical chronological path | Tests only 1 realised path; easily overfit via repeated trials |
| **Resampling / CPCV** (Ch. 12) | Combinatorial Purged CV across $\binom{N}{k}$ splits | Generates full Sharpe distribution & **PBO** (`CSCV_1.py`) |
| **Synthetic Monte Carlo** (Ch. 13) | Calibrate discrete OU process; find **OTR** mesh (`OTR.py`) | No historical peeking, but inherits model-specification assumptions |

* **Chapter 10 Bet Sizing (Snippets 10.1–10.4):** map calibrated probability $p \to z = (p - 1/K)/\sqrt{p(1-p)} \to m = 2\Phi(z) - 1$, average concurrent active bets, and discretise size steps to suppress turnover.
* **Chapter 11 & Bailey et al. (2014) MinBTL (`stats.min_btl`):** AFML §11.2 catalogues the Seven Sins & §11.6 derives CSCV/PBO; `min_btl` (from `quantresearch.org`) shows track-record length must grow faster than $\ln N$ trials.

---

<div class="kicker">Chapters 11–12 & 14 · Frontier 11x · Gençay (2026)</div>

## Overfitting tests do NOT catch look-ahead leakage

DSR and PBO guard against **searching too many random trials** — never against **bugs in the code** (`delay=0`, one missing `.shift(1)`).

<svg viewBox="0 0 860 280" width="860" height="280" xmlns="http://www.w3.org/2000/svg" role="img"><text x="240" y="22" font-size="16" font-weight="700" fill="#191919">11x · DSR &amp; PBO across 31 symbol-months (leaky delay=0 passes 31/31!)</text><line x1="298.2" y1="32" x2="298.2" y2="248" stroke="#333" stroke-width="1.5" stroke-dasharray="4,3"/><text x="298.2" y="270" text-anchor="middle" font-size="13" fill="#666">0</text><text x="228" y="69.2" text-anchor="end" font-size="15" fill="#191919">Honest winner (DSR)</text><rect x="298.2" y="51.2" width="8.1" height="26.0" rx="4" fill="#257de0" opacity="0.82"/><line x1="301.8" y1="64.2" x2="312.2" y2="64.2" stroke="#191919" stroke-width="2"/><line x1="301.8" y1="59.2" x2="301.8" y2="69.2" stroke="#191919" stroke-width="2"/><line x1="312.2" y1="59.2" x2="312.2" y2="69.2" stroke="#191919" stroke-width="2"/><text x="320.2" y="69.2" font-size="14" font-weight="600" fill="#191919">0.0196</text><text x="228" y="121.8" text-anchor="end" font-size="15" fill="#191919">Gross winner (DSR)</text><rect x="298.2" y="103.8" width="168.7" height="26.0" rx="4" fill="#e67e22" opacity="0.82"/><line x1="450.7" y1="116.8" x2="484.0" y2="116.8" stroke="#191919" stroke-width="2"/><line x1="450.7" y1="111.8" x2="450.7" y2="121.8" stroke="#191919" stroke-width="2"/><line x1="484.0" y1="111.8" x2="484.0" y2="121.8" stroke="#191919" stroke-width="2"/><text x="492.0" y="121.8" font-size="14" font-weight="600" fill="#191919">0.406</text><text x="228" y="174.2" text-anchor="end" font-size="15" fill="#191919">Leaky oracle (DSR)</text><rect x="298.2" y="156.2" width="415.6" height="26.0" rx="4" fill="#dc3c3d" opacity="0.82"/><line x1="713.8" y1="169.2" x2="713.8" y2="169.2" stroke="#191919" stroke-width="2"/><line x1="713.8" y1="164.2" x2="713.8" y2="174.2" stroke="#191919" stroke-width="2"/><line x1="713.8" y1="164.2" x2="713.8" y2="174.2" stroke="#191919" stroke-width="2"/><text x="721.8" y="174.2" font-size="14" font-weight="600" fill="#191919">1</text><text x="228" y="226.8" text-anchor="end" font-size="15" fill="#191919">Leaky oracle (PBO)</text><rect x="298.2" y="208.8" width="2.0" height="26.0" rx="4" fill="#006c10" opacity="0.82"/><line x1="298.2" y1="221.8" x2="298.2" y2="221.8" stroke="#191919" stroke-width="2"/><line x1="298.2" y1="216.8" x2="298.2" y2="226.8" stroke="#191919" stroke-width="2"/><line x1="298.2" y1="216.8" x2="298.2" y2="226.8" stroke="#191919" stroke-width="2"/><text x="306.2" y="226.8" font-size="14" font-weight="600" fill="#191919">0</text></svg>

**Panel verdict (`11x`):** `ch11-leaky-oracle-passes` <span class="pill pill-ok">supported</span> — the leaky oracle wins **31/31 (100%)** months with `DSR > 0.95` (min `0.9999`) and `PBO = 0.000`, yet delaying by 1 bar flips Sharpe from `1.05 [0.98, 1.10]` to `-0.12 [-0.14, -0.10]`. **Always run delay & future-perturbation code audits.**

---

<div class="kicker">Chapter 14 · Frontier 14x · López de Prado, Lipton & Zoonekynd (JPM 2026)</div>

## The 2026 Sharpe Ratio Inference Standard (`quantresearch.org`)

Jointly non-Normal + AR(1) variance factor (`src/afml/stats.py`):
$$v(\rho) = \frac{1+\rho}{1-\rho} - \frac{1+\rho+\rho^2}{1-\rho^2}\,\gamma_3\,\widehat{SR} + \frac{1+\rho^2}{1-\rho^2}\,\frac{\gamma_4 - 1}{4}\,\widehat{SR}^2$$

<svg viewBox="0 0 860 280" width="860" height="280" xmlns="http://www.w3.org/2000/svg" role="img"><text x="240" y="22" font-size="16" font-weight="700" fill="#191919">14x · 5% false-alarm rate on zero-skill AR(1) crypto returns (31 symbol-months)</text><line x1="298.2" y1="32" x2="298.2" y2="248" stroke="#333" stroke-width="1.5" stroke-dasharray="4,3"/><text x="298.2" y="270" text-anchor="middle" font-size="13" fill="#666">0</text><text x="228" y="78.0" text-anchor="end" font-size="15" fill="#191919">Naive Normal (ρ=0.5)</text><rect x="298.2" y="60.0" width="395.0" height="26.0" rx="4" fill="#dc3c3d" opacity="0.82"/><line x1="668.5" y1="73.0" x2="713.8" y2="73.0" stroke="#191919" stroke-width="2"/><line x1="668.5" y1="68.0" x2="668.5" y2="78.0" stroke="#191919" stroke-width="2"/><line x1="713.8" y1="68.0" x2="713.8" y2="78.0" stroke="#191919" stroke-width="2"/><text x="721.8" y="78.0" font-size="14" font-weight="600" fill="#191919">18.3%</text><text x="228" y="148.0" text-anchor="end" font-size="15" fill="#191919">AFML-2018 iid PSR (ρ=0.5)</text><rect x="298.2" y="130.0" width="394.3" height="26.0" rx="4" fill="#e67e22" opacity="0.82"/><line x1="667.6" y1="143.0" x2="712.9" y2="143.0" stroke="#191919" stroke-width="2"/><line x1="667.6" y1="138.0" x2="667.6" y2="148.0" stroke="#191919" stroke-width="2"/><line x1="712.9" y1="138.0" x2="712.9" y2="148.0" stroke="#191919" stroke-width="2"/><text x="720.9" y="148.0" font-size="14" font-weight="600" fill="#191919">18.2%</text><text x="228" y="218.0" text-anchor="end" font-size="15" fill="#191919">2026 AR(1) PSR (ρ=0.5)</text><rect x="298.2" y="200.0" width="111.9" height="26.0" rx="4" fill="#006c10" opacity="0.82"/><line x1="395.0" y1="213.0" x2="423.6" y2="213.0" stroke="#191919" stroke-width="2"/><line x1="395.0" y1="208.0" x2="395.0" y2="218.0" stroke="#191919" stroke-width="2"/><line x1="423.6" y1="208.0" x2="423.6" y2="218.0" stroke="#191919" stroke-width="2"/><text x="431.6" y="218.0" font-size="14" font-weight="600" fill="#191919">5.18%</text></svg>

**Panel verdict (`14x`):** `ch14-sharpe-inference-pitfalls` <span class="pill pill-mix">mixed</span> — AR(1) PSR fixes $\rho=0.5$ false alarms (`18.3% → 5.2%`), while on liquid crypto rules $\hat\rho \approx 0.016$ keeps single-test shift tiny (`0.0033`); **multiple testing ($N_{\text{eff}} = 3.63$ of 48) and Bayesian oFDR (`43.5%`, >50% in `16`/31 months!)** dominate.

---

<div class="kicker">Chapters 15–16 · Strategy Risk & HRP/NCO · Audible PDF pp. 130–150</div>

## Strategy risk & escaping Markowitz's curse

<div class="cols"><div>

**Chapter 15 · Strategy Risk (Snippets 15.1–15.5):**
* Asymmetric payouts ($\pi_+, \pi_-$) tie precision $p$ and bet frequency $n$ to target Sharpe $\theta$.
* Even with high precision, a small regime drop in $p$ can trigger strategy failure; model mixtures via `EF3M.py`.

</div><div>

**Chapter 16 · HRP & Post-AFML NCO (Snippets 16.1–16.5):**
* **Markowitz's curse:** inverting a noisy covariance matrix amplifies estimation errors along small eigenvalues.
* **HRP** (`HRP.py`): tree clustering → quasi-diagonalisation → recursive bisection (no matrix inversion).
* **2019–2025 `quantresearch.org` upgrades:** **NCO** (Nested Clustered Optimization) & analytical proof of HRP variance reduction (Antonov, Lipton & López de Prado, Risk 2025).

</div></div>
