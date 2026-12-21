---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 12 · Backtesting through Cross-Validation"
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
<div class="kicker">Part 3 · Backtesting · Chapter 12 Summary · Audible PDF pp. 96-99</div>

# Ch. 12 · Backtesting through Cross-Validation

Walk-forward tests only one easily overfit historical sequence and wastes early sample; Combinatorial Purged CV (CPCV) generates an entire distribution of Sharpe ratios across φ[N,k] complete paths.

<div class="tiles">
  <div class="tile"><b>φ[N,k]</b><span>complete backtest paths</span></div>
  <div class="tile"><b>N−1</b><span>paths at k = 2</span></div>
  <div class="tile"><b>5</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §12.1–12.5 · Figs. 12.1–12.2 · Notebooks: <code>11x_leaky_oracle</code> ✅ · <code>12_cpcv</code> 🟡</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch11-dangers-of-backtesting.html">← Ch. 11</a> · <b>Chapter 12 of 22</b> · <a href="ch13-synthetic-backtests.html">Ch. 13 →</a></div>

---

<div class="kicker">Ch. 12 · Core Theory & Equations · §12.1–12.5 · Figs. 12.1–12.2</div>

## Walk-forward flaws & CPCV combinatorics

- **Walk-forward information deficiency (§12.2.1):** with warm-up $t_0$, the first half of all decisions uses only $(T + 3t_0)/(4T)$ of the data on average — and reversing time often flips an overfit WF winner into a loser! *(Note: WF needs purging, not embargoing; CV/CPCV need both.)*
- **CPCV (§12.4, Figs. 12.1–12.2):** split $T$ into $N$ sequential groups, test all $\binom{N}{k}$ combinations of $k$ test groups (with `PurgedKFold` + embargo), and stitch forecasts into complete backtest paths:
  $$\varphi[N, k] = \frac{k}{N}\binom{N}{k} = \binom{N - 1}{k - 1}, \qquad \theta_{\text{train}} = 1 - \frac{k}{N}.$$
- **Variance reduction against selection bias (§12.5):** averaging Sharpe across $\varphi$ paths with inter-path correlation $\bar\rho$ shrinks estimator variance to $\sigma^2[\bar y] = \sigma^2\big(\bar\rho + \frac{1-\bar\rho}{\varphi}\big) < \sigma^2$, curbing $\mathbb{E}[\max_i y_i]$.


---

<div class="kicker">Ch. 12 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 96-99</div>

## Walk-Forward vs. Purged CV vs. CPCV

| Paradigm (AFML Ch. 12) | Backtest paths | Warm-up loss | Overfitting resistance |
|---|---|---|---|
| **Walk-Forward (§12.2)** | 1 historical sequence | High ($(T+3t_0)/4T$) | Weak — single path easily mined; sensitive to sequence order |
| **Purged CV (§12.3)** | 1 composite path | None (equal train sizes) | Moderate — tests crises (e.g. 2008) but yields only 1 SR estimate |
| **CPCV (§12.4)** | $\varphi[N,k] = \binom{N-1}{k-1}$ paths | None ($\theta = 1 - k/N$) | **Strong** — full empirical SR distribution; referee picks unseen $(N,k)$ |

- **Practical rule of thumb (§12.4.3):** set $k = 2 \implies \varphi = N - 1$ (so $N = \varphi + 1$, requiring $\binom{\varphi+1}{2}$ fits); e.g. $N = 6, k = 2 \implies 15$ splits, $5$ complete paths.
- **Referee audit (§12.5):** a journal referee choosing an unanticipated $(N, k)$ exposes hidden trial mining immediately.


---

<div class="kicker">Ch. 12 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 12)

**Selected AFML Chapter 12 Exercises:**
- **Ex 12.1:** Is there any mathematical reason to dismiss a time-reversed WF backtest (SR = −1.5) of a momentum rule that posted SR = +1.5 forward?
- **Ex 12.2 & 12.3:** Why does reporting only a short-warm-up WF (SR = 1.5) while hiding a longer-warm-up WF or CV result (SR = 0.7) constitute selection bias?
- **Ex 12.4 & 12.5:** Find $(N, k)$ pairs yielding $\varphi = 1{,}000$ CPCV paths from $T = 100{,}000$ forecasts, and evaluate the scientific ethics of journal shopping after failing a referee's CPCV check.

**Next build:** `notebooks/12_cpcv.py` (`CombinatorialPurgedKFold` + path stitcher on DOGE/USDT).

- **YouTube:** [How Easy Is It to Overfit a Backtest? (Why…](https://youtu.be/7REU98IjHAw)
- **Slides:** [ORIE 5256 Lecture 6/10: Backtesting II](https://ssrn.com/abstract=3261943)
- **Code:** [CSCV_1.py.txt (PBO via Monte Carlo)](https://quantresearch.org/CSCV_1.py.txt) · [CSCV_2.py.txt (PBO via Extreme Value Theory)](https://quantresearch.org/CSCV_2.py.txt)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch11-dangers-of-backtesting.html">← Ch. 11</a> · <b>Chapter 12 of 22</b> · <a href="ch13-synthetic-backtests.html">Ch. 13 →</a></div>
