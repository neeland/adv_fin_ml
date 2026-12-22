---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Wiki · 6 · Frontier Verdicts & Ecosystem"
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
<div class="kicker">adv_fin_ml · learning wiki · 6 of 6</div>

# Frontier Verdicts & Ecosystem

Every claim tested against a **pre-committed decision rule** on 31 Binance perpetual symbol-months, plus curated `quantresearch.org`, GitHub, and Hugging Face resources.

<div class="tiles">
  <div class="tile"><b class="ok">4</b><span>supported</span></div>
  <div class="tile"><b class="mix">2</b><span>mixed</span></div>
  <div class="tile"><b class="bad">2</b><span>not supported</span></div>
  <div class="tile"><b>22</b><span>quantresearch chapters</span></div>
</div>

---

<div class="kicker">Empirical Scoreboard · 31 Symbol-Months · 6 Symbols · 23 Calendar Months</div>

## All 9 quote-verified claims (`research/claims.yml`)

| Ch. | Notebook | Claim tested | Verdict |
|---|---|---|---|
| Ch. 2 | `exercise` | In intrinsic time, directional changes settle at 1 - 1/e of all events. | <span class="pill pill-open">not run</span> |
| Ch. 3 | `03x_bars_and_labels` | CUSUM sampling with triple-barrier labels beats time bars with next-bar… | <span class="pill pill-bad">not supported</span> |
| Ch. 3 | `03x_bars_and_labels` | Whatever the bar type, the classifier barely beats the majority class… | <span class="pill pill-ok">supported</span> |
| Ch. 4 | `04x_overlapping_returns` | Overlapping returns manufacture momentum signals; with disjoint returns… | <span class="pill pill-ok">supported</span> |
| Ch. 5 | `05x_rough_volatility` | Realised volatility looks rough even when the true volatility is not. | <span class="pill pill-mix">mixed</span> |
| Ch. 11 | `11x_leaky_oracle` | Overfitting tests do not catch look-ahead leakage. | <span class="pill pill-ok">supported</span> |
| Ch. 14 | `14x_sharpe_inference` | Assuming i.i.d. Normal returns biases Sharpe ratio inference; jointly… | <span class="pill pill-mix">mixed</span> |
| Ch. 18 | `18x_entropy_of_the_tape` | The tape is predictable trade by trade and looks random once aggregated. | <span class="pill pill-ok">supported</span> |
| Ch. 19 | `19x_order_flow_memory` | Signed order flow is persistent with H0 near 3/4, and that one number… | <span class="pill pill-bad">not supported</span> |

<div class="note">Verdicts apply to this 31-symbol-month crypto perpetual panel only (95% calendar-month cluster bootstrap CIs). See <code>docs/frontier.md</code>.</div>

---

<div class="kicker">Verified Open-Source Ecosystem · docs/ecosystem.md</div>

## Key GitHub repositories for AFML practice

| Repository | Ch. | Role |
|---|---|---|
| [`lopezdeprado/FDR-in-Finance`](https://github.com/lopezdeprado/FDR-in-Finance) | 11, 14 | Official Marcos López de Prado (2026) repo: identification failure… |
| [`BlackArbsCEO/Adv_Fin_ML_Exercises`](https://github.com/BlackArbsCEO/Adv_Fin_ML_Exercises) | 02-19 | Community exercise notebooks & snippet reference (bars, labels… |
| [`jjakimoto/finance_ml`](https://github.com/jjakimoto/finance_ml) | 02-19 | Clean Python library porting AFML & ML for Asset Managers utilities |
| [`hudson-and-thames/mlfinlab`](https://github.com/hudson-and-thames/mlfinlab) | 02-19 | Historical open-source AFML package (archived/commercialized later… |
| [`skfolio/skfolio`](https://github.com/skfolio/skfolio) | 07, 12, 16 | Actively maintained scikit-learn portfolio optimization: HRP, HERC… |
| [`robertmartin8/PyPortfolioOpt`](https://github.com/robertmartin8/PyPortfolioOpt) | 16 | Classical + HRP portfolio allocation by Robert Martin (author of… |
| [`dcajasn/Riskfolio-Lib`](https://github.com/dcajasn/Riskfolio-Lib) | 16 | Convex, HRP, HERC, NCO, tail-risk and factor-model portfolio… |
| [`microsoft/qlib`](https://github.com/microsoft/qlib) | 01-16 | End-to-end AI quantitative research platform (factor workflows… |
| [`stefan-jansen/machine-learning-for-trading`](https://github.com/stefan-jansen/machine-learning-for-trading) | 01-19 | Comprehensive Python ML-for-trading notebooks (3rd ed.)… |
| [`nautechsystems/nautilus_trader`](https://github.com/nautechsystems/nautilus_trader) | 11, 19, 20 | Production-grade Rust/Python event-driven backtesting & live… |

<div class="note">Plus time-series & financial foundation model repos: <code>shiyu-coder/Kronos</code>, <code>amazon-science/chronos-forecasting</code>, <code>google-research/timesfm</code>.</div>

---

<div class="kicker">Verified Open-Source Ecosystem · Hugging Face Hub</div>

## High-frequency datasets & foundation models

| Hugging Face dataset | AFML Ch. | Granularity |
|---|---|---|
| [`Obliviongt/binance-futures-aggtrades`](https://huggingface.co/datasets/Obliviongt/binance-futures-aggtrades) | 01-19 (default) | Tick-level aggTrades (exact aggressor side) |
| [`cryptohftdata/binance-futures-top10`](https://huggingface.co/datasets/cryptohftdata/binance-futures-top10) | 01, 02, 18, 19 | High-frequency L1/L2 futures data |
| [`predict-quant/binance-future-orderbook`](https://huggingface.co/datasets/predict-quant/binance-future-orderbook) | 18, 19 | Order book snapshots |
| [`Torch-Trade/btcusdt_perp_bookticker_features_1m_05_2023_to_03_2024`](https://huggingface.co/datasets/Torch-Trade/btcusdt_perp_bookticker_features_1m_05_2023_to_03_2024) | 08, 19 | 1-minute book-ticker features |
| [`tradecatlabs/binance-futures-ohlcv-2018-2026`](https://huggingface.co/datasets/tradecatlabs/binance-futures-ohlcv-2018-2026) | 11, 14, 16, 17 | Multi-year OHLCV (2018-2026) |
| [`commanderzee/1s-crypto-data`](https://huggingface.co/datasets/commanderzee/1s-crypto-data) | 05x, 17, 19 | 1-second bars |

**Hugging Face checkpoints (`docs/ecosystem.md`):** `NeoQuasar/Kronos-base`, `amazon/chronos-bolt-base`, `google/timesfm-2.0-500m-pytorch`, `Salesforce/moirai-1.1-R-base`, `ProsusAI/finbert`.

---

<div class="kicker">Active Learning Loop · Jane Street socratic-tutor + quantresearch.org</div>

## How to turn this wiki into mastery

1. **Refresh the frontier:** `uv run python scripts/research.py` (pulls new arXiv + OpenAlex papers, verifies quotes, regenerates `frontier.md`, `quantresearch.md`, `ecosystem.md`).
2. **Watch / skim the primary source:** follow chapter links in `docs/quantresearch.md` (Cornell ORIE 5256 slides + 2026 videos) alongside your Audible companion PDF.
3. **Implement & predict:** run notebooks `00`–`07` and `03x`–`19x` (predict first, write `✏️ Your turn`, verify with `check(...)`).
4. **Test your understanding:** ask *"teach me chapter N"* — `socratic-tutor` diagnoses gaps and updates `docs/mastery.md` only on demonstrated performance.
