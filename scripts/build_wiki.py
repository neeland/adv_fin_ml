"""Build the interactive Marp learning wiki (wiki/afml/) from live repo data.

    uv run python scripts/build_wiki.py              # render src/*.md + compile html via marp-cli
    uv run python scripts/build_wiki.py --no-html    # render src/*.md only (offline / fast check)

Reads research/book_index.yml, research/claims.yml, research/results/*.csv,
research/quantresearch.yml, and research/ecosystem.yml so every panel statistic, CI, and link
matches the frozen empirical outputs — zero hand-typed stale numbers.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from afml import experiments, stats

try:
    import wiki_chapters
except ImportError:  # invoked as scripts.build_wiki
    from scripts import wiki_chapters

ROOT = Path(__file__).resolve().parents[1]
WIKI = ROOT / "wiki" / "afml"
SRC = WIKI / "src"
HTML_DIR = WIKI / "html"
CHAPTERS = WIKI / "chapters"  # full chapter texts, one Markdown file per chapter
IMG_FROM_SRC = "../html/img/"  # one copy of each chart, kept with the published pages
CHARTS: dict[str, str] = {}    # chart name -> svg, filled by build_decks
MARP_VERSION = "4.5.1"

STYLE = """\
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
  footer { color: #9c9c9c; font-size: 13px; }"""


def frontmatter(title: str, built_date: str) -> str:
    return (
        "---\nmarp: true\npaginate: true\nsize: 16:9\nmath: katex\n"
        f'title: "{title}"\n'
        f'footer: "adv_fin_ml · AFML Learning Wiki · built {built_date} '
        'from frozen 31-month sweeps"\n'
        f"style: |\n{STYLE}\n---\n"
    )


def fill(template: str, **subs: object) -> str:
    """Replace ``@@KEY@@`` placeholders without clashing with LaTeX braces or backslashes."""
    out = template
    for k, v in subs.items():
        out = out.replace(f"@@{k}@@", str(v))
    return out


def chapter_slides(ch: str) -> str | None:
    """The full text of a chapter as slides, or None while it only has a summary.

    ``wiki/afml/chapters/chNN.md`` separates slides with ``---`` lines; each starts with ``## title``.
    """
    path = CHAPTERS / f"ch{ch}.md"
    if not path.exists():
        return None
    slides = [s.strip() for s in re.split(r"(?m)^---$", path.read_text())]
    return "\n\n---\n\n".join(
        f'<!-- _class: text -->\n<div class="kicker">Chapter {int(ch)} · {i} of {len(slides)}</div>\n\n{s}'
        for i, s in enumerate(slides, 1))


# summary slides that need smaller type to fit; scripts/check_slides.py finds them
DENSE = {("04-part3-backtesting", 4), ("02-part1-data-analysis", 5),
         ("ch05-fractional-differentiation", 3), ("ch19-microstructural-features", 4)}


def fit(slug: str, md: str) -> str:
    """Show every bullet at once, and give the slides listed in ``DENSE`` smaller type.

    Marp reveals ``*`` bullets one click at a time, so a slide opens looking empty; ``-`` does not.
    """
    md = re.sub(r"(?m)^( *)\* ", r"\1- ", md)
    head, *slides = re.split(r"(?m)^---$", md)[1:]  # front matter, then slides
    slides = [f"\n<!-- _class: dense -->{s}" if (slug, i) in DENSE else s
              for i, s in enumerate(slides, 1)]
    return "---".join(["", head, *slides])


def ci_str(series: pd.Series, months: pd.Series, fmt: str = ".2f", scale: float = 1.0,
           unit: str = "") -> str:
    m, lo, hi = stats.cluster_ci(series * scale, months)
    return f"{m:{fmt}}{unit} [{lo:{fmt}}, {hi:{fmt}}]"


def svg_hbar_ci(rows: list[tuple[str, float, float, float, str]], title: str,
                unit: str = "", zero_line: bool = True, width: int = 860,
                height: int = 280) -> str:
    """Clean horizontal bar + 95% cluster CI whiskers SVG."""
    left, right, top, bot = 240, 88, 38, 32
    plot_w = width - left - right
    vals = [x for _, m, lo, hi, _ in rows for x in (m, lo, hi)]
    if zero_line:
        vals.append(0.0)
    vmin, vmax = min(vals), max(vals)
    pad = max((vmax - vmin) * 0.14, 1e-6)
    xmin, xmax = vmin - pad, vmax + pad

    def sx(v: float) -> float:
        return left + (v - xmin) / (xmax - xmin) * plot_w

    step = (height - top - bot) / max(len(rows), 1)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'xmlns="http://www.w3.org/2000/svg" role="img" '
        'font-family="Inter, system-ui, -apple-system, Segoe UI, sans-serif">',
        f'<text x="{left}" y="22" font-size="16" font-weight="700" '
        f'fill="#191919">{html.escape(title)}</text>',
    ]
    if zero_line and xmin <= 0 <= xmax:
        zx = sx(0.0)
        parts.append(
            f'<line x1="{zx:.1f}" y1="{top - 6}" x2="{zx:.1f}" y2="{height - bot}" '
            'stroke="#333" stroke-width="1.5" stroke-dasharray="4,3"/>'
        )
        parts.append(
            f'<text x="{zx:.1f}" y="{height - 10}" text-anchor="middle" '
            'font-size="13" fill="#666">0</text>'
        )
    for i, (label, m, lo, hi, color) in enumerate(rows):
        cy = top + (i + 0.5) * step
        x0 = sx(0.0) if (zero_line and xmin <= 0 <= xmax) else sx(xmin)
        xm, xlo, xhi = sx(m), sx(lo), sx(hi)
        bx, bw = min(x0, xm), max(abs(xm - x0), 2.0)
        bh = min(step * 0.52, 26.0)
        parts.append(
            f'<text x="{left - 12}" y="{cy + 5:.1f}" text-anchor="end" '
            f'font-size="15" fill="#191919">{html.escape(label)}</text>'
        )
        parts.append(
            f'<rect x="{bx:.1f}" y="{cy - bh/2:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
            f'rx="4" fill="{color}" opacity="0.82"/>'
        )
        parts.append(
            f'<line x1="{xlo:.1f}" y1="{cy:.1f}" x2="{xhi:.1f}" y2="{cy:.1f}" '
            'stroke="#191919" stroke-width="2"/>'
        )
        parts.append(
            f'<line x1="{xlo:.1f}" y1="{cy - 5:.1f}" x2="{xlo:.1f}" y2="{cy + 5:.1f}" '
            'stroke="#191919" stroke-width="2"/>'
        )
        parts.append(
            f'<line x1="{xhi:.1f}" y1="{cy - 5:.1f}" x2="{xhi:.1f}" y2="{cy + 5:.1f}" '
            'stroke="#191919" stroke-width="2"/>'
        )
        tx = max(xhi, xm, x0) + 8
        parts.append(
            f'<text x="{tx:.1f}" y="{cy + 5:.1f}" font-size="14" font-weight="600" '
            f'fill="#191919">{m:.3g}{html.escape(unit)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def chart(rows: list[tuple[str, float, float, float, str]], title: str, **kwargs) -> str:
    """Keep a chart for `main` to write as a file, and return the Markdown that shows it.

    Marp's editor preview prints inline <svg> as text; an image works there and in the HTML.
    """
    name = title.split()[0]
    CHARTS[name] = svg_hbar_ci(rows, title, **kwargs)
    return f"![{title}]({IMG_FROM_SRC}{name}.svg)"


def trunc(text: str, limit: int) -> str:
    """Truncate text cleanly at a word boundary with an ellipsis."""
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(",;:-(")
    return f"{cut}…"


def badge(verdict: str) -> str:
    cls = {"supported": "pill-ok", "not supported": "pill-bad", "mixed": "pill-mix"}.get(
        verdict, "pill-open"
    )
    return f'<span class="pill {cls}">{html.escape(verdict)}</span>'


DECK1_BODY = r"""
<!-- _class: lead -->
<div class="kicker">adv_fin_ml · learning wiki · 1 of 6</div>

# Advances in Financial Machine Learning

A code-first, real-data learning atlas for López de Prado (2018) — uniting notebooks, Audible companion PDF pointers, `quantresearch.org`, and 31-month empirical sweeps.

<div class="tiles">
  <div class="tile"><b>@@N_NOTEBOOKS@@</b><span>runnable notebooks</span></div>
  <div class="tile"><b>22</b><span>chapters indexed</span></div>
  <div class="tile"><b>31</b><span>symbol-months swept</span></div>
  <div class="tile"><b>@@N_CLAIMS@@</b><span>verified paper claims</span></div>
</div>

---

<div class="kicker">Chapter 1 · Production Chain · Audible PDF pp. 11–12</div>

## Why lone-wolf quants fail — the strategy assembly line

AFML's first lesson is organisational: separate specialised stations instead of judging one researcher on one backtest.

| Station | Deliverable | Repo notebooks |
|---|---|---|
| **Data curators** | Audited tick tables, activity bars, CUSUM events | `01_data`, `02a_bars`, `02b_event_sampling` |
| **Feature analysts** | Path-dependent labels, uniqueness weights, FFD, importance | `03_labelling`, `04_sample_weights`, `05_fracdiff`, `08` |
| **Strategists** | Uniqueness-aware ensembles, purged CV, tuning, bet sizing | `06_ensembles`, `07_purged_cv`, `09`, `10` |
| **Backtesters** | CPCV/PBO, synthetic OU rules, PSR/DSR/MinTRL/oFDR | `11x_leaky_oracle`, `14x_sharpe_inference`, `11–15` |
| **Oversight & features** | HRP/NCO allocation, SADF breaks, entropy, VPIN/order flow | `16–19`, `18x`, `19x` |

<div class="note">Default real data: Binance DOGE/USDT perpetuals (Oct 2022, 9.7M trades, 2× Twitter-takeover pump, missing 2022-10-29).</div>

---

<div class="kicker">Core Principles · Chapters 8, 11, 14</div>

## Marcos's Three Laws of Backtesting

@@LAWS@@

**How to study with this repo:**
1. **Listen / read** the chapter with its Audible companion PDF pages open.
2. **Open the notebook** (`01`–`07`, `03x`–`19x`), write your **🧭 Predict first** number before running the output cell, and implement **✏️ Your turn**.
3. **Drill with `socratic-tutor`:** ask an agent *"teach me chapter N"* to track mastery in `docs/mastery.md`.

---

<div class="kicker">Audible Companion PDF & Snippet Atlas · Chapters 1–10</div>

## Chapters 1–10 (Parts 1–2 + Bet Sizing)

| Ch. | Title | Audible PDF | Key Book Snippets |
|---|---|---|---|
@@CH_ROWS_1@@

---

<div class="kicker">Audible Companion PDF & Snippet Atlas · Chapters 11–16</div>

## Chapters 11–16 (Part 3)

| Ch. | Title | Audible PDF | Key Book Snippets |
|---|---|---|---|
@@CH_ROWS_2@@

---

<div class="kicker">Audible Companion PDF & Snippet Atlas · Chapters 17–22</div>

## Chapters 17–22 (Parts 4–5)

| Ch. | Title | Audible PDF | Key Book Snippets |
|---|---|---|---|
@@CH_ROWS_3@@
"""

DECK2_BODY = r"""
<!-- _class: lead -->
<div class="kicker">adv_fin_ml · learning wiki · 2 of 6</div>

# Part 1 · Data Analysis

**Chapters 2–5** · Bars, CUSUM Event Sampling, Triple-Barrier & Meta-Labelling, Sample Weights, and Fractional Differentiation.

<div class="note">Notebooks: <code>01_data</code> · <code>02a_bars</code> · <code>02b_event_sampling</code> · <code>03_labelling</code> · <code>04_sample_weights</code> · <code>05_fractional_differentiation</code> · Frontier: <code>03x</code>, <code>04x</code>, <code>05x</code></div>

---

<div class="kicker">Chapter 2 · Financial Data Structures · Audible PDF pp. 13–25</div>

## Audit first, sample by information, trigger on moves

<div class="cols"><div>

**Standard vs Information Bars (`02a_bars`):**
* **Time bars** oversample dead hours, undersample bursts.
* **Dollar bars** ($\sum p_t v_t \ge D$) stay invariant when price doubles.
* **Imbalance bars** ($|\sum b_t w_t| \ge \mathbb{E}_0[T]|\mathbb{E}_0[b_t w_t]|$) suffer **EWMA threshold feedback** — unclipped, they collapse to 1-tick bars on DOGE 2022-10. **Run bars** stay bounded.

</div><div>

**Symmetric CUSUM Filter (`02b_event_sampling`, Snippet 2.4):**
$$S^+_t = \max(0, S^+_{t-1} + r_t), \quad S^-_t = \min(0, S^-_{t-1} + r_t)$$
* Fires when $S^+_t > h_t$ or $S^-_t < -h_t$, then resets to $0$.
* Unlike Bollinger bands, hovering never triggers duplicate events.
* Scale $h_t = k\hat\sigma_t$ so quiet weeks are not starved.

</div></div>

> **Real-data trap (`01_data`):** 29 Oct 2022 is missing from DOGEUSDT 2022-10, ~25% of trades share a millisecond, and 7 panel files had an embedded CSV header row (`data.standardise`).

---

<div class="kicker">Chapter 3 · Labelling · Audible PDF pp. 26–34 · Frontier 03x</div>

## Triple-barrier & meta-labelling — honest 31-month test

* **Triple barrier** (Snippets 3.1–3.5): first touch of profit-take ($\pi\sigma$), stop-loss ($-\varsigma\sigma$), or vertical expiry ($t_1$) — eliminates fixed-horizon regime drift.
* **Meta-labelling** (Snippets 3.6–3.7): secondary classifier learns *whether* to bet and *size* given primary side.

@@SVG_03X@@

**Panel verdicts (`03x`):** `ch03-cusum-triple-barrier-wins` @@BADGE_03A@@ · `ch03-no-basis-for-deployment` @@BADGE_03B@@. Better bars and labels structure the task cleanly, yet basic bar features never clear 10 bps taker fees (`cusum_tb − time_next = @@DIFF_03X@@`).

---

<div class="kicker">Chapter 4 · Sample Weights · Audible PDF pp. 35–45 · Frontier 04x</div>

## Overlapping labels manufacture false momentum

* **Concurrency** $c_t = \sum_i \mathbf{1}_{t,i}$ and **average uniqueness** $\bar u_i = \frac{1}{T_i}\sum_t 1/c_t$ measure true independent sample size ($\sum \bar u_i \ll N$).
* **Sequential bootstrap** (Snippets 4.3–4.5) down-weights redundant draws; **return attribution** (4.10) & **cumulative-uniqueness time decay** (4.11) weight economic impact.

@@SVG_04X@@

**Panel verdict (`04x`):** `ch04-overlap-inflates-momentum` @@BADGE_04@@ — at $L=48$, real mean $|t|$ drops from `@@T_OVER_48@@` to `@@T_DIS_48@@` (`|t| > 1.96` plunges from `@@HIT_OVER@@` to `@@HIT_DIS@@`).

---

<div class="kicker">Chapter 5 · Fractional Differentiation · Audible PDF pp. 46–56 · Frontier 05x</div>

## Stationarity without amnesia — and rough-volatility error

* **FFD** (Snippets 5.1–5.4): $(1-B)^d = \sum w_k B^k$ with $w_k = -w_{k-1}\frac{d-k+1}{k}$, truncated at $|w_k| < \tau$. Pick smallest $d^* < 1$ passing 5% ADF while keeping high correlation with $\log p_t$.
* **Frontier `05x` (Cont & Das 2024):** does $\log RV_t = \log\sigma_t^2 + \varepsilon_t$ make *smooth* volatility ($H = 0.5$) look rough?

@@SVG_05X@@

**Panel verdict (`05x`):** `ch05-roughness-is-an-artefact` @@BADGE_05@@ — estimation error creates nearly all apparent roughness (`H_realised = @@H_REAL@@`, 31/31 `< 0.4`), while real data is slightly rougher still (`data − twin = @@H_GAP@@`).
"""

DECK3_BODY = r"""
<!-- _class: lead -->
<div class="kicker">adv_fin_ml · learning wiki · 3 of 6</div>

# Part 2 · Modelling

**Chapters 6–9** · Correlated Ensembles, Purged K-Fold CV, Feature Importance (and Causal Factor Investing), and Leakage-Safe Hyper-Parameter Tuning.

<div class="note">Notebooks: <code>06_ensembles</code> · <code>07_purged_cv</code> · Planned: <code>08_feature_importance</code> · <code>09_hyperparameters</code></div>

---

<div class="kicker">Chapter 6 · Ensemble Methods · Audible PDF pp. 56–61</div>

## Why default random forests lie on overlapping labels

For $N$ bagged learners with variance $\bar\sigma^2$ and average pairwise correlation $\bar\rho$:

$$\mathbb{V}\!\left[\frac{1}{N}\sum_{i=1}^{N} \varphi_i\right] = \bar\sigma^2\!\left(\bar\rho + \frac{1 - \bar\rho}{N}\right) \xrightarrow{N\to\infty} \bar\rho\,\bar\sigma^2$$

| Failure mode | Mechanism | AFML Chapter 6 fix (`06_ensembles`, Snippet 6.2) |
|---|---|---|
| **Variance floor** | Overlapping labels make bags near-duplicates ($\bar\rho \to 1$) | Set `max_samples = u_bar` and `max_features = 1` |
| **OOB inflation** | Out-of-bag rows share return spans with in-bag neighbours | Never trust default OOB; validate with `PurgedKFold` |
| **Boosting overfit** | Boosting chases mislabelled noisy outliers | Prefer regularised bagging (`min_weight_fraction_leaf ≥ 0.05`) |

---

<div class="kicker">Chapter 7 · Cross-Validation in Finance · Audible PDF pp. 62–67</div>

## Never shuffle — purge overlaps and embargo trailing windows

<div class="cols"><div>

**Two-part boundary guard (`07_purged_cv`, Snippets 7.1–7.3):**
1. **Purge:** drop training label $j$ whenever $[t_{j,0}, t_{j,1}] \cap [t_{\text{lo}}, t_{\text{hi}}] \neq \emptyset$.
2. **Embargo:** drop training labels starting within fraction $h$ *after* each test fold to absorb trailing-feature look-backs.

</div><div>

**Sklearn bug caught in AFML Sec. 7.5 (Snippet 7.4):**
* `sklearn.model_selection.cross_val_score` passes `sample_weight` to `.fit()`, **not** to the test-fold scorer!
* `afml.cv.cv_score` weights both training and evaluation (`neg_log_loss` / `accuracy`).

</div></div>

> **Key takeaway (`07_purged_cv`):** Shuffled $k$-fold invents huge fake accuracy on 50-bar overlapping labels; chronological splits kill most of it, and purging + embargo makes the test defensible.

---

<div class="kicker">Chapters 8–9 · Feature Importance & Tuning · Audible PDF pp. 68–85</div>

## Marcos's First Law, substitution effects, and causality

| Method | Scope | Strength | Blind spot |
|---|---|---|---|
| **MDI** (Snippet 8.2) | In-sample tree splits | Fast, built-in | Biased to high-cardinality features; **splits importance** across correlated copies |
| **MDA** (Snippet 8.3) | Out-of-sample purged CV | Measures real generalisation drop | Still diluted by **substitution effects** unless clustered |
| **SFI** (Snippet 8.4) | Single-feature OOS | Immune to substitution | Misses feature interactions |
| **Clustered FI / Causal** | Post-AFML (`quantresearch.org`) | Groups collinear copies; guards against **collider/confounder bias** | Requires explicit causal graph (López de Prado & Zoonekynd, JPM 2026) |

* **Chapter 9 tuning (Snippets 9.1–9.4):** wrap `PurgedKFold` in `RandomizedSearchCV` with **log-uniform priors**, optimise **`neg_log_loss`** (calibrated probabilities, not thresholded accuracy), and count every trial toward DSR!
"""

DECK4_BODY = r"""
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

@@SVG_11X@@

**Panel verdict (`11x`):** `ch11-leaky-oracle-passes` @@BADGE_11@@ — the leaky oracle wins **31/31 (100%)** months with `DSR > 0.95` (min `0.9999`) and `PBO = 0.000`, yet delaying by 1 bar flips Sharpe from `@@LEAKY_SR@@` to `@@FIXED_SR@@`. **Always run delay & future-perturbation code audits.**

---

<div class="kicker">Chapter 14 · Frontier 14x · López de Prado, Lipton & Zoonekynd (JPM 2026)</div>

## The 2026 Sharpe Ratio Inference Standard (`quantresearch.org`)

Jointly non-Normal + AR(1) variance factor (`src/afml/stats.py`):
$$v(\rho) = \frac{1+\rho}{1-\rho} - \frac{1+\rho+\rho^2}{1-\rho^2}\,\gamma_3\,\widehat{SR} + \frac{1+\rho^2}{1-\rho^2}\,\frac{\gamma_4 - 1}{4}\,\widehat{SR}^2$$

@@SVG_14X@@

**Panel verdict (`14x`):** `ch14-sharpe-inference-pitfalls` @@BADGE_14@@ — AR(1) PSR fixes $\rho=0.5$ false alarms (`18.3% → 5.2%`), while on liquid crypto rules $\hat\rho \approx 0.016$ keeps single-test shift tiny (`0.0033`); **multiple testing ($N_{\text{eff}} = @@NEFF_14@@$ of 48) and Bayesian oFDR (`@@OFDR_14@@`, >50% in `@@OFDR_GT50@@`/31 months!)** dominate.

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
"""

DECK5_BODY = r"""
<!-- _class: lead -->
<div class="kicker">adv_fin_ml · learning wiki · 5 of 6</div>

# Parts 4 & 5 · Features & HPC

**Chapters 17–22** · Structural Breaks (SADF), Entropy Features, Three Generations of Microstructure, and High-Performance Computing.

<div class="note">Frontier notebooks: <code>18x_entropy_of_the_tape</code> · <code>19x_order_flow_memory</code> · Distributed sweeps: <code>scripts/sweep.py</code> + <code>gpu-swarm</code></div>

---

<div class="kicker">Chapter 17 · Structural Breaks · Audible PDF pp. 156–166</div>

## Detecting explosive regimes before models break

* **Problem:** Standard regressions assume stable parameters, yet DOGE 2022-10 doubles in 72 hours.
* **CUSUM & Chow-type tests:** detect mean/slope shifts once a candidate break date is tested.
* **SADF / GSADF (Snippets 17.1–17.4):** compute the supremum of backward-expanding Augmented Dickey–Fuller statistics to catch **explosive bubbles** ($\delta > 0$ in $\Delta y_t = \alpha + \beta y_{t-1} + \dots$) in real time.

> **Connection to Chapter 5:** Notebook `05_fractional_differentiation` warned that a single ADF statistic can be fooled across a structural break — SADF tracks the break directly.

---

<div class="kicker">Chapter 18 · Entropy Features · Audible PDF pp. 167–179 · Frontier 18x</div>

## The tape is predictable trade by trade — and random by 256 trades

* **Plug-in entropy** (Snippet 18.1) is biased downward in small samples; subtract from 20 shuffled copies at equal symbol length (`afml.entropy.predictability`).

@@SVG_18X@@

**Panel verdict (`18x`):** `ch18-randomness-grows-with-aggregation` @@BADGE_18@@ — `pred_1 − pred_256 = @@DIFF_18X@@` bits/symbol (**31/31 > 0**, rank corr `-0.89`). Microstructure splits **17/31 bid–ask bounce** (SOL `flip_1 = 0.80`) vs **14/31 sweeps** (BONK `0.39`).

---

<div class="kicker">Chapter 19 · Microstructural Features · Audible PDF pp. 180–186 · Frontier 19x</div>

## Order-flow memory: dollars vs trade counts

* **Three generations:** (1) Tick rule, Roll, Corwin–Schultz (Snippets 19.1–19.2); (2) Kyle's $\lambda$, Amihud's $\lambda$, Hasbrouck's $\lambda$ (as *t*-values); (3) PIN, **VPIN** (`VPIN.pdf`), order-splitting persistence (§19.6.5), and microstructural info $\varphi_\tau$.

@@SVG_19X@@

**Panel verdict (`19x`):** `ch19-flow-persistence` @@BADGE_19@@ — dollar flow IS persistent (**30/31**), yet whale bursts pull `H0` down to `@@H0_19@@` (vs `H0_count = @@H0_CNT_19@@`), turning $2H_0 - 1.5$ negative (`@@HVOL_PRED_19@@` vs measured `@@HVOL_19@@`). Volume scaling $H_0 - 0.5$ matches within CI!

---

<div class="kicker">Chapters 20–22 · HPC & Distributed Sweeps · Audible PDF pp. 187–218</div>

## From `mpPandasObj` to `gpu-swarm`

| AFML Part 5 concept | Book snippets | Modern equivalent in `adv_fin_ml` |
|---|---|---|
| **Vectorise first** (Ch. 20.2) | Snippets 20.1–20.2 | NumPy cumulative sums (`bars.dollar_bars`, `momentum_tstat`, `scipy.signal.lfilter`) |
| **Atoms & molecules** (Ch. 20.4–20.5) | Snippets 20.5–20.13 (`linParts`, `nestedParts`) | Symbol-month work items in `research/panel.csv` (31 items) |
| **Cluster / remote execution** (Ch. 22) | HPC recipes | `scripts/sweep.py` + `gpu-swarm` (free local workers or Kaggle; resumable queue) |
| **Quantum / combinatorial** (Ch. 21) | Snippets 21.1–21.7 | Dynamic integer trajectory optimisation (reference indexed in `book_index.yml`) |
"""

DECK6_BODY = r"""
<!-- _class: lead -->
<div class="kicker">adv_fin_ml · learning wiki · 6 of 6</div>

# Frontier Verdicts & Ecosystem

Every claim tested against a **pre-committed decision rule** on 31 Binance perpetual symbol-months, plus curated `quantresearch.org`, GitHub, and Hugging Face resources.

<div class="tiles">
  <div class="tile"><b class="ok">@@N_SUP@@</b><span>supported</span></div>
  <div class="tile"><b class="mix">@@N_MIX@@</b><span>mixed</span></div>
  <div class="tile"><b class="bad">@@N_NOT@@</b><span>not supported</span></div>
  <div class="tile"><b>@@N_QR@@</b><span>quantresearch chapters</span></div>
</div>

---

<div class="kicker">Empirical Scoreboard · 31 Symbol-Months · 6 Symbols · 23 Calendar Months</div>

## All @@N_CLAIMS@@ quote-verified claims (`research/claims.yml`)

| Ch. | Notebook | Claim tested | Verdict |
|---|---|---|---|
@@CLAIM_ROWS@@

<div class="note">Verdicts apply to this 31-symbol-month crypto perpetual panel only (95% calendar-month cluster bootstrap CIs). See <code>docs/frontier.md</code>.</div>

---

<div class="kicker">Verified Open-Source Ecosystem · docs/ecosystem.md</div>

## Key GitHub repositories for AFML practice

| Repository | Ch. | Role |
|---|---|---|
@@GH_TOP@@

<div class="note">Plus time-series & financial foundation model repos: <code>shiyu-coder/Kronos</code>, <code>amazon-science/chronos-forecasting</code>, <code>google-research/timesfm</code>.</div>

---

<div class="kicker">Verified Open-Source Ecosystem · Hugging Face Hub</div>

## High-frequency datasets & foundation models

| Hugging Face dataset | AFML Ch. | Granularity |
|---|---|---|
@@HF_TOP@@

**Hugging Face checkpoints (`docs/ecosystem.md`):** `NeoQuasar/Kronos-base`, `amazon/chronos-bolt-base`, `google/timesfm-2.0-500m-pytorch`, `Salesforce/moirai-1.1-R-base`, `ProsusAI/finbert`.

---

<div class="kicker">Active Learning Loop · Jane Street socratic-tutor + quantresearch.org</div>

## How to turn this wiki into mastery

1. **Refresh the frontier:** `uv run python scripts/research.py` (pulls new arXiv + OpenAlex papers, verifies quotes, regenerates `frontier.md`, `quantresearch.md`, `ecosystem.md`).
2. **Watch / skim the primary source:** follow chapter links in `docs/quantresearch.md` (Cornell ORIE 5256 slides + 2026 videos) alongside your Audible companion PDF.
3. **Implement & predict:** run notebooks `00`–`07` and `03x`–`19x` (predict first, write `✏️ Your turn`, verify with `check(...)`).
4. **Test your understanding:** ask *"teach me chapter N"* — `socratic-tutor` diagnoses gaps and updates `docs/mastery.md` only on demonstrated performance.
"""


def build_decks() -> tuple[list[tuple[str, str, str]], dict]:
    built_date = datetime.now(UTC).date().isoformat()
    book = yaml.safe_load((ROOT / "research" / "book_index.yml").read_text())
    claims = yaml.safe_load((ROOT / "research" / "claims.yml").read_text())
    qr = yaml.safe_load((ROOT / "research" / "quantresearch.yml").read_text())
    eco = yaml.safe_load((ROOT / "research" / "ecosystem.yml").read_text())

    p03 = experiments.panel("03x")
    p04 = experiments.panel("04x")
    p05 = experiments.panel("05x")
    p11 = experiments.panel("11x")
    p14 = experiments.panel("14x")
    p18 = experiments.panel("18x")
    p19 = experiments.panel("19x")

    n_notebooks = len(list((ROOT / "notebooks").glob("[0-9]*.py")))
    n_supported = sum(c["verdict"] == "supported" for c in claims)
    n_mixed = sum(c["verdict"] == "mixed" for c in claims)
    n_not = sum(c["verdict"] == "not supported" for c in claims)

    rows = [f"| Ch. {int(k)} | {v['title']} | {v['audible_pdf']} | {v['snippets']} |"
            for k, v in book["chapters"].items()]
    ch_rows_1, ch_rows_2, ch_rows_3 = map("\n".join, (rows[:10], rows[10:16], rows[16:]))
    laws_md = "\n".join(
        f'> **Law {lw["number"]} (Ch. {int(lw["chapter"])} · {lw["title"]}):** '
        f'*"{lw["statement"]}"*'
        for lw in book["laws"]
    )
    deck1 = frontmatter("AFML Wiki · 1 · Course Map & Production Chain", built_date) + fill(
        DECK1_BODY, N_NOTEBOOKS=n_notebooks, N_CLAIMS=len(claims), LAWS=laws_md,
        CH_ROWS_1=ch_rows_1, CH_ROWS_2=ch_rows_2, CH_ROWS_3=ch_rows_3,
    )

    svg_03x = chart(
        [
            ("time + next bar", *stats.cluster_ci(p03["time_next_net_bps"], p03["month"]), "#dc3c3d"),
            ("time + triple barrier", *stats.cluster_ci(p03["time_tb_net_bps"], p03["month"]), "#e67e22"),
            ("dollar + triple barrier", *stats.cluster_ci(p03["dollar_tb_net_bps"], p03["month"]), "#dc3c3d"),
            ("CUSUM + triple barrier", *stats.cluster_ci(p03["cusum_tb_net_bps"], p03["month"]), "#dc3c3d"),
        ],
        "03x · Net return per bet after 10 bps taker fees (31 symbol-months, 95% CI)",
        unit=" bps",
    )
    svg_04x = chart(
        [
            ("Overlapping (step=1)", *stats.cluster_ci(p04["fa_over_48"] * 100, p04["month"]), "#dc3c3d"),
            ("Disjoint (step=48)", *stats.cluster_ci(p04["fa_dis_48"] * 100, p04["month"]), "#006c10"),
            ("Uniqueness (t / √48)", *stats.cluster_ci(p04["fa_corr_48"] * 100, p04["month"]), "#257de0"),
        ],
        "04x · 5% test false-alarm rate on shuffled noise at look-back L = 48",
        unit="%",
    )
    svg_05x = chart(
        [
            ("Twin: true spot (OU)", *stats.cluster_ci(p05["H_spot"], p05["month"]), "#257de0"),
            ("Twin: realised (30 rets)", *stats.cluster_ci(p05["H_realised"], p05["month"]), "#e67e22"),
            ("Real crypto data (RV)", *stats.cluster_ci(p05["H_data"], p05["month"]), "#dc3c3d"),
        ],
        "05x · Hurst exponent H: smooth OU twin vs real 5-min realised variance (31 months)",
    )
    deck2 = frontmatter("AFML Wiki · 2 · Part 1: Data Analysis (Ch. 2–5)", built_date) + fill(
        DECK2_BODY,
        SVG_03X=svg_03x, BADGE_03A=badge("not supported"), BADGE_03B=badge("supported"),
        DIFF_03X=ci_str(p03["cusum_tb_net_bps"] - p03["time_next_net_bps"], p03["month"], "+.2f", unit=" bps"),
        SVG_04X=svg_04x, BADGE_04=badge("supported"),
        T_OVER_48=ci_str(p04["abs_t_over_48"], p04["month"]),
        T_DIS_48=ci_str(p04["abs_t_dis_48"], p04["month"]),
        HIT_OVER=f"{(p04['abs_t_over_48'] > 1.96).mean():.0%}",
        HIT_DIS=f"{(p04['abs_t_dis_48'] > 1.96).mean():.0%}",
        SVG_05X=svg_05x, BADGE_05=badge("mixed"),
        H_REAL=ci_str(p05["H_realised"], p05["month"], ".3f"),
        H_GAP=ci_str(p05["H_data"] - p05["H_realised"], p05["month"], "+.3f"),
    )

    deck3 = frontmatter("AFML Wiki · 3 · Part 2: Modelling (Ch. 6–9)", built_date) + DECK3_BODY

    svg_11x = chart(
        [
            ("Honest winner (DSR)", *stats.cluster_ci(p11["honest_dsr"], p11["month"]), "#257de0"),
            ("Gross winner (DSR)", *stats.cluster_ci(p11["gross_dsr"], p11["month"]), "#e67e22"),
            ("Leaky oracle (DSR)", *stats.cluster_ci(p11["leaky_dsr"], p11["month"]), "#dc3c3d"),
            ("Leaky oracle (PBO)", *stats.cluster_ci(p11["leaky_pbo"], p11["month"]), "#006c10"),
        ],
        "11x · DSR & PBO across 31 symbol-months (leaky delay=0 passes 31/31!)",
    )
    svg_14x = chart(
        [
            ("Naive Normal (ρ=0.5)", *stats.cluster_ci(p14["fa_naive_50"] * 100, p14["month"]), "#dc3c3d"),
            ("AFML-2018 iid PSR (ρ=0.5)", *stats.cluster_ci(p14["fa_iid_50"] * 100, p14["month"]), "#e67e22"),
            ("2026 AR(1) PSR (ρ=0.5)", *stats.cluster_ci(p14["fa_ar1_50"] * 100, p14["month"]), "#006c10"),
        ],
        "14x · 5% false-alarm rate on zero-skill AR(1) crypto returns (31 symbol-months)",
        unit="%",
    )
    deck4 = frontmatter("AFML Wiki · 4 · Part 3: Backtesting & Allocation (Ch. 10–16)", built_date) + fill(
        DECK4_BODY,
        SVG_11X=svg_11x, BADGE_11=badge("supported"),
        LEAKY_SR=ci_str(p11["leaky_sharpe"], p11["month"]),
        FIXED_SR=ci_str(p11["oracle_fixed_sharpe"], p11["month"]),
        SVG_14X=svg_14x, BADGE_14=badge("mixed"),
        NEFF_14=f"{p14['n_eff'].mean():.2f}",
        OFDR_14=f"{p14['ofdr_005'].mean():.1%}",
        OFDR_GT50=int((p14["ofdr_005"] > 0.5).sum()),
    )

    svg_18x = chart(
        [
            ("k = 1 trade", *stats.cluster_ci(p18["pred_1"], p18["month"]), "#257de0"),
            ("k = 4 trades", *stats.cluster_ci(p18["pred_4"], p18["month"]), "#257de0"),
            ("k = 16 trades", *stats.cluster_ci(p18["pred_16"], p18["month"]), "#6c8ebf"),
            ("k = 64 trades", *stats.cluster_ci(p18["pred_64"], p18["month"]), "#999999"),
            ("k = 256 trades", *stats.cluster_ci(p18["pred_256"], p18["month"]), "#999999"),
        ],
        "18x · Shuffle-corrected predictability (bits/symbol) by transaction-time aggregation",
    )
    svg_19x = chart(
        [
            ("Signed dollars H0", *stats.cluster_ci(p19["H0"], p19["month"]), "#dc3c3d"),
            ("Signed trade count H0", *stats.cluster_ci(p19["H0_count"], p19["month"]), "#257de0"),
            ("Volume H (measured)", *stats.cluster_ci(p19["H_volume"], p19["month"]), "#006c10"),
            ("Vol H (measured)", *stats.cluster_ci(p19["H_volatility"], p19["month"]), "#006c10"),
            ("Vol H (2·H0 − 1.5 pred)", *stats.cluster_ci(p19["H_volatility_predicted"], p19["month"]), "#e67e22"),
        ],
        "19x · Order-flow H0 and unified scaling predictions (31 symbol-months, 95% CI)",
    )
    deck5 = frontmatter("AFML Wiki · 5 · Parts 4–5: Features & HPC (Ch. 17–22)", built_date) + fill(
        DECK5_BODY,
        SVG_18X=svg_18x, BADGE_18=badge("supported"),
        DIFF_18X=ci_str(p18["pred_1"] - p18["pred_256"], p18["month"], "+.4f"),
        SVG_19X=svg_19x, BADGE_19=badge("not supported"),
        H0_19=ci_str(p19["H0"], p19["month"], ".3f"),
        H0_CNT_19=f"{p19['H0_count'].mean():.3f}",
        HVOL_PRED_19=f"{p19['H_volatility_predicted'].mean():.3f}",
        HVOL_19=f"{p19['H_volatility'].mean():.3f}",
    )

    claim_rows = "\n".join(
        f"| Ch. {int(c['chapter'])} | `{c['experiment'] or 'exercise'}` | "
        f"{trunc(c['claim'], 72)} | {badge(c['verdict'])} |"
        for c in claims
    )
    gh_top = "\n".join(
        f"| [`{r['repo']}`]({r['url']}) | {r['chapters']} | {trunc(r['role'], 68)} |"
        for grp in ("official_author", "afml_companions", "portfolio_and_cv", "backtesting_and_research")
        for r in (eco["github"].get(grp) or [])[: (1 if grp == "official_author" else 3)]
    )
    hf_top = "\n".join(
        f"| [`{d['id']}`]({d['url']}) | {d['chapters']} | {d['granularity']} |"
        for d in eco["huggingface_datasets"][:6]
    )
    deck6 = frontmatter("AFML Wiki · 6 · Frontier Verdicts & Ecosystem", built_date) + fill(
        DECK6_BODY,
        N_SUP=n_supported, N_MIX=n_mixed, N_NOT=n_not, N_QR=len(qr),
        N_CLAIMS=len(claims), CLAIM_ROWS=claim_rows, GH_TOP=gh_top, HF_TOP=hf_top,
    )

    overview_decks = [
        ("01-course-map", "Course Map, Production Chain & Audible PDF Atlas", deck1),
        ("02-part1-data-analysis", "Part 1 · Data Analysis (Ch. 2–5 & 03x, 04x, 05x)", deck2),
        ("03-part2-modelling", "Part 2 · Modelling: Ensembles, Purged CV, Importance & Tuning (Ch. 6–9)", deck3),
        ("04-part3-backtesting", "Part 3 · Backtesting, 2026 Sharpe Inference & HRP (Ch. 10–16 & 11x, 14x)", deck4),
        ("05-part4-features-and-hpc", "Parts 4–5 · Breaks, Entropy, Microstructure & HPC (Ch. 17–22 & 18x, 19x)", deck5),
        ("06-frontier-and-ecosystem", "Frontier Verdicts, quantresearch.org, GitHub & Hugging Face Ecosystem", deck6),
    ]

    ch_subs = {
        "SVG_03X": svg_03x, "BADGE_03A": badge("not supported"), "BADGE_03B": badge("supported"),
        "DIFF_03X": ci_str(p03["cusum_tb_net_bps"] - p03["time_next_net_bps"], p03["month"], "+.2f"),
        "SVG_04X": svg_04x, "BADGE_04": badge("supported"),
        "T_OVER_04": ci_str(p04["abs_t_over_48"], p04["month"]),
        "T_DIS_04": ci_str(p04["abs_t_dis_48"], p04["month"]),
        "SVG_05X": svg_05x, "BADGE_05": badge("mixed"),
        "HREAL_05": ci_str(p05["H_realised"], p05["month"], ".3f"),
        "GAP_05": ci_str(p05["H_data"] - p05["H_realised"], p05["month"], "+.3f"),
        "SVG_11X": svg_11x, "BADGE_11": badge("supported"),
        "LEAKY_SR": ci_str(p11["leaky_sharpe"], p11["month"]),
        "FIXED_SR": ci_str(p11["oracle_fixed_sharpe"], p11["month"]),
        "SVG_14X": svg_14x, "BADGE_14": badge("mixed"),
        "NEFF_14": f"{p14['n_eff'].mean():.2f}",
        "OFDR_14": f"{p14['ofdr_005'].mean():.1%}",
        "OFDR_HI_14": int((p14["ofdr_005"] > 0.5).sum()),
        "SVG_18X": svg_18x, "BADGE_18": badge("supported"),
        "DIFF_18X": ci_str(p18["pred_1"] - p18["pred_256"], p18["month"], "+.4f"),
        "SVG_19X": svg_19x, "BADGE_19": badge("not supported"),
        "H0_19": ci_str(p19["H0"], p19["month"], ".3f"),
        "H0_CNT_19": f"{p19['H0_count'].mean():.3f}",
        "HVOL_PRED_19": f"{p19['H_volatility_predicted'].mean():.3f}",
        "HVOL_19": f"{p19['H_volatility'].mean():.3f}",
    }

    chapter_decks = []
    ch_specs = wiki_chapters.CHAPTER_DECKS
    for idx, spec in enumerate(ch_specs):
        ch = spec["chapter"]
        info = book["chapters"][ch]
        prev_link = f'<a href="{ch_specs[idx - 1]["slug"]}.html">← Ch. {int(ch) - 1}</a> · ' if idx > 0 else ""
        next_link = f' · <a href="{ch_specs[idx + 1]["slug"]}.html">Ch. {int(ch) + 1} →</a>' if idx + 1 < len(ch_specs) else ""
        nav = f'<div class="note"><a href="index.html">← Wiki Index</a> · {prev_link}<b>Chapter {int(ch)} of 22</b>{next_link}</div>'
        tiles_html = "\n".join(
            f'  <div class="tile"><b>{big}</b><span>{html.escape(cap)}</span></div>'
            for big, cap in spec["tiles"]
        )
        qr_entry = qr.get(ch, {})
        qr_bits = []
        for kind, lbl in (("videos", "YouTube"), ("lectures", "Slides"), ("code", "Code")):
            items = qr_entry.get(kind) or []
            if items:
                joined = " · ".join(f"[{trunc(it['title'], 44)}]({it['url']})" for it in items[:3])
                qr_bits.append(f"* **{lbl}:** {joined}")
        qr_block = "\n".join(qr_bits) if qr_bits else "* See `docs/quantresearch.md` for full lecture & paper links."
        nb_html = re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(spec["notebooks"]))
        # a full chapter text replaces the two summary slides
        core = chapter_slides(ch) or (
            f'<div class="kicker">Ch. {int(ch)} · Core Theory & Equations · {html.escape(spec["sections"])}</div>\n\n'
            f"## {spec['slide2_title']}\n"
            f"{fill(spec['slide2_body'], **ch_subs)}\n\n---\n\n"
            f'<div class="kicker">Ch. {int(ch)} · Pitfalls, Benchmarks & Evidence · Audible PDF {html.escape(info["audible_pdf"])}</div>\n\n'
            f"## {spec['slide3_title']}\n"
            f"{fill(spec['slide3_body'], **ch_subs)}"
        )
        body = (
            f"<!-- _class: lead -->\n"
            f'<div class="kicker">{html.escape(spec["part"])} · Chapter {int(ch)} Summary · Audible PDF {html.escape(info["audible_pdf"])}</div>\n\n'
            f"# Ch. {int(ch)} · {info['title']}\n\n"
            f"{spec['thesis']}\n\n"
            f'<div class="tiles">\n{tiles_html}\n</div>\n\n'
            f'<div class="note">Sections: {html.escape(spec["sections"])} · Notebooks: {nb_html}</div>\n\n'
            f"{nav}\n\n---\n\n"
            f"{core}\n\n---\n\n"
            f'<div class="kicker">Ch. {int(ch)} · Exercises & Primary Resources (quantresearch.org)</div>\n\n'
            f"## {spec['slide4_title']}\n"
            f"{fill(spec['slide4_body'], **ch_subs)}\n"
            f"{qr_block}\n\n"
            f"{nav}\n"
        )
        md = frontmatter(f"AFML Ch. {int(ch)} · {info['title']}", built_date) + body
        chapter_decks.append((spec["slug"], f"Ch. {int(ch)} · {info['title']}", md))

    decks = [(slug, label, fit(slug, md)) for slug, label, md in overview_decks + chapter_decks]
    meta = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "html_dir": "wiki/afml/html",
        "marp_cli": MARP_VERSION,
        "overview_count": len(overview_decks),
        "chapter_count": len(chapter_decks),
        "files": [f"{slug}.html" for slug, _, _ in decks] + ["index.html"],
        "sources": [f"{slug}.md" for slug, _, _ in decks],
    }
    return decks, meta


def render_index(decks: list[tuple[str, str, str]], built_date: str) -> str:
    book = yaml.safe_load((ROOT / "research" / "book_index.yml").read_text())["chapters"]
    prog_path = ROOT / "docs" / "progress.yml"
    prog = yaml.safe_load(prog_path.read_text()) if prog_path.exists() else {"chapters": {}, "frontier": {}}

    overviews = [(s, lbl) for s, lbl, _ in decks if not s.startswith("ch")]
    overview_items = "".join(
        f'<li><a href="{slug}.html">{html.escape(label)}</a></li>'
        for slug, label in overviews
    )

    parts_order = [
        "Preamble",
        "Part 1 · Data Analysis",
        "Part 2 · Modelling",
        "Part 3 · Backtesting",
        "Part 4 · Useful Financial Features",
        "Part 5 · High-Performance Computing",
    ]
    by_part: dict[str, list[dict]] = {p: [] for p in parts_order}
    for spec in wiki_chapters.CHAPTER_DECKS:
        by_part.setdefault(spec["part"], []).append(spec)

    chapter_sections = []
    for part in parts_order:
        specs = by_part.get(part) or []
        if not specs:
            continue
        rows = []
        for sp in specs:
            ch = sp["chapter"]
            info = book[ch]
            nbs = html.escape(sp["notebooks"].replace("`", ""))
            cbs = "".join(
                f'<td class="c"><input type="checkbox" data-sec="chapters" data-id="{ch}" data-f="{f}"></td>'
                for f in ("book", "slides", "notebook", "your_turn", "exercises")
            )
            rows.append(
                f"<tr><td><b>Ch. {int(ch)}</b></td>"
                f'<td><a href="{sp["slug"]}.html">{html.escape(info["title"])}</a>'
                f'<div class="meta">PDF {html.escape(info["audible_pdf"])} · {nbs}</div></td>'
                f"{cbs}</tr>"
            )
        chapter_sections.append(
            f"<h3>{html.escape(part)}</h3>"
            "<table><thead><tr><th>Ch.</th><th>Summary Slides &amp; Notebooks</th>"
            "<th class='c'>Book</th><th class='c'>Slides</th><th class='c'>NB</th>"
            "<th class='c'>Code</th><th class='c'>Ex.</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )

    frontier_rows = []
    fr_labels = {
        "03x": "03x · Do better bars and labels make money?",
        "04x": "04x · Overlapping returns manufacture momentum",
        "05x": "05x · Rough volatility: fact or artefact?",
        "11x": "11x · The oracle that passes every test",
        "14x": "14x · Sharpe ratio inference under AR(1) & fat tails",
        "18x": "18x · How random is the tape?",
        "19x": "19x · One number for order flow, volume & volatility?",
    }
    for fid, flbl in fr_labels.items():
        cbs = "".join(
            f'<td class="c"><input type="checkbox" data-sec="frontier" data-id="{fid}" data-f="{f}"></td>'
            for f in ("predicted", "notebook", "your_turn")
        )
        frontier_rows.append(f"<tr><td><code>{fid}</code></td><td>{html.escape(flbl)}</td>{cbs}</tr>")

    seed_json = json.dumps(prog)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>adv_fin_ml · AFML Learning Wiki &amp; Progress Tracker</title>
<style>
body{{font-family:Inter,system-ui,-apple-system,sans-serif;max-width:980px;margin:48px auto;padding:0 24px;color:#191919;line-height:1.5}}
h1{{letter-spacing:-.02em;margin:0 0 6px;font-size:34px}}
h2{{margin:36px 0 12px;font-size:22px;border-bottom:2px solid #e7e7e7;padding-bottom:6px}}
h3{{margin:22px 0 8px;font-size:16px;color:#257de0;text-transform:uppercase;letter-spacing:.06em}}
p.sub{{color:#555;margin:0 0 18px}}
a{{color:#1b64be;text-decoration:none}} a:hover{{text-decoration:underline}}
.navpills{{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0 24px}}
.navpills a{{background:#f3f6fb;border:1px solid #d7e3f4;padding:6px 12px;border-radius:999px;font-size:14px;font-weight:600}}
.prog-box{{background:#f8fafd;border:1.5px solid #dce6f5;border-radius:12px;padding:16px 20px;margin:18px 0 28px}}
.bar-bg{{background:#e4eaf2;height:14px;border-radius:999px;overflow:hidden;margin:10px 0}}
.bar-fg{{background:#257de0;height:100%;width:0%;transition:width .25s ease}}
.prog-head{{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}}
.btn{{background:#fff;border:1px solid #c5d1e0;border-radius:8px;padding:5px 11px;font-size:13px;cursor:pointer;font-weight:600;color:#191919}}
.btn:hover{{background:#eef4fc}}
ol.ov{{padding-left:22px}} ol.ov li{{margin:8px 0;font-size:17px}}
table{{width:100%;border-collapse:collapse;font-size:15px;margin-bottom:14px}}
th,td{{padding:7px 8px;border-bottom:1px solid #ececec;text-align:left;vertical-align:middle}}
th{{font-size:13px;color:#666;border-bottom:2px solid #d0d7de}}
td.c,th.c{{text-align:center;width:54px}}
input[type=checkbox]{{width:16px;height:16px;accent-color:#257de0;cursor:pointer}}
.meta{{font-size:12.5px;color:#666;margin-top:2px}}
small.ft{{color:#666;display:block;margin-top:36px}}
</style></head><body>
<h1>adv_fin_ml · AFML Learning Wiki</h1>
<p class="sub">28 interactive Marp slide decks (6 part overviews + 22 chapter summaries) for <em>Advances in Financial Machine Learning</em> — uniting real-data notebooks, Audible companion PDF pointers, <code>quantresearch.org</code>, 31-symbol-month sweeps, and verified GitHub/Hugging Face resources.</p>
<div class="navpills">
  <a href="https://github.com/neeland/adv_fin_ml" target="_blank" rel="noopener">GitHub Repo</a>
  <a href="https://huggingface.co/neelan" target="_blank" rel="noopener">Hugging Face Project</a>
  <a href="https://quantresearch.org/" target="_blank" rel="noopener">quantresearch.org</a>
  <a href="https://github.com/lopezdeprado/FDR-in-Finance" target="_blank" rel="noopener">lopezdeprado/FDR-in-Finance</a>
</div>

<div class="prog-box">
  <div class="prog-head">
    <div><strong id="prog-label">Progress: 0 / 131 milestones (0.0%)</strong> <span id="prog-detail" style="color:#666;font-size:14px"></span></div>
    <div>
      <button class="btn" id="btn-export">Export JSON</button>
      <label class="btn" style="display:inline-block">Import JSON<input type="file" id="btn-import" accept=".json" hidden></label>
      <button class="btn" id="btn-reset">Reset to repo</button>
    </div>
  </div>
  <div class="bar-bg"><div class="bar-fg" id="prog-bar"></div></div>
  <div style="font-size:13px;color:#555">Saves automatically in your browser (<code>localStorage</code>). Sync back to git anytime via <code>uv run python scripts/progress.py import afml-progress.json</code>.</div>
</div>

<h2>Part Overviews &amp; Frontier Atlas (6 Decks)</h2>
<ol class="ov">{overview_items}</ol>

<h2>Chapter-by-Chapter Summary Slides &amp; Progress Tracker (Chapters 1–22)</h2>
{''.join(chapter_sections)}

<h2>Frontier Experiments Checklist (31-Symbol-Month Sweeps)</h2>
<table><thead><tr><th>Exp.</th><th>Experiment</th><th class="c">Predict</th><th class="c">NB</th><th class="c">Code</th></tr></thead>
<tbody>{''.join(frontier_rows)}</tbody></table>

<small class="ft">Built {built_date} by <code>uv run python scripts/build_wiki.py</code> using Marp CLI {MARP_VERSION} ({len(decks)} decks).</small>
<script>
const KEY = "adv_fin_ml_progress_v1";
const SEED = {seed_json};
function loadState(){{
  try {{ const s = JSON.parse(localStorage.getItem(KEY) || "null"); if (s && s.chapters) return s; }} catch(e){{}}
  return JSON.parse(JSON.stringify(SEED));
}}
let state = loadState();
function saveState(){{ localStorage.setItem(KEY, JSON.stringify(state)); }}
function refreshUI(){{
  let chDone=0, chTot=0, frDone=0, frTot=0;
  document.querySelectorAll("input[type=checkbox][data-sec]").forEach(cb => {{
    const sec = cb.dataset.sec, id = cb.dataset.id, f = cb.dataset.f;
    const val = !!(state[sec] && state[sec][id] && state[sec][id][f]);
    cb.checked = val;
    if (sec === "chapters"){{ chTot++; if (val) chDone++; }} else {{ frTot++; if (val) frDone++; }}
  }});
  const done = chDone + frDone, tot = chTot + frTot, pct = tot ? (100*done/tot) : 0;
  document.getElementById("prog-label").textContent = `Progress: ${{done}} / ${{tot}} milestones (${{pct.toFixed(1)}}%)`;
  document.getElementById("prog-detail").textContent = `· Chapters ${{chDone}}/${{chTot}} · Frontier ${{frDone}}/${{frTot}}`;
  document.getElementById("prog-bar").style.width = `${{pct.toFixed(1)}}%`;
}}
document.querySelectorAll("input[type=checkbox][data-sec]").forEach(cb => {{
  cb.addEventListener("change", () => {{
    const sec = cb.dataset.sec, id = cb.dataset.id, f = cb.dataset.f;
    state[sec] = state[sec] || {{}}; state[sec][id] = state[sec][id] || {{}};
    state[sec][id][f] = cb.checked; saveState(); refreshUI();
  }});
}});
document.getElementById("btn-export").addEventListener("click", () => {{
  const blob = new Blob([JSON.stringify(state, null, 2)], {{type:"application/json"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "afml-progress.json"; a.click();
}});
document.getElementById("btn-import").addEventListener("change", e => {{
  const file = e.target.files[0]; if (!file) return;
  const r = new FileReader();
  r.onload = () => {{ try {{ state = JSON.parse(r.result); saveState(); refreshUI(); }} catch(err){{ alert("Invalid JSON"); }} }};
  r.readAsText(file);
}});
document.getElementById("btn-reset").addEventListener("click", () => {{
  if (confirm("Reset browser checkboxes to repo docs/progress.yml?")){{
    state = JSON.parse(JSON.stringify(SEED)); saveState(); refreshUI();
  }}
}});
refreshUI();
</script></body></html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-html", action="store_true",
                    help="write wiki/afml/src/*.md only; skip marp-cli HTML compilation")
    args = ap.parse_args()

    decks, meta = build_decks()
    built_date = meta["built_at"][:10]
    SRC.mkdir(parents=True, exist_ok=True)
    for slug, _, content in decks:
        (SRC / f"{slug}.md").write_text(content.lstrip("\n"))
    (HTML_DIR / "img").mkdir(parents=True, exist_ok=True)
    for name, svg in CHARTS.items():
        (HTML_DIR / "img" / f"{name}.svg").write_text(svg + "\n")
    index_html = render_index(decks, built_date)
    (SRC / "index.html").write_text(index_html)

    if not args.no_html:
        cmd = [
            "npx", "-y", f"@marp-team/marp-cli@{MARP_VERSION}",
            "--html", "--allow-local-files", "-I", str(SRC), "-o", str(HTML_DIR),
        ]
        subprocess.run(cmd, check=True)
        for slug, _, _ in decks:
            page = HTML_DIR / f"{slug}.html"
            page.write_text(page.read_text().replace(IMG_FROM_SRC, "img/"))
        (HTML_DIR / "index.html").write_text(index_html)
        (WIKI / "export.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(f"✅ Compiled {len(decks)} Marp decks → {HTML_DIR.relative_to(ROOT)}/index.html")
    else:
        print(f"✅ Rendered {len(decks)} Marp sources → {SRC.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
