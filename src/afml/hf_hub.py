"""Hugging Face Hub integration for adv_fin_ml (datasets, baseline models, Spaces & leaderboards).

Centralises repo identifiers, honest model/dataset card generation, reproducible baseline model
logging (Ch. 3 meta-labeller, Ch. 6 uniqueness-capped bagging vs. default RF), and a GIFT-Eval /
FinVerse leaderboard submission scaffold. Never uploads copyrighted raw data or book files.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from afml import bars, cv, data, features, filters, labeling, weights

HF_USER = "neelan"
DATASET_REPO = f"{HF_USER}/adv-fin-ml-benchmarks"
MODEL_REPO = f"{HF_USER}/adv-fin-ml-baselines"
SPACE_REPO = f"{HF_USER}/adv-fin-ml"
COLLECTION_TITLE = "Advances in Financial Machine Learning (adv_fin_ml)"
GITHUB_URL = "https://github.com/neeland/adv_fin_ml"
WIKI_URL = "https://neeland.github.io/adv_fin_ml/"

UPSTREAM_DATASETS = [
    "Obliviongt/binance-futures-aggtrades",
    "cryptohftdata/binance-futures-top10",
    "tradecatlabs/binance-futures-ohlcv-2018-2026",
    "Zihan1004/FNSPID",
]
UPSTREAM_MODELS = [
    "NeoQuasar/Kronos-base",
    "amazon/chronos-bolt-base",
    "google/timesfm-2.0-500m-pytorch",
    "Salesforce/moirai-1.1-R-base",
    "ProsusAI/finbert",
]
LEADERBOARD_SPACES = [
    "LG-AI-Research/FinVerse",
    "Salesforce/GIFT-Eval",
    "Real-TSF/TIME-leaderboard",
]


def gift_eval_config(model_name: str = "adv-fin-ml-baseline",
                     model_link: str = f"https://huggingface.co/{MODEL_REPO}",
                     code_link: str = GITHUB_URL) -> dict:
    """Return a schema-valid config.json template for Salesforce/GIFT-Eval PR submissions."""
    return {
        "model": model_name,
        "model_type": "statistical",
        "model_dtype": "float64",
        "model_link": model_link,
        "code_link": code_link,
        "org": HF_USER,
        "testdata_leakage": "No",
        "replication_code_available": "Yes",
    }


def build_dataset_card(root: Path) -> str:
    """Generate a Hugging Face Dataset Card documenting all 31-symbol-month frozen sweeps."""
    import yaml  # dev dependency: only needed when publishing

    claims = yaml.safe_load((root / "research" / "claims.yml").read_text()) or []
    panel = pd.read_csv(root / "research" / "panel.csv")
    rows = "\n".join(
        f"| Ch. {int(c['chapter'])} | `{c['experiment'] or 'exercise'}` | "
        f"`{c['id']}` | **{c['verdict']}** |"
        for c in claims
    )
    n_sym = panel["symbol"].nunique()
    n_mo = panel["month"].nunique()
    space_url = f"https://huggingface.co/spaces/{SPACE_REPO}"
    ds_src = "https://huggingface.co/datasets/Obliviongt/binance-futures-aggtrades"
    return f"""---
license: mit
task_categories:
  - tabular-classification
  - time-series-forecasting
tags:
  - finance
  - quantitative-finance
  - afml
  - crypto
  - backtesting
  - purged-cv
  - sharpe-ratio
pretty_name: Advances in Financial Machine Learning — 31-Symbol-Month Benchmark Panel
---

# adv_fin_ml · 31-Symbol-Month Empirical Benchmark Panel

Frozen empirical sweep outputs, pre-committed claim verdicts, and structural metadata from
[`neeland/adv_fin_ml`]({GITHUB_URL}) — a code-first implementation of Marcos López de Prado's
*Advances in Financial Machine Learning* (Wiley, 2018) evaluated on real Binance USDT perpetual
futures trades ([`Obliviongt/binance-futures-aggtrades`]({ds_src})).

* **Interactive 28-deck Marp Learning Wiki:** [GitHub Pages]({WIKI_URL}) · [HF Space]({space_url})
* **Baseline Models:** [`{MODEL_REPO}`](https://huggingface.co/{MODEL_REPO})
* **Panel coverage:** `{len(panel)}` symbol-months across `{n_sym}` perpetual contracts and
  `{n_mo}` calendar months (95% calendar-month cluster bootstrap intervals).

## Frozen Frontier Verdicts (`research/claims.yml`)

| Ch. | Experiment | Claim ID | Verdict |
|---|---|---|---|
{rows}

## Files Included

* `panel.csv` — the 31 symbol-month evaluation panel (2022–2026)
* `results/{{03x,04x,05x,11x,14x,18x,19x}}.csv` — frozen per-symbol-month sweep tables
* `claims.yml` — quote-verified literature claims & pre-committed falsification rules
* `book_index.yml`, `quantresearch.yml`, `ecosystem.yml` — chapter/lecture/ecosystem metadata
"""


def train_and_log_baselines(out_dir: Path, trades: pd.DataFrame | None = None) -> dict:
    """Train honest AFML baseline models (Ch. 3, Ch. 6, Ch. 7) and save checkpoints + metrics.

    Uses real DOGE/USDT perpetual trades (default month, or smoke slice when AFML_SMOKE=1) and
    evaluates every model strictly under PurgedKFold(5) so OOB leakage vs. honest purged-CV
    performance is logged transparently.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if trades is None:
        trades = data.load_trades()
    db = bars.dollar_bars(trades, trades["dollar"].sum() / 6000)
    close = db["close"]
    gap = bars.spans_silence(db)
    vol = labeling.ewm_vol(close, span=100, skip=gap)
    feats = features.bar_features(db, skip=gap)

    # 1. Chapter 3: CUSUM + triple-barrier meta-labeller (purged 5-fold CV)
    side = filters.cusum_filter(close, 1.5 * vol, return_side=True, skip=gap)
    side = side[side.index >= close.index[100]]  # the volatility estimate needs a warm-up
    t1_cusum = labeling.vertical_barrier(side.index, close, n_bars=20).dropna()
    t1_cusum = t1_cusum[~labeling.crosses(t1_cusum, gap)]
    side = side[t1_cusum.index]
    meta = labeling.triple_barrier(close, side.index, vol * np.sqrt(20), t1_cusum, pt_sl=(1, 1),
                                   side=side)
    X_m = feats.reindex(meta.index).assign(side=meta["side"])
    ok_m = X_m.notna().all(axis=1)
    X_m, y_m, t1_m = X_m[ok_m], meta.loc[ok_m, "label"], meta.loc[ok_m, "t1"]

    rf_meta = RandomForestClassifier(
        n_estimators=200, max_features=1, min_weight_fraction_leaf=0.05,
        class_weight="balanced_subsample", n_jobs=-1, random_state=0,
    )
    pkf_m = cv.PurgedKFold(n_splits=5, t1=t1_m, embargo_pct=0.01)
    meta_acc = float(cv.cv_score(rf_meta, X_m, y_m, pkf_m, scoring="accuracy").mean())
    meta_nll = float(cv.cv_score(rf_meta, X_m, y_m, pkf_m).mean())
    rf_meta.fit(X_m, y_m)
    joblib.dump(rf_meta, out_dir / "ch03_meta_labeler_rf.joblib")

    # 2. Chapters 6 & 7: Overlapping 50-bar labels — Default RF vs. uniqueness-capped Bagging
    t1_ov = labeling.vertical_barrier(close.index[::2], close, n_bars=50).dropna()
    t1_ov = t1_ov[~labeling.crosses(t1_ov, gap)]
    ret_ov = close.reindex(t1_ov.to_numpy()).to_numpy() / close.reindex(t1_ov.index).to_numpy() - 1
    y_ov = pd.Series(np.sign(ret_ov), index=t1_ov.index)
    X_ov = feats.reindex(t1_ov.index)
    ok_ov = X_ov.notna().all(axis=1) & (y_ov != 0)
    X_ov, y_ov, t1_ov = X_ov[ok_ov], y_ov[ok_ov], t1_ov[ok_ov]
    u_bar = float(weights.average_uniqueness(close.index, t1_ov).mean())
    pkf_ov = cv.PurgedKFold(n_splits=5, t1=t1_ov, embargo_pct=0.02)

    rf_def = RandomForestClassifier(n_estimators=200, oob_score=True, n_jobs=-1, random_state=0)
    rf_def.fit(X_ov, y_ov)
    def_acc = float(cv.cv_score(rf_def, X_ov, y_ov, pkf_ov, scoring="accuracy").mean())
    def_nll = float(cv.cv_score(rf_def, X_ov, y_ov, pkf_ov).mean())
    joblib.dump(rf_def, out_dir / "ch06_rf_default.joblib")

    bag_u = BaggingClassifier(
        DecisionTreeClassifier(max_features=1, min_weight_fraction_leaf=0.05),
        n_estimators=200, max_samples=u_bar, oob_score=True, n_jobs=-1, random_state=0,
    )
    bag_u.fit(X_ov, y_ov)
    bag_acc = float(cv.cv_score(bag_u, X_ov, y_ov, pkf_ov, scoring="accuracy").mean())
    bag_nll = float(cv.cv_score(bag_u, X_ov, y_ov, pkf_ov).mean())
    joblib.dump(bag_u, out_dir / "ch06_bagged_uniqueness.joblib")

    summary = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": "Obliviongt/binance-futures-aggtrades",
        "smoke_mode": data.smoke(),
        "n_trades": int(len(trades)),
        "n_dollar_bars": int(len(db)),
        "models": {
            "ch03_meta_labeler_rf": {
                "file": "ch03_meta_labeler_rf.joblib",
                "n_samples": int(len(y_m)),
                "primary_precision": float(y_m.mean()),
                "purged_cv_accuracy": meta_acc,
                "purged_cv_neg_log_loss": meta_nll,
            },
            "ch06_rf_default": {
                "file": "ch06_rf_default.joblib",
                "n_samples": int(len(y_ov)),
                "avg_uniqueness": u_bar,
                "oob_accuracy": float(rf_def.oob_score_),
                "purged_cv_accuracy": def_acc,
                "oob_minus_purged_gap": float(rf_def.oob_score_ - def_acc),
                "purged_cv_neg_log_loss": def_nll,
            },
            "ch06_bagged_uniqueness": {
                "file": "ch06_bagged_uniqueness.joblib",
                "n_samples": int(len(y_ov)),
                "avg_uniqueness": u_bar,
                "oob_accuracy": float(bag_u.oob_score_),
                "purged_cv_accuracy": bag_acc,
                "oob_minus_purged_gap": float(bag_u.oob_score_ - bag_acc),
                "purged_cv_neg_log_loss": bag_nll,
            },
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "gift_eval_config_template.json").write_text(
        json.dumps(gift_eval_config(), indent=2) + "\n"
    )
    (out_dir / "README.md").write_text(build_model_card(summary))
    return summary


def build_model_card(summary: dict) -> str:
    """Generate an honest Hugging Face Model Card with YAML model-index metadata."""
    m = summary["models"]
    ch3 = m["ch03_meta_labeler_rf"]
    ch6d = m["ch06_rf_default"]
    ch6u = m["ch06_bagged_uniqueness"]
    ds_url = f"https://huggingface.co/datasets/{DATASET_REPO}"
    tbl = "\n".join([
        "| Checkpoint | Rows | Avg $\\bar u$ | OOB Acc | Purged Acc | OOB − Purged | Neg LogLoss |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `ch03_meta_labeler_rf.joblib` | {ch3['n_samples']:,} | – | – | "
        f"`{ch3['purged_cv_accuracy']:.4f}` | – | `{ch3['purged_cv_neg_log_loss']:.4f}` |",
        f"| `ch06_rf_default.joblib` | {ch6d['n_samples']:,} | `{ch6d['avg_uniqueness']:.4f}` | "
        f"`{ch6d['oob_accuracy']:.4f}` | `{ch6d['purged_cv_accuracy']:.4f}` | "
        f"**`{ch6d['oob_minus_purged_gap']:+.4f}`** | `{ch6d['purged_cv_neg_log_loss']:.4f}` |",
        f"| `ch06_bagged_uniqueness.joblib` | {ch6u['n_samples']:,} | "
        f"`{ch6u['avg_uniqueness']:.4f}` | `{ch6u['oob_accuracy']:.4f}` | "
        f"`{ch6u['purged_cv_accuracy']:.4f}` | "
        f"**`{ch6u['oob_minus_purged_gap']:+.4f}`** | `{ch6u['purged_cv_neg_log_loss']:.4f}` |",
    ])
    return f"""---
license: mit
library_name: scikit-learn
datasets:
  - Obliviongt/binance-futures-aggtrades
  - {DATASET_REPO}
tags:
  - finance
  - quantitative-finance
  - afml
  - purged-cv
  - meta-labeling
  - bagging
  - tabular-classification
model-index:
  - name: adv-fin-ml-baselines
    results:
      - task:
          type: tabular-classification
          name: AFML Financial Meta-Labelling & Overlapping-Label Diagnostics
        dataset:
          type: Obliviongt/binance-futures-aggtrades
          name: Binance DOGE/USDT Perpetual AggTrades
        metrics:
          - type: accuracy
            name: Ch03 Meta-Labeller Purged 5-Fold CV Accuracy
            value: {ch3['purged_cv_accuracy']:.4f}
          - type: accuracy
            name: Ch06 Default RF OOB Accuracy (Inflated)
            value: {ch6d['oob_accuracy']:.4f}
          - type: accuracy
            name: Ch06 Default RF Purged 5-Fold CV Accuracy
            value: {ch6d['purged_cv_accuracy']:.4f}
          - type: accuracy
            name: Ch06 Uniqueness-Capped Bagging Purged 5-Fold CV Accuracy
            value: {ch6u['purged_cv_accuracy']:.4f}
---

# adv_fin_ml · Reproducible AFML Baseline Models

Honest, leakage-controlled scikit-learn baselines from [`neeland/adv_fin_ml`]({GITHUB_URL}),
trained on real Binance DOGE/USDT perpetual dollar bars (`{summary['n_trades']:,}` trades →
`{summary['n_dollar_bars']:,}` dollar bars) and evaluated under **AFML Ch. 7 `PurgedKFold`**.

> **Honest empirical disclosure:** None of these bar-feature baselines has tradable alpha after
> 10 bps round-trip taker fees (see the 31-symbol-month panel in [`{DATASET_REPO}`]({ds_url})).
> Their scientific purpose is demonstrating **OOB accuracy inflation under overlapping labels**
> (AFML Ch. 6) and **honest purged cross-validation** (AFML Ch. 7).

## Evaluation Summary (`metrics.json`)

{tbl}

## Leaderboard Readiness

This repository includes `gift_eval_config_template.json` matching the
[`Salesforce/GIFT-Eval`](https://huggingface.co/spaces/Salesforce/GIFT-Eval) PR schema. Note that
GIFT-Eval and [`LG-AI-Research/FinVerse`](https://huggingface.co/spaces/LG-AI-Research/FinVerse)
rank **probabilistic time-series forecasting models** across full multi-dataset benchmark suites
(not single-asset tabular classifiers); evaluate foundation checkpoints (`NeoQuasar/Kronos-base`,
`amazon/chronos-bolt-base`, `google/timesfm-2.0-500m-pytorch`) before submitting an external PR.
"""


def build_space_readme() -> str:
    """YAML frontmatter + README for the static Hugging Face Space hosting wiki/afml/html/."""
    return f"""---
title: AFML Learning Wiki
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: mit
---

# adv_fin_ml · Interactive AFML Learning Wiki

Static hosting of all 28 compiled Marp slide decks (6 Part Overviews + 22 Chapter Summaries) and
the interactive study Progress Tracker from [`neeland/adv_fin_ml`]({GITHUB_URL}).

* **Benchmarks Dataset:** [`{DATASET_REPO}`](https://huggingface.co/datasets/{DATASET_REPO})
* **Baseline Models:** [`{MODEL_REPO}`](https://huggingface.co/{MODEL_REPO})
"""
