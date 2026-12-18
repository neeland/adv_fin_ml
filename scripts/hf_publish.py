"""Publish and sync the adv_fin_ml Hugging Face project (Dataset, Models, Static Space, Collection).

    uv run python scripts/hf_publish.py --dry-run    # build artifacts under data/cache/hf_stage
    uv run python scripts/hf_publish.py              # publish repos + collection on HF Hub

Publishes strictly derived empirical results, baseline models, and compiled Marp HTML decks —
NEVER uploads copyrighted books or raw exchange downloads from data/raw/.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi

from afml import hf_hub

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "data" / "cache" / "hf_stage"


def stage_dataset(stage_dir: Path) -> Path:
    ds_dir = stage_dir / "dataset"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    (ds_dir / "results").mkdir(parents=True)
    for name in ("panel.csv", "claims.yml", "book_index.yml", "quantresearch.yml", "ecosystem.yml"):
        src = ROOT / "research" / name
        if src.exists():
            shutil.copy2(src, ds_dir / name)
    for csv in sorted((ROOT / "research" / "results").glob("*.csv")):
        shutil.copy2(csv, ds_dir / "results" / csv.name)
    (ds_dir / "README.md").write_text(hf_hub.build_dataset_card(ROOT))
    return ds_dir


def stage_space(stage_dir: Path) -> Path:
    sp_dir = stage_dir / "space"
    if sp_dir.exists():
        shutil.rmtree(sp_dir)
    shutil.copytree(ROOT / "wiki" / "afml" / "html", sp_dir)
    (sp_dir / "README.md").write_text(hf_hub.build_space_readme())
    return sp_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true",
                    help="stage dataset, baselines, and cards locally without uploading")
    ap.add_argument("--smoke", action="store_true",
                    help="train baseline models on smoke slice instead of full default month")
    ap.add_argument("--skip-models", action="store_true",
                    help="skip baseline training/upload (sync dataset + space + collection)")
    ap.add_argument("--upload-staged", action="store_true",
                    help="upload already-staged artifacts without retraining")
    ap.add_argument("--collection-only", action="store_true",
                    help="only create/sync the Hugging Face Collection")
    args = ap.parse_args()

    if args.smoke:
        os.environ["AFML_SMOKE"] = "1"

    STAGE.mkdir(parents=True, exist_ok=True)
    ds_dir = STAGE / "dataset"
    sp_dir = STAGE / "space"
    model_dir = STAGE / "models"
    if not args.upload_staged and not args.collection_only:
        ds_dir = stage_dataset(STAGE)
        sp_dir = stage_space(STAGE)
        if not args.skip_models:
            summary = hf_hub.train_and_log_baselines(model_dir)
            m = summary["models"]
            g_def = m["ch06_rf_default"]["oob_minus_purged_gap"]
            g_u = m["ch06_bagged_uniqueness"]["oob_minus_purged_gap"]
            print(
                f"✅ Trained & staged 3 baseline models "
                f"(default RF OOB−purged gap: {g_def:+.4f}, uniqueness-capped gap: {g_u:+.4f})"
            )

    if args.dry_run:
        print(f"✅ Dry-run staged under {STAGE.relative_to(ROOT)} (dataset, models, space)")
        return 0

    api = HfApi()
    me = api.whoami()["name"]
    print(f"Authenticated on Hugging Face Hub as: {me}")

    if not args.collection_only:
        # 1. Dataset repo
        api.create_repo(hf_hub.DATASET_REPO, repo_type="dataset", exist_ok=True)
        api.upload_folder(
            folder_path=str(ds_dir), repo_id=hf_hub.DATASET_REPO, repo_type="dataset",
            commit_message="Sync 31-symbol-month AFML benchmark panel & verified metadata",
        )
        print(f"✅ Published Dataset: https://huggingface.co/datasets/{hf_hub.DATASET_REPO}")

        # 2. Baseline Models repo
        if not args.skip_models:
            api.create_repo(hf_hub.MODEL_REPO, repo_type="model", exist_ok=True)
            api.upload_folder(
                folder_path=str(model_dir), repo_id=hf_hub.MODEL_REPO, repo_type="model",
                commit_message="Log honest AFML Ch. 3 & Ch. 6–7 baselines + purged-CV metrics",
            )
            print(f"✅ Published Models: https://huggingface.co/{hf_hub.MODEL_REPO}")

        # 3. Static Wiki Space
        api.create_repo(hf_hub.SPACE_REPO, repo_type="space", space_sdk="static", exist_ok=True)
        api.upload_folder(
            folder_path=str(sp_dir), repo_id=hf_hub.SPACE_REPO, repo_type="space",
            commit_message="Deploy 28-deck AFML Marp Learning Wiki & Progress Tracker",
        )
        print(f"✅ Published Space: https://huggingface.co/spaces/{hf_hub.SPACE_REPO}")

    # 4. Collection uniting project repos, upstream HF assets, and relevant leaderboards
    existing = {c.title: c for c in api.list_collections(owner=me)}
    if hf_hub.COLLECTION_TITLE in existing:
        col = existing[hf_hub.COLLECTION_TITLE]
    else:
        col = api.create_collection(
            title=hf_hub.COLLECTION_TITLE,
            namespace=me,
            description=(
                "AFML (López de Prado) hub: 31-symbol-month benchmarks, purged-CV baselines, "
                "28-deck Marp wiki, tick datasets, TS models & leaderboards."
            ),
            private=False,
        )
    items = [
        (hf_hub.SPACE_REPO, "space", "Interactive 28-deck Marp Learning Wiki + Progress Tracker"),
        (hf_hub.DATASET_REPO, "dataset", "31-symbol-month AFML empirical sweep panel & claims"),
        (hf_hub.MODEL_REPO, "model", "Honest Ch. 3 & Ch. 6–7 AFML baseline models (purged CV)"),
        *[(d, "dataset", "Upstream financial dataset cataloged in adv_fin_ml")
          for d in hf_hub.UPSTREAM_DATASETS],
        *[(m, "model", "Time-series / financial foundation model in ecosystem")
          for m in hf_hub.UPSTREAM_MODELS],
        *[(s, "space", "Relevant financial / time-series forecasting HF leaderboard")
          for s in hf_hub.LEADERBOARD_SPACES],
    ]
    for item_id, item_type, note in items:
        try:
            api.add_collection_item(
                collection_slug=col.slug, item_id=item_id, item_type=item_type,
                note=note, exists_ok=True,
            )
        except Exception as exc:
            print(f"  ⚠️ skipped collection item {item_id} ({item_type}): {exc}")
    print(f"✅ Updated Collection: https://huggingface.co/collections/{col.slug}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
