"""The research pipeline, offline: the quote check is what makes the claims trustworthy."""

import re
from datetime import date

import pytest

import research

CHAPTERS = {"04": {"title": "Sample weights", "query": "", "keywords": ["overlap"]}}
PAPER = {"id": "arxiv:1", "title": "On overlap", "authors": ["A. One", "B. Two", "C. Three"],
         "published": "2026-01-01", "venue": "arXiv preprint", "url": "https://arxiv.org/abs/1",
         "abstract": "We find that “overlap” inflates t-statistics in stock returns.",
         "citations": None, "first_seen": "2026-01-02"}
STORE = {"updated": "2026-02-01", "papers": {"arxiv:1": PAPER},
         "chapters": {"04": [{"id": "arxiv:1", "score": 5}]}}
CLAIM = {"id": "c1", "chapter": "04", "source": "arxiv:1", "claim": "Overlap inflates t.",
         "quote": '"overlap"  inflates\n t-statistics', "status": "established", "test": "rule",
         "experiment": None, "verdict": "not run"}


def test_quote_matches_despite_whitespace_and_curly_quotes():
    assert research.verify([CLAIM], STORE, CHAPTERS) == []


@pytest.mark.parametrize("change, message", [
    ({"quote": "overlap deflates t-statistics"}, "quote not found"),
    ({"quote": "  "}, "quote not found"),
    ({"source": "arxiv:2"}, "not in the radar"),
    ({"status": "proven"}, "status must be"),
    ({"chapter": "99"}, "unknown chapter"),
    ({"experiment": "99x_missing"}, "does not exist"),
    ({"verdict": "supported"}, "needs an experiment and a finding"),
])
def test_bad_claims_are_rejected(change, message):
    assert message in " ".join(research.verify([CLAIM | change], STORE, CHAPTERS))


def test_score_needs_topic_and_finance_and_prefers_recent():
    today = date(2026, 2, 1)
    new = research.score(PAPER, ["overlap"], today)
    assert new > research.score(PAPER | {"published": "2022-01-01"}, ["overlap"], today) > 0
    assert research.score(PAPER, ["entropy"], today) == 0
    assert research.score(PAPER, ["overlap"], today, require="asset pricing") == 0
    chem = PAPER | {"abstract": "Overlap of orbitals: accuracy trade-offs."}
    assert research.score(chem, ["overlap"], today) == 0


def test_merge_joins_preprint_and_journal_versions():
    journal = PAPER | {"id": "doi:10/x", "title": "On Overlap.", "venue": "J. Finance",
                       "citations": 7}
    (one,) = research.merge([PAPER, journal])
    assert (one["id"], one["venue"], one["citations"]) == ("arxiv:1", "J. Finance", 7)


def test_report_marks_only_papers_new_since_the_first_run():
    fresh = PAPER | {"id": "arxiv:3", "title": "Newer overlap", "first_seen": "2026-02-01"}
    store = STORE | {"papers": {"arxiv:1": PAPER, "arxiv:3": fresh},
                     "chapters": {"04": [{"id": "arxiv:1"}, {"id": "arxiv:3"}]}}
    text = research.report(store, [CLAIM], CHAPTERS)
    assert "🆕 [Newer overlap]" in text and "🆕 [On overlap]" not in text
    assert "One et al. 2026" in text


def test_committed_claims_and_report_are_current():
    """Every committed claim passes, and generated frontier + quantresearch docs are current."""
    import json

    import yaml

    chapters = yaml.safe_load(research.CHAPTERS.read_text())
    store, claims = json.loads(research.RADAR.read_text()), research.load_claims()
    qr = research.load_quantresearch()
    eco = research.load_ecosystem()
    assert research.verify(claims, store, chapters) == []
    assert research.REPORT.read_text() == research.report(store, claims, chapters, qr=qr)
    assert research.QR_DOC.read_text() == research.quantresearch_guide(qr, chapters)
    assert research.ECO_DOC.read_text() == research.ecosystem_guide(eco)
    # Every quantresearch.yml entry has valid https URLs and covers every chapter in chapters.yml
    assert set(chapters) <= set(qr)
    for entry in qr.values():
        for kind in ("lectures", "videos", "code", "papers"):
            for item in entry.get(kind, []):
                assert item["title"].strip() and item["url"].startswith("https://")
    for group in (eco.get("github") or {}).values():
        for item in group:
            assert item["url"].startswith("https://github.com/")
    for item in eco.get("huggingface_datasets", []):
        assert item["url"].startswith("https://huggingface.co/datasets/")
    for item in eco.get("huggingface_models", []):
        assert item["url"].startswith("https://huggingface.co/")


def test_marp_wiki_sources_build_cleanly():
    """All 28 Marp wiki decks (6 overviews + 22 chapters) build cleanly without placeholders."""
    import build_wiki

    decks, meta = build_wiki.build_decks()
    assert len(decks) == 28
    assert meta["overview_count"] == 6 and meta["chapter_count"] == 22
    assert len(meta["sources"]) == 28
    for slug, label, md in decks:
        assert label.strip()
        assert "marp: true" in md and "math: katex" in md
        assert "@@" not in md, f"unreplaced placeholder in {slug}"
        src = build_wiki.SRC / f"{slug}.md"
        assert src.exists(), f"missing rendered Marp source {src}"
        assert "@@" not in src.read_text()
        assert "<svg" not in md, f"{slug}: the editor preview prints inline SVG as text"
        for img in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md):
            assert (build_wiki.SRC / img).exists(), f"{slug}: missing chart {img}"
        html_file = build_wiki.HTML_DIR / f"{slug}.html"
        if html_file.exists():
            assert "katex-error" not in html_file.read_text(), f"KaTeX error in {slug}.html"


def test_progress_tracker_and_hf_hub_scaffolding():
    """Progress tracker renders cleanly and HF dataset card / GIFT-Eval config match schema."""
    import progress

    from afml import hf_hub

    data = progress.load_progress()
    assert len(data["chapters"]) == 22 and len(data["frontier"]) == 7
    md = progress.render_markdown(data)
    assert progress.PROGRESS_MD.read_text() == md
    assert "Chapters 1–22" in md and "Frontier experiments" in md

    card = hf_hub.build_dataset_card(progress.ROOT)
    assert "license: mit" in card and "ch14-sharpe-inference-pitfalls" in card
    cfg = hf_hub.gift_eval_config()
    for key in ("model", "model_type", "model_dtype", "model_link", "code_link",
                "org", "testdata_leakage", "replication_code_available"):
        assert key in cfg and cfg[key]
