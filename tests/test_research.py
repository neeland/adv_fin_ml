"""The research pipeline, offline: the quote check is what makes the claims trustworthy."""

import json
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


# ------------------------------------------------------------ citation graph


def _fake_openalex():
    """A tiny OpenAlex: two seeds, one paper citing both, one referenced by a seed."""
    def work(pid, doi, title, date, cited=0):
        return {"id": f"https://openalex.org/{pid}", "doi": f"https://doi.org/{doi}",
                "title": title, "publication_date": date, "primary_location": {},
                "authorships": [], "cited_by_count": cited, "abstract_inverted_index": {}}

    db = {
        "W1": work("W1", "10.1/seed-a", "Seed A on overlap", "2022-01-01"),
        "W2": work("W2", "10.1/seed-b", "Seed B on barriers", "2022-02-01"),
        "W3": work("W3", "10.48550/arXiv.2401.00001", "Shared citing paper", "2025-01-01", 9),
        "W4": work("W4", "10.1/backward", "Backward reference", "2020-01-01"),
        "W5": work("W5", "10.1/one-seed", "Citing one seed", "2024-01-01"),
    }
    by_doi = {w["doi"].removeprefix("https://doi.org/").lower(): w for w in db.values()}

    def fetch(url: str) -> bytes:
        from urllib.parse import parse_qs, urlparse

        u = urlparse(url)
        q = parse_qs(u.query)
        if u.path.startswith("/works/https://doi.org/"):
            doi = u.path.rsplit("https://doi.org/", 1)[1].lower()
            if doi not in by_doi:
                raise KeyError(doi)
            return json.dumps({"id": by_doi[doi]["id"]}).encode()
        if u.path == "/works/W1":
            return json.dumps({"id": db["W1"]["id"],
                               "referenced_works": [db["W4"]["id"]]}).encode()
        if u.path == "/works/W2":
            return json.dumps({"id": db["W2"]["id"], "referenced_works": []}).encode()
        flt = q.get("filter", [""])[0]
        if flt.startswith("cites:W1,"):
            return json.dumps({"results": [db["W3"], db["W5"]]}).encode()
        if flt.startswith("cites:W2,"):
            return json.dumps({"results": [db["W3"]]}).encode()
        if flt.startswith("openalex_id:"):
            return json.dumps({"results": [db["W4"]]}).encode()
        raise KeyError(url)

    return fetch


def test_openalex_id_resolves_doi_and_arxiv_ids():
    fetch = _fake_openalex()
    assert research.openalex_id("doi:10.1/seed-a", fetch) == "W1"
    assert research.openalex_id("arxiv:2401.00001", fetch) == "W3"
    assert research.openalex_id("unknown:1", fetch) is None
    assert research.citing("arxiv:9999.99999", fetch=fetch) == []


def test_citation_expand_ranks_shared_citations_first_and_skips_seeds():
    store = {"papers": {}, "chapters": {}}
    specs = {"07": {"title": "CV", "keywords": ["overlap"], "query": ""}}
    research.citation_expand(store, {"07": ["doi:10.1/seed-a", "doi:10.1/seed-b"]},
                             today=date(2026, 12, 27), fetch=_fake_openalex(),
                             chapter_specs=specs)
    rows = store["citation_graph"]["chapters"]["07"]
    assert rows[0]["id"] == "arxiv:2401.00001" and rows[0]["cites_seeds"] == 2
    assert rows[0]["score"] == 2.0
    ids = {r["id"] for r in rows}
    assert "arxiv:2401.00001" in ids and "doi:10.1/backward" in ids
    assert "doi:10.1/seed-a" not in ids and "doi:10.1/seed-b" not in ids
    assert store["papers"]["arxiv:2401.00001"]["first_seen"] == "2026-12-27"
    assert store["citation_graph"]["seeds"]["07"] == ["doi:10.1/seed-a", "doi:10.1/seed-b"]


def test_citation_expand_keeps_existing_first_seen_and_limits_to_top():
    store = {"papers": {"arxiv:2401.00001": {"first_seen": "2026-01-01"}}, "chapters": {}}
    research.citation_expand(store, {"07": ["doi:10.1/seed-a"]}, fetch=_fake_openalex(),
                             today=date(2026, 12, 27), top=1)
    rows = store["citation_graph"]["chapters"]["07"]
    assert len(rows) == 1 and rows[0]["id"] == "arxiv:2401.00001"
    assert store["papers"]["arxiv:2401.00001"]["first_seen"] == "2026-01-01"


def test_citation_seeds_and_gold_are_well_formed():
    spec = research.yaml.safe_load(research.CITATION_SEEDS.read_text())
    assert spec["since"] >= 2018 and spec["max_pages"] >= 1
    for ch, ids in spec["seeds"].items():
        assert ch.isdigit() and len(ch) == 2 and ids
        assert all(i.startswith(("arxiv:", "doi:", "openalex:")) for i in ids)
    gold = research.yaml.safe_load(research.CITATION_GOLD.read_text())["gold"]
    assert len(gold) >= 8
    assert all(g["id"].startswith(("arxiv:", "doi:")) and g["title"] for g in gold)


def test_measure_citation_recall_counts_id_and_title_hits():
    import measure_citation

    gold = [{"id": "arxiv:1", "title": "One paper about something"},
            {"id": "arxiv:2", "title": "Another paper on something else"},
            {"id": "arxiv:3", "title": "A missing paper entirely here"}]
    store = {
        "papers": {"arxiv:1": {"title": "One paper about something"},
                   "doi:9": {"title": "Another paper on something else (journal)"}},
        "chapters": {"01": [{"id": "arxiv:1", "score": 1}]},
        "citation_graph": {"chapters": {"01": [{"id": "doi:9", "score": 1}]}},
    }
    res = measure_citation.evaluate(store, gold, k=25)
    assert res["recall"]["keyword"] == pytest.approx(1 / 3)
    assert res["recall"]["citation"] == pytest.approx(1 / 3)
    assert res["recall"]["union"] == pytest.approx(2 / 3)
    md = measure_citation.render(store, res)
    assert "Recall@k" in md and "Another paper" in md
