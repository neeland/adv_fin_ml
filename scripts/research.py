"""Research pipeline: what is new on each chapter of the book, and which claims can we test here?

    uv run python scripts/research.py            # radar + verify + report
    uv run python scripts/research.py --offline  # verify + report from the stored radar
    uv run python scripts/research.py --chapter 19 14   # refresh only these chapters

Stages (each reads and writes plain files, so any stage can be inspected or rerun):

    research/chapters.yml ─ radar ─▶ research/radar.json ─┐
                                                          ├─ verify ─ report ─▶ docs/frontier.md
    research/claims.yml (written by you or an agent) ─────┘

* **radar** asks the arXiv API (newest first) and OpenAlex (published work, citations) for papers
  matching each chapter. No keys, no cost. Papers keep their ``first_seen`` date, so the report
  can show what is new since the previous run.
* **citation** (``--citation``) expands each chapter's seeds through OpenAlex: papers that cite a
  seed, papers a seed references, and papers co-citing several seeds. It is a second discovery
  source ranked by how many seeds a paper is connected to, stored under ``citation_graph``.
* **verify** is the trust boundary: every quote in ``claims.yml`` must appear word for word in the
  stored abstract of the paper it cites. A claim that fails stops the pipeline.
* **report** renders, per chapter, the verified claims with their experiment and the ranked papers.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = ROOT / "research" / "chapters.yml"
CLAIMS = ROOT / "research" / "claims.yml"
QUANTRESEARCH = ROOT / "research" / "quantresearch.yml"
ECOSYSTEM = ROOT / "research" / "ecosystem.yml"
RADAR = ROOT / "research" / "radar.json"
CITATION_SEEDS = ROOT / "research" / "citation_seeds.yml"
CITATION_GOLD = ROOT / "research" / "citation_gold.yml"
REPORT = ROOT / "docs" / "frontier.md"
QR_DOC = ROOT / "docs" / "quantresearch.md"
ECO_DOC = ROOT / "docs" / "ecosystem.md"

HEADERS = {"User-Agent": "research-radar/1.0"}
CATEGORIES = "(cat:q-fin* OR cat:stat.ML OR cat:stat.ME OR cat:cs.LG OR cat:econ.EM)"
FINANCE = re.compile(
    r"financ|\btrad(es|ing|ers?)\b|market|portfolio|\bassets?\b|\bstocks?\b|crypto|bitcoin|"
    r"order (book|flow)|volatility|sharpe|backtest|investor", re.I)
# OpenAlex fields: economics & finance, business, decision sciences, mathematics, computer science
OPENALEX_FIELDS = "20|14|18|26|17"
DATA_DUMPS = re.compile(r"zenodo|figshare|osf\.io|mendeley data", re.I)
SINCE_YEAR = 2022
PER_CHAPTER = 25
STATUSES = {"established", "interpretation", "open"}
VERDICTS = {"supported", "not supported", "mixed", "not run"}
ATOM = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}


# ---------------------------------------------------------------- radar


def _get(url: str, tries: int = 3) -> bytes:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(
                    urllib.request.Request(url, headers=HEADERS), timeout=40) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == tries - 1:
                raise
            print(f"  retry ({e})", file=sys.stderr)
            time.sleep(10 * (attempt + 1))
    raise AssertionError("unreachable")


def _squash(s: str | None) -> str:
    return " ".join((s or "").split())


def parse_arxiv(xml: bytes) -> list[dict]:
    """Atom feed → paper records. The id is version-free, so revisions do not duplicate."""
    out = []
    for e in ET.fromstring(xml).findall("a:entry", ATOM):
        aid = re.sub(r"v\d+$", "", e.findtext("a:id", "", ATOM).split("/abs/")[-1])
        out.append({
            "id": f"arxiv:{aid}",
            "title": _squash(e.findtext("a:title", "", ATOM)),
            "authors": [_squash(a.findtext("a:name", "", ATOM))
                        for a in e.findall("a:author", ATOM)],
            "published": e.findtext("a:published", "", ATOM)[:10],
            "venue": _squash(e.findtext("x:journal_ref", "", ATOM)) or "arXiv preprint",
            "url": f"https://arxiv.org/abs/{aid}",
            "abstract": _squash(e.findtext("a:summary", "", ATOM)),
            "citations": None,
        })
    return out


def arxiv(clause: str) -> list[dict]:
    """Newest matches. Bare phrases in ``clause`` are searched in abstracts."""
    clause = re.sub(r'(?<!:)"([^"]+)"', r'abs:"\1"', clause)
    q = urllib.parse.urlencode({
        "search_query": f"({clause}) AND {CATEGORIES}", "max_results": 60,
        "sortBy": "submittedDate", "sortOrder": "descending"})
    return parse_arxiv(_get(f"https://export.arxiv.org/api/query?{q}"))


def arxiv_by_id(ids: list[str]) -> list[dict]:
    q = urllib.parse.urlencode({"id_list": ",".join(ids), "max_results": len(ids)})
    return parse_arxiv(_get(f"https://export.arxiv.org/api/query?{q}"))


def _openalex_abstract(inv: dict | None) -> str:
    words = sorted((i, w) for w, places in (inv or {}).items() for i in places)
    return " ".join(w for _, w in words)


def parse_openalex(results: list[dict]) -> list[dict]:
    out = []
    for w in results:
        loc = w.get("primary_location") or {}
        doi = (w.get("doi") or "").removeprefix("https://doi.org/").lower()
        m = re.search(r"arxiv\.(\d{4}\.\d{4,5})", doi)
        venue = (loc.get("source") or {}).get("display_name") or "unknown venue"
        if not w.get("title") or not doi or DATA_DUMPS.search(f"{doi} {venue}"):
            continue
        out.append({
            "id": f"arxiv:{m[1]}" if m else f"doi:{doi}",
            "title": _squash(re.sub(r"<[^>]+>", "", w["title"])),
            "authors": [a["author"]["display_name"] for a in w.get("authorships", [])],
            "published": w.get("publication_date") or "",
            "venue": venue,
            "url": f"https://arxiv.org/abs/{m[1]}" if m else f"https://doi.org/{doi}",
            "abstract": _squash(_openalex_abstract(w.get("abstract_inverted_index"))),
            "citations": w.get("cited_by_count"),
        })
    return out


def openalex(clause: str) -> list[dict]:
    """Published work (title and abstract search), most relevant first."""
    phrases = " OR ".join(f'"{p}"' for p in re.findall(r'(?<!:)"([^"]+)"', clause))
    q = urllib.parse.urlencode({
        "filter": f"title_and_abstract.search:({phrases}) AND (trading OR financial OR market),"
                  f"type:article|preprint,primary_topic.field.id:{OPENALEX_FIELDS},"
                  f"from_publication_date:{SINCE_YEAR}-01-01",
        "per-page": 40})
    return parse_openalex(json.loads(_get(f"https://api.openalex.org/works?{q}"))["results"])


def score(paper: dict, keywords: list[str], today: date, require: str = "") -> float:
    """Transparent ranking: topic match (title counts triple), then recency, then citations."""
    title, body = paper["title"], paper["abstract"]
    topic = sum(3 * bool(re.search(k, title, re.I)) + bool(re.search(k, body, re.I))
                for k in keywords)
    text = f"{title} {body}"
    if not topic or not FINANCE.search(text) or not re.search(require, text, re.I):
        return 0.0
    age = max((today - date.fromisoformat(paper["published"])).days / 365.25, 0)
    cites = (paper["citations"] or 0) / (age + 1)
    return round(topic + 3 * 0.5 ** (age / 1.5) + min(cites / 10, 2), 3)


def _title_key(p: dict) -> str:
    return re.sub(r"\W+", "", p["title"].lower())


def merge(found: list[dict]) -> list[dict]:
    """One record per paper: the same title on arXiv and in a journal is one paper."""
    by_title: dict[str, dict] = {}
    for p in found:
        old = by_title.get(_title_key(p))
        if old is None:
            by_title[_title_key(p)] = dict(p)
            continue
        if len(p["abstract"]) > len(old["abstract"]) and not old["id"].startswith("arxiv:"):
            old["abstract"] = p["abstract"]
        if old["venue"] == "arXiv preprint" and "arxiv" not in p["venue"].lower():
            old["venue"] = p["venue"]
        if p["citations"] is not None:
            old["citations"] = max(p["citations"], old["citations"] or 0)
    return list(by_title.values())


def radar(chapters: dict, only: list[str] | None = None) -> dict:
    """Refresh ``radar.json``. A source that fails leaves that chapter's old papers in place."""
    old = json.loads(RADAR.read_text()) if RADAR.exists() else {"papers": {}, "chapters": {}}
    today = datetime.now(UTC).date()
    papers, ranked = dict(old["papers"]), dict(old["chapters"])
    wanted = {ch: spec for ch, spec in chapters.items() if not only or ch in only}

    def sweep(source, pause: float) -> tuple[dict, list[str]]:
        got, failed = {}, []
        for ch, spec in wanted.items():
            try:
                got[ch] = source(spec["query"])
            except Exception as e:  # one API being down must not lose the other's results
                failed.append(f"ch. {ch} {source.__name__}: {e}")
            time.sleep(pause)
        return got, failed

    with ThreadPoolExecutor(2) as pool:  # arXiv asks for one request every three seconds
        (from_arxiv, f1), (from_openalex, f2) = pool.map(sweep, (arxiv, openalex), (3.0, 0.2))
    failures = f1 + f2
    for ch, spec in wanted.items():
        if ch not in from_arxiv and ch not in from_openalex:
            continue
        found = from_arxiv.get(ch, []) + from_openalex.get(ch, [])
        scored = [(score(p, spec["keywords"], today, spec.get("require", "")), p)
                  for p in merge(found)
                  if p["published"] >= f"{SINCE_YEAR}" and p["published"] <= str(today)]
        top = sorted((x for x in scored if x[0] > 0), key=lambda x: -x[0])[:PER_CHAPTER]
        for _, p in top:
            p["first_seen"] = papers.get(p["id"], {}).get("first_seen", str(today))
            papers[p["id"]] = p
        ranked[ch] = [{"id": p["id"], "score": s} for s, p in top]
        print(f"ch. {ch} {spec['title']}: {len(found)} found, {len(top)} kept")

    # A cited paper stays in the store even when it drops out of the ranking.
    cited = {c["source"] for c in load_claims()}
    missing = [i.removeprefix("arxiv:") for i in sorted(cited - set(papers))
               if i.startswith("arxiv:")]
    if missing:
        for p in arxiv_by_id(missing):
            papers[p["id"]] = p | {"first_seen": str(today)}
    keep = cited | {r["id"] for rows in ranked.values() for r in rows}
    cg = (old.get("citation_graph") or {})
    keep |= {r["id"] for rows in (cg.get("chapters") or {}).values() for r in rows}
    out = {"updated": str(today), "failures": failures,
           "chapters": dict(sorted(ranked.items())),
           "papers": {k: papers[k] for k in sorted(keep & set(papers))}}
    if old.get("citation_graph"):
        out["citation_graph"] = old["citation_graph"]
    RADAR.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    for f in failures:
        print(f"⚠️  {f}", file=sys.stderr)
    return out


# ---------------------------------------------------------------- citation graph


def _json(url: str, fetch=None) -> dict:
    return json.loads((fetch or _get)(url))


def openalex_id(paper_id: str, fetch=None) -> str | None:
    """Resolve a radar id (``doi:``, ``arxiv:``) to an OpenAlex work id, or None."""
    try:
        if paper_id.startswith("openalex:"):
            return paper_id.split(":", 1)[1]
        if paper_id.startswith("doi:"):
            lookup = f"https://api.openalex.org/works/https://doi.org/{paper_id[4:]}"
        elif paper_id.startswith("arxiv:"):
            # every arXiv paper has DOI 10.48550/arXiv.<id> in OpenAlex
            lookup = ("https://api.openalex.org/works/https://doi.org/10.48550/arXiv."
                      + paper_id[6:])
        else:
            return None
        w = _json(f"{lookup}?select=id", fetch)
        return w["id"].rsplit("/", 1)[-1]
    except Exception:  # not indexed in OpenAlex: skip the seed, keep the rest
        return None


_SELECT = ("id,doi,title,publication_date,primary_location,authorships,cited_by_count,"
           "abstract_inverted_index")


def citing(paper_id: str, since: int = SINCE_YEAR, per_seed: int = 200,
           fetch=None, pause: float = 0.0, max_pages: int = 1) -> list[dict]:
    """Works that cite the seed (published since ``since``), same fields as the radar.

    Paged with ``page`` (OpenAlex's cursor needs a key; ``page`` does not) up to ``max_pages``.
    Restricted to the finance/econ/maths/CS topic fields the radar already uses: a TimesFM seed
    is cited by thousands of health and energy papers that are not this book's business.
    """
    wid = openalex_id(paper_id, fetch)
    if not wid:
        return []
    found: dict[str, dict] = {}
    for page in range(1, max_pages + 1):
        q = urllib.parse.urlencode({
            "filter": f"cites:{wid},from_publication_date:{since}-01-01,"
                      f"primary_topic.field.id:{OPENALEX_FIELDS}",
            "per-page": per_seed, "page": page, "select": _SELECT})
        time.sleep(pause)
        batch = _json(f"https://api.openalex.org/works?{q}", fetch)["results"]
        for p in parse_openalex(batch):
            found.setdefault(p["id"], p)
        if len(batch) < per_seed:
            break
    return list(found.values())


def referenced_by_seed(paper_id: str, since: int = SINCE_YEAR, fetch=None,
                       pause: float = 0.0) -> list[dict]:
    """Works the seed cites (published since ``since``): the backward edge of the graph."""
    wid = openalex_id(paper_id, fetch)
    if not wid:
        return []
    seed = _json(f"https://api.openalex.org/works/{wid}?select=id,referenced_works", fetch)
    refs = [x.rsplit("/", 1)[-1] for x in seed.get("referenced_works", [])]
    out: list[dict] = []
    for i in range(0, len(refs), 50):
        ids = "|".join(refs[i:i + 50])
        q = urllib.parse.urlencode({
            "filter": f"openalex_id:{ids},from_publication_date:{since}-01-01",
            "per-page": 50, "select": _SELECT})
        time.sleep(pause)
        out += parse_openalex(_json(f"https://api.openalex.org/works?{q}", fetch)["results"])
    return out


def citation_expand(store: dict, seeds: dict[str, list[str]], since: int = 2018,
                    per_seed: int = 200, today: date | None = None, fetch=None,
                    pause: float = 0.0, top: int = PER_CHAPTER, max_pages: int = 1,
                    chapter_specs: dict | None = None) -> dict:
    """Add a citation-graph discovery layer to ``store`` in place.

    For each chapter, every seed is expanded forward (papers citing it) and backward (papers it
    references). A candidate scores ``cites_seeds + 0.5 * cited_by_seeds``: appearing as a cited
    work of two seeds counts as strong as cited by one. Only the top ``top`` per chapter are kept
    in ``citation_graph.chapters``; their papers are merged into ``store['papers']``.
    """
    today = today or datetime.now(UTC).date()
    seeds = {ch: [s for s in ids if s] for ch, ids in seeds.items()}
    papers = store["papers"]
    chapters_out: dict[str, list[dict]] = {}
    for ch, ids in seeds.items():
        cand: dict[str, dict] = {}
        for seed in ids:
            for p in citing(seed, since, per_seed, fetch, pause, max_pages=max_pages):
                if p["id"] != seed:
                    cand.setdefault(p["id"], {"paper": p, "cites": set(),
                                              "cited_by": set()})["cites"].add(seed)
            for p in referenced_by_seed(seed, since, fetch, pause):
                if p["id"] != seed:
                    cand.setdefault(p["id"], {"paper": p, "cites": set(),
                                              "cited_by": set()})["cited_by"].add(seed)
        spec = (chapter_specs or {}).get(ch)
        ranked = []
        for cid, rec in cand.items():
            links = round(len(rec["cites"]) + 0.5 * len(rec["cited_by"]), 2)
            p = rec["paper"]
            kw = score(p, spec["keywords"], today, spec.get("require", "")) if spec else 0.0
            p["first_seen"] = papers.get(cid, {}).get("first_seen", str(today))
            papers[cid] = p
            ranked.append({"id": cid, "score": links, "cites_seeds": len(rec["cites"]),
                           "cited_by_seeds": len(rec["cited_by"]), "keyword_score": kw})
        # connection first, then the chapter's own topic match, then citations
        ranked = sorted(ranked, key=lambda r: (
            -r["score"], -r["keyword_score"], -(papers[r["id"]].get("citations") or 0),
            r["id"]))[:top]
        chapters_out[ch] = ranked
        print(f"citation ch. {ch}: {len(cand)} candidates, {len(ranked)} kept "
              f"from {len(ids)} seeds")
    store["citation_graph"] = {"generated": str(today), "since": since, "seeds": seeds,
                               "chapters": chapters_out}
    return store


def load_citation_seeds() -> tuple[dict[str, list[str]], int, int]:
    """Seeds per chapter, since year and max pages from ``research/citation_seeds.yml``.

    Every claim's verified source is added to its chapter's seeds, so the citation graph always
    starts from the papers the repo has quoted.
    """
    if not CITATION_SEEDS.exists():
        return {}, 2018, 1
    spec = yaml.safe_load(CITATION_SEEDS.read_text()) or {}
    seeds = {str(ch).zfill(2): list(ids or []) for ch, ids in (spec.get("seeds") or {}).items()}
    for c in load_claims():
        seeds.setdefault(c["chapter"], [])
        if c.get("source") and c["source"] not in seeds[c["chapter"]]:
            seeds[c["chapter"]].append(c["source"])
    return seeds, int(spec.get("since", 2018)), int(spec.get("max_pages", 1))


def expand_citation(store: dict, fetch=None, pause: float = 0.0,
                    chapter_specs: dict | None = None) -> list[str]:
    """Run the citation stage on a store (used by ``radar`` and ``--citation --offline``)."""
    seeds, since, max_pages = load_citation_seeds()
    if not seeds:
        return ["citation: research/citation_seeds.yml not found"]
    citation_expand(store, seeds, since=since, fetch=fetch, pause=pause,
                    max_pages=max_pages, chapter_specs=chapter_specs)
    keep = {r["id"] for rows in store["citation_graph"]["chapters"].values() for r in rows}
    # a cited paper stays in store["papers"] while it is in the citation top; drop stale others
    store["papers"] = {k: v for k, v in store["papers"].items() if k in keep or k in {
        r["id"] for rows in store["chapters"].values() for r in rows} | {
        c["source"] for c in load_claims()}}
    return []


# ---------------------------------------------------------------- verify


def load_claims() -> list[dict]:
    return (yaml.safe_load(CLAIMS.read_text()) or []) if CLAIMS.exists() else []


def load_quantresearch() -> dict:
    return (yaml.safe_load(QUANTRESEARCH.read_text()) or {}) if QUANTRESEARCH.exists() else {}


def load_ecosystem() -> dict:
    return (yaml.safe_load(ECOSYSTEM.read_text()) or {}) if ECOSYSTEM.exists() else {}


def _normalise(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(str.maketrans("‘’“”–—", "''\"\"--"))
    return _squash(s).lower()


def verify(claims: list[dict], store: dict, chapters: dict) -> list[str]:
    """Every problem found, as text. An empty list means every quote is really in its source."""
    bad, seen = [], set()
    for c in claims:
        cid = c.get("id", "?")
        if lacking := {"id", "chapter", "source", "claim", "quote", "status", "test",
                       "experiment", "verdict"} - set(c):
            bad.append(f"{cid}: missing {sorted(lacking)}")
            continue
        if cid in seen:
            bad.append(f"{cid}: duplicate id")
        seen.add(cid)
        if c["chapter"] not in chapters:
            bad.append(f"{cid}: unknown chapter {c['chapter']}")
        if c["status"] not in STATUSES:
            bad.append(f"{cid}: status must be one of {sorted(STATUSES)}")
        if c["verdict"] not in VERDICTS:
            bad.append(f"{cid}: verdict must be one of {sorted(VERDICTS)}")
        exp = c["experiment"]
        if exp and not (ROOT / "notebooks" / f"{exp}.py").exists():
            bad.append(f"{cid}: notebook {exp} does not exist")
        if (c["verdict"] != "not run") and not (exp and c.get("finding")):
            bad.append(f"{cid}: a verdict needs an experiment and a finding")
        paper = store["papers"].get(c["source"])
        if paper is None:
            bad.append(f"{cid}: {c['source']} is not in the radar; run the radar stage")
        elif not c["quote"].strip() or _normalise(c["quote"]) not in _normalise(paper["abstract"]):
            bad.append(f"{cid}: quote not found in the abstract of {c['source']}")
    return bad


# ---------------------------------------------------------------- report


def _cite(p: dict) -> str:
    who = p["authors"][0].split()[-1] if p["authors"] else "Unknown"
    who += " et al." if len(p["authors"]) > 2 else (
        f" & {p['authors'][1].split()[-1]}" if len(p["authors"]) == 2 else "")
    title = p["title"].replace("|", "\\|").replace("[", "(").replace("]", ")")
    return f"[{title}]({p['url']}) · {who} {p['published'][:4]}"


def _qr_links(entry: dict) -> list[str]:
    labels = (("lectures", "Slides"), ("videos", "Videos"), ("code", "Code"), ("papers", "Papers"))
    parts = []
    for key, label in labels:
        items = entry.get(key) or []
        if items:
            links = " · ".join(f"[{it['title']}]({it['url']})" for it in items)
            parts.append(f"**{label}:** {links}")
    return parts


def quantresearch_guide(qr: dict, chapters: dict) -> str:
    """Render docs/quantresearch.md from research/quantresearch.yml."""
    out = [
        "# Companion resources from quantresearch.org",
        "",
        "<!-- Generated by scripts/research.py. Edit research/quantresearch.yml instead. -->",
        "",
        "Primary course materials from Marcos López de Prado's portal "
        "([quantresearch.org](https://quantresearch.org/)): Cornell ORIE 5256 lecture slides "
        "([Lectures](https://quantresearch.org/Lectures.htm)), companion talks "
        "([Videos](https://quantresearch.org/Videos.htm)), official Python reference scripts "
        "([Software](https://quantresearch.org/Software.htm)), and post-AFML papers "
        "([Publications](https://quantresearch.org/Publications.htm), "
        "[Innovations](https://quantresearch.org/Innovations.htm)).",
        "",
        "| Ch. | Topic | Cornell ORIE 5256 / Seminars | Code & Videos |",
        "|---|---|---|---|",
    ]
    for ch, entry in sorted(qr.items()):
        title = entry.get("title") or chapters.get(ch, {}).get("title", "")
        lecs = " · ".join(f"[{x['title']}]({x['url']})" for x in entry.get("lectures", [])) or "–"
        extras = [*(entry.get("code") or []), *(entry.get("videos") or [])]
        ex = " · ".join(f"[{x['title']}]({x['url']})" for x in extras) or "–"
        out.append(f"| {int(ch)} | {title} | {lecs} | {ex} |")
    out.append("")
    for ch, entry in sorted(qr.items()):
        title = entry.get("title") or chapters.get(ch, {}).get("title", "")
        nbs = entry.get("notebooks") or chapters.get(ch, {}).get("notebooks") or []
        out.append(f"## Chapter {int(ch)} · {title}")
        if nbs:
            nb_links = " · ".join(f"`{nb}`" for nb in nbs)
            out += ["", f"Notebooks: {nb_links}"]
        out.append("")
        for line in _qr_links(entry):
            out.append(f"- {line}")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def ecosystem_guide(eco: dict) -> str:
    """Render docs/ecosystem.md from research/ecosystem.yml."""
    out = [
        "# Open-source ecosystem: GitHub & Hugging Face resources",
        "",
        "<!-- Generated by scripts/research.py. Edit research/ecosystem.yml instead. -->",
        "",
        f"Curated, API-verified open-source repositories, datasets, and models (verified "
        f"{eco.get('verified_date', '')}) mapped to chapters of *Advances in Financial Machine "
        "Learning*. Treat external models and backtest engines with the same leakage and "
        "multiple-testing discipline taught in chapters 7, 11, and 14.",
        "",
        "## GitHub repositories",
        "",
    ]
    groups = (
        ("official_author", "Official author repository (github.com/lopezdeprado)"),
        ("afml_companions", "AFML companions & direct implementations"),
        ("portfolio_and_cv", "Portfolio construction & leakage-safe cross-validation"),
        ("backtesting_and_research", "Backtesting engines, analytics & research platforms"),
        ("foundation_models", "Time-series & financial foundation model codebases"),
    )
    gh = eco.get("github") or {}
    for key, heading in groups:
        rows = gh.get(key) or []
        if not rows:
            continue
        out += [f"### {heading}", "", "| Repository | AFML Ch. | Role |", "|---|---|---|"]
        for r in rows:
            out.append(f"| [`{r['repo']}`]({r['url']}) | {r['chapters']} | {r['role']} |")
        out.append("")
    out += [
        "## Hugging Face datasets",
        "",
        "| Dataset | AFML Ch. | Granularity | Role |",
        "|---|---|---|---|",
    ]
    for d in eco.get("huggingface_datasets") or []:
        out.append(
            f"| [`{d['id']}`]({d['url']}) | {d['chapters']} | {d['granularity']} | {d['role']} |"
        )
    out += [
        "",
        "## Hugging Face models",
        "",
        "| Model | AFML Ch. | Role |",
        "|---|---|---|",
    ]
    for m in eco.get("huggingface_models") or []:
        out.append(f"| [`{m['id']}`]({m['url']}) | {m['chapters']} | {m['role']} |")
    proj = eco.get("huggingface_project") or {}
    if proj:
        out += [
            "",
            "## Hugging Face project (`neelan/adv-fin-ml`)",
            "",
            "| Artifact | Hugging Face Repo | Role |",
            "|---|---|---|",
        ]
        for kind, entry in proj.items():
            out.append(
                f"| **{kind.title()}** | [`{entry['id']}`]({entry['url']}) | {entry['role']} |"
            )
    lbs = eco.get("huggingface_leaderboards") or []
    if lbs:
        out += [
            "",
            "## Relevant Hugging Face leaderboards",
            "",
            "| Leaderboard Space | AFML Ch. | Role & Submission Path |",
            "|---|---|---|",
        ]
        for lb in lbs:
            out.append(f"| [`{lb['id']}`]({lb['url']}) | {lb['chapters']} | {lb['role']} |")
    return "\n".join(out).rstrip() + "\n"


def report(store: dict, claims: list[dict], chapters: dict, n: int = 6,
           qr: dict | None = None) -> str:
    runs = {p["first_seen"] for p in store["papers"].values()}
    first_run = min(runs) if runs else ""
    icon = {"supported": "✅", "not supported": "❌", "mixed": "⚖️", "not run": "🟡"}
    out = ["# Research frontier", "",
           "<!-- Generated by scripts/research.py. Edit research/claims.yml, "
           "research/chapters.yml or research/quantresearch.yml instead. -->", "",
           f"Recent work on each chapter, refreshed {store['updated']}. A **claim** has a quote "
           "checked word for word against the paper's abstract, and an experiment that tests it "
           "on this repo's data. A verdict covers that data only; it is not a verdict on the "
           "paper. The **papers** are ranked by a keyword score and have not been reviewed: "
           "treat them as a reading queue. For López de Prado's primary lectures, videos, code, "
           "and post-AFML papers, see [`quantresearch.md`](quantresearch.md).", "",
           "Verdicts: ✅ supported here · ❌ not supported here · ⚖️ mixed · 🟡 not run yet", ""]
    for ch, spec in chapters.items():
        out += [f"## Chapter {int(ch)} · {spec['title']}", ""]
        if qr and (entry := qr.get(ch)):
            out += ["**From [quantresearch.org](https://quantresearch.org/):** "
                    + " | ".join(_qr_links(entry)), ""]
        for c in (c for c in claims if c["chapter"] == ch):
            p = store["papers"][c["source"]]
            out += [f"**{icon[c['verdict']]} {c['claim']}**  ", f"{_cite(p)} · *{c['status']}*", "",
                    f"> {_squash(c['quote'])}", ""]
            if c["experiment"]:
                out += [f"Experiment: [`{c['experiment']}`](../notebooks/{c['experiment']}.ipynb). "
                        f"{_squash(c.get('finding'))}".strip(), ""]
        rows = [store["papers"][r["id"]] for r in store["chapters"].get(ch, [])][:n]
        if rows:
            out += ["| Reading queue | Venue | Cited |", "|---|---|---|"]
            for p in rows:
                new = "🆕 " if p["first_seen"] == store["updated"] != first_run else ""
                cites = "–" if p["citations"] is None else p["citations"]
                out.append(f"| {new}{_cite(p)} | {p['venue'].replace('|', '/')} | {cites} |")
            out.append("")
        else:
            out += ["No recent papers matched.", ""]
        cg = (store.get("citation_graph") or {}).get("chapters", {}).get(ch, [])[:n]
        if cg:
            out += ["**Citation graph (connected to this chapter's seeds, not reviewed):**", "",
                    "| Paper | Venue | Cites seeds | Cited by seeds |", "|---|---|---|---|"]
            for r in cg:
                p = store["papers"].get(r["id"])
                if p is None:
                    continue
                new = "🆕 " if p["first_seen"] == store["updated"] != first_run else ""
                out.append(f"| {new}{_cite(p)} | {p['venue'].replace('|', '/')} | "
                           f"{r.get('cites_seeds', 0)} | {r.get('cited_by_seeds', 0)} |")
            out.append("")
    return "\n".join(out).rstrip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="skip the radar; use radar.json as is")
    ap.add_argument("--chapter", nargs="+", metavar="NN", help="refresh only these chapters")
    ap.add_argument("--citation", action="store_true",
                    help="also expand the citation graph from the seeds (OpenAlex)")
    args = ap.parse_args()

    chapters = yaml.safe_load(CHAPTERS.read_text())
    only = [c.zfill(2) for c in args.chapter] if args.chapter else None
    if unknown := set(only or []) - set(chapters):
        ap.error(f"unknown chapter(s): {sorted(unknown)}")
    store = json.loads(RADAR.read_text()) if args.offline else radar(chapters, only)
    if args.citation:
        failures = expand_citation(store, pause=0.1, chapter_specs=chapters)
        store.setdefault("failures", []).extend(failures)
        RADAR.write_text(json.dumps(store, indent=1, ensure_ascii=False) + "\n")
    claims = load_claims()
    if problems := verify(claims, store, chapters):
        print("❌ claims failed verification:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    qr = load_quantresearch()
    eco = load_ecosystem()
    REPORT.write_text(report(store, claims, chapters, qr=qr))
    if qr:
        QR_DOC.write_text(quantresearch_guide(qr, chapters))
    if eco:
        ECO_DOC.write_text(ecosystem_guide(eco))
    print(f"✅ {len(claims)} claims verified, {len(store['papers'])} papers → "
          f"{REPORT.relative_to(ROOT)}, {QR_DOC.relative_to(ROOT)}, {ECO_DOC.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
