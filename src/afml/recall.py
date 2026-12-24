"""Search what this repo already knows before testing a new claim (AFML rule 9).

Borrowed from Benchling's "flag models we've already tested": before a paper claim becomes an
experiment, the agent asks the repo whether the question is already settled — in
``research/claims.yml``, the trial ledger, the notebooks, the docs or the bug hunts. Searching is
deliberately lexical (BM25-style, offline, no keys) so it runs in CI; the question bank in
``tests/test_questions.py`` keeps recall honest on questions whose source is known.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were",
    "be", "by", "with", "as", "at", "from", "that", "this", "it", "its", "do", "does", "did",
    "how", "what", "which", "who", "why", "when", "where", "can", "i", "we", "you", "my",
    "about", "into", "than", "then", "not", "but", "if", "so", "there", "their", "has", "have",
}


def tokens(text: str) -> list[str]:
    """Lower-case word tokens with a light plural stem, stop words dropped."""
    out = []
    for w in re.findall(r"[a-z0-9_]+", text.lower()):
        if w in STOP or len(w) < 2:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


@dataclass
class Doc:
    """One searchable unit: a claim, a notebook section, a doc page or a bug hunt."""

    ref: str      # e.g. "claims.yml#ch11-leaky-oracle"
    kind: str     # claim | notebook | doc | bug_hunt | trial
    title: str
    text: str


def _split_sections(path: Path) -> list[tuple[str, str]]:
    """Markdown sections of a jupytext .py file or a .md file: [(heading, body)]."""
    lines = path.read_text().splitlines()
    out, title, body = [], "", []
    for line in lines:
        if path.suffix == ".py":
            if not line.startswith("#"):
                continue
            line = line.lstrip("# ").rstrip()
        if line.startswith("#"):
            if title or body:
                out.append((title, "\n".join(body)))
            title, body = line.lstrip("# ").strip(), []
        else:
            body.append(line)
    if title or body:
        out.append((title, "\n".join(body)))
    return [(t, b) for t, b in out if b.strip()]


def build_index(root: Path = ROOT) -> list[Doc]:
    """Every searchable unit, rebuilt on each call (the repo is small, ~1 MB of text)."""
    docs: list[Doc] = []
    claims_path = root / "research" / "claims.yml"
    if claims_path.exists():
        for c in yaml.safe_load(claims_path.read_text()) or []:
            text = " ".join(str(c.get(k, "")) for k in
                            ("claim", "test", "finding", "quote", "status", "verdict", "chapter"))
            docs.append(Doc(f"claims.yml#{c['id']}", "claim", c.get("claim", c["id"]), text))
    for p in sorted((root / "notebooks").glob("*.py")):
        for i, (title, body) in enumerate(_split_sections(p)):
            if title:
                docs.append(Doc(f"notebooks/{p.name}#{i}", "notebook", title, body))
    for p in sorted((root / "docs").glob("*.md")):
        docs.append(Doc(f"docs/{p.name}", "doc", p.stem, p.read_text()))
    for p in sorted((root / "exercises" / "bug_hunts").glob("*.py")):
        if p.name.startswith("test_"):
            continue
        docs.append(Doc(f"exercises/bug_hunts/{p.name}", "bug_hunt", p.stem, p.read_text()))
    ledger = root / "research" / "trials.jsonl"
    if ledger.exists():
        import json

        by_claim: dict[str, list[dict]] = {}
        for line in ledger.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                by_claim.setdefault(row["claim"], []).append(row)
        for claim, rows in by_claim.items():
            text = " ".join(" ".join(f"{k}={v}" for k, v in r.items()) for r in rows)
            docs.append(Doc(f"trials.jsonl#{claim}", "trial",
                            f"{claim} · {len(rows)} trials", text))
    return docs


def _bm25_scores(query: str, docs: list[Doc], k1: float = 1.5, b: float = 0.75) -> list[float]:
    import math

    q = tokens(query)
    if not q:
        return [0.0] * len(docs)
    corpus = [tokens(d.title + " " + d.text) for d in docs]
    n = len(corpus)
    avg = sum(len(c) for c in corpus) / max(n, 1)
    df = {t: sum(t in c for c in corpus) for t in set(q)}
    scores = []
    for c in corpus:
        s = 0.0
        for t in q:
            f = c.count(t)
            if f == 0:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(c) / max(avg, 1)))
        scores.append(s)
    return scores


def search(query: str, *, k: int = 5, kinds: list[str] | None = None,
           full: bool = False, root: Path = ROOT) -> list[dict]:
    """Top-k passages for a query, each with its ``ref``, kind, title, score and a short text."""
    docs = build_index(root)
    if kinds:
        docs = [d for d in docs if d.kind in kinds]
    scores = _bm25_scores(query, docs)
    order = sorted(range(len(docs)), key=lambda i: (-scores[i], docs[i].ref))
    hits = []
    for i in order:
        if scores[i] <= 0:
            break
        d = docs[i]
        hits.append({"ref": d.ref, "kind": d.kind, "title": d.title,
                     "score": round(scores[i], 3),
                     "text": d.text if full else d.text[:400]})
        if len(hits) == k:
            break
    return hits


def settled(claim_text: str, *, threshold: float = 4.0, root: Path = ROOT) -> list[dict]:
    """Existing claims/trials that look like the same question (for the pre-claim check)."""
    hits = search(claim_text, k=10, kinds=["claim", "trial"], root=root)
    return [h for h in hits if h["score"] >= threshold]
