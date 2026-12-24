"""A scored question bank over the repo (AFML validation rule; Benchling's ask-the-notebook).

Every question in ``research/questions.yml`` names the file that must supply the answer and a word
the answer must contain. ``evaluate`` asks ``recall.search`` for the top passages, checks whether
the right source is cited and the answer word is present, and reports recall, answer-in-top-k,
mean reciprocal rank and a failure list. No model key: retrieval is deterministic and measured, so
the number moves only when the repo's retrieval does.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from afml import recall

ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / "research" / "questions.yml"


def load(path: Path | str = BANK) -> list[dict]:
    """Questions from YAML: id, question, source (ref prefix), contains (a word or phrase)."""
    return yaml.safe_load(Path(path).read_text()) or []


def check_bank(questions: list[dict], root: Path = ROOT) -> list[str]:
    """Every question needs id, question, source and contains; ids unique; source file exists."""
    bad, seen = [], set()
    for q in questions:
        qid = q.get("id", "?")
        if qid in seen:
            bad.append(f"{qid}: duplicate id")
        seen.add(qid)
        for k in ("id", "question", "source", "contains"):
            if not q.get(k):
                bad.append(f"{qid}: missing {k}")
        src = q.get("source", "").split("#")[0]
        if src and not ((root / src).exists() or (root / "research" / src).exists()):
            bad.append(f"{qid}: source {src} does not exist")
    return bad


@dataclass
class Result:
    id: str
    question: str
    source_hit: bool
    contains_hit: bool
    first_rank: int | None
    top_ref: str


def evaluate(questions: list[dict], *, k: int = 3, search=None,
             root: Path = ROOT) -> dict:
    """Score retrieval on the bank: per-question results and the aggregate metrics."""
    search = search or recall.search
    rows = []
    for q in questions:
        hits = search(q["question"], k=k, full=True, root=root)
        refs = [h["ref"] for h in hits]
        source = q["source"]
        rank = next((i + 1 for i, r in enumerate(refs) if r.startswith(source)), None)
        blob = " ".join(h["title"] + " " + h["text"] for h in hits).lower()
        rows.append(Result(q["id"], q["question"], rank is not None,
                           q["contains"].lower() in blob, rank, refs[0] if refs else ""))
    n = len(rows) or 1
    return {
        "n": len(rows),
        "source_recall_at_k": sum(r.source_hit for r in rows) / n,
        "answer_in_top_k": sum(r.contains_hit for r in rows) / n,
        "mrr": sum(1 / r.first_rank for r in rows if r.first_rank) / n,
        "results": [r.__dict__ for r in rows],
    }


def render_markdown(metrics: dict) -> str:
    """A short table for docs/ (the measured number, with the failures shown)."""
    lines = ["| Question | Right source cited | Answer in top k | First rank | Top hit |",
             "|---|---|---|---|---|"]
    for r in metrics["results"]:
        lines.append(f"| {r['id']} | {'✅' if r['source_hit'] else '❌'} | "
                     f"{'✅' if r['contains_hit'] else '❌'} | {r['first_rank'] or '—'} | "
                     f"`{r['top_ref']}` |")
    lines += ["", f"Source recall@k **{metrics['source_recall_at_k']:.0%}**, "
                  f"answer present **{metrics['answer_in_top_k']:.0%}**, "
                  f"MRR **{metrics['mrr']:.2f}** over {metrics['n']} questions."]
    return "\n".join(lines)
