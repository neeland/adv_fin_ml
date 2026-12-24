"""The shape every experiment must have before its result is believed (AFML ch. 1-22).

Borrowed from Benchling's notebook templates: structure is enforced, not hoped for. A frontier
notebook (``NNx_topic.py``) must be a complete MSc-style report, state its prediction *before* the
result and show a placebo or null. A claim must have a decision rule written before the sweep, and
a finished claim must name its experiment and its finding. ``check_repo`` returns every problem;
CI runs it so a new experiment cannot skip the contract.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The seven sections rule 2 of AGENTS.md asks for, matched loosely on the heading text.
SECTIONS = {
    "introduction": r"(?m)^\s*1\s*[·.\-]\s*Introduction",
    "background": r"(?m)^\s*2\s*[·.\-]\s*Background",
    "hypotheses": r"(?m)^\s*3\s*[·.\-]\s*Hypothes",
    "method": r"(?m)^\s*4\s*[·.\-]\s*(?:Proposed )?Method",
    "findings": r"(?m)^\s*[56]\s*[·.\-]\s*Findings",
    "future": r"(?m)^\s*7\s*[·.\-]\s*Future research",
}
PREDICTION = r"Predict first"
PLACEBO = r"(?i)placebo|shuffl|null|randomi[sz]ed|oracle|honest|baseline|twin|control"
CLAIM_FIELDS = ("id", "chapter", "source", "claim", "quote", "status", "test", "experiment",
                "verdict")


def notebook_text(path: Path) -> str:
    """Only the markdown cells of a jupytext percent notebook, as plain text."""
    if path.suffix == ".ipynb":
        nb = json.loads(path.read_text())
        return "\n".join("".join(c.get("source", [])) for c in nb.get("cells", [])
                         if c.get("cell_type") == "markdown")
    lines = []
    for line in path.read_text().splitlines():
        if line.startswith("# %%"):
            lines.append("")
        elif line.startswith("#"):
            lines.append(line.lstrip("# ").rstrip())
    return "\n".join(lines)


def check_notebook(path: Path) -> list[str]:
    """What a frontier (``NNx``) notebook is missing; empty means it keeps the contract."""
    text = notebook_text(path)
    name = path.name
    bad = [f"{name}: missing section '{k}'" for k, pat in SECTIONS.items()
           if not re.search(pat, text)]
    if not re.search(PREDICTION, text):
        bad.append(f"{name}: no '🧭 Predict first' cell before the result")
    if not re.search(PLACEBO, text):
        bad.append(f"{name}: no placebo, shuffle or null comparison")
    if "claims.yml" not in path.read_text() and "claims.yml" not in text:
        bad.append(f"{name}: does not name the claim it tests in research/claims.yml")
    return bad


def check_claims(claims: list[dict]) -> list[str]:
    """Problems a static check can see, on top of ``research.verify``'s quote check."""
    bad = []
    for c in claims:
        cid = c.get("id", "?")
        if missing := [f for f in CLAIM_FIELDS if f not in c]:
            bad.append(f"{cid}: missing {missing}")
            continue
        if not str(c.get("test", "")).strip():
            bad.append(f"{cid}: no decision rule (test) written before the sweep")
        if c.get("verdict") != "not run" and not str(c.get("finding", "")).strip():
            bad.append(f"{cid}: a verdict needs a finding")
        if c.get("verdict") == "not run" and c.get("finding"):
            bad.append(f"{cid}: has a finding but no verdict")
    return bad


def check_trials(ledger_path: Path | str | None = None) -> list[str]:
    """The trial ledger chain must be intact and every trial must serve a claim."""
    from afml.trials import LEDGER, TrialLedger

    path = Path(ledger_path or LEDGER)
    bad = TrialLedger.verify(path)
    claims_path = ROOT / "research" / "claims.yml"
    if claims_path.exists():
        import yaml

        ids = {c["id"] for c in yaml.safe_load(claims_path.read_text()) or []}
        for n, row in enumerate(TrialLedger(path).entries(), 1):
            if row.get("claim") not in ids:
                bad.append(f"trial line {n}: claim {row.get('claim')} is not in claims.yml")
    return bad


def check_repo(root: Path = ROOT) -> list[str]:
    """Everything CI checks: notebooks, claims, ledger."""
    import yaml

    bad: list[str] = []
    for p in sorted((root / "notebooks").glob("*x_*.py")):
        bad += check_notebook(p)
    claims = yaml.safe_load((root / "research" / "claims.yml").read_text()) or []
    bad += check_claims(claims)
    for c in claims:
        exp = c.get("experiment")
        if exp and not (root / "notebooks" / f"{exp}.py").exists():
            bad.append(f"{c['id']}: experiment {exp} has no notebook")
    bad += check_trials(root / "research" / "trials.jsonl")
    return bad
