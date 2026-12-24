"""Command line for the AFML trust layer (``python -m afml ...`` or ``afml ...``).

    afml audit --returns r.csv --trials 100 --out report.md --html report.html
    afml trials verify | list [--claim ID] | add --claim ID --experiment EXP --metric sharpe
    afml recall "triple barrier"          # what the repo already knows before a new claim
    afml qa [--k 3]                       # score retrieval on research/questions.yml
    afml register [--write] [--fingerprints]
    afml models [--write]
    afml check                            # notebook, claim and ledger contract (CI)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _audit(a: argparse.Namespace) -> int:
    import pandas as pd

    from afml import audit

    df = pd.read_csv(a.returns)
    if a.column not in df.columns:
        print(f"column {a.column!r} not in {list(df.columns)}", file=sys.stderr)
        return 2
    trial_sharpes = None
    if a.trial_sharpes:
        trial_sharpes = [float(x) for x in a.trial_sharpes.split(",") if x.strip()]
    matrix = pd.read_csv(a.trials_matrix) if a.trials_matrix else None
    result = audit.audit_returns(df[a.column], n_trials=a.trials, trial_sharpes=trial_sharpes,
                                trials_matrix=matrix, sr_std=a.sr_std, autocorr=not a.no_autocorr)
    meta = {"returns file": str(a.returns), "column": a.column,
            "declared trials": a.trials or (len(trial_sharpes) if trial_sharpes else "—"),
            "periods per year": a.periods_per_year}
    md = audit.report_markdown(result, title=a.title, meta=meta)
    if a.out:
        Path(a.out).write_text(md)
        print(f"wrote {a.out}")
    else:
        print(md)
    if a.html:
        Path(a.html).write_text(audit.report_html(md, a.title))
        print(f"wrote {a.html}")
    return 0 if result.verdict != "fail" else 1


def _trials(a: argparse.Namespace) -> int:
    from afml.trials import LEDGER, TrialLedger

    led = TrialLedger()
    if a.action == "verify":
        bad = TrialLedger.verify()
        print("ledger intact" if not bad else "\n".join(bad))
        return 1 if bad else 0
    if a.action == "list":
        rows = led.for_claim(a.claim) if a.claim else led.entries()
        for r in rows:
            print(f"{r['recorded_at']}  {r['claim']}  {r['experiment']}  "
                  f"{r['metric']}={r['value']}  n_trials={r['n_trials']}  {r['hash'][:8]}")
        return 0
    if a.action == "add":
        row = led.record(a.claim, a.experiment, metric=a.metric, value=a.value,
                         data_id=a.data_id, n_trials=a.n_trials,
                         params=json.loads(a.params) if a.params else {}, note=a.note or "")
        print(f"recorded {row['hash'][:12]} → {LEDGER}")
        return 0
    return 2


def _qa(a: argparse.Namespace) -> int:
    from afml import questions

    metrics = questions.evaluate(questions.load(), k=a.k)
    print(questions.render_markdown(metrics))
    return 0 if metrics["source_recall_at_k"] >= a.min_recall else 1


def _register(a: argparse.Namespace) -> int:
    from afml import register

    datasets = register.load()
    claims = set()
    claims_path = ROOT / "research" / "claims.yml"
    if claims_path.exists():
        import yaml

        claims = {c["id"] for c in yaml.safe_load(claims_path.read_text()) or []}
    bad = register.verify(datasets, claims=claims)
    if bad:
        print("\n".join(bad))
        return 1
    md = register.render(datasets, fingerprints=a.fingerprints)
    if a.write:
        register.REPORT.write_text(md)
        print(f"wrote {register.REPORT}")
    elif a.fingerprints and not a.write:
        print(md)
    else:
        print(f"register ok: {len(datasets)} datasets")
    return 0


def _models(a: argparse.Namespace) -> int:
    from afml import models

    bad = models.verify_registry()
    if bad:
        print("\n".join(bad))
        return 1
    md = models.render_markdown()
    if a.write:
        (ROOT / "docs" / "models.md").write_text(md)
        print("wrote docs/models.md")
    else:
        print(md)
    return 0


def _check(_a: argparse.Namespace) -> int:
    from afml import schema

    bad = schema.check_repo()
    print("trust contract holds" if not bad else "\n".join(bad))
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="afml", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("audit", help="audit a return series for selection bias (AFML ch. 11, 14)")
    p.add_argument("--returns", required=True, help="CSV of returns")
    p.add_argument("--column", default="ret")
    p.add_argument("--trials", type=int, default=None, help="number of trials tried")
    p.add_argument("--trial-sharpes", default=None, help="comma list of every trial's Sharpe")
    p.add_argument("--trials-matrix", default=None, help="wide CSV: one returns column per trial")
    p.add_argument("--sr-std", type=float, default=None)
    p.add_argument("--no-autocorr", action="store_true")
    p.add_argument("--periods-per-year", type=int, default=252)
    p.add_argument("--title", default="Backtest audit")
    p.add_argument("--out", default=None)
    p.add_argument("--html", default=None)
    p.set_defaults(func=_audit)

    p = sub.add_parser("trials", help="append-only trial ledger")
    p.add_argument("action", choices=["verify", "list", "add"])
    p.add_argument("--claim")
    p.add_argument("--experiment")
    p.add_argument("--metric", default="sharpe")
    p.add_argument("--value", type=float)
    p.add_argument("--data-id", default="doge-2022-10")
    p.add_argument("--n-trials", type=int)
    p.add_argument("--params")
    p.add_argument("--note")
    p.set_defaults(func=_trials)

    p = sub.add_parser("recall", help="search past claims, trials, notebooks and docs")
    p.add_argument("query", nargs="+")
    p.add_argument("-k", type=int, default=5)
    p.set_defaults(func=lambda a: (print("\n".join(
        f"{h['score']:6.2f}  [{h['kind']}] {h['ref']} — {h['title']}"
        for h in __import__("afml.recall", fromlist=["search"]).search(
            " ".join(a.query), k=a.k))) or 0))

    p = sub.add_parser("qa", help="score retrieval on research/questions.yml")
    p.add_argument("-k", type=int, default=3)
    p.add_argument("--min-recall", type=float, default=0.0)
    p.set_defaults(func=_qa)

    p = sub.add_parser("register", help="verify and render the data register")
    p.add_argument("--write", action="store_true")
    p.add_argument("--fingerprints", action="store_true")
    p.set_defaults(func=_register)

    p = sub.add_parser("models", help="render and verify the pinned model hub")
    p.add_argument("--write", action="store_true")
    p.set_defaults(func=_models)

    p = sub.add_parser("check", help="notebook, claim and trial-ledger contract")
    p.set_defaults(func=_check)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
