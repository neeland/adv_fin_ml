"""Append-only, hash-chained ledger of every trial run (AFML ch. 11, 14).

The deflated Sharpe ratio and the false discovery rate both depend on *how many* strategies were
tried. That count is only honest if every try is written down at the time, not counted afterwards.
Borrowed from Benchling's registry-first lab notebook: each trial names the claim it serves, the
data it used, the code commit, the metric and its value, and carries the hash of the entry before
it, so a line cannot be edited, reordered or back-dated without breaking the chain.

    >>> led = TrialLedger(path)
    >>> led.record("ch11-x", "11x_leaky_oracle", data_id="doge-2022-10", metric="sharpe",
    ...            value=0.03, n_trials=24, params={"rules": 24})
    >>> TrialLedger.verify(path)          # [] when the chain is intact
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "research" / "trials.jsonl"
GENESIS = "0" * 64
METRICS = {"sharpe", "psr", "dsr", "pbo", "return_bps", "accuracy", "statistic"}


def _canonical(obj: dict) -> bytes:
    """Stable bytes for hashing: sorted keys, no whitespace, floats as given."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def entry_hash(entry: dict) -> str:
    """SHA-256 of the entry without its own hash; the link to the next entry."""
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(_canonical(body)).hexdigest()


def git_head(root: Path = ROOT) -> str:
    """Short commit of the code that produced the trial, or '' outside git."""
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


@dataclass
class Trial:
    """One recorded trial. ``n_trials`` is the running total of tries the claim has had."""

    claim: str
    experiment: str
    metric: str
    value: float
    data_id: str = "doge-2022-10"
    params: dict = field(default_factory=dict)
    n_trials: int = 1
    git_commit: str = ""
    recorded_at: str = ""
    note: str = ""
    prev: str = GENESIS
    hash: str = ""

    def sealed(self) -> dict:
        d = asdict(self)
        stamp = self.recorded_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
        d["recorded_at"] = stamp
        d["git_commit"] = self.git_commit or git_head()
        d.pop("hash")
        d["hash"] = hashlib.sha256(_canonical(d)).hexdigest()
        return d


class TrialLedger:
    """The JSONL file is append-only: ``record`` only ever opens it in append mode."""

    def __init__(self, path: Path | str = LEDGER):
        self.path = Path(path)

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows = []
        for n, line in enumerate(self.path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{self.path}:{n}: not JSON ({e})") from e
        return rows

    def _append(self, entry: dict) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    def record(self, claim: str, experiment: str, *, metric: str, value: float,
               data_id: str = "doge-2022-10", params: dict | None = None,
               n_trials: int | None = None, note: str = "",
               recorded_at: str = "") -> dict:
        """Append one trial. ``n_trials`` defaults to one more than the claim's recorded count."""
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {sorted(METRICS)}")
        if not claim or not experiment:
            raise ValueError("a trial needs the claim and experiment it serves")
        rows = self.entries()
        prev = rows[-1]["hash"] if rows else GENESIS
        count = sum(r["claim"] == claim for r in rows) + 1
        t = Trial(claim=claim, experiment=experiment, metric=metric, value=float(value),
                  data_id=data_id, params=params or {}, n_trials=int(n_trials or count),
                  note=note, recorded_at=recorded_at, prev=prev)
        return self._append(t.sealed())

    def for_claim(self, claim: str) -> list[dict]:
        return [r for r in self.entries() if r["claim"] == claim]

    def trial_sharpes(self, claim: str) -> list[float]:
        """Sharpe values recorded for the claim, in order (for ``afml.stats.dsr``)."""
        return [float(r["value"]) for r in self.for_claim(claim) if r["metric"] == "sharpe"]

    def count(self, claim: str) -> int:
        """Largest ``n_trials`` recorded for the claim (0 if it has never been tried)."""
        rows = self.for_claim(claim)
        return max((int(r["n_trials"]) for r in rows), default=0)

    # ------------------------------------------------------------ verification

    @staticmethod
    def verify(path: Path | str = LEDGER) -> list[str]:
        """Every problem in the chain: bad JSON, wrong hash, broken link, missing fields."""
        p = Path(path)
        if not p.exists():
            return []
        bad, prev = [], GENESIS
        for n, line in enumerate(p.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad.append(f"line {n}: not JSON")
                continue
            missing = {"claim", "experiment", "metric", "value", "n_trials", "prev", "hash",
                       "recorded_at", "data_id"} - set(row)
            if missing:
                bad.append(f"line {n}: missing {sorted(missing)}")
            if row.get("prev") != prev:
                bad.append(f"line {n}: prev hash does not match the entry before it")
            if row.get("hash") != entry_hash(row):
                bad.append(f"line {n}: hash does not match the entry")
            prev = row.get("hash", prev)
        return bad


def environment() -> dict:
    """Runtime recorded alongside trials so a result can be reproduced."""
    import numpy
    import pandas
    import scipy

    return {"python": platform.python_version(), "numpy": numpy.__version__,
            "pandas": pandas.__version__, "scipy": scipy.__version__}
