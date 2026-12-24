"""Build the demo audit report from the real DOGE/USDT 2022-10 backtest (notebook 11x shape).

    uv run python scripts/demo_audit.py     # writes docs/demo-audit.md and docs/demo-audit.html

Loads the real month, builds 3,000 dollar bars, searches the 48 honest trend/reversal rules net of
10 bps taker fees, picks the in-sample best and audits it with n_trials=48. The point: PSR alone
likes it; DSR and PBO (the search-adjusted tests) pass judgement. Labelled a demonstration of the
tool, not a tradeable strategy.
"""

from __future__ import annotations

import json
from pathlib import Path

from afml import audit, bars, data, experiments, stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs"


def main() -> None:
    trades = data.load_trades()
    close = bars.dollar_bars(trades, trades["dollar"].sum() / 3000)["close"]
    trials = experiments.rule_search(close)
    sr = trials.apply(stats.sharpe)
    best = sr.idxmax()
    result = audit.audit_returns(trials[best], n_trials=len(trials.columns),
                                 trial_sharpes=sr.to_numpy(), trials_matrix=trials)
    meta = {"returns": f"DOGE/USDT perpetual 2022-10, best of 48 rules ({best}), "
                       "net of 10 bps fees",
            "source": "afml.data.load_trades → 3,000 dollar bars → afml.experiments.rule_search",
            "trials": f"{len(trials.columns)} rules (trend/reversal × 6 look-backs × 4 holds)"}
    md = audit.report_markdown(result, title="AFML Proof — demo audit", meta=meta)
    (OUT / "demo-audit.md").write_text(md)
    (OUT / "demo-audit.html").write_text(audit.report_html(md, "AFML Proof — demo audit"))
    print(json.dumps({"best": best, "sharpe": result.sharpe, "psr": result.psr,
                      "dsr": result.dsr, "pbo": result.pbo, "verdict": result.verdict,
                      "n_obs": result.n_obs}, indent=1))


if __name__ == "__main__":
    main()
