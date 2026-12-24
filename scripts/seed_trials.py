"""Seed the trial ledger from the real 31-symbol-month panel sweeps in research/results/.

Each entry names the experiments's arms/rules as reported by its notebook and the panel mean of the
statistic that sweep produced. Run once on an empty ledger; refuse to append to a non-empty one.

    uv run python scripts/seed_trials.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from afml.trials import LEDGER, TrialLedger

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research" / "results"

# (claim, experiment, n_trials reported by the notebook, metric, column to average)
SEEDS = [
    ("ch03-cusum-triple-barrier-wins", "03x_bars_and_labels", 4, "return_bps",
     ["time_next_net_bps", "time_tb_net_bps", "dollar_tb_net_bps", "cusum_tb_net_bps"]),
    ("ch03-no-basis-for-deployment", "03x_bars_and_labels", 4, "accuracy",
     ["time_next_accuracy", "time_tb_accuracy", "dollar_tb_accuracy",
      "cusum_tb_accuracy"]),
    ("ch04-overlap-inflates-momentum", "04x_overlapping_returns", 6, "statistic",
     ["abs_t_over_1", "abs_t_over_3", "abs_t_over_6", "abs_t_over_12", "abs_t_over_24",
      "abs_t_over_48"]),
    ("ch05-roughness-is-an-artefact", "05x_rough_volatility", 2, "statistic",
     ["H_spot", "H_realised"]),
    ("ch11-leaky-oracle-passes", "11x_leaky_oracle", 48, "sharpe",
     ["honest_sharpe", "gross_sharpe", "leaky_sharpe"]),
    ("ch14-sharpe-inference-pitfalls", "14x_sharpe_inference", 3, "psr",
     ["psr_naive", "psr_iid", "psr_ar1"]),
    ("ch18-randomness-grows-with-aggregation", "18x_entropy_of_the_tape", 5, "statistic",
     ["pred_1", "pred_4", "pred_16", "pred_64", "pred_256"]),
    ("ch19-flow-persistence", "19x_order_flow_memory", 3, "statistic",
     ["H0", "plain", "persistent"]),
]


def main() -> None:
    led = TrialLedger()
    if led.entries():
        raise SystemExit(f"{LEDGER} already has entries; the ledger is append-only")
    for claim, exp, n_trials, metric, cols in SEEDS:
        df = pd.read_csv(RESULTS / f"{exp.split('_')[0]}.csv")
        for col in cols:
            value = float(df[col].mean())
            led.record(claim, exp, data_id="binance-panel-31", metric=metric, value=value,
                        n_trials=n_trials,
                        params={"column": col, "panel_rows": len(df),
                                "results": f"research/results/{exp}.csv"},
                        note="seeded from the frozen 31-symbol-month panel sweep",
                        recorded_at="2026-12-27T00:00:00+00:00")
    print(f"seeded {len(led.entries())} trials into {LEDGER}")


if __name__ == "__main__":
    main()
