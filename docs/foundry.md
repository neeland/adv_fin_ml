# Agent foundries

Borrowed from Benchling's Science Foundries: a named team of agents runs one complete workflow,
each stage with a role, a tool, an output and a gate that stops it moving on. `research/foundries.yml`
is the source; `tests/test_foundry.py` checks every script and skill it names exists, so a rename
breaks CI instead of the workflow.

```mermaid
graph TD;
  A["scout: papers + quote check"] --> B["recall + register claim"];
  B --> C["build NNx notebook"];
  C --> D["sweep 31 symbol-months"];
  D --> E["audit: DSR, PBO, MinTRL"];
  E --> F["verdict + finding"];
  F --> G["teach: tutor + mastery"];
  H["product audit (reader's own backtest)"] --> I["intake"];
  I --> J["compute"];
  J --> K["deliver report"];
```

## Chapter foundry

| Stage | Uses | Produces | Gate |
|---|---|---|---|
| scout | `scripts/research.py`, `frontier-lesson` | radar hits, claims, frontier report | quote verified word for word |
| recall | `afml.recall`, `afml.trials` | prior claims, trials, hunts | no duplicate claim; trials counted |
| register-claim | `afml.schema`, `claims.yml` | claim with decision rule | `afml check` |
| build-notebook | `frontier-lesson` | `NNx` notebook + `.ipynb` | seven sections, Predict first, comparator |
| sweep | `scripts/sweep.py` | `research/results/NNx.csv` + trials | `afml trials verify`; collect only |
| audit | `leakage-audit`, `afml.audit` | DSR, PBO, MinTRL | trial count stated; survives fees |
| verdict | `scripts/research.py` | verdict, finding, frontier report | matches measured result |
| teach | `socratic-tutor`, `check-my-work` | mastery levels, slides | owner confirms |

## Product audit foundry

| Stage | Uses | Produces | Gate |
|---|---|---|---|
| intake | `afml.audit`, `afml.trials` | inputs with the report | trials ≥ 2; enough observations |
| compute | `afml.stats`, `afml.audit` | numbers + references | synthetic known-answer tests |
| deliver | `python -m afml audit` | `report.md`, `report.html` | pass labelled not an endorsement |

Run it on a chapter with: *"run the chapter foundry for chapter 11"*; the agent reads
`HANDOFF.md`, then `research/foundries.yml`, and reports at each gate.
