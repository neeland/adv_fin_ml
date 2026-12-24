# The trust layer

What turns a book-learning repo into a product a reviewer can rely on: every claim is registered
before it is tested, every trial is written down, every dataset has a lineage, every model is
pinned, and every headline number can be audited by one offline command.

```mermaid
graph LR;
  P["paper (quote verified)"] --> C["claim + decision rule (claims.yml)"];
  C --> R["recall: already settled?"];
  R --> N["NNx notebook (contract checked)"];
  N --> T["trial ledger (hash-chained)"];
  T --> S["sweep panel (results CSV)"];
  S --> A["audit: PSR, DSR, MinTRL, PBO"];
  A --> V["verdict + finding"];
  V --> Q["question bank (scored retrieval)"];
  D["data register (lineage)"] --> N;
  M["model hub (pinned revisions)"] --> N;
```

| Piece | Code | Config | Doc | Check |
|---|---|---|---|---|
| Trial ledger | `afml.trials` | `research/trials.jsonl` | this page | `afml trials verify` |
| Experiment contract | `afml.schema` | `research/claims.yml` | this page | `afml check` |
| Data register | `afml.register` | `research/lineage.yml` | [data-register.md](data-register.md) | `afml register` |
| Model hub | `afml.models` | `REGISTRY` in code | [models.md](models.md) | `afml models` |
| Recall | `afml.recall` | indexes claims, notebooks, docs, hunts, trials | this page | `afml recall` |
| Citation graph | `scripts/research.py --citation` | `research/citation_seeds.yml`, `research/citation_gold.yml` | [citation-graph.md](citation-graph.md) | `scripts/measure_citation.py` |
| Question bank | `afml.questions` | `research/questions.yml` | [product.md](product.md) | `afml qa` |
| Audit the backtest | `afml.audit` | any returns CSV | [product.md](product.md) | `afml audit` |
| Agent foundries | `.claude/skills/*`, scripts | `research/foundries.yml` | [foundry.md](foundry.md) | `tests/test_foundry.py` |

## Trial ledger

The deflated Sharpe ratio and the false discovery rate need to know how many strategies were tried.
Counting after the fact is how overfitting hides. `afml.trials.TrialLedger` appends one JSON line
per trial: claim, experiment, data id, code commit, parameters, metric, value, running trial count
and the hash of the previous line. Editing, deleting or reordering a line breaks the chain and
`afml trials verify` fails. Seed the count with the sweeps that already exist:

```bash
uv run python scripts/seed_trials.py
uv run python -m afml trials list --claim ch11-leaky-oracle-passes
```

## Experiment contract

`afml.schema` holds frontier notebooks and claims to the shape in `AGENTS.md` rule 2: seven
sections, a `🧭 Predict first` cell, a placebo or honest comparator, and a named claim in
`research/claims.yml`. A claim needs a decision rule; a verdict needs a finding. CI runs
`python -m afml check`, so a new `NNx` notebook cannot skip the contract.

## Recalling past work first

Benchling flags a molecule or model the lab has already tested. Here `afml recall` searches the
claims, the trial ledger, notebook markdown, the docs and the bug hunts before a claim is written:

```bash
uv run python -m afml recall "overlap in momentum t-statistics"
```

It is lexical BM25, offline and deterministic. The question bank below measures whether it finds
the right source.

## Question bank

`research/questions.yml` holds questions whose answering file is known. `afml qa` reports source
recall@k, whether the answer word is present in the top k, and mean reciprocal rank. The measured
result is in [product.md](product.md).

## Model hub

`afml.models.REGISTRY` pins each time-series foundation model to a Hugging Face commit SHA, so a
forecast made today can be reproduced. Chronos-2 has a wired adapter; the rest are pinned with the
adapter listed as planned. A pinned model is a baseline, never a result: it enters through an
`NNx` notebook with a pre-registered rule, purged CV and fees.

## Data register

`research/lineage.yml` names, for every dataset, its source, terms, loader, artefacts, notebooks
and the claims resting on it. `afml register --write --fingerprints` renders
[data-register.md](data-register.md) with checksums of the committed artefacts.

## Findings so far

- Built December 2026 on branch `feat/trust-layer`, from reading Elicit and Benchling.
- `afml check` passes on the 7 existing frontier notebooks and 9 claims; the contract matched the
  shape the notebooks already use (section 4 `Method`, sections 5–6 `Findings`), with the placebo
  check accepting an honest, baseline, oracle or twin comparator.
- The ledger starts from the real panel sweeps in `research/results/`; the counts are the arms and
  rules each notebook reports, not invented.
- Question-bank scores are in [product.md](product.md); they measure lexical retrieval, not an LLM,
  and must not be quoted as an LLM accuracy figure.
- **Citation graph** (December 2026): OpenAlex expansion of 6 chapters' seeds (forward citations,
  references, co-citation), ranked by seed links then chapter topic match. On the 8-paper gold
  list of time-series foundation-model and limit-order-book papers: keyword radar **0/8**,
  citation graph **3/8** (38%), union 3/8. Tuned once by adding two survey-neutral foundation
  seeds (TimesFM, Chronos) and paging 6×200 finance-field citing works; the gold list was written
  before the run. Details in [citation-graph.md](citation-graph.md). Five gold papers remain
  missed, mostly because they do not cite the seeds or fall outside the top 25 after ranking.
