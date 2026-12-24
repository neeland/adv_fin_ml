# Handoff

The baton between agents (Claude Code, Antigravity) working on this repo. Rule 13 in
[`AGENTS.md`](AGENTS.md): pull, read this, work on the branch below, update this before you stop.

## Now

- **Branch:** `feat/trust-layer` — the Elicit/Benchling-inspired trust layer and AFML Proof audit
  product. Not yet merged or pushed.
- **Last agent:** pi (DeepSeek V4.1 Flash), 2026-12-27.
- **State:** `python -m afml` (version 0.2.0) exposes `audit`, `trials`, `recall`, `qa`, `register`,
  `models`, `check`. New: `src/afml/{trials,schema,register,models,recall,questions,audit}.py`,
  `src/afml/__main__.py`, `research/{lineage,questions,foundries,trials}.yml/jsonl`,
  `docs/{product,trust-layer,foundry,models,data-register,demo-audit}.md` + demo HTML,
  `scripts/{seed_trials,demo_audit}.py`, `tests/test_trust_layer.py` (25 tests).
- **Citation graph (step 2 of the ResearchRabbit idea):** `scripts/research.py --citation` expands
  each chapter's seeds through OpenAlex (forward + references, 6×200 finance-field pages),
  `scripts/measure_citation.py --write` scores it. On the 8-paper gold list
  (`research/citation_gold.yml`): keyword radar 0/8, citation graph 3/8 (38%). Doc
  `docs/citation-graph.md`; tests in `tests/test_research.py`.
- **Measured:** demo on DOGE 2022-10 best-of-48 rules: PSR 0.965, DSR 0.015, PBO 0.42 → fail.
  QA bank (`python -m afml qa -k 3`): source recall 100%, answer present 100%, MRR 0.92 (lexical
  retrieval, 12 questions — not an LLM score).
- **Still the real baton:** `scripts/publish_github_wiki.py` rebuilds the GitHub wiki from this repo.

## Graph fraud experiment (branch feat/trust-layer)

- Added `src/afml/graph_fraud.py`, `notebooks/19x_fraud_graph.py/.ipynb`, `tests/test_graph_fraud.py`,
  dataset `capitalmarketsfraud` in `research/lineage.yml`, claim `ch19-graph-fraud-relation`
  (arXiv:2411.05815, verdict supported), `docs/fraud-graph.md`.
- Measured on 24,726 synthetic transfers (851 fraud), 68 scheme groups held out, 5 folds:
  row-only PR-AUC 0.124 / recall@5% 26.1%; row+graph 0.974 / 98.5%; graph-only 0.971 / 99.3%;
  shuffled-graph placebo 0.135 / 25.0%. Honest limits: synthetic, transductive graph features,
  not a GNN.
- Branch also pushed to origin (`feat/trust-layer`); nothing merged to main.

## Next after the trust layer

1. Review and merge `feat/trust-layer` to `main`; add `uv run python -m afml check` to CI.
2. Chapter 8, 14–17 notebooks still planned (see `docs/curriculum.md`); use `--citation` when
   refreshing a chapter's reading queue.
3. After adv_fin_ml: feed this repo's curated knowledge (claims, verdicts, papers, lineage,
   model pins) into FaxMachine as a topic — searchable record, knowledge graph/ontology with
   lineage to source.
4. Build the hosted audit page (CSV in, HTML out) from `afml.audit`; marked "not built" in
   `docs/product.md`.
5. Wire a sweep commit hook so `scripts/sweep.py` refuses to write results without recording
   trials; run Chronos-2 (adapter wired) in an `NNx` notebook after fees.

## Done in PR #1 (merged)

- PBO relative rank fixed to Bailey et al.'s ω = rank / (N + 1): mean PBO on noise is now 0.5
  for any N (was 1.0 for N = 2). `research/results/11x.csv` re-swept; findings unchanged.
- PurgedKFold embargo now starts where the purge ends (AFML Snippet 7.3); input checks added.
- Binance's own server as a checksum-verified fallback for trades; `afml.public` loaders for
  Ken French, FRED and Numerai v6.0 (`docs/datasets.md`).
- Learning helpers: `check-my-work` and `leakage-audit` skills, vendored `gpu-swarm` skill,
  `exercises/bug_hunts/`, `.mcp.json` (Jupyter, arXiv, Context7), CI for tests.

## Next

1. Build notebook `08_feature_importance` on Numerai v6.0 (`afml.public.numerai`, purge with
   `afml.public.era_t1`), following rule 2.
2. Ch 14-16 notebooks on Ken French factors; ch 17 on FRED.

## Test before you hand off

```bash
uv run ruff check . && uv run pytest -m "not notebooks" -q && uv run pytest -m notebooks -q
```
