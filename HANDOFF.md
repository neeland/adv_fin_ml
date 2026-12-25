# Handoff

The baton between agents (Claude Code, Antigravity) working on this repo. Rule 13 in
[`AGENTS.md`](AGENTS.md): pull, read this, work on the branch below, update this before you stop.

## Parked: lecture voice and slide quality (branch `feat/lecture-quality`, not merged)

- Added `scripts/voice_check.py`: Whisper round trip on every narrated sentence (WER vs `say_as`), optional UTMOS.
  ch01 baseline run: 90 sentences, WER 0.088, 17 above 0.15, but the scorer still counts spelled acronyms
  ("M C P" vs "MCP") as errors: collapse spelled letters before trusting the number. UTMOS on cached WAVs ~4.5.
- Findings to act on: published audio -22.5 LUFS (target -16, true peak -1.5); published video 720p at 70 kbps;
  faxmachine-books `books/lectures/*.vtt` turned every comma into a full stop (bad SRT to VTT conversion);
  ch01 C08 text spills out of its boxes; ch01 C09 "Notebook 01audit" has no gap; the progress scene is
  triplicated (ch01 C10, ch02 C19, ch03 C15) and sparse; `_inspect` misses text spilling out of boxes.
- Next: fix scorer, run ch02/ch03, fix pronunciations, add loudness mastering in render.py, shared
  `videos/progress.py`, re-render, publish to faxmachine-books with a script that converts captions correctly.

## Now

- **Branch:** `main` — merged `feat/trust-layer` at `d896704` and pushed (27 Dec 2026).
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

## Video progress update (branch feat/videos-progress, merged to main)

- Brought the video lecture machinery (`videos/`, tests/test_videos.py, scripts/wiki_figures.py,
  scripts/check_slides.py, wiki/afml/chapters/ch02.md + ch03.md, pyproject `video` group) onto main.
- Added closing progress scenes: `C19Progress` in ch02 and `C15Progress` in ch03. They cover the
  trust layer, AFML Proof (PSR 0.965 → DSR 0.015, PBO 0.42), citation graph (3/8 vs 0/8), fraud
  graph (row PR-AUC 0.124 → 0.974, recall@5% 26.1% → 98.5%, placebo 0.135), OpenVerify verification
  layer (VCP, code-grounded checks, LLM verifier, fast verifier, harness, MCP + Lambda endpoint).
- Voice quality pass (24 Dec 2026): kept Kokoro's top-graded `af_heart` voice; added natural
  spoken forms for acronyms and symbols in `videos/speech_text.py` (PSR, DSR, PBO, MinTRL, MinBTL,
  VCP, MCP, LLM, MRR, verify_claim, R27.8 → rand, arrows, middle dots, 2024/25) and re-rendered
  the progress scenes, splicing them into ch01/ch02/ch03 MP4s and SRTs. `tests/test_videos.py`
  now checks the pronunciations.
- Rendered both new scenes at 1080p60 and appended them to `data/cache/video/ch02.mp4` (~39.1 min)
  and `ch03.mp4` (~30.2 min), with merged `.srt` (751 and 570 cues). `tests/test_videos.py` passes.
- Added **Chapter 1 lecture** `videos/ch01.py` (10 scenes, 7.7 min, 1080p60) with real DOGE/USDT
  October 2022 audit data (`videos/data/ch01.json`: 9,662,943 trades, 744 hours, 29 Oct missing,
  23.7% shared ms, tick rule 95.3% moving / 73.2% flat): Sisyphus vs assembly line, Table 1.2
  pitfalls, best-of-N multiple testing, concave allocation lifecycle, real data audit, quantamental,
  check-yourself, and the progress closing scene. Rendered to `data/cache/video/ch01.mp4` (24 MB).

## Next after the trust layer

1. ~~Merge `feat/trust-layer` to `main`~~ done (`d896704`); CI runs `python -m afml check`.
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
