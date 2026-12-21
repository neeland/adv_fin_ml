# Handoff

The baton between agents (Claude Code, Antigravity) working on this repo. Rule 13 in
[`AGENTS.md`](AGENTS.md): pull, read this, work on the branch below, update this before you stop.

## Now

- **Branch:** `claude/wiki-textbook-decks` (contains `claude/wiki-deep-decks`; not merged). Goal: every
  chapter deck and wiki page detailed enough to replace the textbook chapter. **Chapter 2 is done and is
  the model; the other 21 still have short summaries.**
- **Last agent:** Claude Code, 2026-12-21.
- **State:** `scripts/publish_github_wiki.py` rebuilds the [GitHub wiki](https://github.com/neeland/adv_fin_ml/wiki)
  from this repo; it pushes only with `--push`, from a clean checkout that matches `origin/main`.

## Done in PR #1 (merged)

- PBO relative rank fixed to Bailey et al.'s ω = rank / (N + 1): mean PBO on noise is now 0.5
  for any N (was 1.0 for N = 2). `research/results/11x.csv` re-swept; findings unchanged.
- PurgedKFold embargo now starts where the purge ends (AFML Snippet 7.3); input checks added.
- Binance's own server as a checksum-verified fallback for trades; `afml.public` loaders for
  Ken French, FRED and Numerai v6.0 (`docs/datasets.md`).
- Learning helpers: `check-my-work` and `leakage-audit` skills, vendored `gpu-swarm` skill,
  `exercises/bug_hunts/`, `.mcp.json` (Jupyter, arXiv, Context7), CI for tests.

## Writing a full chapter

- Text: `wiki/afml/chapters/chNN.md`, slides split by `---`, each starting `## `. It replaces the two
  summary slides. Original prose only; use the book to check facts, never copy it.
- Python blocks must run on their own and contain an `assert` (`tests/test_wiki_chapters.py`).
- Real-data charts: add `chNN()` to `scripts/wiki_figures.py`; SVGs are committed.
- Then `uv run python scripts/build_wiki.py` and
  `uv run --with playwright python scripts/check_slides.py` (no slide may run past its footer).

## Open questions for the owner

- `02b_event_sampling` calls the volatility-scaled CUSUM "Supported (H1)", but on 6,000 dollar bars the event
  rate is slightly *less* steady with it (CV 0.169 against 0.146 fixed). Chapter 2 reports the measurement.
- `02a_bars` drops returns across gaps, but the missing 29 October falls *inside* one dollar bar, so the
  filter misses it and distorts the full-month normality figures.

## Next

0. Full text for the other chapters, starting with 3-7, which have notebooks to draw results from.
1. Build notebook `08_feature_importance` on Numerai v6.0 (`afml.public.numerai`, purge with
   `afml.public.era_t1`), following rule 2.
2. Ch 14-16 notebooks on Ken French factors; ch 17 on FRED.

## Test before you hand off

```bash
uv run ruff check . && uv run pytest -m "not notebooks" -q && uv run pytest -m notebooks -q
```
