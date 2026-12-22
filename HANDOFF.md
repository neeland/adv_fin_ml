# Handoff

The baton between agents (Claude Code, Antigravity) working on this repo. Rule 13 in
[`AGENTS.md`](AGENTS.md): pull, read this, work on the branch below, update this before you stop.

## Now

- **Branch:** `claude/wiki-textbook-decks` (contains `claude/wiki-deep-decks`; not merged). Goal: for every chapter, an
  original, self-contained lesson on its ideas (deck, wiki page, notebooks) plus a narrated video lecture.
  **Done: Chapters 2 and 3, reviewed by several Claude agents and by Antigravity. The other 20 have short summaries.**
- **Last agent:** Claude Code, 2026-12-22.
- **What the review changed:** the missing 29 October 2022 sits *inside* one dollar bar, so the old gap check missed it.
  Use `bars.spans_silence(bars)` and pass it as `skip=` to `ewm_vol`, `cusum_filter`, `crosses` and `bar_features`.
  Volatility, events, labels, features and several conclusions were re-measured.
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
  summary slides. Original prose, examples and
  pictures only; use the book to check facts, never copy or closely paraphrase it.
- Python blocks must run on their own and contain an `assert` (`tests/test_wiki_chapters.py`).
- Real-data charts: add `chNN()` to `scripts/wiki_figures.py`; SVGs are committed.
- Then `uv run python scripts/build_wiki.py` and
  `uv run --with playwright python scripts/check_slides.py` (no slide may run past its footer).

## Making a chapter's video lecture

- `videos/chNN.py`: Manim scenes (`Lecture` subclasses, rendered in name order) that follow the chapter text.
  `self.say("First {a} this, {b} then that.", a=..., b=...)` speaks a passage (Kokoro voice, cached) and starts each
  animation at its word. `axes`, `readout`, `Math(...).part/.paint/.light` and the colour names (red only for down,
  sell or loss) are in `videos/lecture.py`; `videos/ch03.py` shows them in use.
- Both lectures (Chapter 2: 36 min, Chapter 3: 28 min) are built this way. Frames were checked by eye; nobody has listened
  to the narration yet, so pronunciation is unchecked.
- Stop only processes you started, by PID. A `pkill -f` pattern once closed parts of the owner's other apps.
- Real-data arrays: `scripts/wiki_figures.py` writes `videos/data/chNN.json` alongside the wiki charts.
- One-off setup and commands are in the `videos/lecture.py` docstring; `uv sync --group video` installs Manim.
  Preview fast with `-q l`, then check frames before the 1080p render (`-q h`, about 15 min a chapter). `LAYOUT` lines
  warn about small, clipped or overlapping text. `AFML_VIDEO_OUT=<folder>` keeps previews away from finished videos.
- Output goes to `data/cache/video/chNN.mp4` + `.srt` (not committed; a 24-minute lecture is about 75 MB).
  Where to publish the files is still the owner's call.

## Open questions for the owner

- `03x`, `04x`, `11x` and `14x` were rerun on all 31 symbol-months after the last missing-day fix (`bars.spliced_close`)
  and with flat bets kept in the 03x returns. Every verdict stands; notebooks, `claims.yml` and `docs/frontier.md` hold the
  new numbers. **Still to do:** the wiki pages and charts that quote these panels (Parts 1 and 3, `ch04`, `ch11`, `ch14`,
  `img/03x.svg`, `img/04x.svg`) hold the old decimals.
- The results table on Hugging Face (`neelan/adv-fin-ml-benchmarks`) and the Space still hold the older sweep. The owner
  approved republishing the models only.

## Next

0. Full text and video for the other chapters, next 4-7, which have notebooks to draw results from.
1. Build notebook `08_feature_importance` on Numerai v6.0 (`afml.public.numerai`, purge with
   `afml.public.era_t1`), following rule 2.
2. Ch 14-16 notebooks on Ken French factors; ch 17 on FRED.

## Test before you hand off

```bash
uv run ruff check . && uv run pytest -m "not notebooks" -q && uv run pytest -m notebooks -q
```
