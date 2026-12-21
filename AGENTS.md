# Agent guidelines

`adv_fin_ml` teaches *Advances in Financial Machine Learning* through notebooks. The owner learns by implementing
each method; agents build and maintain the notebooks and the reference library.

## Rules

1. **Notebook-first.** Each chapter idea is a notebook `notebooks/NN_topic.py` (jupytext percent format, the source of
   truth) paired with `NN_topic.ipynb`. Edit the `.py`, then `uv run jupytext --sync notebooks/NN_topic.py`.
   Commit `.ipynb` with outputs stripped (`uv run jupyter nbconvert --clear-output --inplace notebooks/*.ipynb`).
2. **Shape of a notebook (MSc research report style):** title with chapter number → `1 · Introduction` → `2 · Background`
   (multi-step aligned `\begin{aligned}` derivations with sub-equation labels `(2.Xa)–(2.Xd)` and step-by-step
   narrated algebra, publication-grade LaTeX using `\mathbb{E}`, `\mathbb{V}`, `\mathbb{P}`, `\mathbb{H}`,
   `D_{\mathbb{KL}}(\cdot\|\cdot)`, `\mathbf{1}\{\cdot\}`, bold vectors `\mathbf{x}, \mathbf{w}` and matrices
   `\mathbf{V}, \mathbf{W}, \mathbf{\Lambda}`, proper `\mid` conditioning, **bold** key terms, framed
   `> **A note on ...**` callouts, comparison table) → `3 · Hypotheses and research questions` (with falsification
   criteria) → `4 · Proposed method` (algorithm box) → `5 · Experimental method` (real data + `✏️ Your turn` stub
   raising `NotImplementedError` + `check(mine, reference, ...)` + spoiler-free `🧭 Predict first`) → `6 · Findings
   and discussion` (plots, RQ-linked subsections, honest commentary & nuance, Summary of findings table) →
   `7 · Future research and exercises` (including adapted AFML chapter exercises). Follow `notebooks/02b_event_sampling.py`
   for chapter notebooks and `notebooks/04x_overlapping_returns.py` for frontier (`NNx`) notebooks.
3. **Reference code lives in `src/afml`**, one module per chapter idea, documented with the book section and formula.
   Every function gets a unit test in `tests/test_afml.py` on synthetic data with a known answer.
4. **Real, dirty data only.** Default is DOGEUSDT 2022-10 via `afml.data.load_trades()`. Other symbols and months come
   from the same Hugging Face dataset. Never swap in a clean toy series to make a method look good. Say what the data
   broke (missing day, tied timestamps, imbalance-bar instability) instead. Chapters that need other data use the
   industry-class public sources in [`docs/datasets.md`](docs/datasets.md) (Numerai, Ken French, FRED) via
   `afml.public`. Never scrape a site against its terms.
5. **Scale-free parameters.** Derive thresholds from the data (e.g. `dollar.sum() / n_bars`), so notebooks also run in
   smoke mode (`AFML_SMOKE=1`: 300k trades from a quiet month).
6. **Honest results.** Prose must hold on both the full month and the smoke sample. Do not quote numbers in markdown that
   the cell output does not show; describe what to look for instead. If a model has no edge, say so.
7. **Tests gate everything:** `uv run pytest` runs unit tests and executes every notebook in smoke mode.
8. Update `docs/curriculum.md` status when a notebook is built.
9. **Frontier experiments** are notebooks `NNx_topic.py`, next to the chapter they extend. Build them with the
   [`frontier-lesson`](.claude/skills/frontier-lesson/SKILL.md) skill. Every claim about a paper lives in `research/claims.yml`
   with a quote copied from its abstract (`scripts/research.py` checks it word for word) and a decision rule written **before** the
   sweep. Never cite a paper from memory. Never edit `docs/frontier.md`; it is generated.
10. **Teaching uses Jane Street's `socratic-tutor`** (`.claude/skills/socratic-tutor`, vendored unmodified; refresh with
    `scripts/update_janestreet_skills.sh`). When the owner asks to be taught or quizzed on a chapter, take the subskills from
    `research/chapters.yml` and the levels from `docs/mastery.md`, use that chapter's notebook as the practical exercise, and write
    the new levels and misconceptions back at the end. Do not give away a `✏️ Your turn` answer unless told "just tell me".
11. **Compute.** Sweeps go through the `gpu-swarm` work queue (`scripts/sweep.py`). Local workers and Kaggle are free. Ask before
    using Colab compute units or Lightning credits. `research/results/*.csv` is written only by `scripts/sweep.py collect`.
12. **Learning helpers.** Skills in `.claude/skills/`: `check-my-work` (checks a ✏️ exercise or bug hunt with a hint
    ladder, never the answer), `leakage-audit` (the look-ahead and overfitting checklist, each finding proved by a test),
    `frontier-lesson`, `socratic-tutor` and `gpu-swarm` (vendored unmodified; `scripts/update_gpu_swarm_skill.sh`).
    `exercises/bug_hunts/` holds real bugs from this repo's history; `tests/test_exercises.py` keeps each hunt failing on
    the bug and passing on `src/afml`. MCP servers are in `.mcp.json` ([`docs/tutor-setup.md`](docs/tutor-setup.md)).
    Teach visually: a timeline, table or plot before prose.
13. **Working with Antigravity (agy) and other agents.** `AGENTS.md` is the shared rulebook (`CLAUDE.md` imports it).
    `HANDOFF.md` is the baton: pull first, read it, work on the branch it names; before you stop or hit a usage limit,
    update it (what changed, what is half done, the next step, the test command) and commit it with your work. Mark commits
    with your agent's co-author line. Never leave uncommitted work for the other agent to find.
