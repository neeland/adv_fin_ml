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
   broke (missing day, tied timestamps, imbalance-bar instability) instead.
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
