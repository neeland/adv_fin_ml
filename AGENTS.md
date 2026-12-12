# Agent guidelines

`afml-in-code` teaches *Advances in Financial Machine Learning* through notebooks. The owner learns by implementing
each method; agents build and maintain the notebooks and the reference library.

## Rules

1. **Notebook-first.** Each chapter idea is a notebook `notebooks/NN_topic.py` (jupytext percent format, the source of
   truth) paired with `NN_topic.ipynb`. Edit the `.py`, then `uv run jupytext --sync notebooks/NN_topic.py`.
   Commit `.ipynb` with outputs stripped (`uv run jupyter nbconvert --clear-output --inplace notebooks/*.ipynb`).
2. **Shape of a notebook:** title with chapter number → theory (one or two equations, the reason the method exists)
   → method on real data with plots → `✏️ Your turn` stub raising `NotImplementedError` + `check(mine, reference, ...)`
   → honest commentary on what the data showed → 3–4 exercises. Follow `notebooks/02_event_sampling.py` as the template.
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
