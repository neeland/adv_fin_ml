# adv_fin_ml

Learn López de Prado's *Advances in Financial Machine Learning* by building it: one Jupyter notebook per idea,
run on **real, dirty tick data**, with every method implemented twice: once by you in the notebook, once as a tested
reference in `src/afml`.

The data is every trade on Binance's DOGE/USDT perpetual future in October 2022: 9.7 million trades, three
quiet weeks, then the price doubled on the Twitter-takeover news. One day of the pump is missing from the
published file. Finding that is the first lesson.

## Start

```bash
uv sync                      # Python 3.12 env with JupyterLab
uv run jupyter lab notebooks/
```

The first notebook downloads 204 MB from Hugging Face into `data/raw/` (cached; never committed).

## How a notebook works

1. **Theory**: the chapter's key equations, briefly.
2. **On real data**: the reference implementation run on the month, with plots.
3. **✏️ Your turn**: a stub that raises `NotImplementedError`. Fill it in and run the `check(...)` cell below it:
   ✅ matches the reference, ❌ shows the first difference, ⏭️ means not done yet (the notebook still runs).
4. **Exercises**: open questions that extend the chapter.

Results are reported honestly. When a model has no edge (most do not), the notebook says so.

## Map

| Part | Notebooks | Book |
|---|---|---|
| Data analysis | 00 data audit · 01 bars · 02 CUSUM events · 03 labelling · 04 sample weights · 05 fractional differentiation | ch. 1–5 |
| Modelling | 06 ensembles · 07 purged CV · *08 feature importance · 09 hyperparameters* | ch. 6–9 |
| Backtesting | *10–16: bet sizing, dangers, CPCV, synthetic data, statistics, strategy risk, HRP* | ch. 10–16 |
| Features | *17 structural breaks · 18 entropy · 19 microstructure* | ch. 17–19 |

Italics are planned. See [`docs/curriculum.md`](docs/curriculum.md) for the full syllabus and status.

## Keep up with the research

Notebooks ending in `x` test a claim from a recent paper on this data, with your prediction first and a placebo beside the result.

| Notebook | Question | Book |
|---|---|---|
| `03x_bars_and_labels` | Two papers disagree: do better bars and labels make money after fees? | ch. 2–3 |
| `04x_overlapping_returns` | How much momentum is just overlapping rows? | ch. 4 |
| `05x_rough_volatility` | Is rough volatility a fact, or estimation error? | ch. 5 |
| `11x_leaky_oracle` | Do overfitting tests notice a look-ahead bug? | ch. 11, 12, 14 |
| `14x_sharpe_inference` | How badly does assuming i.i.d. Normal returns distort Sharpe inference (MinTRL, power, oFDR)? | ch. 14 |
| `18x_entropy_of_the_tape` | How random is the tape, trade by trade? | ch. 18 |
| `19x_order_flow_memory` | Does one number explain order flow and volatility? | ch. 19 |

```bash
uv run python scripts/research.py               # what is new per chapter → docs/frontier.md (about 1 min, no keys)
uv run python scripts/sweep.py run --workers 3  # repeat every experiment on 31 symbol-months (about 3.4 GB of downloads)
uv run python scripts/sweep.py collect          # freeze the results the notebooks read
```

[`docs/frontier.md`](docs/frontier.md) holds the verdicts and a reading queue for each chapter,
[`docs/quantresearch.md`](docs/quantresearch.md) maps every chapter to López de Prado's Cornell ORIE 5256 slides,
official Python scripts, companion videos, and post-2018 papers from [quantresearch.org](https://quantresearch.org/),
[`docs/ecosystem.md`](docs/ecosystem.md) catalogs verified GitHub repos and Hugging Face datasets/models, and
[`wiki/afml/html/index.html`](wiki/afml/html/index.html) is a compiled Marp slide-deck learning wiki
([live on GitHub Pages](https://neeland.github.io/adv_fin_ml/), built by `scripts/build_wiki.py`).
The sweep runs on a [gpu-swarm](https://github.com/neeland/gpu-swarm) work queue, so Kaggle or Colab can share it
(see `scripts/sweep.py`).

**Be taught, not told.** In Claude Code, say *"teach me chapter 4"*. Jane Street's
[`socratic-tutor`](https://github.com/janestreet/agent_skills) skill asks one question at a time and keeps your levels in
[`docs/mastery.md`](docs/mastery.md).

## Layout

```
notebooks/NN_topic.py     # source of truth (jupytext percent format, diffable)
notebooks/NN_topic.ipynb  # paired notebook, outputs stripped; open this one
notebooks/NNx_topic.*     # frontier experiments
research/                 # chapters.yml, claims.yml, quantresearch.yml, ecosystem.yml, book_index.yml, radar.json, results/
scripts/                  # research.py (papers + guides), sweep.py (experiments at scale), build_wiki.py (Marp learning wiki)
wiki/afml/                # compiled Marp slide-deck learning wiki (src/*.md + html/*.html + index.html)
src/afml/                 # reference implementations: data, bars, filters, labeling, weights, fracdiff, cv, features, stats, roughness, entropy, experiments
tests/                    # unit tests + every notebook executed in smoke mode
docs/curriculum.md        # chapter → notebook → Audible PDF pages → concepts → status
docs/quantresearch.md     # chapter → quantresearch.org ORIE 5256 slides, videos, code & post-AFML papers
docs/ecosystem.md         # verified GitHub repos & Hugging Face datasets/models mapped to chapters
```

## Test

```bash
uv run pytest                 # unit tests + all notebooks on a small sample (~1 min)
AFML_SMOKE=0 uv run jupyter nbconvert --execute --to notebook notebooks/01_bars.ipynb   # one notebook, full month
```

## References

* M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley. ISBN 978-1-119-48208-6.
* M. López de Prado, [quantresearch.org](https://quantresearch.org/) — Cornell ORIE 5256 lecture slides, official code (`Software.htm`), companion talks (`Videos.htm`), and 2019–2026 research (`Publications.htm`); mapped per chapter in [`docs/quantresearch.md`](docs/quantresearch.md).
* R. Martin, [notes on AFML](https://reasonabledeviations.com/notes/adv_fin_ml/), the outline this course follows.
* Data: [`Obliviongt/binance-futures-aggtrades`](https://huggingface.co/datasets/Obliviongt/binance-futures-aggtrades) (Binance public market data).
