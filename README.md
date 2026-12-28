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

Start with `00_data_setup` (or open it in Colab): it plans archive URLs, downloads them in parallel with
checksum verification, converts zips to parquet in bounded memory, and can mirror the tree to or from S3
(`afml.bulk`).

The first notebook downloads 204 MB from Hugging Face into `data/raw/` (cached; never committed).
If Hugging Face is blocked on your network, the loader falls back to the upstream source, Binance's own
public market-data server (`data.binance.vision`, checksum-verified), and warns you: that file is the
exchange's original, so re-run the data audit before trusting prose written on the Hugging Face copy.
`AFML_SOURCE=binance` uses Binance directly; `AFML_DATA=/some/folder` keeps the data elsewhere.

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
| Data analysis | 01 data audit · 02a bars · 02b CUSUM events · 03 labelling · 04 sample weights · 05 fractional differentiation | ch. 1–5 |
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
| `19x_fraud_graph` | Is fraud a property of relationships? Graph features vs row-only on held-out schemes | ch. 19 |

```bash
uv run python scripts/research.py               # what is new per chapter → docs/frontier.md (about 1 min, no keys)
uv run python scripts/research.py --offline --citation  # expand the citation graph from research/citation_seeds.yml
uv run python scripts/sweep.py run --workers 3  # repeat every experiment on 31 symbol-months (about 3.4 GB of downloads)
uv run python scripts/sweep.py collect          # freeze the results the notebooks read
```

[`docs/frontier.md`](docs/frontier.md) holds the verdicts and a reading queue for each chapter,
[`docs/quantresearch.md`](docs/quantresearch.md) maps every chapter to López de Prado's Cornell ORIE 5256 slides,
official Python scripts, companion videos, and post-2018 papers from [quantresearch.org](https://quantresearch.org/),
[`docs/ecosystem.md`](docs/ecosystem.md) catalogs verified GitHub repos (including Marcos López de Prado's official
[`lopezdeprado/FDR-in-Finance`](https://github.com/lopezdeprado/FDR-in-Finance)), Hugging Face datasets/models, and
financial forecasting leaderboards (`LG-AI-Research/FinVerse`, `Salesforce/GIFT-Eval`),
[`docs/progress.md`](docs/progress.md) (`scripts/progress.py`) tracks your personal study progress across all 22 chapters
and 7 frontier experiments, and [`wiki/afml/html/index.html`](wiki/afml/html/index.html) is a compiled 28-deck Marp
slide-deck learning wiki with an interactive progress tracker ([GitHub Pages](https://neeland.github.io/adv_fin_ml/) ·
[Hugging Face Space](https://huggingface.co/spaces/neelan/adv-fin-ml), built by `scripts/build_wiki.py`).
The [GitHub wiki](https://github.com/neeland/adv_fin_ml/wiki) holds the same guides as plain pages, with the datasets map,
tutor skills and bug hunts. Rebuild it from `main` with `uv run python scripts/publish_github_wiki.py` (add `--push` to publish).
All frozen benchmark panels and honest baseline checkpoints are logged on Hugging Face Hub via `scripts/hf_publish.py`:
[`neelan/adv-fin-ml-benchmarks`](https://huggingface.co/datasets/neelan/adv-fin-ml-benchmarks) (Dataset),
[`neelan/adv-fin-ml-baselines`](https://huggingface.co/neelan/adv-fin-ml-baselines) (Models), and the unified
[Hugging Face Collection](https://huggingface.co/collections/neelan/advances-in-financial-machine-learning-adv-fin-ml-6b25949bbaaf2b79110c7185).
The sweep runs on a [gpu-swarm](https://github.com/neeland/gpu-swarm) work queue, so Kaggle or Colab can share it
(see `scripts/sweep.py`).

**Be taught, not told.** In Claude Code, say *"teach me chapter 4"*. Jane Street's
[`socratic-tutor`](https://github.com/janestreet/agent_skills) skill asks one question at a time and keeps your levels in
[`docs/mastery.md`](docs/mastery.md).

## Learn with an agent

Ask Claude Code (or Antigravity) to *"quiz me on chapter 7"*, *"check my work on 07 section 5.2"* or
*"is this backtest leaking?"*. The skills behind those asks, the MCP servers that let the tutor see
your live notebook, and how to hand work between agents are in [`docs/tutor-setup.md`](docs/tutor-setup.md).
Start with the two [bug hunts](exercises/bug_hunts/): real bugs this repo shipped, found by tests
that know the answer. Which public data serves which chapter: [`docs/datasets.md`](docs/datasets.md).

## AFML Proof: the trust layer and the audit product

The repo ships an offline audit of a backtest for selection bias, plus the register that keeps its
own claims honest. [docs/product.md](docs/product.md) is the product brief.

```bash
uv pip install -e .                       # gives the `afml` command (version 0.2.0)
afml audit --returns my_returns.csv --trials 100 --out audit.md --html audit.html
afml check                                # notebook, claim and trial-ledger contract (CI)
afml recall "triple barrier"              # what the repo already knows before a new claim
afml qa -k 3                              # score retrieval on research/questions.yml
afml register && afml models && afml trials verify
```

| Piece | What it is | Doc |
|---|---|---|
| Trial ledger | append-only hash-chained record of every trial, seeded from the 31-symbol-month sweeps | [trust-layer.md](docs/trust-layer.md) |
| Experiment contract | seven sections, `🧭 Predict first`, a comparator, a pre-registered claim | `afml check` |
| Audit engine | PSR, DSR, MinTRL, MinBTL, PBO with references and caveats | [demo-audit.md](docs/demo-audit.md) |
| Data register | five dataset chains: source, terms, loader, artefacts, notebooks, claims | [data-register.md](docs/data-register.md) |
| Model hub | 8 foundation models pinned to Hugging Face commit SHAs (Chronos-2 adapter wired) | [models.md](docs/models.md) |
| Recall + question bank | BM25 search over claims, trials, notebooks, docs, hunts; 12 scored questions | [product.md](docs/product.md) |
| Agent foundries | named agent teams per workflow, checked in CI | [foundry.md](docs/foundry.md) |
| Citation graph | seeds → OpenAlex citing + referenced works, ranked by seed links (3/8 gold vs 0/8 keyword radar) | [citation-graph.md](docs/citation-graph.md) |

The demo on real data: the best of 48 rules on DOGE 2022-10 has PSR 0.965 but DSR 0.015, so the
audit fails it after declaring the search. A pass is not an endorsement, and a hosted API, billing
and accounts are **not built yet** ([product.md](docs/product.md)).

## Layout

```
videos/                   # narrated Manim lectures: ch01, ch02, ch03, each with a closing progress scene
notebooks/NN_topic.py     # source of truth (jupytext percent format, diffable)
notebooks/NN_topic.ipynb  # paired notebook, outputs stripped; open this one
notebooks/NNx_topic.*     # frontier experiments
research/                 # chapters.yml, claims.yml, quantresearch.yml, ecosystem.yml, book_index.yml, radar.json, results/
scripts/                  # research.py (papers + guides), sweep.py (experiments), build_wiki.py (28 Marp decks), publish_github_wiki.py, progress.py, hf_publish.py
wiki/afml/                # compiled 28-deck Marp learning wiki (6 overviews + 22 ch01–ch22 summaries + interactive progress tracker)
src/afml/                 # reference implementations: data, bars, filters, labeling, weights, fracdiff, cv, features, stats, roughness, entropy, experiments, hf_hub
tests/                    # unit tests + every notebook executed in smoke mode
exercises/bug_hunts/      # real bugs from this repo's history, each with a failing test and a hint ladder
docs/datasets.md          # chapter → public data source (Binance, Numerai, Ken French, FRED), and what was left out
docs/tutor-setup.md       # skills, MCP servers (.mcp.json) and the agent handoff (HANDOFF.md)
docs/curriculum.md        # chapter → notebook → Audible PDF pages → concepts → status
docs/progress.md          # study progress tracker generated from docs/progress.yml via scripts/progress.py
docs/quantresearch.md     # chapter → quantresearch.org ORIE 5256 slides, videos, code & post-AFML papers
docs/ecosystem.md         # verified GitHub repos & Hugging Face datasets/models mapped to chapters
docs/product.md           # AFML Proof: product brief, measured results, pricing, roadmap
docs/trust-layer.md       # trial ledger, experiment contract, data register, model hub, recall, QA
docs/foundry.md           # agent teams per workflow (research/foundries.yml)
docs/models.md            # pinned time-series foundation models (afml.models)
docs/data-register.md     # dataset lineage with checksums (research/lineage.yml)
docs/demo-audit.md        # real-data audit demo: PSR 0.965, DSR 0.015, verdict fail
docs/citation-graph.md    # citation-graph discovery scored on the 8-paper gold list (3/8 vs 0/8)
docs/fraud-graph.md       # graph features vs row-only fraud detection on held-out schemes
src/afml/audit.py         # AFML Proof: PSR, DSR, MinTRL, MinBTL, PBO report (markdown + HTML)
src/afml/trials.py        # append-only hash-chained trial ledger
src/afml/recall.py        # BM25 over claims, trials, notebooks, docs, bug hunts
videos/README.md          # lecture videos, including the Dec 2026 progress scene (trust, audit, fraud, verification)
scripts/seed_trials.py    # seed research/trials.jsonl from research/results/*.csv
scripts/demo_audit.py     # regenerate docs/demo-audit.md and .html from DOGE 2022-10
scripts/measure_citation.py # score citation-graph discovery against research/citation_gold.yml
```

## Test

```bash
uv run pytest                 # unit tests + all notebooks on a small sample (~1 min)
AFML_SMOKE=0 uv run jupyter nbconvert --execute --to notebook notebooks/02a_bars.ipynb   # one notebook, full month
```

## References

* M. López de Prado (2018), *Advances in Financial Machine Learning*, Wiley. ISBN 978-1-119-48208-6.
* M. López de Prado, [quantresearch.org](https://quantresearch.org/) — Cornell ORIE 5256 lecture slides, official code (`Software.htm`), companion talks (`Videos.htm`), and 2019–2026 research (`Publications.htm`); mapped per chapter in [`docs/quantresearch.md`](docs/quantresearch.md).
* R. Martin, [notes on AFML](https://reasonabledeviations.com/notes/adv_fin_ml/), the outline this course follows.
* Data: [`Obliviongt/binance-futures-aggtrades`](https://huggingface.co/datasets/Obliviongt/binance-futures-aggtrades) (Binance public market data).
