# Graph features for fraud detection (frontier experiment)

Prompted by Rao (2026), "Graph algorithms for fraud detection" (keras2kubernetes.substack.com)
and the pinned synthetic dataset [`dattaraj/CapitalMarketsFraud`](https://huggingface.co/datasets/dattaraj/CapitalMarketsFraud)
(revision `0902dba6a03a3217af994bf7e5a4aab5cd2792c3`): 24,726 transfers between 2,500 accounts,
851 fraud (3.4%), two schemes — 26 circular rings and 18 money-mule clusters.

**Question.** Does adding graph features to a row-only classifier catch fraud that a tabular model
misses when whole fraud schemes are held out?

**Method.** `afml.graph_fraud` builds row features (amount, hour, channel, new payee, account ages)
and graph features from `src -> dst` alone (in/out degree, unique counterparties, PageRank,
strongly-connected-component size, same-SCC flag, repeat pair, reverse pair, neighbour degree,
amount relative to the sender's mean and spread). Ground-truth roles and communities define 68
held-out groups (one per ring, mule cluster and customer community) and are never model features.
5 folds; `HistGradientBoostingClassifier`; PR-AUC and recall at the top-5% alert budget.

| Arm | PR-AUC | Recall@5% |
|---|---|---|
| Row-only (9 features) | 0.124 | 26.1% |
| Graph-only (17 features) | 0.971 | 99.3% |
| Row + graph (26 features) | **0.974** | **98.5%** |
| Placebo: row + shuffled graph | 0.135 | 25.0% |

The claim `ch19-graph-fraud-relation` (arXiv:2411.05815) is **supported** on this dataset: adding
graph features raises PR-AUC by +0.85 (threshold +0.10) and recall@5% by +72 points (threshold +20);
the placebo stays near the row-only arm.

**Honest limits.** The data is synthetic and built so the graph signal is clear; the graph features
are transductive (built on all transfers, including held-out ones), as in the source analysis. This
tests hand-built graph features, not a GNN, and the data has no account ids to bring the method to
the Binance `aggTrades` panel. For real transaction or exchange-account data it is an upper bound.

Reproduce: `uv run jupyter nbconvert --execute notebooks/19x_fraud_graph.ipynb` (full run, ~15 s).
