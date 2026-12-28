# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 19x · Is fraud a property of relationships?
#
# **Frontier experiment for AFML chapter 19 (microstructural features)**
#
# - A transfer can look ordinary row by row (amount, hour, account age) and still be one edge of a circular ring or a money-mule fan.
# - This notebook compares a row-only classifier with the same classifier given graph features.
# - It holds out whole fraud schemes.
# - It uses the pinned synthetic `dattaraj/CapitalMarketsFraud` edge list (24,726 transfers, 2,500 accounts, 3.4% fraud).
# - The claim is `ch19-graph-fraud-relation` in `research/claims.yml`.

# %% [markdown]
# ## 1 · Introduction
#
# - Rao (2026) tested fraud detection on this dataset: a row-only XGBoost reached PR-AUC 0.16 and caught 21% of unseen fraud at the alert budget.
# - Hand-built graph features reached 0.97 and 91%.
# - The review by Li et al. (2024, arXiv:2411.05815) claims graph methods significantly outperform traditional fraud detection.
# - This notebook asks whether a simple, transparent set of graph features (degrees, PageRank, cycle membership, reciprocity, repeat pairs) carries that gain here, with the schemes held out.

# %% [markdown]
# ## 2 · Background
#
# - A transfer network is a directed graph on accounts; circular rings are directed cycles and money mules are fan-in/fan-out stars.
# - Row features see neither.
# - For each transfer, graph features summarise the neighbourhood: sender's and receiver's degree, unique counterparties, PageRank, strongly connected component size, whether both ends lie in one SCC, whether a reverse transfer exists, how often the pair has transacted, and how the amount compares with the sender's average.
# - Because ring/mule roles and communities are ground truth, they are used only to define held-out groups, never as model features.

# %% [markdown]
# ## 3 · Hypotheses and research questions
#
# - **H1 (claim `ch19-graph-fraud-relation`):** adding graph features to the row-only model raises
#   PR-AUC by at least 0.10 and recall at the top-5% alert budget by at least 20 percentage points,
#   with whole fraud schemes held out across 5 folds.
# - **H1 placebo:** if the gain is real, shuffling the graph-feature rows across transfers should
#   collapse it back toward the row-only model.
# - **Falsification:** supported if both thresholds are met, mixed if only one, not supported
#   otherwise.

# %% [markdown]
# ## 4 · Method
#
# 1. Load the pinned edge list (`afml.graph_fraud.load_fraud`).
# 2. Build row features (amount, hour, channel, new payee, account ages) and graph features from
#    `src -> dst` alone.
# 3. Group every transfer by its fraud scheme (ring component, mule cluster) or customer community;
#    assign whole groups to 5 folds so no scheme appears in both train and test.
# 4. Fit `HistGradientBoostingClassifier` on each training fold and score the held-out fold, for
#    four arms: row-only, graph-only, row+graph and a placebo with shuffled graph features.
# 5. Report out-of-fold PR-AUC and recall at the top-5% alert budget.

# %% [markdown]
# ### 🧭 Predict first
#
# - Before running, write your guess.
# - Will the row-only model already separate fraud, because rings and mules move unusual amounts?
# - Or will the held-out schemes be invisible to row features and only the graph arms catch them?
# - The placebo tells you whether any gain is really graph structure.

# %%


from afml import data, graph_fraud

df = graph_fraud.load_fraud()
if data.smoke():
    df = df.sample(4000, random_state=0).sort_index()
splits, iters = (3, 40) if data.smoke() else (5, 120)
print(f"{len(df):,} transfers, {int(df['is_fraud'].sum())} fraud, {splits} folds")

# %%
res = graph_fraud.evaluate(df, n_splits=splits, max_iter=iters)
for arm in ("row_only", "graph_only", "row_plus_graph", "placebo_shuffled_graph"):
    r = res[arm]
    print(f"{arm:24s} PR-AUC {r['pr_auc']:.3f}  recall@5% {r['recall_at_budget']:.1%}")
print("groups held out:", res["groups"])

# %% [markdown]
# ## 5 · Findings on the dataset
#
# - The table above is the measured result.
# - Compare the row-only arm against the row+graph arm: claim supported only if PR-AUC rises by at least 0.10 and recall@5% by at least 20 points.
# - Read the placebo row as the control: if shuffled graph features matched the real ones, the gain would be a fitting artefact rather than network information.

# %% [markdown]
# ## 6 · Findings beyond one data set
#
# - Data set is synthetic; fraud signal is deliberately clear.
# - Real transaction graphs have dense background activity and weaker separation, so the headline gain here is an upper bound on what graph features will buy in production.
# - Transferable method is the evaluation: hold out whole schemes, score at a fixed alert budget, and include a shuffled-graph placebo.
# - Next comparison: a GNN hybrid (GraphSAGE embeddings into the tabular model).
# - Hand-built features win when the schemes are known; GNNs when they are not.

# %% [markdown]
# ## 7 · Future research and exercises
#
# 1. Replace hand-built graph features with GraphSAGE account embeddings and rerun the held-out
#    scheme folds; compare PR-AUC and recall@5% with the hybrid (`frontier` pattern).
# 2. Add temporal order (the rows are shuffled): recompute graph features only from transfers before
#    each hour, so the evaluation is causal as well as group-held-out.
# 3. Build the same graph features from Binance `aggTrades` account-less data? You cannot without
#    account ids: explain what additional public data would be needed and add it to the register.
# 4. Write your own `✏️ Your turn`: a `recall_at_budget` variant that reports dollars saved rather
#    than fraud count, and check it against the reference in `afml.graph_fraud`.
