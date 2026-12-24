"""Graph features vs row-only features for fraud detection on held-out schemes (AFML ch. 19).

Frontier experiment prompted by Rao (2026) "Graph algorithms for fraud detection" and the
CapitalMarketsFraud synthetic dataset: fraud in a transfer network (circular rings, money mules)
is a property of relationships, so a row-only classifier should miss what graph features catch.
Evaluation holds out whole fraud schemes (every ring and mule cluster, plus customer communities)
across folds, and reports PR-AUC and recall at a fixed alert budget — not accuracy.

Features deliberately exclude the ground-truth columns (roles, communities, kind). Those are used
only to define held-out groups for the evaluation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DATASET = "dattaraj/CapitalMarketsFraud"
FILENAME = "Financial_Fraud_Graph_transactions.csv"
REVISION = "0902dba6a03a3217af994bf7e5a4aab5cd2792c3"
ALERT_BUDGET = 0.05
ROW_COLUMNS = ["amount", "hour", "new_payee", "src_age_days", "dst_age_days", "channel"]


def load_fraud(path=None) -> pd.DataFrame:
    """Load the pinned CapitalMarketsFraud edge list (24,726 transfers, 2,500 accounts)."""
    if path is not None:
        return pd.read_csv(path)
    from huggingface_hub import hf_hub_download

    file = hf_hub_download(DATASET, FILENAME, repo_type="dataset", revision=REVISION)
    return pd.read_csv(file)


def _scc(nodes: list[int], edges: list[tuple[int, int]]) -> dict[int, int]:
    """Strongly connected component id and size for each node (iterative Tarjan)."""
    adj: dict[int, list[int]] = {n: [] for n in nodes}
    for a, b in edges:
        adj[a].append(b)
    index: dict[int, int] = {}
    low: dict[int, int] = {}
    on: set[int] = set()
    stack: list[int] = []
    comp: dict[int, int] = {}
    counter = 0
    sizes: list[int] = []
    for root in nodes:
        if root in index:
            continue
        work = [(root, iter(adj[root]))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on.add(root)
        while work:
            node, it = work[-1]
            advanced = False
            for nxt in it:
                if nxt not in index:
                    index[nxt] = low[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on.add(nxt)
                    work.append((nxt, iter(adj[nxt])))
                    advanced = True
                    break
                if nxt in on:
                    low[node] = min(low[node], index[nxt])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == index[node]:
                members = []
                while True:
                    w = stack.pop()
                    on.discard(w)
                    members.append(w)
                    if w == node:
                        break
                cid = len(sizes)
                sizes.append(len(members))
                for m in members:
                    comp[m] = cid
    return {n: (comp[n], sizes[comp[n]]) for n in nodes}


def graph_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tabular graph features per transfer, computed from src -> dst alone.

    Degrees, unique counterparties, PageRank, SCC cycle membership, reciprocity, repeat pairs,
    neighbour-degree sums and amount relative to the sender's average. No label/role/community
    columns are used.
    """
    nodes = sorted(set(df["src"]).union(set(df["dst"])))
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    src = df["src"].to_numpy()
    dst = df["dst"].to_numpy()
    pairs = pd.Series(list(zip(src, dst, strict=False))).value_counts()
    out_deg = df.groupby("src").size().reindex(nodes, fill_value=0)
    in_deg = df.groupby("dst").size().reindex(nodes, fill_value=0)
    out_uniq = df.groupby("src")["dst"].nunique().reindex(nodes, fill_value=0)
    in_uniq = df.groupby("dst")["src"].nunique().reindex(nodes, fill_value=0)
    # directed PageRank, 25 power iterations
    a = np.zeros((n, n))
    for u, v in zip(src, dst, strict=False):
        a[idx[u], idx[v]] += 1
    row = a.sum(axis=1, keepdims=True)
    row[row == 0] = 1
    p = a / row
    rank = np.full(n, 1 / n)
    for _ in range(25):
        rank = 0.15 / n + 0.85 * (p.T @ rank)
    scc = _scc(nodes, list(zip(src.tolist(), dst.tolist(), strict=False)))
    scc_id = np.array([scc[x][0] for x in nodes])
    scc_size = np.array([scc[x][1] for x in nodes])
    pair_key = list(zip(src, dst, strict=False))
    repeat = np.array([pairs[k] - 1 for k in pair_key])
    reverse = np.array([(b, a) in pairs.index for a, b in pair_key])
    src_mean = df.groupby("src")["amount"].transform("mean").to_numpy()
    src_std = df.groupby("src")["amount"].transform("std").fillna(1).to_numpy()
    nbr_out = out_deg.to_numpy() + in_deg.to_numpy()
    src_i, dst_i = [idx[x] for x in src], [idx[x] for x in dst]
    return pd.DataFrame({
        "src_out_deg": out_deg.to_numpy()[src_i],
        "dst_in_deg": in_deg.to_numpy()[dst_i],
        "src_in_deg": in_deg.to_numpy()[src_i],
        "dst_out_deg": out_deg.to_numpy()[dst_i],
        "src_uniq_out": out_uniq.to_numpy()[src_i],
        "dst_uniq_in": in_uniq.to_numpy()[dst_i],
        "src_pagerank": rank[src_i],
        "dst_pagerank": rank[dst_i],
        "src_scc_size": scc_size[src_i],
        "dst_scc_size": scc_size[dst_i],
        "in_same_scc": (scc_id[src_i] == scc_id[dst_i]).astype(int),
        "repeat_pair": repeat,
        "reverse_pair": reverse.astype(int),
        "src_nbr_degree": nbr_out[src_i],
        "dst_nbr_degree": nbr_out[dst_i],
        "amount_over_src_mean": df["amount"].to_numpy() / np.maximum(src_mean, 1e-9),
        "amount_z_src": (df["amount"].to_numpy() - src_mean) / np.maximum(src_std, 1e-9),
    }, index=df.index)


def row_features(df: pd.DataFrame) -> pd.DataFrame:
    """The six row columns the article's row-only model uses (channel one-hot encoded)."""
    out = df[["amount", "hour", "new_payee", "src_age_days", "dst_age_days"]].astype(float).copy()
    for ch in ("card", "mobile", "online", "branch"):
        out[f"channel_{ch}"] = (df["channel"] == ch).astype(float)
    return out


def scheme_groups(df: pd.DataFrame) -> np.ndarray:
    """Group each transfer by the fraud scheme or customer community it touches (for CV only)."""
    # accounts in a scheme: use the ground-truth roles only to define groups, never as features
    scheme_account = {}
    for role in ("ring", "mule", "cash-out"):
        nodes = sorted(set(df.loc[df["src_role"] == role, "src"]) |
                       set(df.loc[df["dst_role"] == role, "dst"]))
        # connected components among scheme accounts over fraud edges
        mask = (df["kind"] != "normal")
        adj: dict[int, set[int]] = {}
        for r in df[mask].itertuples():
            adj.setdefault(r.src, set()).add(r.dst)
            adj.setdefault(r.dst, set()).add(r.src)
        seen: set[int] = set()
        for start in nodes:
            if start in seen:
                continue
            stack, comp = [start], []
            while stack:
                u = stack.pop()
                if u in seen:
                    continue
                seen.add(u)
                comp.append(u)
                stack.extend(adj.get(u, ()))
            if role == "ring":
                gid = f"ring-{min(comp)}"
            else:
                gid = f"mule-{min(comp)}"
            for c in comp:
                scheme_account.setdefault(c, gid)
    # rows touching a scheme account inherit that scheme's group; others use sender's community
    groups = []
    for src, dst, com in zip(df["src"], df["dst"], df["src_community"], strict=False):
        g = scheme_account.get(src) or scheme_account.get(dst)
        groups.append(g or f"community-{int(com)}")
    return np.array(groups)


def fold_labels(groups: np.ndarray, n_splits: int, seed: int = 0) -> np.ndarray:
    """Group k-fold assignment: largest groups first, round-robin across folds (deterministic)."""
    uniq, counts = np.unique(groups, return_counts=True)
    order = np.lexsort((uniq, -counts))
    fold_of = {uniq[i]: rank % n_splits for rank, i in enumerate(order)}
    return np.array([fold_of[g] for g in groups])


def _fit_predict(X: pd.DataFrame, y: np.ndarray, folds: np.ndarray, seed: int,
                 max_iter: int) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingClassifier

    oof = np.zeros(len(y))
    for k in range(folds.max() + 1):
        tr, te = folds != k, folds == k
        model = HistGradientBoostingClassifier(max_iter=max_iter, random_state=seed)
        model.fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
    return oof


def recall_at_budget(y: np.ndarray, score: np.ndarray, budget: float = ALERT_BUDGET) -> float:
    """Share of frauds caught among the top ``budget`` share of scored transfers."""
    k = max(int(np.ceil(budget * len(y))), 1)
    top = np.argsort(-score, kind="stable")[:k]
    caught = y[top].sum()
    total = y.sum()
    return float(caught / total) if total else 0.0


def evaluate(df: pd.DataFrame, n_splits: int = 5, seed: int = 0,
             max_iter: int = 150) -> dict:
    """Row-only vs graph vs row+graph vs placebo (shuffled graph features), schemes held out."""
    from sklearn.metrics import average_precision_score

    y = df["is_fraud"].to_numpy()
    folds = fold_labels(scheme_groups(df), n_splits, seed)
    row = row_features(df)
    graph = graph_features(df)
    rng = np.random.default_rng(seed)
    shuffled = pd.DataFrame(rng.permutation(graph.to_numpy()), columns=graph.columns,
                            index=graph.index)
    arms = {
        "row_only": row,
        "graph_only": graph,
        "row_plus_graph": pd.concat([row, graph], axis=1),
        "placebo_shuffled_graph": pd.concat([row, shuffled], axis=1),
    }
    out: dict[str, dict] = {}
    for name, X in arms.items():
        score = _fit_predict(X, y, folds, seed, max_iter)
        out[name] = {
            "pr_auc": float(average_precision_score(y, score)),
            "recall_at_budget": recall_at_budget(y, score),
            "n_features": int(X.shape[1]),
        }
    out["n_rows"] = int(len(df))
    out["n_fraud"] = int(y.sum())
    out["n_folds"] = int(n_splits)
    out["alert_budget"] = ALERT_BUDGET
    out["groups"] = int(len(np.unique(scheme_groups(df))))
    return out
