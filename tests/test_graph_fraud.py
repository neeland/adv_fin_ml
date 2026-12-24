"""Graph fraud features: cycle detection, held-out groups, placebo and the claim threshold."""

import numpy as np
import pandas as pd

from afml import graph_fraud


def _ring_df() -> pd.DataFrame:
    """Two 4-account rings plus normal transfers between ordinary accounts."""
    rows = []
    tx = 0
    for base in (0, 100):
        for i in range(4):
            a, b = base + i, base + (i + 1) % 4
            for _ in range(3):
                rows.append((tx, a, b, 50.0, 1, "mobile", 1, 100.0, 100.0,
                             "ring", "ring", 9, 9, "ring", 1))
                tx += 1
    for k in range(60):
        a, b = 200 + (k % 15), 220 + ((k * 7) % 15)
        rows.append((tx, a, b, 40.0 + k, k % 24, "card", 0, 500.0, 400.0,
                     "customer", "customer", k % 5, k % 5, "normal", 0))
        tx += 1
    return pd.DataFrame(rows, columns=[
        "tx_id", "src", "dst", "amount", "hour", "channel", "new_payee", "src_age_days",
        "dst_age_days", "src_role", "dst_role", "src_community", "dst_community", "kind",
        "is_fraud"])


def test_graph_features_mark_ring_edges_and_not_normal_ones():
    df = _ring_df()
    g = graph_fraud.graph_features(df)
    ring = df["is_fraud"] == 1
    assert (g.loc[ring, "in_same_scc"] == 1).all()
    assert g.loc[ring, "src_scc_size"].min() == 4
    assert g.loc[~ring, "in_same_scc"].max() == 0
    assert (g.loc[ring, "repeat_pair"] >= 2).all()


def test_row_features_never_include_the_ground_truth_columns():
    g = graph_fraud.row_features(_ring_df())
    assert not {"src_role", "dst_role", "kind", "src_community", "is_fraud"} & set(g.columns)
    gcols = set(graph_fraud.graph_features(_ring_df()).columns)
    assert not {"src_role", "dst_role", "kind", "src_community"} & gcols


def test_scheme_groups_keep_each_ring_and_mule_together_and_folds_are_disjoint():
    df = _ring_df()
    groups = graph_fraud.scheme_groups(df)
    ring = df["is_fraud"] == 1
    assert len(np.unique(groups[ring])) == 2  # two rings, each one group
    folds = graph_fraud.fold_labels(groups, 5)
    for g in np.unique(groups):
        assert len(np.unique(folds[groups == g])) == 1
    assert folds.min() == 0 and folds.max() == 4


def test_recall_at_budget_scores_the_top_slice_only():
    y = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0, 0])
    score = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.4, 0.5, 0.6, 0.7, 0.0])
    # top 20% = 2 transfers, both fraud
    assert graph_fraud.recall_at_budget(y, score, budget=0.2) == 1.0
    assert graph_fraud.recall_at_budget(y, -score, budget=0.2) == 0.0


def test_evaluate_finds_a_graph_gain_and_the_placebo_does_not():
    res = graph_fraud.evaluate(_ring_df(), n_splits=3, max_iter=30)
    assert res["row_plus_graph"]["pr_auc"] >= res["row_only"]["pr_auc"]
    assert (res["row_plus_graph"]["pr_auc"]
            > res["placebo_shuffled_graph"]["pr_auc"])
    assert res["n_rows"] == len(_ring_df()) and res["n_folds"] == 3


def test_register_lists_the_pinned_fraud_dataset_and_its_claim():
    import yaml

    from afml.schema import ROOT

    datasets = yaml.safe_load((ROOT / "research" / "lineage.yml").read_text())["datasets"]
    entry = next(d for d in datasets if d["id"] == "capitalmarketsfraud")
    assert entry["loader"] == "afml.graph_fraud.load_fraud"
    assert entry["claims"] == ["ch19-graph-fraud-relation"]
    assert graph_fraud.REVISION[:12] in entry["source"]
