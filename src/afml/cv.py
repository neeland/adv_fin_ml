"""Cross-validation that respects label overlap (AFML ch. 7)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import BaseCrossValidator


class PurgedKFold(BaseCrossValidator):
    """K contiguous test folds; training drops every label that overlaps a test label.

    * **Purge**: remove training label i if [t0_i, t1_i] intersects [min test t0, max test t1].
    * **Embargo**: also remove the ``h = int(n * embargo_pct)`` training labels that start
      right *after* the purged zone, i.e. after the last test label has ended (AFML Snippet
      7.3). Features built from trailing windows (e.g. moving averages) leak test information
      forward; the embargo absorbs that. Starting it at the end of the test *rows* instead
      would hide it inside the purge whenever labels are longer than the embargo.

    ``t1`` is a Series indexed by label start time (sorted), valued with label end time, in
    the same order as the rows of X.
    """

    def __init__(self, n_splits: int = 5, t1: pd.Series | None = None, embargo_pct: float = 0.0):
        if t1 is None:
            raise ValueError("t1 (label end times) is required")
        self.n_splits, self.t1, self.embargo_pct = n_splits, t1, embargo_pct

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None):
        n = len(self.t1)
        if X is not None and len(X) != n:
            raise ValueError(f"X has {len(X)} rows but t1 has {n}: one row per label, please")
        if not self.t1.index.is_monotonic_increasing:
            raise ValueError("t1 must be sorted by label start time (its index)")
        t0 = self.t1.index.to_numpy()
        t1 = self.t1.to_numpy()
        idx = np.arange(n)
        embargo = int(n * self.embargo_pct)
        for test in np.array_split(idx, self.n_splits):
            lo, hi = t0[test[0]], t1[test].max()
            overlap = (t0 <= hi) & (t1 >= lo)
            after = int(np.searchsorted(t0, hi, side="right"))  # first label after the purge
            emb = np.zeros(n, dtype=bool)
            emb[after:min(after + embargo, n)] = True
            train = idx[~overlap & ~emb]
            yield train, test


def cv_score(clf, X: pd.DataFrame, y: pd.Series, cv, sample_weight: pd.Series | None = None,
             scoring: str = "neg_log_loss") -> np.ndarray:
    """Score per fold, passing sample weights to both ``fit`` and the metric.

    sklearn's ``cross_val_score`` does not weight the *score*; AFML 7.4.2 explains why
    that matters. Only ``neg_log_loss`` and ``accuracy`` are supported.
    """
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight)
    scores = []
    for train, test in cv.split(X):
        fit = clf.fit(X.iloc[train], y.iloc[train], sample_weight=w[train])
        if scoring == "neg_log_loss":
            p = fit.predict_proba(X.iloc[test])
            scores.append(-log_loss(y.iloc[test], p, sample_weight=w[test], labels=fit.classes_))
        elif scoring == "accuracy":
            scores.append(accuracy_score(y.iloc[test], fit.predict(X.iloc[test]),
                                         sample_weight=w[test]))
        else:
            raise ValueError(scoring)
    return np.array(scores)
