"""Series built from more than one contract or product (AFML ch. 2.4).

Two jobs: choose holdings that place a portfolio's risk on chosen principal components, and turn
a chain of expiring contracts into one price series a model can use.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def pca_weights(cov, risk=None, target: float = 1.0) -> np.ndarray:
    """Holdings whose variance is split over the principal components as ``risk`` asks (AFML 2.4.2).

    With V = W Λ Wᵀ, holdings w load the components with exposures β = Wᵀw, and component n adds
    β_n² Λ_n to the variance. Asking for β_n² Λ_n = R_n σ² gives β_n = σ √(R_n / Λ_n), then w = Wβ.

    ``risk`` holds one share per component, **largest eigenvalue first**, and sums to 1. By default
    all risk goes on the smallest component: the combination that has moved least. ``target`` is
    the standard deviation σ of the result. Eigenvectors have no natural sign, so neither do the
    weights: check the variance split, not the signs.
    """
    lam, W = np.linalg.eigh(np.asarray(cov, dtype=float))
    lam, W = lam[::-1], W[:, ::-1]  # eigh sorts smallest first
    risk = np.eye(len(lam))[-1] if risk is None else np.asarray(risk, dtype=float)
    if len(risk) != len(lam) or (risk < 0).any() or not np.isclose(risk.sum(), 1):
        raise ValueError("risk needs one non-negative share per component, summing to 1")
    return W @ (target * np.sqrt(risk / lam))


def roll_adjust(close: pd.Series, open_: pd.Series, contract: pd.Series) -> pd.DataFrame:
    """Remove the jumps between contracts from a stitched futures series (AFML 2.4.3).

    Where ``contract`` changes, the step from the old contract's last close to the new one's first
    open is a change of product, not a profit. ``adjusted`` subtracts all such steps so far, so it
    starts at the raw price and its changes are what a holder earned.

    ``one_dollar`` is the value of $1 invested at the start: each change of ``adjusted`` divided by
    the previous **raw** close, compounded. The raw price is what a unit cost. The adjusted one
    can fall to zero or below, where dividing by it means nothing.
    """
    new = contract.ne(contract.shift())
    new.iloc[0] = False
    gap = (open_ - close.shift()).where(new, 0.0)
    adjusted = close - gap.cumsum()
    growth = 1 + (adjusted.diff() / close.shift()).fillna(0.0)
    return pd.DataFrame({"adjusted": adjusted, "one_dollar": growth.cumprod()})


def risk_split(weights, cov) -> np.ndarray:
    """Variance each principal component adds to the portfolio, largest eigenvalue first.

    The entries sum to the portfolio variance ``w @ cov @ w``.
    """
    lam, W = np.linalg.eigh(np.asarray(cov, dtype=float))
    return ((W.T @ np.asarray(weights, dtype=float)) ** 2 * lam)[::-1]
