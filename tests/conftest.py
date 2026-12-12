import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def trades() -> pd.DataFrame:
    """Synthetic ticks shaped like afml.data.clean output: a random walk with clustered sides."""
    rng = np.random.default_rng(0)
    n = 20_000
    t = pd.Timestamp("2024-01-01", tz="UTC") + pd.to_timedelta(
        np.cumsum(rng.exponential(2.0, n)), unit="s")
    side = np.where(rng.random(n) < 0.5, 1, -1).astype(np.int8)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 1e-4, n) + side * 2e-5))
    qty = rng.lognormal(0, 1, n)
    df = pd.DataFrame({"price": np.round(price, 2), "qty": qty, "side": side,
                       "n_fills": 1}, index=pd.DatetimeIndex(t, name="time"))
    df["dollar"] = df["price"] * df["qty"]
    return df


@pytest.fixture
def close() -> pd.Series:
    rng = np.random.default_rng(1)
    idx = pd.date_range("2024-01-01", periods=3000, freq="1min", tz="UTC")
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 1e-3, len(idx)))), index=idx)
