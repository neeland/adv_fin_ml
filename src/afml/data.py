"""Load and audit raw trade data (AFML ch. 2: financial data structures).

The data is Binance USDT-margined perpetual futures *aggregated trades* from the
Hugging Face dataset ``Obliviongt/binance-futures-aggtrades``: one row per taker
order filled at one price, with the true aggressor side. It is real and dirty:
24/7 trading with no sessions, exchange outages, liquidation cascades, fat-finger
quantities and bursts of thousands of trades per second.

Smoke mode (``AFML_SMOKE=1``, used by the tests) swaps in a small, quiet month
and truncates it so every notebook runs in seconds.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

HF_REPO = "Obliviongt/binance-futures-aggtrades"
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "WIFUSDT",
           "1000PEPEUSDT", "1000SHIBUSDT", "1000BONKUSDT")

# DOGE in October 2022: quiet for four weeks, then the Twitter takeover pump on
# 27-29 Oct roughly doubled the price. A structural break inside one file.
DEFAULT = ("DOGEUSDT", "2022-10")
SMOKE = ("DOGEUSDT", "2023-09")
SMOKE_ROWS = 300_000

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("AFML_DATA", ROOT / "data"))


def smoke() -> bool:
    """True when running in fast test mode (``AFML_SMOKE=1``)."""
    return os.environ.get("AFML_SMOKE", "") not in ("", "0")


def raw_path(symbol: str, month: str) -> Path:
    """Download (once) and return the local path of one symbol-month parquet file."""
    filename = f"aggTrades/{symbol}/{symbol}-aggTrades-{month}.parquet"
    local = DATA_DIR / "raw" / filename
    if local.exists():
        return local
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(HF_REPO, filename, repo_type="dataset",
                                local_dir=DATA_DIR / "raw"))


def load_raw(symbol: str | None = None, month: str | None = None,
             max_rows: int | None = None) -> pd.DataFrame:
    """The file exactly as published, columns untouched."""
    if symbol is None or month is None:
        symbol, month = SMOKE if smoke() else DEFAULT
    if smoke():
        max_rows = min(max_rows or SMOKE_ROWS, SMOKE_ROWS)
    df = pd.read_parquet(raw_path(symbol, month))
    return df.iloc[:max_rows] if max_rows else df


def audit(raw: pd.DataFrame, gap: str = "1min", jump_sigmas: float = 8.0) -> pd.DataFrame:
    """Count the defects a careful data curator would check for before building bars.

    Each row is one check: how many records fail it and what that means.
    """
    t = raw["transact_time"].to_numpy()
    ids = raw["agg_trade_id"].to_numpy()
    px = raw["price"].to_numpy()
    qty = raw["quantity"].to_numpy()
    dt = np.diff(t)
    logret = np.diff(np.log(px))
    # Robust sigma of the *non-zero* tick returns: most ticks do not move the price,
    # so a MAD over all ticks can be 0 and would flag every price change.
    moved = logret[logret != 0]
    sd = np.median(np.abs(moved)) * 1.4826 if len(moved) else 0.0
    gap_ms = pd.Timedelta(gap).total_seconds() * 1000
    q99 = np.quantile(qty, 0.99)
    checks = {
        "duplicate agg_trade_id": (int(pd.Series(ids).duplicated().sum()),
                                   "same trade published twice"),
        "missing agg_trade_id": (int(np.sum(np.clip(np.diff(ids) - 1, 0, None))),
                                 "ids skipped: trades we never see"),
        "time goes backwards": (int(np.sum(dt < 0)), "rows out of order"),
        "same millisecond": (int(np.sum(dt == 0)),
                             "trades sharing a timestamp: a time index is not unique"),
        f"silence > {gap}": (int(np.sum(dt > gap_ms)), "outages or dead periods"),
        "zero or negative quantity": (int(np.sum(qty <= 0)), "impossible fills"),
        f"tick jump > {jump_sigmas:g} robust sigma": (
            int(np.sum(np.abs(logret) > jump_sigmas * max(sd, 1e-12))),
            "fat fingers, liquidation sweeps or bad prints"),
        "quantity > 100x the 99th pct": (int(np.sum(qty > 100 * q99)),
                                         "whale or erroneous size"),
    }
    out = pd.DataFrame(checks, index=["count", "meaning"]).T
    out["share"] = out["count"].astype(float) / len(raw)
    if len(dt):
        k = int(np.argmax(dt))
        out.attrs["largest_silence"] = (pd.to_datetime(t[k], unit="ms", utc=True),
                                        pd.Timedelta(int(dt[k]), unit="ms"))
    return out


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw aggTrades into the tick table every later notebook uses.

    Returns a frame indexed by trade time (UTC, ms) with columns:

    * ``price``, ``qty`` (base units), ``dollar`` (= price * qty, in USDT)
    * ``side``: +1 if the buyer was the aggressor, -1 if the seller was.
      ``is_buyer_maker`` True means the *seller* crossed the spread.
    * ``n_fills``: how many exchange-level trades were aggregated into this row

    Cleaning is deliberately minimal (drop duplicates, sort, drop non-positive
    quantities). Outliers stay in: deciding what to do with them is part of the course.
    """
    df = raw.drop_duplicates("agg_trade_id").sort_values(["transact_time", "agg_trade_id"])
    df = df[df["quantity"] > 0]
    out = pd.DataFrame({
        "price": df["price"].to_numpy(),
        "qty": df["quantity"].to_numpy(),
        "side": np.where(df["is_buyer_maker"].to_numpy(), -1, 1).astype(np.int8),
        "n_fills": (df["last_trade_id"] - df["first_trade_id"] + 1).to_numpy(),
    }, index=pd.to_datetime(df["transact_time"].to_numpy(), unit="ms", utc=True))
    out.index.name = "time"
    out["dollar"] = out["price"] * out["qty"]
    return out


def load_trades(symbol: str | None = None, month: str | None = None,
                max_rows: int | None = None) -> pd.DataFrame:
    """Download, clean and return the tick table (see :func:`clean`)."""
    return clean(load_raw(symbol, month, max_rows))
