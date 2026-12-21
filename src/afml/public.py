"""Industry-standard public datasets for the chapters that tick data cannot serve.

The trades in :mod:`afml.data` cover one asset at a time. Later chapters need a cross-section
(many assets, many features) or long histories, so they use free, widely cited sources:

==========================  ===============================  ==================================
Source                      What                             Chapters
==========================  ===============================  ==================================
Numerai tournament          point-in-time stock features in  7 purged CV across eras, 8 feature
(``numerai``)               weekly eras, overlapping 60-day  importance, 9 tuning
                            residual-return targets
Kenneth French library      factor and industry portfolio    14 Sharpe inference, 15 strategy
(``french``)                returns since 1926               risk, 16 HRP
FRED (``fred``)             macro and rates series           17 structural breaks
==========================  ===============================  ==================================

Every loader caches the raw download under ``data/public/`` (never committed) and returns a
tidy pandas object. ``fetch(url) -> bytes`` can be swapped out, which is how the tests run offline.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from afml.data import DATA_DIR

CACHE = DATA_DIR / "public"
FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


def _urlopen(url: str) -> bytes:
    import urllib.request

    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def _cached(url: str, path: Path, fetch=None) -> bytes:
    if path.exists():
        return path.read_bytes()
    blob = (fetch or _urlopen)(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return blob


# ---------------------------------------------------------------- Kenneth French data library

def parse_french(text: str) -> list[pd.DataFrame]:
    """Every table in one French CSV, in file order, as returns in decimals (not percent).

    The files hold several tables (e.g. value-weighted monthly, equal-weighted monthly,
    annual), each introduced by a header row that starts with a comma. Dates are YYYYMM
    (month end), YYYYMMDD or YYYY. -99.99 and -999 mean missing.
    """
    tables, header, rows = [], None, []

    def close():
        if header and rows:
            df = pd.DataFrame(rows, columns=["date", *header]).set_index("date")
            tables.append(df.apply(pd.to_numeric, errors="coerce")
                          .replace([-99.99, -999.0], np.nan) / 100)

    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if line.startswith(",") and len(cells) > 1:
            close()
            header, rows = cells[1:], []
        elif header and re.fullmatch(r"\d{4}(\d{2}(\d{2})?)?", cells[0]):
            d = cells[0]
            date = (pd.Timestamp(f"{d}-12-31") if len(d) == 4 else
                    pd.Timestamp(d[:4] + "-" + d[4:6] + "-01") + pd.offsets.MonthEnd(0)
                    if len(d) == 6 else pd.Timestamp(d))
            rows.append([date, *cells[1:len(header) + 1]])
        elif header and rows and not line.strip():
            close()
            header, rows = None, []
    close()
    return tables


def french(name: str = "F-F_Research_Data_Factors", table: int = 0, fetch=None) -> pd.DataFrame:
    """One table from the Kenneth French data library, e.g. ``"49_Industry_Portfolios"``.

    ``table=0`` is the first table in the file: monthly (value-weighted, for portfolio files).
    """
    blob = _cached(FRENCH_URL.format(name=name), CACHE / "french" / f"{name}_CSV.zip", fetch)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    return parse_french(text)[table]


# ---------------------------------------------------------------- FRED

def fred(series: str, fetch=None) -> pd.Series:
    """One FRED series (e.g. ``"DGS10"``, the 10-year Treasury yield), indexed by date."""
    blob = _cached(FRED_URL.format(series=series), CACHE / "fred" / f"{series}.csv", fetch)
    df = pd.read_csv(io.BytesIO(blob), na_values=["."])
    s = df.set_index(pd.to_datetime(df.iloc[:, 0])).iloc[:, 1].astype(float)
    return s.rename(series).rename_axis("date")


# ---------------------------------------------------------------- Numerai tournament

def numerai(version: str = "v6.0", split: str = "train", features: str | None = "small",
            target: str = "target_factor_neutral_20", era: str = "date",
            api=None) -> pd.DataFrame:
    """Numerai tournament rows (stocks x eras) with one feature set and one named target.

    Needs ``numerapi`` (``uv sync --group datasets``). ``features`` names a feature set in the
    release's ``features.json`` (v6.0: "small" 101, "medium" 351, "all" 1040); the train file
    is several GB, so reading only those columns keeps memory sane. Name the target explicitly:
    the bare ``target`` alias moves between releases. Rows with a missing target are dropped:
    recent targets have not matured yet. Each era is one date (column ``era``; ``"era"`` before
    v6), and a 20-day target overlaps the next eras, which is exactly the leakage purging and
    embargo exist for (AFML ch. 7).
    """
    import json

    if api is None:
        from numerapi import NumerAPI

        api = NumerAPI()
    folder = CACHE / "numerai" / version
    folder.mkdir(parents=True, exist_ok=True)

    def get(name: str) -> Path:
        path = folder / name
        if not path.exists():
            api.download_dataset(f"{version}/{name}", str(path))
        return path

    meta = json.loads(get("features.json").read_text())
    cols = None
    if features is not None:
        cols = [era, *meta["feature_sets"][features], target]
    df = pd.read_parquet(get(f"{split}.parquet"), columns=cols)
    return df.dropna(subset=[target])


def era_t1(eras: pd.Series, horizon_eras: int) -> pd.Series:
    """Label spans for :class:`afml.cv.PurgedKFold` on Numerai-style data.

    One row per era (as an integer position), ending ``horizon_eras`` later: a 20-business-day
    target on weekly eras overlaps about the next 4 eras. Aggregate rows to eras first:
    PurgedKFold wants one sorted label per row.
    """
    e = pd.Index(sorted(pd.unique(eras)))
    pos = pd.Series(np.arange(len(e)), index=e)
    return pd.Series(np.minimum(pos.to_numpy() + horizon_eras, len(e) - 1), index=pos.to_numpy())
