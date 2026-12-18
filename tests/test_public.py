"""Public-data loaders, offline: each source is replaced by a fake that serves a tiny file."""

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from afml import cv, public

FRENCH = """This file was created using the 202610 CRSP database.

,Mkt-RF,SMB,HML,RF
192607,    2.89,   -2.55,   -2.39,    0.22
192608,    2.64,   -1.14,    3.81,    0.25
192609,  -99.99,   -1.36,    0.05,    0.23

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RF
  1927,   29.47,   -2.04,   -4.54,    3.12
"""


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(public, "CACHE", tmp_path)


def test_french_parses_every_table_in_decimals():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("F-F_Research_Data_Factors.csv", FRENCH)
    monthly = public.french(fetch=lambda url: buf.getvalue())
    assert list(monthly.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert monthly.index[0] == pd.Timestamp("1926-07-31")
    assert monthly.loc["1926-08-31", "HML"] == pytest.approx(0.0381)
    assert np.isnan(monthly.loc["1926-09-30", "Mkt-RF"])  # -99.99 means missing
    annual = public.parse_french(FRENCH)[1]
    assert annual.index[0] == pd.Timestamp("1927-12-31")


def test_fred_reads_missing_dots():
    csv = b"observation_date,DGS10\n2024-01-01,.\n2024-01-02,3.95\n"
    s = public.fred("DGS10", fetch=lambda url: csv)
    assert s.name == "DGS10" and np.isnan(s.iloc[0]) and s.iloc[1] == 3.95


def test_numerai_reads_one_feature_set_and_drops_unmatured_targets():
    class FakeAPI:
        def download_dataset(self, name, dest):
            if name.endswith("features.json"):
                meta = {"feature_sets": {"small": ["feature_a"]}, "targets": []}
                return open(dest, "w").write(json.dumps(meta))
            pd.DataFrame({"date": ["2024-01-05"] * 2 + ["2024-01-12"],
                          "feature_a": [0, 2, 4], "feature_b": [1, 1, 1],
                          "target_factor_neutral_20": [0.5, 0.25, None]}).to_parquet(dest)

    df = public.numerai(api=FakeAPI())
    assert list(df.columns) == ["date", "feature_a", "target_factor_neutral_20"]
    assert len(df) == 2


def test_era_spans_purge_the_overlapping_eras():
    eras = pd.Series(np.repeat(np.arange(100), 3))
    t1 = public.era_t1(eras, horizon_eras=4)
    train, test = list(cv.PurgedKFold(5, t1).split(t1))[2]
    assert test.min() == 40 and test.max() == 59
    assert not set(range(36, 64)) & set(train)  # 4 eras either side are purged
