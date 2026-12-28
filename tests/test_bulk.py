"""Unit tests for bulk download helpers (network code runs against a local server)."""

from __future__ import annotations

import functools
import hashlib
import http.server
import threading
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from afml import bulk


def test_binance_urls_builds_monthly_and_daily_archives():
    monthly = bulk.binance_urls("BTCUSDT", "2024-11", "2025-01")
    assert len(monthly) == 3
    assert monthly[0].endswith("/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2024-11.zip")
    assert monthly[-1].endswith("BTCUSDT-1m-2025-01.zip")

    daily = bulk.binance_urls("DOGEUSDT", "2022-10-28", "2022-10-29", dataset="aggTrades",
                              freq="daily")
    assert len(daily) == 2
    assert daily[0].endswith("/futures/um/daily/aggTrades/DOGEUSDT/DOGEUSDT-aggTrades-2022-10-28.zip")

    spot = bulk.binance_urls("ETHUSDT", "2024-01", market="spot", interval="1h")
    assert spot[0].endswith("/spot/monthly/klines/ETHUSDT/1h/ETHUSDT-1h-2024-01.zip")
    with pytest.raises(ValueError):
        bulk.binance_urls("X", "2024-02", "2024-01")
    with pytest.raises(ValueError):
        bulk.binance_urls("X", "2024-01", dataset="trades")


@pytest.fixture
def server(tmp_path):
    """Serve a folder over HTTP on a free local port (real GET requests, no internet)."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler,
                                directory=str(tmp_path))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", tmp_path
    httpd.shutdown()
    httpd.server_close()


def _publish(folder: Path, name: str, data: bytes, *, good_checksum: bool = True) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    if not good_checksum:
        digest = "0" * 64
    (folder / (name + ".CHECKSUM")).write_text(f"{digest}  {name}\n")
    return name


def test_download_many_verifies_checksums_and_remembers_cached(server):
    base, folder = server
    _publish(folder, "a.zip", b"alpha")
    _publish(folder, "b.zip", b"beta")
    bad = folder / "bad.zip"
    bad.write_bytes(b"oops")
    (folder / "bad.zip.CHECKSUM").write_text("0" * 64 + "  bad.zip\n")
    urls = [f"{base}/a.zip", f"{base}/b.zip", f"{base}/missing.zip", f"{base}/bad.zip"]

    out = folder / "downloads"
    manifest = bulk.download_many(urls, out, workers=4, log=None)
    status = dict(zip(manifest["url"], manifest["status"], strict=True))
    assert status[f"{base}/a.zip"] == "downloaded"
    assert status[f"{base}/b.zip"] == "downloaded"
    assert status[f"{base}/missing.zip"] == "failed"
    assert status[f"{base}/bad.zip"] == "failed"
    assert not (out / "bad.zip").exists()  # a checksum mismatch is not kept
    assert (out / "a.zip").read_bytes() == b"alpha"
    assert (out / "manifest.csv").exists()

    again = bulk.download_many([f"{base}/a.zip"], out, log=None)
    assert again.loc[0, "status"] == "cached"
    forced = bulk.download_many([f"{base}/a.zip"], out, force=True, log=None)
    assert forced.loc[0, "status"] == "downloaded"


def test_zip_csv_to_parquet_handles_header_and_headerless(tmp_path):
    out_header = tmp_path / "with.parquet"
    rows = "open_time,close\n1,10.5\n2,11.0\n"
    z1 = tmp_path / "with.zip"
    with zipfile.ZipFile(z1, "w") as z:
        z.writestr("x.csv", rows)
    n = bulk.zip_csv_to_parquet(z1, out_header)
    assert n == 2
    df = pd.read_parquet(out_header)
    assert list(df.columns) == ["open_time", "close"]
    assert df["close"].tolist() == [10.5, 11.0]

    out_headless = tmp_path / "without.parquet"
    z2 = tmp_path / "without.zip"
    with zipfile.ZipFile(z2, "w") as z:
        z.writestr("y.csv", "1,10.5\n2,11.0\n")
    with pytest.raises(ValueError):
        bulk.zip_csv_to_parquet(z2, out_headless)
    n = bulk.zip_csv_to_parquet(z2, out_headless, columns=["open_time", "close"],
                                chunksize=1)
    assert n == 2
    assert pd.read_parquet(out_headless)["close"].tolist() == [10.5, 11.0]


class _FakeS3:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise Exception("NoSuchKey")
        return {"ContentLength": len(self.objects[Key])}

    def upload_file(self, local, bucket, key, ExtraArgs=None, Config=None):
        self.objects[key] = Path(local).read_bytes()

    def list_objects_v2(self, Bucket, Prefix=None, ContinuationToken=None):
        keys = sorted(k for k in self.objects if not Prefix or k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start:start + 2]
        out = {"Contents": [{"Key": k, "Size": len(self.objects[k])} for k in page]}
        if start + 2 < len(keys):
            out["NextContinuationToken"] = str(start + 2)
        return out

    def download_file(self, bucket, key, dest):
        Path(dest).write_bytes(self.objects[key])


def test_upload_and_download_tree_round_trip(tmp_path):
    src = tmp_path / "local"
    (src / "klines").mkdir(parents=True)
    (src / "klines" / "a.parquet").write_bytes(b"one")
    (src / "klines" / "b.parquet").write_bytes(b"two")
    client = _FakeS3()

    up = bulk.upload_tree(src, "s3://bucket/afml/raw", client=client)
    assert set(up["status"]) == {"uploaded"}
    assert set(client.objects) == {"afml/raw/klines/a.parquet", "afml/raw/klines/b.parquet"}

    again = bulk.upload_tree(src, "s3://bucket/afml/raw", client=client)
    assert set(again["status"]) == {"skipped"}

    dst = tmp_path / "copy"
    down = bulk.download_tree("s3://bucket/afml/raw", dst, client=client)
    assert len(down) == 2
    assert (dst / "klines" / "a.parquet").read_bytes() == b"one"
    cached = bulk.download_tree("s3://bucket/afml/raw", dst, client=client)
    assert set(cached["status"]) == {"cached"}

    with pytest.raises(ValueError):
        bulk._split_s3("bucket/prefix")
    with pytest.raises(ValueError):
        bulk._split_s3("s3://")
