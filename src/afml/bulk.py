"""Download public market archives at scale, to local disk or S3.

The course's data is published as monthly or daily zip archives on an HTTPS
server (Binance's ``data.binance.vision`` is the default). This module turns a
symbol and a date range into a list of URLs, fetches them with several workers
and retries, verifies each file's published SHA-256 checksum, converts the CSV
inside each zip to partitioned parquet in bounded memory, and can mirror the
whole tree to or from S3 with multipart uploads.

Destination is a path or an ``s3://bucket/prefix`` URI: the notebook
``00_data_setup`` shows both. Only boto3 is imported when an S3 call is made.
"""

from __future__ import annotations

import hashlib
import os
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

BASE = "https://data.binance.vision/data"
_CHUNK = 1 << 20  # 1 MiB streaming buffer


def _months(start: str, end: str) -> list[str]:
    """Inclusive ``YYYY-MM`` range as strings."""
    a = pd.Period(start, freq="M")
    b = pd.Period(end, freq="M")
    if b < a:
        raise ValueError("end is before start")
    return [str(p) for p in pd.period_range(a, b, freq="M")]


def _days(start: str, end: str) -> list[str]:
    """Inclusive ``YYYY-MM-DD`` range as strings."""
    a = pd.Timestamp(start)
    b = pd.Timestamp(end)
    if b < a:
        raise ValueError("end is before start")
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(a, b, freq="D")]


def binance_urls(
    symbol: str,
    start: str,
    end: str | None = None,
    *,
    dataset: str = "klines",
    interval: str = "1m",
    market: str = "futures/um",
    freq: str = "monthly",
) -> list[str]:
    """Zip URLs on data.binance.vision for one symbol, date range inclusive.

    ``dataset`` is ``"klines"`` or ``"aggTrades"``; ``interval`` is only used
    for klines. ``market`` is ``"futures/um"`` (perpetuals) or ``"spot"``.
    ``start``/``end`` are ``YYYY-MM`` (monthly) or ``YYYY-MM-DD`` (daily).
    """
    if freq not in ("monthly", "daily"):
        raise ValueError("freq must be 'monthly' or 'daily'")
    end = end or start
    periods = _months(start, end) if freq == "monthly" else _days(start, end)
    root = f"{BASE}/{market}/{freq}"
    out = []
    for p in periods:
        if dataset == "klines":
            name = f"{symbol}-{interval}-{p}.zip"
            out.append(f"{root}/klines/{symbol}/{interval}/{name}")
        elif dataset == "aggTrades":
            name = f"{symbol}-aggTrades-{p}.zip"
            out.append(f"{root}/aggTrades/{symbol}/{name}")
        else:
            raise ValueError("dataset must be 'klines' or 'aggTrades'")
    return out


def _stream(url: str, dest: Path, *, timeout: int = 120, retries: int = 3,
            resume: bool = True, opener=None) -> Path:
    """Download ``url`` to ``dest`` (resuming a ``.part`` file) with retries."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    part = dest.with_name(dest.name + ".part")
    open_url = opener or urllib.request.urlopen
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            offset = part.stat().st_size if (resume and part.exists()) else 0
            req = urllib.request.Request(url, headers={"User-Agent": "afml-bulk/1.0"})
            if offset:
                req.add_header("Range", f"bytes={offset}-")
            with open_url(req, timeout=timeout) as r:
                mode = "ab" if (offset and getattr(r, "status", 200) == 206) else "wb"
                with open(part, mode) as f:
                    while blob := r.read(_CHUNK):
                        f.write(blob)
            os.replace(part, dest)
            return dest
        except Exception as e:  # noqa: BLE001 - reported after the last attempt
            last = e
            if attempt < retries:
                time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"could not download {url}: {type(last).__name__}: {last}")


def checksum(url: str, *, opener=None, timeout: int = 60) -> str:
    """The SHA-256 printed in ``<url>.CHECKSUM``."""
    open_url = opener or urllib.request.urlopen
    req = urllib.request.Request(url + ".CHECKSUM",
                                 headers={"User-Agent": "afml-bulk/1.0"})
    with open_url(req, timeout=timeout) as r:
        return r.read().decode().split()[0].lower()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while blob := f.read(_CHUNK):
            h.update(blob)
    return h.hexdigest()


def download_many(
    urls: list[str],
    dest_dir: str | Path,
    *,
    workers: int = 8,
    verify: bool = True,
    force: bool = False,
    opener=None,
    log=print,
) -> pd.DataFrame:
    """Fetch every URL into ``dest_dir`` and return (and save) the manifest.

    Existing files are kept unless ``force``. Each new file is checked against
    the server's ``.CHECKSUM`` when ``verify`` is true. The manifest is written
    to ``<dest_dir>/manifest.csv`` with one row per URL and a status of
    ``downloaded``, ``cached`` or ``failed``.
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    def one(url: str) -> dict:
        path = dest / url.rsplit("/", 1)[-1]
        row = {"url": url, "path": str(path), "status": "cached", "bytes": 0,
               "sha256": "", "error": ""}
        try:
            if path.exists() and not force:
                row["bytes"] = path.stat().st_size
                return row
            _stream(url, path, opener=opener)
            digest = sha256(path)
            if verify and digest != checksum(url, opener=opener):
                path.unlink(missing_ok=True)
                raise ValueError("checksum mismatch")
            row.update(status="downloaded", bytes=path.stat().st_size, sha256=digest)
        except Exception as e:  # noqa: BLE001 - recorded in the manifest
            row.update(status="failed", error=f"{type(e).__name__}: {e}")
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, u) for u in urls]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            rows.append(row)
            if log and (row["status"] != "cached" or i % 20 == 0):
                log(f"[{i}/{len(urls)}] {row['status']:10s} {Path(row['path']).name} "
                    f"{row['bytes'] / 1e6:8.2f} MB {row['error']}")

    manifest = pd.DataFrame(rows).sort_values("url").reset_index(drop=True)
    out = dest / "manifest.csv"
    if out.exists():
        old = pd.read_csv(out)
        manifest = (pd.concat([old, manifest]).drop_duplicates("url", keep="last")
                    .sort_values("url").reset_index(drop=True))
    manifest.to_csv(out, index=False)
    return manifest


def zip_csv_to_parquet(
    zip_path: str | Path,
    out_path: str | Path,
    *,
    columns: list[str] | None = None,
    chunksize: int = 500_000,
) -> int:
    """Convert the CSV inside a zip to parquet without loading it all at once.

    Older Binance files have no header row; newer ones do. If the first line
    starts with a letter (or quote) it is read as a header, otherwise
    ``columns`` names the fields. Returns the number of rows written.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    zip_path, out_path = Path(zip_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        member = z.namelist()[0]
        with z.open(member) as fh:
            first = fh.readline().decode(errors="replace").strip()
            has_header = bool(first) and (first[0].isalpha() or first[0] == '"')
        with z.open(member) as fh:
            if has_header:
                reader = pd.read_csv(fh, chunksize=chunksize)
            else:
                if columns is None:
                    raise ValueError("no header in zip and no columns supplied")
                reader = pd.read_csv(fh, header=None, names=columns, chunksize=chunksize)
            writer = None
            rows = 0
            try:
                for chunk in reader:
                    table = pa.Table.from_pandas(chunk, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(out_path, table.schema)
                    writer.write_table(table)
                    rows += len(chunk)
            finally:
                if writer is not None:
                    writer.close()
    return rows


def _split_s3(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError("expected s3://bucket/prefix")
    bucket, _, prefix = uri[5:].partition("/")
    if not bucket:
        raise ValueError("missing bucket in s3 URI")
    return bucket, prefix.strip("/")


def upload_tree(
    local_root: str | Path,
    s3_uri: str,
    *,
    profile: str | None = None,
    workers: int = 16,
    pattern: str = "*",
    client=None,
) -> pd.DataFrame:
    """Upload every matching file under ``local_root`` to ``s3://bucket/prefix``.

    Uses boto3's managed multipart upload (TransferConfig) so large parquet
    files never sit in memory. Returns a table of key, bytes and status
    (``uploaded`` or ``skipped`` when the key already has the same size).
    """
    if client is None:
        import boto3
        from botocore.config import Config
        from boto3.s3.transfer import TransferConfig

        session = boto3.Session(profile_name=profile)
        client = session.client("s3",
                                config=Config(max_pool_connections=workers * 2))
        cfg = TransferConfig(multipart_threshold=16 * 1024 * 1024,
                             multipart_chunksize=16 * 1024 * 1024,
                             max_concurrency=workers, use_threads=True)
    else:
        cfg = None
    bucket, prefix = _split_s3(s3_uri)
    root = Path(local_root)
    rows = []
    for path in sorted(root.rglob(pattern)):
        if not path.is_file() or path.name.endswith(".part"):
            continue
        rel = path.relative_to(root).as_posix()
        key = f"{prefix}/{rel}" if prefix else rel
        size = path.stat().st_size
        status = "uploaded"
        try:
            head = client.head_object(Bucket=bucket, Key=key)
            if head["ContentLength"] == size:
                status = "skipped"
        except Exception:  # noqa: BLE001 - not there yet
            pass
        if status == "uploaded":
            client.upload_file(str(path), bucket, key,
                               ExtraArgs={"Metadata": {"sha256": sha256(path)}},
                               Config=cfg)
        rows.append({"key": key, "bytes": size, "status": status})
    return pd.DataFrame(rows)


def download_tree(
    s3_uri: str,
    local_root: str | Path,
    *,
    profile: str | None = None,
    client=None,
) -> pd.DataFrame:
    """Download every object under ``s3://bucket/prefix`` to ``local_root``."""
    if client is None:
        import boto3

        session = boto3.Session(profile_name=profile)
        client = session.client("s3")
    bucket, prefix = _split_s3(s3_uri)
    root = Path(local_root)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    kwargs = {"Bucket": bucket}
    if prefix:
        kwargs["Prefix"] = prefix + "/"
    while True:
        page = client.list_objects_v2(**kwargs)
        for obj in page.get("Contents", []):
            key = obj["Key"]
            rel = key[len(prefix) + 1:] if prefix else key
            if not rel or key.endswith("/"):
                continue
            dest = root / rel
            if dest.exists() and dest.stat().st_size == obj["Size"]:
                status = "cached"
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                client.download_file(bucket, key, str(dest))
                status = "downloaded"
            rows.append({"key": key, "path": str(dest), "bytes": obj["Size"],
                         "status": status})
        token = page.get("NextContinuationToken")
        if not token:
            break
        kwargs["ContinuationToken"] = token
    return pd.DataFrame(rows)
