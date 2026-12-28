# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 00 · Data setup at scale: download to local or S3
#
# **Course setup notebook (run before Chapter 1).**
#
# - The notebooks download public exchange archives from `data.binance.vision`.
# - This notebook turns a symbol and date range into a list of zip URLs, downloads them in parallel,
#   verifies each published SHA-256 checksum, converts the CSV inside to parquet in bounded memory,
#   and mirrors the tree to or from S3.
# - Every step works the same on a laptop, in Google Colab, or on an EC2 machine; only the destination changes.
#
# | You want | Set | Where |
# |---|---|---|
# | Local disk / Colab disk | `WORK = "data/bulk"` (default) | this notebook |
# | S3 bucket | `AFML_DEST=s3://bucket/prefix` in the environment | `bulk.upload_tree` |
# | A big machine | `workers=16` (network bound, not CPU bound) | `bulk.download_many` |
#
# > **A note on why not just call the exchange API.** The public archive server serves one file per
# > symbol-month (or day), with a checksum beside it. Files are immutable and free of rate limits, so
# > a rerun is safe and identical — unlike a live API that only returns recent candles and throttles.

# %% [markdown]
# ## 1 · Config and imports

# %%
import os
import zipfile
from pathlib import Path

import pandas as pd

from afml import bulk, data
from afml.lab import setup, check

setup()
SMOKE = data.smoke()
WORK = Path(os.environ.get("AFML_WORK", data.DATA_DIR / "bulk"))
DEST = os.environ.get("AFML_DEST", str(WORK))  # or "s3://my-bucket/afml/raw"
SYMBOL, START, END, INTERVAL = "BTCUSDT", "2022-01", "2022-03", "1m"

print("smoke mode:", SMOKE)
print("working folder:", WORK)
print("destination:", DEST)

# %% [markdown]
# ## 2 · Plan the download
#
# - `binance_urls` builds archive URLs for one symbol and an inclusive month or day range.
# - `klines` files are small (1-minute bars for one symbol-month are a few MB zipped).
# - `aggTrades` files are the full trade tape (one symbol-month can be ~100 MB zipped and tens of millions of rows).
# - Keep the plan as a plain list: it is easy to split across machines and compare against the manifest.

# %%
urls = bulk.binance_urls(SYMBOL, START, END, interval=INTERVAL)
print(f"{len(urls)} monthly kline archives for {SYMBOL}:")
for u in urls:
    print(" ", u.rsplit("/", 1)[-1])

# %% [markdown]
# ## 3 · Download locally (parallel, resumable, checksum-verified)
#
# - In smoke mode (`AFML_SMOKE=1`, the test run) this cell uses the cached real sample instead of the network.
# - In a normal run it fetches every URL with 8 workers, checks each file's SHA-256 against the server's
#   `.CHECKSUM`, and writes `manifest.csv` (url, path, status, bytes, sha256, error).
# - Already-present files are reported `cached`; a mismatch is deleted and reported `failed`, never kept.

# %%
WORK.mkdir(parents=True, exist_ok=True)
KLINES_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                  "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume",
                  "ignore"]

if SMOKE:
    # A real 5,000-trade slice, zipped exactly as an archive would be: no network needed.
    sample = data.load_trades(max_rows=5_000).reset_index()[["price", "qty", "side"]]
    zip_paths = [WORK / "sample-aggTrades.zip"]
    with zipfile.ZipFile(zip_paths[0], "w", compression=8) as z:
        z.writestr("sample.csv", sample.to_csv(index=False))
    manifest = pd.DataFrame({"url": ["(smoke sample, not fetched)"], "status": ["sample"],
                             "bytes": [zip_paths[0].stat().st_size]})
else:
    manifest = bulk.download_many(urls, WORK, workers=8)
    zip_paths = [Path(p) for p in manifest.loc[manifest["status"] != "failed", "path"]]

print(manifest[["status", "bytes"]].to_string(index=False))
print(f"{len(zip_paths)} usable archives")

# %% [markdown]
# ## 4 · Convert each zip to parquet (chunked)
#
# - The CSV inside a zip can be millions of rows; `zip_csv_to_parquet` reads it in chunks and streams
#   row groups to parquet, so memory stays flat.
# - Older Binance files have no header row (the 12 kline columns are fixed); newer files do. The
#   converter detects which and normalises both.
# - Partition the output (here one file per symbol-month) so later notebooks can read a single month
#   without touching the rest.

# %%
parquet_dir = WORK / "parquet"
parquet_dir.mkdir(exist_ok=True)
converted = []
for z in zip_paths:
    out = parquet_dir / (z.stem + ".parquet")
    rows = bulk.zip_csv_to_parquet(z, out, columns=KLINES_COLUMNS, chunksize=250_000)
    converted.append((out, rows))

for out, rows in converted:
    print(f"{out.name}: {rows:,} rows, {out.stat().st_size / 1e6:.2f} MB")

first = pd.read_parquet(converted[0][0])
print("columns:", list(first.columns))
first.head()

# %% [markdown]
# ## 5 · Move the tree to S3 (or bring it back)
#
# - **Colab:** run `!pip install -q boto3`, then either `!aws configure` or set
#   `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` (and `AWS_DEFAULT_REGION`) in the environment.
# - **Upload:** `bulk.upload_tree(local_folder, "s3://bucket/prefix")` uses managed multipart uploads
#   (16 MB parts, 16 threads); files already in S3 with the same size are skipped, so reruns are cheap.
# - **Download:** `bulk.download_tree("s3://bucket/prefix", "local/folder")` mirrors it back (useful in Colab).
# - **Command line alternative:** `!aws s3 sync data/bulk s3://bucket/afml/raw` does the same thing.
# - Only the parquet files and the manifest are needed downstream; zips can be deleted after conversion.

# %%
if SMOKE:
    print("smoke mode: skipping S3. Would upload:", parquet_dir, "->", DEST)
elif DEST.startswith("s3://"):
    up = bulk.upload_tree(WORK, DEST, workers=16)
    print(up["status"].value_counts().to_string())
else:
    print("DEST is local; set AFML_DEST=s3://bucket/prefix and rerun this cell to upload.")
    print("Files ready:", [p.name for p in parquet_dir.glob("*.parquet")])

# %% [markdown]
# ### Reading the parquet back (also works from S3)
#
# - With the directory of parquet files on disk, pandas or DuckDB can read one month or the whole hive.
# - After a restart in Colab, `bulk.download_tree("s3://bucket/afml/raw/parquet", "data/bulk/parquet")`
#   restores everything without re-downloading from the exchange.

# %%
# Full panel once several months are present:
#   panel = pd.read_parquet(parquet_dir, columns=["open_time", "close"])
# From S3 (needs s3fs): pd.read_parquet("s3://bucket/afml/raw/parquet")
# Download to this machine first: bulk.download_tree("s3://bucket/afml/raw/parquet", parquet_dir)
print("local parquet files:", sorted(p.name for p in parquet_dir.glob("*.parquet")))

# %% [markdown]
# ## 6 · ✏️ Your turn: plan a year of the trade tape
#
# - Write `plan_year(symbol, year)` to return the 12 monthly `aggTrades` URLs for one symbol-year.
# - Reference: `bulk.binance_urls(symbol, f"{year}-01", f"{year}-12", dataset="aggTrades")`.
# - The `check` helper compares your output and prints `⏭️` until you have filled it in.

# %%
def plan_year(symbol: str, year: int) -> list[str]:
    """Return the 12 monthly aggTrades zip URLs for ``symbol`` in ``year``."""
    raise NotImplementedError  # ✏️ your code here

check(plan_year, lambda symbol, year: bulk.binance_urls(symbol, f"{year}-01", f"{year}-12", dataset="aggTrades"), "DOGEUSDT", 2022)
