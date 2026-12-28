# Datasets: which public data each chapter uses, and why

Every lesson runs on real, dirty, public data (AGENTS.md rule: no toy data where real data
exists). This page says which source serves which chapter, how to load it, and what was
considered and left out.

```mermaid
flowchart LR
  B[Binance USD-M futures<br/>aggregated trades] --> P1[Ch 1-5 · bars, labels,<br/>weights, fracdiff]
  B --> P3[Ch 11-14 · backtests<br/>Ch 18-19 · microstructure]
  N[Numerai v6.0<br/>obfuscated features, eras] --> P2[Ch 7-9 · purged CV,<br/>feature importance, tuning]
  F[Ken French library<br/>factors, industries] --> P4[Ch 14-16 · strategy risk,<br/>asset allocation]
  R[FRED<br/>rates, macro] --> P5[Ch 17 · structural breaks]
```

| Source | Chapters | Load with | Licence / terms | Why it is industry class |
|---|---|---|---|---|
| **Binance aggregated trades** (USD-M futures) via the Hugging Face mirror, falling back to `data.binance.vision` | 1-5, 11-14, 18-19 | `afml.data.load_trades(symbol, month)` | Binance public data; checksums verified | True aggressor side on every trade, so no tick-rule guessing; the same feed crypto desks use |
| **Numerai v6.0** tournament data | 7-9 | `afml.public.numerai(features="small")` (`uv sync --group datasets`) | Numerai terms; free to download | Obfuscated real equity features with overlapping 20-day targets indexed by era: the purging problem AFML ch 7 is about, at hedge-fund scale. `afml.public.era_t1` gives PurgedKFold its label end times |
| **Kenneth R. French data library** | 14-16 | `afml.public.french("F-F_Research_Data_Factors")`, `"49_Industry_Portfolios"` | Free download; cite the library | The factor returns academic and practitioner papers benchmark against, back to 1926 |
| **FRED** (St. Louis Fed) | 17 | `afml.public.fred("DGS10")` | FRED's terms; Federal Reserve series such as DGS10 | Reference macro series with documented revisions |

Files are cached under `data/` (git-ignored). `AFML_DATA` points the trade loader at a local
parquet, and `AFML_SOURCE=binance` skips Hugging Face.

## Text and earnings calls (beyond the book)

AFML has no text chapter, but sentiment from earnings calls is a common next project
(an r/quant thread the owner shared, Dec 2026). Sources weighed:

| Source | Verdict | Why |
|---|---|---|
| [SEC EDGAR APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) (filings by CIK, XBRL financials) | **Recommended** | Official and free, with no key. Filing timestamps make it point in time, and the CIK joins it to prices. Automated access must follow the SEC's Privacy and Security Policy; use the nightly bulk ZIPs for large pulls. Any contact details the SEC asks clients to send are yours to set locally, never committed |
| [`jlh-ibm/earnings_call`](https://huggingface.co/datasets/jlh-ibm/earnings_call) | **Recommended for a first exercise** | CC0, from an academic study (Lelli, 2021): 188 calls with paragraph sentiment labels and the matching daily prices. Small enough to run in a notebook |
| [`zcyeee/sp500-earnings-call-turns`](https://huggingface.co/datasets/zcyeee/sp500-earnings-call-turns) | **Personal study only** | 33,362 S&P 500 calls 2005-2025 with speaker roles and SEC CIKs. The annotations are MIT, but the card traces the transcript text through two copies of another upload, so the original rights are unclear: do not republish it |
| Company investor-relations sites | Fine by hand | Usually post the transcript or the audio; good for a handful of companies, not reproducible at scale |
| Seeking Alpha, Koyfin | **Left out** | Getting transcripts in bulk means scraping against the sites' terms |
| Yahoo Finance | **Left out** | No official API; the unofficial one is rate limited and against the terms for bulk use. Daily prices are covered by the sources above |

Before using text with prices, apply the [leakage audit](../.claude/skills/leakage-audit/SKILL.md):
a call held after the close belongs to the next day's bar.

## Setup at scale (local or S3)

`00_data_setup` is the first notebook: it builds a list of archive URLs (`afml.bulk.binance_urls`), downloads
them in parallel with SHA-256 checks (`afml.bulk.download_many`), converts the CSV inside each zip to parquet in
bounded memory (`afml.bulk.zip_csv_to_parquet`), and uploads or downloads the tree to S3 with boto3
(`afml.bulk.upload_tree` / `download_tree`). It opens directly in Colab and runs offline in smoke mode.

## South Africa: local sources (Dec 2026)

The course numbers use Binance and US sources, but a South African reader can run the same methods on local data:
JSE historical data (the only real JSE order book; academic fee waiver), SARB Online Statistical Query and
Quarterly Bulletin zips, Stats SA time series and ISIbalo microdata, National Treasury budget tables, SARS tax
statistics, Luno and VALR APIs for ZAR crypto markets, ASSA mortality tables and the South African Actuarial
Journal. Local research: SARB working papers, ERSA working papers, and JSE machine-learning papers such as Page,
Seetharam & Auret (2026) on the South African factor zoo (DOI 10.61351/mf.v4i3.606) and Muir (2025) on JSE return
forecasting. Full descriptions, terms and scale are on the FaxMachine book shelf Data page.

## Considered and left out (Dec 2026 audit)

- **quantdata.us**: paid subscription, personal-use licence.
- **Quantpedia's alternative-data list**: a directory of vendors; none gave free price or tick data.
- **The Open University's OpenLearn finance course**: teaching material, no datasets.
