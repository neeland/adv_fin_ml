"""Repeat every frontier experiment across many symbol-months, through the gpu-swarm work queue.

    uv run python scripts/sweep.py panel                 # choose the symbol-months (once)
    uv run python scripts/sweep.py run --workers 3       # this machine only: free, resumable
    uv run python scripts/sweep.py collect               # outputs → research/results/*.csv

    # share the queue with remote machines (needs HF_TOKEN with write scope):
    uv run python scripts/sweep.py create --target <hf-user>/afml-sweep
    gpu-swarm acquire --on kaggle --max-hours 1 -- map work <hf-user>/afml-sweep
    uv run python scripts/sweep.py collect --target <hf-user>/afml-sweep

Each item downloads one month of trades, runs all experiments and returns small JSON files. Local
workers keep the downloads in data/raw (about 3.4 GB), remote ones discard them. The experiments
are CPU work: one item takes seconds once the data is there, so remote machines help with download
bandwidth, not with their GPUs. A new Kaggle kernel needs HF_TOKEN attached once by hand
(Add-ons > Secrets), so its first run fails until you do that.

After changing a run_* function, use ``run --fresh``: finished items are otherwise not repeated.

The panel is chosen by rule, before seeing any result: for each symbol, up to six months spread
evenly over those whose file is at most 200 MB. That leaves out BTC and ETH, whose months are all
larger, and favours quieter months of the rest.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from afml import data
from afml.experiments import RESULTS, RUNS

PANEL = data.ROOT / "research" / "panel.csv"
QUEUE = data.ROOT / "data" / "cache" / "sweep"
MAX_MB, PER_SYMBOL = 200, 6
GPU_SWARM_SRC = "git+https://github.com/neeland/gpu-swarm"


def gpu_swarm(*args: str) -> list[str]:
    exe = shutil.which("gpu-swarm")
    return [exe, *args] if exe else ["uvx", "--from", GPU_SWARM_SRC, "gpu-swarm", *args]


def choose_panel() -> pd.DataFrame:
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(data.HF_REPO, files_metadata=True)
    rows = [(m[1], m[2], s.size / 1e6) for s in info.siblings
            if (m := re.search(r"/([A-Z0-9]+)-aggTrades-(\d{4}-\d\d)\.parquet$", s.rfilename))]
    files = pd.DataFrame(rows, columns=["symbol", "month", "mb"]).sort_values(["symbol", "month"])
    files = files[files["mb"] <= MAX_MB]
    picks = [g.iloc[np.unique(np.linspace(0, len(g) - 1, PER_SYMBOL).round().astype(int))]
             for _, g in files.groupby("symbol")]
    return pd.concat(picks).round({"mb": 0}).reset_index(drop=True)


def create(target: str, only: list[str] | None = None) -> None:
    """Fill the queue. Items already in it keep their status, so this is safe to repeat."""
    remote = not target.startswith("file://")
    panel = pd.read_csv(PANEL)
    with tempfile.TemporaryDirectory() as tmp:
        items = Path(tmp) / "items.jsonl"
        items.write_text("".join(
            json.dumps({"id": f"{r.symbol}-{r.month}", "symbol": r.symbol, "month": r.month}) + "\n"
            for r in panel.itertuples()))
        python = "python" if remote else shlex.quote(sys.executable)
        where = "AFML_DATA=. " if remote else ""  # the item's temporary directory
        only_flag = (" --only " + " ".join(only)) if only else ""
        run = (f"{where}AFML_SMOKE=0 {python} -m afml.experiments "
               f"--symbol {{arg_symbol}} --month {{arg_month}} --out {{out}}{only_flag}")
        setup = ""
        if remote:
            subprocess.run(["uv", "build", "--wheel", "-q", "-o", tmp, str(data.ROOT)], check=True)
            wheel = next(Path(tmp).glob("*.whl"))
            fetch = ("import subprocess, sys; from huggingface_hub import hf_hub_download as get; "
                     f"subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', "
                     f"get('{target}', 'code/{wheel.name}')])")
            setup = f"python -c {shlex.quote(fetch)}"
        subprocess.run(gpu_swarm("map", "create", target, "--items", str(items), "--run", run,
                                 "--setup", setup, "--item-timeout-minutes", "30"), check=True)
        if remote:
            from huggingface_hub import HfApi

            HfApi().upload_file(path_or_fileobj=wheel, path_in_repo=f"code/{wheel.name}",
                                repo_id=target)


def work(target: str, workers: int) -> int:
    env = os.environ | {"OMP_NUM_THREADS": "2", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    procs = [subprocess.Popen(gpu_swarm("map", "work", target), env=env) for _ in range(workers)]
    return max(p.wait() for p in procs)


def collect(target: str, only: list[str] | None = None) -> None:
    """Freeze finished items into one CSV per experiment, and say what is missing."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(gpu_swarm("map", "fetch", target, "--out", tmp), check=True)
        RESULTS.mkdir(parents=True, exist_ok=True)
        wanted = set(pd.read_csv(PANEL)[["symbol", "month"]].itertuples(index=False, name=None))
        for exp in (only or list(RUNS)):
            rows = [json.loads(f.read_text()) for f in Path(tmp).glob(f"outputs/*/{exp}.json")]
            rows = [r for r in rows if (r["symbol"], r["month"]) in wanted]
            if not rows:
                print(f"⚠️  {exp}: no results")
                continue
            df = pd.DataFrame(rows).sort_values(["symbol", "month"])
            df.to_csv(RESULTS / f"{exp}.csv", index=False, float_format="%.6g")
            print(f"{'✅' if len(df) == len(wanted) else '⚠️ '} {exp}: {len(df)}/{len(wanted)} "
                  "symbol-months")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["panel", "create", "run", "collect"])
    ap.add_argument("--target", default=None, help="HF repo id, or file:///dir")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", nargs="+", choices=sorted(RUNS),
                    help="run/collect only these experiments")
    ap.add_argument("--fresh", action="store_true", help="run: forget finished items first")
    a = ap.parse_args()
    default_queue = QUEUE if not a.only else QUEUE.parent / ("sweep-" + "-".join(a.only))
    target = a.target or f"file://{default_queue}"
    if a.command == "panel":
        p = choose_panel()
        p.to_csv(PANEL, index=False)
        print(p.groupby("symbol")["month"].agg(", ".join).to_string())
    elif a.command == "create":
        create(target, a.only)
    elif a.command == "run":
        if a.fresh and target == f"file://{default_queue}":
            shutil.rmtree(default_queue, ignore_errors=True)
        create(target, a.only)
        return work(target, a.workers)
    else:
        collect(target, a.only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
