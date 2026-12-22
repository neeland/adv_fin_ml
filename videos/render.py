"""Render a chapter's lecture: every scene in parallel, then one MP4 with subtitles.

    uv run --group video python videos/render.py ch02            # 1080p
    uv run --group video python videos/render.py ch02 -q l       # 480p preview
    uv run --group video python videos/render.py ch02 -s C04     # only scenes whose name starts C04

Writes data/cache/video/<chapter>.mp4 and .srt (git ignores data/cache), or into AFML_VIDEO_OUT if set.
Prints any LAYOUT line a scene logs: text that is too small, off the frame, or on top of other text.
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import srt

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("AFML_VIDEO_OUT")
           or Path(os.environ.get("AFML_DATA", HERE.parent / "data")) / "cache" / "video").resolve()
QUALITY = {"l": ("-ql", "480p15"), "m": ("-qm", "720p30"), "h": ("-qh", "1080p60")}


def scenes(chapter: str) -> list[str]:
    tree = ast.parse((HERE / f"{chapter}.py").read_text())
    return [n.name for n in tree.body if isinstance(n, ast.ClassDef)
            and any(getattr(b, "id", "") == "Lecture" for b in n.bases)]


def render(chapter: str, scene: str, flag: str) -> Path:
    media = OUT / "media"
    log = OUT / "logs" / f"{chapter}-{scene}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "manim", flag, "--disable_caching", "--media_dir", str(media),
           str(HERE / f"{chapter}.py"), scene]
    with log.open("w") as f:
        done = subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT,
                              env={**os.environ, "PYTHONPATH": str(HERE)})
    if done.returncode:
        raise RuntimeError(f"{scene} failed; see {log}")
    for line in log.read_text().splitlines():
        if line.startswith("LAYOUT"):
            print(line)
    return media / "videos" / chapter / QUALITY_DIR / f"{scene}.mp4"


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(path)], capture_output=True, text=True, check=True).stdout
    return float(out)


def main() -> None:
    global QUALITY_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("chapter")
    ap.add_argument("-q", choices=QUALITY, default="h")
    ap.add_argument("-s", "--scene", default="")
    ap.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    flag, QUALITY_DIR = QUALITY[a.q]
    names = [s for s in scenes(a.chapter) if s.startswith(a.scene)]
    with ThreadPoolExecutor(a.jobs) as pool:
        parts = list(pool.map(lambda s: render(a.chapter, s, flag), names))

    subs, offset = [], 0.0
    for part in parts:
        for sub in srt.parse(part.with_suffix(".srt").read_text()):
            sub.start += timedelta(seconds=offset)
            sub.end += timedelta(seconds=offset)
            subs.append(sub)
        offset += duration(part)
    suffix = "" if a.q == "h" and not a.scene else f"-{a.q}{a.scene}"
    target = OUT / f"{a.chapter}{suffix}.mp4"
    listing = OUT / f"{a.chapter}{suffix}.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", "-movflags", "+faststart", str(target)], check=True)
    target.with_suffix(".srt").write_text(srt.compose(subs))
    print(f"{target}  {offset / 60:.1f} min, {len(names)} scenes")


if __name__ == "__main__":
    main()
