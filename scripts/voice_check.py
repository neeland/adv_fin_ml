"""Listen back to the lectures: transcribe every spoken sentence and flag the ones a listener would mishear.

    uv run --group video --with mlx-whisper python scripts/voice_check.py            # all chapters
    uv run --group video --with mlx-whisper python scripts/voice_check.py ch01 --utmos  # also score naturalness

For every sentence the narrator says, it synthesises (or reuses) the cached Kokoro WAV, transcribes it with
Whisper, and compares the words heard with the words meant (``say_as``). A sentence whose word error rate
is above ``--flag`` is listed with the words that differ. ``--utmos`` adds a UTMOS22 naturalness score
(1 to 5, needs ``--with torch --with librosa``). Results go to data/cache/voice_check.csv and a
summary is printed, so a change to the voice or the pronunciation table can be measured before and after.
"""

from __future__ import annotations

import argparse
import ast
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / "videos"
sys.path.insert(0, str(VIDEOS))
from speech_text import say_as, sentences, split_cues  # noqa: E402

OUT = ROOT / "data" / "cache" / "voice_check.csv"  # research/results is written only by sweep.py
_ONES = "zero one two three four five six seven eight nine".split()


def narration(chapter: str) -> list[str]:
    """Every sentence of a chapter's narration, as written (cue marks removed), in order."""
    out = []
    for path in [VIDEOS / f"{chapter}.py", VIDEOS / "progress.py"]:
        if path.name == "progress.py" and not path.exists():
            continue
        for call in ast.walk(ast.parse(path.read_text())):
            if isinstance(call, ast.Call) and getattr(call.func, "attr", "") == "say" and call.args:
                arg = call.args[0]
                parts = arg.values if isinstance(arg, ast.JoinedStr) else [arg]
                text = "".join(p.value if isinstance(p, ast.Constant) else "X" for p in parts)
                out += [s for _, s in sentences(split_cues(text)[0])]
    return out


def words(text: str) -> list[str]:
    """Lower-case words with digits spelled one by one, so '0.42' and 'zero point four two' compare."""
    text = text.lower().replace("-", " ").replace("%", " percent")
    text = re.sub(r"(\d)\.(\d)", r"\1 point \2", text)
    text = re.sub(r"\d", lambda m: f" {_ONES[int(m.group())]} ", text)
    return re.findall(r"[a-z']+", text)


def edits(a: list[str], b: list[str]) -> tuple[int, list[str]]:
    """Word-level edit distance and the words of ``a`` that were not heard as such."""
    d = [[i + j if not (i and j) else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    missed, i, j = [], len(a), len(b)
    while i and j:
        if a[i - 1] == b[j - 1] and d[i][j] == d[i - 1][j - 1]:
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j - 1] + 1:
            missed.append(f"{a[i - 1]}>{b[j - 1]}")
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            missed.append(f"{a[i - 1]}>_")
            i -= 1
        else:
            j -= 1
    missed += [f"{w}>_" for w in a[:i]]
    return d[-1][-1], missed[::-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("chapters", nargs="*", default=["ch01", "ch02", "ch03"])
    ap.add_argument("--flag", type=float, default=0.15, help="word error rate that lists a sentence")
    ap.add_argument("--utmos", action="store_true")
    ap.add_argument("--model", default="mlx-community/whisper-large-v3-turbo")
    a = ap.parse_args()

    import mlx_whisper
    from lecture import SPEED, VOICE, speech

    mos = None
    if a.utmos:
        import librosa
        import soundfile as sf
        import torch

        predictor = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)

        def mos(path):
            wav, rate = sf.read(path)
            wav = librosa.resample(wav, orig_sr=rate, target_sr=16000)
            return float(predictor(torch.tensor(wav, dtype=torch.float32)[None], 16000).detach())

    rows, said, wrong = [], 0, 0
    for ch in a.chapters:
        for s in dict.fromkeys(narration(ch)):  # each distinct sentence once
            path, seconds = speech(s)
            heard = mlx_whisper.transcribe(str(path), path_or_hf_repo=a.model, language="en",
                                           condition_on_previous_text=False)["text"].strip()
            meant = words(say_as(s))
            n, missed = edits(meant, words(heard))
            wer = n / max(len(meant), 1)
            said, wrong = said + len(meant), wrong + n
            rows.append({"chapter": ch, "voice": VOICE, "speed": SPEED, "seconds": round(seconds, 2),
                         "wer": round(wer, 3), "utmos": round(mos(path), 3) if mos else "",
                         "missed": " ".join(missed), "text": s, "heard": heard})
            if wer > a.flag:
                print(f"{ch} wer {wer:.2f} | {s}\n    heard: {heard}\n    missed: {' '.join(missed)}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    flagged = sum(r["wer"] > a.flag for r in rows)
    line = f"{len(rows)} sentences, {said} words, WER {wrong / max(said, 1):.3f}, {flagged} above {a.flag}"
    if mos:
        line += f", UTMOS mean {sum(r['utmos'] for r in rows) / len(rows):.3f}"
    print(line, "->", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
