"""Lecture videos: each chapter script is well formed (rendering needs the optional video group)."""

import ast
import json
import re
from pathlib import Path

import pytest

VIDEOS = Path(__file__).resolve().parents[1] / "videos"
CHAPTERS = sorted(VIDEOS.glob("ch[0-9][0-9].py"))


@pytest.mark.parametrize("path", CHAPTERS, ids=lambda p: p.stem)
def test_lecture_scenes_are_ordered_and_narrated(path: Path):
    tree = ast.parse(path.read_text())
    scenes = [n for n in tree.body if isinstance(n, ast.ClassDef)
              and any(getattr(b, "id", "") == "Lecture" for b in n.bases)]
    names = [s.name for s in scenes]
    assert len(names) >= 5 and names == sorted(names), "scenes render in name order"
    for scene in scenes:
        says = [c for c in ast.walk(scene) if isinstance(c, ast.Call)
                and getattr(c.func, "attr", "") == "say"]
        assert says, f"{scene.name} has no narration"


@pytest.mark.parametrize("path", CHAPTERS, ids=lambda p: p.stem)
def test_real_data_keys_exist(path: Path):
    used = set(re.findall(r'DATA\["(\w+)"\]', path.read_text()))
    data_file = VIDEOS / "data" / f"{path.stem}.json"
    if used:
        assert used <= set(json.loads(data_file.read_text())), "run scripts/wiki_figures.py"
