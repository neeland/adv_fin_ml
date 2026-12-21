"""The full chapter texts: every code block runs, and every chart and slide is well formed."""

import re
from pathlib import Path

import build_wiki
import pytest

TEXTS = sorted(build_wiki.CHAPTERS.glob("ch*.md"))


@pytest.mark.parametrize("path", TEXTS, ids=lambda p: p.stem)
def test_worked_examples_run_and_their_asserts_hold(path: Path):
    blocks = re.findall(r"(?ms)^```python\n(.*?)^```", path.read_text())
    assert blocks and all("assert" in b for b in blocks)
    for block in blocks:
        exec(compile(block, path.name, "exec"), {})


@pytest.mark.parametrize("path", TEXTS, ids=lambda p: p.stem)
def test_slides_have_a_title_and_charts_exist(path: Path):
    slides = re.split(r"(?m)^---$", path.read_text())
    assert len(slides) >= 20, "a chapter text should be able to replace the book chapter"
    assert all(s.strip().startswith("## ") for s in slides)
    for name in re.findall(r"\]\(\.\./html/img/([^)]+)\)", path.read_text()):
        assert (build_wiki.HTML_DIR / "img" / name).exists(), name


def test_chapter_text_replaces_the_summary_slides():
    decks = {slug: md for slug, _, md in build_wiki.build_decks()[0]}
    for path in TEXTS:
        deck = next(md for slug, md in decks.items() if slug.startswith(path.stem + "-"))
        assert "Core Theory & Equations" not in deck and "Exercises & Primary Resources" in deck


def test_bullets_are_not_hidden_until_clicked():
    for slug, _, md in build_wiki.build_decks()[0]:
        assert not re.search(r"(?m)^ *\* ", md), f"{slug}: Marp reveals * bullets one at a time"
