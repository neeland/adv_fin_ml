"""Lecture videos: each chapter script is well formed (rendering needs the optional video group)."""

import ast
import json
import re
import sys
from pathlib import Path

import pytest

VIDEOS = Path(__file__).resolve().parents[1] / "videos"
sys.path.insert(0, str(VIDEOS))
from speech_text import CAPTION_MAX, captions, say_as, sentences, shown, split_cues  # noqa: E402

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


@pytest.mark.parametrize("path", CHAPTERS, ids=lambda p: p.stem)
def test_cues_match_their_animations(path: Path):
    for call in ast.walk(ast.parse(path.read_text())):
        if not (isinstance(call, ast.Call) and getattr(call.func, "attr", "") == "say"):
            continue
        text = call.args[0]
        pieces = text.values if isinstance(text, ast.JoinedStr) else [text]
        words = "".join(p.value for p in pieces if isinstance(p, ast.Constant))
        given = {k.arg for k in call.keywords} - {"lag", "run", "pause", None}
        assert {name for name, _ in split_cues(words)[1]} == given, f"line {call.lineno}"


def test_cues_are_taken_out_and_located():
    plain, marks = split_cues("Widen it, {wide} and wait. {next} Then stop.")
    assert plain == "Widen it, and wait. Then stop."
    assert [(name, plain[at:at + 4]) for name, at in marks] == [("wide", "and "), ("next", "Then")]


def test_subtitles_are_short_and_complete():
    text = ("Take a trade that falls by 2.5 percent, recovers over the next few bars, and then "
            "ends one percent up, so that a label which only looks at the end calls it a win. "
            "It never was.")
    parts = [c for _, s in sentences(text) for c in captions(s)]
    assert len(sentences(text)) == 2
    assert all(len(c) <= CAPTION_MAX + 1 and c.count("\n") <= 1 for _, c in parts)
    assert " ".join(c.replace("\n", " ") for _, c in parts) == text


@pytest.mark.parametrize("written, spoken", [
    ("b over a plus b", "b over eh plus b"),
    ("Take a walk.", "Take a walk."),
    ("a times b", "eh times b"),
    ("notebook two a.", "notebook two eh."),
    ("every k-th row", "every kayth row"),
    ("61.5% of $53", "61.5 percent of 53 dollars"),
    ("Set [[h|aitch]] first", "Set aitch first"),
])
def test_pronunciation_leaves_subtitles_alone(written, spoken):
    assert say_as(written) == spoken
    assert "|" not in shown(written) and "eh" not in shown(written)


def test_axes_need_labels_and_text_knows_its_baseline(tmp_path):
    manim = pytest.importorskip("manim")
    import lecture

    manim.config.media_dir = str(tmp_path)

    with pytest.raises(ValueError, match="y_label"):
        lecture.axes(x=(0, 1, 1), y=(0, 1, 1), x_label="bars", y_label="")
    chart = lecture.axes(x=(0, 20, 5), y=(-2, 2, 1), x_label="bars", y_label="return, %")
    before = chart.c2p(10, 0)
    assert abs(chart.scale(0.5).shift([1, 0, 0]).c2p(10, 0) - before - [1, 0, 0]).max() < 1
    assert len(chart.line([0, 1, 2, 3], [0, 1, None, 1]).get_subpaths()) >= 1
    assert abs(lecture.T("trades").baseline - lecture.T("trades").get_bottom()[1]) < 0.02
    assert lecture.T("gap").baseline > lecture.T("gap").get_bottom()[1] + 0.02
    assert lecture.T("small", 12).font_size >= lecture.MIN_SIZE - 0.1


def test_ch03_numbers_from_the_notebook_match_the_text():
    code = (VIDEOS / "ch03.py").read_text()
    wide = ast.literal_eval(re.search(r"^WIDE = (\{.*?\})", code, re.M).group(1))
    text = (VIDEOS.parent / "wiki" / "afml" / "chapters" / "ch03.md").read_text()
    row = next(line for line in text.splitlines() if "sqrt{20} \\approx 4.5" in line)
    for piece in (f"{wide['auc']}", f"{wide['gain']} points", f"{wide['match']} of {wide['of']}"):
        assert piece in row


def test_a_live_number_leaves_no_ghost_and_its_copies_stand_still():
    pytest.importorskip("manim")
    import lecture

    box = [1.0]
    live = lecture.readout("value", lambda: box[0], "{:.0f}")
    old, twin = live.submobjects[1], live.copy()
    box[0] = 1234.0
    live.update(0.1)
    twin.update(0.1)
    assert live.shown == "1234" and twin.shown == "1"
    assert not old.family_members_with_points()


def test_two_cues_can_move_the_same_object():
    manim = pytest.importorskip("manim")
    import lecture

    level = manim.ValueTracker(0)
    first, second = level.animate.set_value(1), level.animate.set_value(5)
    for builder, end in ((first, 1), (second, 5)):
        anim = lecture._ready(builder)
        anim.begin()
        anim.finish()
        assert level.get_value() == end


def test_dash_count_ignores_rounding_noise():
    manim = pytest.importorskip("manim")
    import lecture

    length = 45 * manim.DEFAULT_DASH_LENGTH / 0.5  # exactly 45 dashes
    counts = {len(lecture.SteadyDashes([0, 0, 0], [length + e, 0, 0]).submobjects)
              for e in (-1e-12, 0, 1e-12)}
    assert counts == {45}


def test_ch01_real_audit_numbers_match_the_data():
    data = json.loads((VIDEOS / "data" / "ch01.json").read_text())
    assert data["raw_rows"] == 9_662_943 and data["hours"] == 744
    assert data["missing_days"] == ["2022-10-29"] and len(data["missing_hours"]) == 24
    assert abs(data["shared_ms"] - 0.2373) < 0.001
    assert abs(data["tick_acc_moved"] - 0.9527) < 0.001
    assert abs(data["tick_acc_flat"] - 0.7324) < 0.001
    code = (VIDEOS / "ch01.py").read_text()
    for piece in ("9,662,943", "29 Oct", "23.7%", "95.3%", "73.2%"):
        assert piece in code


def test_narration_spells_symbols_and_acronyms_naturally():
    assert say_as("PSR 0.965 → DSR 0.015 · PBO 0.42") == "P S R 0.965 to D S R 0.015, P B O 0.42"
    assert "min T R L" in say_as("MinTRL and MinBTL") and "M C P" in say_as("over MCP")
    assert "verify claim" in say_as("verify_claim") and "zero point one" in say_as("vcp-0.1")
    assert "rand 27.8" in say_as("R27.8 billion")
