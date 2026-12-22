"""Narrated, animated lectures in the style of 3Blue1Brown, built with Manim.

Each chapter is a file ``videos/chNN.py`` holding a few ``Lecture`` scenes. Narration is spoken by
Kokoro, an open-weight voice model that runs locally, and each sentence is timed so that the
animation and the voice end together. Equations are typeset by MathJax (no LaTeX install needed).

    uv run --group video python videos/render.py ch02           # render, join, add subtitles
    uv run --group video python videos/render.py ch02 -q l      # fast low-quality preview

One-off setup (both go under data/cache, which git ignores):
    npm install --prefix data/cache/node mathjax-full@3
    curl -LO .../kokoro-onnx/releases/download/model-files-v1.0/{kokoro-v1.0.onnx,voices-v1.0.bin}
      into data/cache/models
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from functools import cache
from pathlib import Path

import numpy as np
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    UR,
    AnimationGroup,
    Create,
    FadeIn,
    FadeOut,
    NumberLine,
    Scene,
    SVGMobject,
    Text,
    VGroup,
    Write,
    config,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("AFML_DATA", ROOT / "data")) / "cache"
VOICE = os.environ.get("AFML_VOICE", "af_heart")
SPEED = float(os.environ.get("AFML_VOICE_SPEED", "0.95"))

# colours close to 3Blue1Brown's
BG = "#0e1117"
BLUE, TEAL, GREEN, YELLOW, GOLD, RED, MAROON, PURPLE, GREY = (
    "#58C4DD", "#5CD0B3", "#83C167", "#FFFF00", "#F0AC5F", "#FC6255", "#C55F73", "#9A72AC", "#888888")
WHITE = "#ECECEC"
config.background_color = BG
FONT = "Helvetica Neue"


class _Number(Text):
    """Axis numbers as plain text, so that Manim never calls LaTeX."""

    def __init__(self, text: str = "", **kw):
        kw.pop("tex_environment", None)
        kw.pop("tex_template", None)
        super().__init__(str(text).replace("-", "−"), font=FONT, **kw)


_number_line_init = NumberLine.__init__


def _plain_numbers(self, *args, label_constructor=_Number, **kw):
    _number_line_init(self, *args, label_constructor=label_constructor, **kw)


NumberLine.__init__ = _plain_numbers


@cache
def _voice():
    from kokoro_onnx import Kokoro

    models = CACHE / "models"
    return Kokoro(str(models / "kokoro-v1.0.onnx"), str(models / "voices-v1.0.bin"))


def speech(text: str) -> tuple[Path, float]:
    """Speak ``text`` to a cached WAV file; return the file and its length in seconds."""
    import soundfile as sf

    key = hashlib.sha1(f"{VOICE}|{SPEED}|{text}".encode()).hexdigest()[:16]
    path = CACHE / "tts" / f"{key}.wav"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        audio, rate = _voice().create(say_as(text), voice=VOICE, speed=SPEED, lang="en-us")
        sf.write(path, audio, rate)
    return path, sf.info(path).duration


def say_as(text: str) -> str:
    """Spell out the symbols a voice model would otherwise misread."""
    for a, b in (("%", " percent"), ("≈", "about"), ("×", "times"), ("−", "minus "), ("$", "")):
        text = text.replace(a, b)
    return text


@cache
def _tex_svg(latex: str) -> Path:
    path = CACHE / "tex" / (hashlib.sha1(latex.encode()).hexdigest()[:16] + ".svg")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        node = CACHE / "node" / "node_modules"
        svg = subprocess.run(["node", str(Path(__file__).with_name("mathjax.js")), latex],
                             env={**os.environ, "NODE_PATH": str(node)}, check=True,
                             capture_output=True, text=True).stdout
        path.write_text(svg.replace("currentColor", "#FFFFFF"))
    return path


def Tex(latex: str, color: str = WHITE, scale: float = 1.0) -> SVGMobject:  # noqa: N802
    """Display maths typeset by MathJax, as a Manim object whose height follows the formula."""
    svg = _tex_svg(latex)
    ex = float(svg.read_text().split('height="')[1].split("ex")[0])
    m = SVGMobject(str(svg), stroke_width=0).set_fill(color, 1)
    return m.scale_to_fit_height(0.2 * ex * scale)


MAX_WIDTH = 13.0  # the frame is 14.2 units wide


def fit(m, width: float = MAX_WIDTH):
    """Shrink ``m`` to ``width`` if it is wider; never enlarge it."""
    if m.width > width:
        m.scale_to_fit_width(width)
    return m


def T(text: str, size: float = 30, color: str = WHITE, weight: str = "NORMAL", **kw) -> Text:  # noqa: N802
    return Text(text, font=FONT, font_size=size, color=color, weight=weight, **kw)


def bullets(*lines: str, size: float = 28, color: str = WHITE, gap: float = 0.32) -> VGroup:
    rows = [T("•  " + line, size, color) for line in lines]
    return fit(VGroup(*rows).arrange(DOWN, aligned_edge=LEFT, buff=gap))


def table(rows: list[list[str]], size: float = 24, colors: dict | None = None,
          col_gap: float = 0.55, row_gap: float = 0.22) -> VGroup:
    """A borderless table; the first row is the header. ``colors[(r, c)]`` colours one cell."""
    colors = colors or {}
    cells = [[T(c, size, colors.get((r, i), GOLD if r == 0 else WHITE)) for i, c in enumerate(row)]
             for r, row in enumerate(rows)]
    widths = [max(cells[r][c].width for r in range(len(rows))) for c in range(len(rows[0]))]
    height = max(m.height for row in cells for m in row)
    y = 0.0
    for row in cells:
        x = 0.0
        for c, m in enumerate(row):
            m.move_to([x + widths[c] / 2, y, 0])
            x += widths[c] + col_gap
        y -= height + row_gap
    g = VGroup(*[VGroup(*row) for row in cells])
    return fit(g.move_to([0, 0, 0]))


class Lecture(Scene):
    """A scene whose animations follow its narration.

    ``self.say(text, *animations)`` speaks one passage and plays the animations during it,
    stretched or followed by a pause so that the next passage starts when the voice stops.
    """

    chapter = ""

    def say(self, text: str, *animations, lag: float = 0.0, run: float | None = None) -> None:
        path, seconds = speech(text)
        self.add_sound(str(path))
        self.add_subcaption(text, duration=seconds)
        if animations:
            run = min(run or max(seconds - 0.3, 0.5), max(seconds - 0.2, 0.3))
            self.play(AnimationGroup(*animations, lag_ratio=lag), run_time=run)
            seconds -= run
        if seconds > 0.02:
            self.wait(seconds)
        self.wait(0.25)

    def title(self, text: str, kicker: str = "") -> VGroup:
        head = fit(T(text, 38, WHITE, weight="BOLD"))
        if kicker:
            k = T(kicker.upper(), 18, BLUE).next_to(head, UP, buff=0.12).align_to(head, LEFT)
            head = VGroup(k, head)
        return head.to_corner(UP + LEFT, buff=0.5)

    def clear_all(self, run: float = 0.6) -> None:
        if self.mobjects:
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=run)


__all__ = [n for n in dir() if not n.startswith("_")] + [
    "DOWN", "LEFT", "RIGHT", "UP", "UR", "Create", "FadeIn", "FadeOut", "Write", "np"]
