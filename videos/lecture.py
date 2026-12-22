"""The engine for the repo's narrated, animated lectures, built on Manim.

Each chapter is a file ``videos/chNN.py`` holding a few ``Lecture`` scenes. Narration is spoken by
Kokoro, an open-weight voice model that runs locally. An animation starts when its clause is spoken:
put a ``{cue}`` in the text and pass the animation under that name. Equations are typeset by MathJax
(no LaTeX install needed), and named parts of an equation can be coloured or moved.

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
import re
import shutil
import subprocess
import tempfile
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
    Arc,
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    Line,
    NumberLine,
    Scene,
    SVGMobject,
    Text,
    Transform,
    ValueTracker,
    VGroup,
    VMobject,
    Write,
    config,
    linear,
)
from manim.animation.animation import prepare_animation
from manim.mobject.mobject import _AnimationBuilder
from speech_text import CAPTION_MAX, captions, say_as, sentences, split_cues

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("AFML_DATA", ROOT / "data")) / "cache"
VOICE = os.environ.get("AFML_VOICE", "af_heart")
SPEED = float(os.environ.get("AFML_VOICE_SPEED", "0.95"))
GAP = 0.22  # silence between two sentences of one passage, in seconds

# ---------------------------------------------------------------- colours, each with one meaning

BG = "#0F1821"
BLUE, TEAL, GREEN, YELLOW, GOLD, RED, ORANGE, PURPLE, GREY = (
    "#58A6FF", "#3CC9BB", "#74C97A", "#FFE066", "#F2B84B", "#FF5F5F", "#FF9142", "#A992F5", "#8C99A6")
MAROON = "#C55F73"
WHITE = "#EDF1F5"
GAIN = GREEN      # up, buy, profit-take, a bet that made money
LOSS = RED        # down, sell, stop-loss, a bet that lost. Nothing else is red
LIMIT = GOLD      # a threshold or barrier you chose, such as an expiry
ACTIVITY = BLUE   # the price path, and bars cut by activity (tick, volume, dollar)
CLOCK = PURPLE    # bars cut by the wall clock
NOISE = GREY      # simulations, placebos, anything that no longer counts
MODEL = TEAL      # a model or an estimate
WARN = ORANGE     # look-ahead, missing data, a mistake
MUTED = "#AAB6C2"  # table headers, axis labels, captions
config.background_color = BG
# Manim writes a temporary file next to every SVG it reads; scenes rendered side by side must not share it.
_PRIVATE = tempfile.TemporaryDirectory(prefix="afml-video-")
config.text_dir = _PRIVATE.name
FONT = "Helvetica Neue"
MIN_SIZE = 24     # smaller text is unreadable in a small player
MAX_WIDTH = 13.0  # the frame is 14.2 units wide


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


# ---------------------------------------------------------------- speech

@cache
def _voice():
    from kokoro_onnx import Kokoro

    models = CACHE / "models"
    return Kokoro(str(models / "kokoro-v1.0.onnx"), str(models / "voices-v1.0.bin"))


@cache
def _tokenizer():
    from kokoro_onnx.tokenizer import Tokenizer

    return Tokenizer()


def speech(text: str) -> tuple[Path, float]:
    """Speak ``text`` to a cached WAV file; return the file and its length in seconds."""
    import soundfile as sf

    spoken = say_as(text)
    key = hashlib.sha1(f"{VOICE}|{SPEED}|{spoken}".encode()).hexdigest()[:16]
    path = CACHE / "tts" / f"{key}.wav"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        audio, rate = _voice().create(spoken, voice=VOICE, speed=SPEED, lang="en-us")
        part = path.with_suffix(f".{os.getpid()}.wav")  # several scenes render at once
        sf.write(part, audio, rate)
        part.replace(path)
    return path, sf.info(path).duration


def quietest(audio: np.ndarray, rate: int, guess: float, window: float) -> float:
    """The time within ``window`` seconds of ``guess`` where the voice pauses, or ``guess``."""
    step = int(0.02 * rate)
    n = len(audio) // step
    if n < 5:
        return guess
    loud = np.sqrt((audio[:n * step].reshape(n, step) ** 2).mean(axis=1))
    loud = np.convolve(loud, np.ones(5) / 5, "same") / (loud.max() + 1e-9)  # over 0.1 s
    t = (np.arange(n) + 0.5) * 0.02
    near = np.abs(t - guess) <= window
    if not near.any():
        return guess
    cost = np.where(near, loud + 0.15 * np.abs(t - guess) / window, np.inf)
    return float(t[int(np.argmin(cost))])


def moment(sentence: str, at: int) -> float:
    """When, in the spoken ``sentence``, the voice reaches character ``at``.

    The guess is the share of phonemes before that point; a pause close by then fixes it.
    """
    import soundfile as sf

    path, seconds = speech(sentence)
    before = sentence[:at].strip()
    if not before:
        return 0.0
    if not sentence[at:].strip():
        return seconds
    ph = _tokenizer().phonemize
    share = len(ph(say_as(before), "en-us")) / max(len(ph(say_as(sentence), "en-us")), 1)
    audio, rate = sf.read(path)
    guess = min(share, 1.0) * seconds
    return quietest(audio, rate, guess, 0.45 if before[-1] in ",;:" else 0.12)


# ---------------------------------------------------------------- text and formulas

class Label(Text):
    """A line of text that knows its baseline. Make one with ``T``."""

    def __init__(self, text: str, size: float, color: str, weight: str, **kw):
        super().__init__(text, font=FONT, font_size=size, color=color, weight=weight, **kw)
        self.words = text
        self.sink = _sink(text, weight)

    @property
    def baseline(self) -> float:
        return self.get_bottom()[1] + self.sink * self.height


@cache
def _sink(text: str, weight: str) -> float:
    """How far ``text`` reaches below its baseline, as a share of its height."""
    if "\n" in text or not text.strip():
        return 0.0
    m = Text("x" + text, font=FONT, font_size=48, weight=weight)
    ink = VGroup(*m.submobjects[1:])
    return (m.submobjects[0].get_bottom()[1] - ink.get_bottom()[1]) / ink.height if ink.height else 0.0


def T(text: str, size: float = 30, color: str = WHITE, weight: str = "NORMAL", **kw) -> Label:  # noqa: N802
    """Plain text, never below ``MIN_SIZE``."""
    return Label(text, max(size, MIN_SIZE), color, weight, **kw)


def fit(m, width: float = MAX_WIDTH):
    """Shrink ``m`` to ``width`` if it is wider; never enlarge it."""
    if m.width > width:
        m.scale_to_fit_width(width)
    return m


@cache
def _tex_svg(latex: str) -> Path:
    path = CACHE / "tex" / (hashlib.sha1(latex.encode()).hexdigest()[:16] + ".svg")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        node = CACHE / "node" / "node_modules"
        svg = subprocess.run(["node", str(Path(__file__).with_name("mathjax.js")), latex],
                             env={**os.environ, "NODE_PATH": str(node)}, check=True,
                             capture_output=True, text=True).stdout
        part = path.with_suffix(f".{os.getpid()}.svg")
        part.write_text(svg.replace("currentColor", "#FFFFFF"))
        part.replace(path)
    mine = Path(_PRIVATE.name) / path.name
    if not mine.exists():
        shutil.copyfile(path, mine)
    return mine


class Formula(SVGMobject):
    """Maths typeset by MathJax. Make one with ``Math``."""

    def __init__(self, latex: str, color: str, scale: float):
        super().__init__(str(_tex_svg(latex)), height=None, width=None, stroke_width=0)
        self.words = latex
        self.set_fill(color, 1).scale(EM * scale / 1000 / _svg_unit()).move_to([0, 0, 0])

    def part(self, name: str) -> VGroup:
        r"""The glyphs written as ``\cssId{name}{...}``. ``name`` also finds name1, name2, ..."""
        found = [g for key, g in self.id_to_vgroup_dict.items() if re.fullmatch(re.escape(name) + r"\d*", key)]
        if not found:
            raise KeyError(f"no \\cssId{{{name}}} in this formula")
        return found[0] if len(found) == 1 else VGroup(*found)

    def paint(self, **colors: str) -> Formula:
        """Colour named parts now: ``eq.paint(u=GAIN, d=LOSS)``."""
        for name, color in colors.items():
            self.part(name).set_color(color)
        return self

    def light(self, name: str, color: str = YELLOW, run_time: float = 0.5):
        """Animate a named part to ``color``."""
        return self.part(name).animate(run_time=run_time).set_color(color)

    def grow(self, name: str, source, run_time: float = 1.2) -> Transform:
        """Fly a copy of ``source`` (a piece of the picture) onto a named part of a formula on screen."""
        return Transform(source.copy(), self.part(name).copy(), run_time=run_time, remover=True)


EM = 0.52  # height of one em of maths at scale 1, in scene units


@cache
def _svg_unit() -> float:
    """Scene units per MathJax unit as Manim loads them (the same for every formula)."""
    svg = _tex_svg(r"\rule{1em}{1em}")
    return SVGMobject(str(svg), height=None, width=None).width / 1000


def Math(latex: str, color: str = WHITE, scale: float = 1.0) -> Formula:  # noqa: N802
    r"""Display maths. The same ``scale`` gives the same letter size in every formula."""
    return Formula(latex, color, scale)


Tex = Math  # the older name; ``from manim import *`` would replace it, so prefer Math


def bullets(*lines: str, size: float = 28, color: str = WHITE, gap: float = 0.32) -> VGroup:
    rows = [T("•  " + line, size, color) for line in lines]
    return fit(VGroup(*rows).arrange(DOWN, aligned_edge=LEFT, buff=gap))


_NUMERIC = re.compile(r"[+−\-±]?[$]?[\d.,]+\s*(%|k|M)?")


def table(rows: list[list[str]], size: float = 24, colors: dict | None = None,
          col_gap: float = 0.55, row_gap: float = 0.3) -> VGroup:
    """A borderless table; the first row is the header. ``colors[(r, c)]`` colours one cell.

    Rows share a baseline. Columns of numbers align right, all others left.
    """
    colors = colors or {}
    cells = [[T(c or " ", size, colors.get((r, i), MUTED if r == 0 else WHITE)) for i, c in enumerate(row)]
             for r, row in enumerate(rows)]
    n = len(rows[0])
    widths = [max(row[c].width for row in cells) for c in range(n)]
    right = [all(_NUMERIC.fullmatch(row[c].strip()) for row in rows[1:]) for c in range(n)]
    step = T("Hg", size).height + row_gap
    for r, row in enumerate(cells):
        x = 0.0
        for c, m in enumerate(row):
            if m.width:
                m.shift([x + (widths[c] - m.width if right[c] else 0) - m.get_left()[0], -r * step - m.baseline, 0])
            x += widths[c] + col_gap
    return fit(VGroup(*[VGroup(*row) for row in cells]).move_to([0, 0, 0]))


class Readout(VGroup):
    """A live number: ``label value``, where only the value is redrawn, and only when it changes.

    ``value`` is a ValueTracker or a function without arguments; ``fmt`` a format string or a function.
    It is plain text, so no LaTeX is needed. ``color`` may also be a function of the value.
    """

    def __init__(self, label: str, value, fmt="{:.2f}", color=WHITE, size: float = 30, gap: float = 0.2):
        self.read = value.get_value if isinstance(value, ValueTracker) else value
        self.fmt = fmt if callable(fmt) else fmt.format
        self.tint, self.size_, self.gap = color, size, gap
        self.shown = None
        self.label = T(label, size, MUTED) if label else None
        super().__init__(*([self.label] if label else []), VGroup())
        self.where = Dot(radius=0.001).set_opacity(0)  # holds the value's left end on the baseline
        if self.label:
            self.where.move_to([self.label.get_right()[0] + gap, self.label.baseline, 0])
        self.add(self.where)
        self.ramp = 1.0  # below 1 while fading in
        self.refresh()
        # an animation updates copies of what it moves; only the original follows the value
        self.add_updater(lambda m, dt: self.tick(dt) if m is self else None)

    def tick(self, dt: float) -> None:
        if self.ramp < 1:
            self.ramp = min(1.0, self.ramp + dt / 0.5)
            self.shown = None
            if self.label:
                self.label.set_opacity(self.ramp)
        self.refresh()

    def refresh(self) -> None:
        v = self.read()
        text = self.fmt(v).replace("-", "−")
        if text == self.shown:
            return
        self.shown = text
        new = T(text, self.size_, self.tint(v) if callable(self.tint) else self.tint)
        x, y, _ = self.where.get_center()
        new.shift([x - new.get_left()[0], y - new.baseline, 0]).set_opacity(self.ramp)
        at = 1 if self.label else 0
        for old in self.submobjects[at].get_family():
            old.clear_points()  # a running animation still draws the glyphs it started with
        self.submobjects[at] = new


def readout(label: str, value, fmt="{:.2f}", color=WHITE, size: float = 30) -> Readout:
    return Readout(label, value, fmt, color, size)


# ---------------------------------------------------------------- charts

class Chart(VGroup):
    """A plot frame with labelled axes. Make one with ``axes``, and show it with ``FadeIn``."""

    def __init__(self, x, y, x_label, y_label, width, height, x_ticks, y_ticks, x_fmt, y_fmt, log_y, grid):
        super().__init__()
        self.x0, self.x1, self.y0, self.y1, self.log_y = x[0], x[1], y[0], y[1], log_y
        w, h = width, height
        self.xaxis = Line([0, 0, 0], [w, 0, 0], color=GREY, stroke_width=2)
        self.yaxis = Line([0, 0, 0], [0, h, 0], color=GREY, stroke_width=2)
        self.add(self.xaxis, self.yaxis)
        self.ticks = VGroup()
        for v, s in _ticks(x, x_ticks, x_fmt):
            p = self.c2p(v, self.y0)
            t = T(s, 24, MUTED)
            t.shift([p[0] - t.get_center()[0], -0.42 - t.baseline, 0])
            self.ticks.add(Line(p, p + DOWN * 0.08, color=GREY, stroke_width=2), t)
        wide = 0.0
        for v, s in _ticks(y, y_ticks, y_fmt):
            p = self.c2p(self.x0, v)
            t = T(s, 24, MUTED).move_to(p).align_to([-0.16, 0, 0], RIGHT)
            wide = max(wide, t.width)
            self.ticks.add(Line(p, p + LEFT * 0.08, color=GREY, stroke_width=2), t)
            if grid:
                self.ticks.add(Line(p, p + RIGHT * w, color=GREY, stroke_width=1, stroke_opacity=0.25))
        self.x_label = T(x_label, 24, MUTED)
        self.x_label.move_to([w / 2, -0.62 - self.x_label.height / 2, 0])
        self.y_label = T(y_label, 24, MUTED)
        self.y_label.move_to([0, h + 0.3, 0]).align_to([-wide - 0.16, 0, 0], LEFT)
        self.add(self.ticks, self.x_label, self.y_label)
        self.move_to([0, 0, 0])

    def c2p(self, x: float, y: float) -> np.ndarray:
        """The point of the picture at data values ``(x, y)``; follows any shift or scale."""
        o, r = self.xaxis.get_start(), self.xaxis.get_end()
        u = self.yaxis.get_end()
        if self.log_y:
            v = (np.log(y) - np.log(self.y0)) / (np.log(self.y1) - np.log(self.y0))
        else:
            v = (y - self.y0) / (self.y1 - self.y0)
        return o + (x - self.x0) / (self.x1 - self.x0) * (r - o) + v * (u - o)

    def line(self, xs, ys, color=ACTIVITY, width: float = 4, **kw) -> VMobject:
        """A line through the points; ``None`` or NaN breaks it, so missing data shows as a gap."""
        m = VMobject(stroke_color=color, stroke_width=width, **kw)
        pen = False
        for x, y in zip(xs, ys, strict=True):
            if y is None or not np.isfinite(y):
                pen = False
                continue
            (m.add_line_to if pen else m.start_new_path)(self.c2p(x, y))
            pen = True
        return m

    def hline(self, y: float, color=LIMIT, dashed: bool = True, x0=None, x1=None, width: float = 3):
        ends = (self.c2p(self.x0 if x0 is None else x0, y), self.c2p(self.x1 if x1 is None else x1, y))
        return (SteadyDashes if dashed else Line)(*ends, color=color, stroke_width=width)

    def vline(self, x: float, color=LIMIT, dashed: bool = True, y0=None, y1=None, width: float = 3):
        ends = (self.c2p(x, self.y0 if y0 is None else y0), self.c2p(x, self.y1 if y1 is None else y1))
        return (SteadyDashes if dashed else Line)(*ends, color=color, stroke_width=width)

    def dot(self, x: float, y: float, color=WHITE, radius: float = 0.08) -> Dot:
        return Dot(self.c2p(x, y), color=color, radius=radius)


class SteadyDashes(DashedLine):
    """A dashed line whose dash count ignores rounding noise in its length.

    Lines redrawn on every frame must keep the same number of dashes, or a fade over them crashes.
    """

    def _calculate_num_dashes(self) -> int:
        return max(2, int(np.ceil(round(self.get_length() / self.dash_length * self.dashed_ratio, 6))))


def _ticks(span, given, fmt):
    if isinstance(given, dict):
        return list(given.items())
    if given is None:
        lo, hi, step = span
        given = np.arange(lo, hi + step * 1e-6, step)
    f = fmt if callable(fmt) else fmt.format
    return [(v, f(v).replace("-", "−")) for v in given]


def axes(*, x, y, x_label: str, y_label: str, width: float = 9, height: float = 4, x_ticks=None,
         y_ticks=None, x_fmt="{:g}", y_fmt="{:g}", log_y: bool = False, grid: bool = False) -> Chart:
    """Axes that insist on labels. Put the unit in the label: ``y_label="return, %"``.

    ``x`` and ``y`` are (low, high, step). Ticks can also be a list, or a dict {value: "text"}.
    """
    for name, text in (("x_label", x_label), ("y_label", y_label)):
        if not text or not text.strip():
            raise ValueError(f"{name} is empty: say what the axis shows, with its unit")
    return Chart(x, y, x_label, y_label, width, height, x_ticks, y_ticks, x_fmt, y_fmt, log_y, grid)


# ---------------------------------------------------------------- the scene

def _ready(anim):
    """Build an ``.animate`` chain from how its object looks now, not when the line was written.

    Manim keeps one target per object, so two cues that both animate it would otherwise share the last one.
    """
    if isinstance(anim, _AnimationBuilder) and anim.overridden_animation is None:
        target = anim.mobject.generate_target()
        for step in anim.methods:
            getattr(target, step.method.__name__)(*step.args, **step.kwargs)
    return prepare_animation(anim)


class Lecture(Scene):
    """A scene whose animations follow its narration.

        self.say("Widen both barriers, {wide} and the first touch comes later.",
                 FadeIn(chart),                                       # starts with the passage
                 wide=up.animate(run_time=2).set_value(2.4))          # starts when the voice gets there

    A cue may hold one animation or a list. Each keeps its own ``run_time``, cut short if the next
    cue comes first. The next passage starts when both the voice and the animations are done.
    """

    chapter = ""

    def say(self, text: str, *animations, lag: float | None = None, run: float | None = None,
            pause: float = 0.35, **cues) -> None:
        plain, marks = split_cues(text)
        names = [name for name, _ in marks]
        if sorted(names) != sorted(cues):
            raise ValueError(f"cues in the text {names} do not match those given {list(cues)}")
        start, clock, stamps = self.renderer.time, 0.0, []
        for s0, sentence in sentences(plain):
            path, seconds = speech(sentence)
            self.add_sound(str(path), time_offset=clock)
            s1 = s0 + len(sentence)
            stamps += [(name, clock + moment(sentence, at - s0)) for name, at in marks
                       if s0 <= at < s1 or (at == s1 and at == len(plain))]
            pieces = captions(sentence)
            edges = [moment(sentence, a) for a, _ in pieces] + [seconds]
            for (_, words), a, b in zip(pieces, edges, edges[1:], strict=False):
                self.add_subcaption(words, duration=max(b - a - 0.02, 0.2), offset=clock + a)
            clock += seconds + GAP
        clock -= GAP

        beats = [(0.0, self._opening(animations, lag, run, clock))] if animations else []
        beats += [(t, cues[name]) for name, t in stamps]
        for i, (t, anims) in enumerate(beats):
            self._until(start + t)
            anims = [_ready(a) for a in (anims if isinstance(anims, (list, tuple)) else [anims])]
            for a in anims:  # a readout keeps counting while it fades in
                if isinstance(a, FadeIn) and isinstance(a.mobject, Readout):
                    a.mobject.ramp = 0.0
                    self.add(a.mobject)
            anims = [a for a in anims if not (isinstance(a, FadeIn) and isinstance(a.mobject, Readout))]
            if not anims:
                continue
            room = (start + beats[i + 1][0] - self.renderer.time) if i + 1 < len(beats) else np.inf
            longest = max(a.run_time for a in anims)
            if longest > room:
                for a in anims:
                    a.run_time *= max(room, 0.25) / longest
            self.play(*anims)
        self._until(start + clock + pause)
        self._inspect(plain)

    def _opening(self, animations, lag, run, seconds) -> list:
        """Animations without a cue: titles and formulas are quick, staged groups follow the voice."""
        anims = [prepare_animation(a) for a in animations]
        if lag is not None or run is not None:
            return [AnimationGroup(*anims, lag_ratio=lag or 0, run_time=min(run or seconds, seconds))]
        for a in anims:
            if getattr(a.mobject, "is_title", False):
                a.run_time = 0.6
            elif isinstance(a, Write):
                a.run_time = min(a.run_time, 2.0)
            elif isinstance(a, (FadeIn, Create)) and a.lag_ratio > 0 and a.run_time == 1.0 and len(a.mobject) > 1:
                a.run_time = max(seconds - 0.3, 0.6)  # rows that appear as they are read out
        return anims

    def _until(self, t: float) -> None:
        left = t - self.renderer.time
        if left >= 1 / config.frame_rate:
            self.wait(left)

    def _inspect(self, words: str) -> None:
        """Log text that is too small, off the frame, or on top of other text."""
        seen = [m for top in self.mobjects for m in top.get_family()
                if isinstance(m, (Label, Formula)) and m.width
                and max((g.get_fill_opacity() for g in m.family_members_with_points()), default=0) > 0.15]
        flaws = []
        for i, m in enumerate(seen):
            if isinstance(m, Label) and m.font_size < MIN_SIZE - 0.6:
                flaws.append(f"size {m.font_size:.0f}: {m.words!r}")
            if abs(m.get_center()[0]) + m.width / 2 > 6.95 or abs(m.get_center()[1]) + m.height / 2 > 3.9:
                flaws.append(f"near the edge: {m.words!r}")
            for o in seen[i + 1:]:
                if (abs(m.get_center()[0] - o.get_center()[0]) < (m.width + o.width) / 2 - 0.03
                        and abs(m.get_center()[1] - o.get_center()[1]) < (m.height + o.height) / 2 - 0.03):
                    flaws.append(f"overlap: {m.words!r} and {o.words!r}")
        for f in flaws:
            print(f"LAYOUT {type(self).__name__} {self.renderer.time:.1f}s {f} | {words[:50]}", flush=True)

    def title(self, text: str, kicker: str = "") -> VGroup:
        head = fit(T(text, 38, WHITE, weight="BOLD"))
        if kicker:
            k = T(kicker, 24, BLUE).next_to(head, UP, buff=0.14).align_to(head, LEFT)
            head = VGroup(k, head)
        head.is_title = True
        return head.to_corner(UP + LEFT, buff=0.4)

    def retitle(self, old, text: str, kicker: str = "") -> Transform:
        """Animate one title into the next while the picture stays."""
        return Transform(old, self.title(text, kicker), run_time=0.6)

    def countdown(self, seconds: float = 5, at=(6.3, -3.2, 0)) -> None:
        """A ring that empties while the viewer thinks."""
        left = ValueTracker(1.0)
        ring = Arc(radius=0.35, start_angle=np.pi / 2, angle=-2 * np.pi, color=LIMIT, stroke_width=7).move_to(at)
        ring.add_updater(lambda m: m.become(Arc(radius=0.35, start_angle=np.pi / 2, color=LIMIT, stroke_width=7,
                                                angle=-2 * np.pi * max(left.get_value(), 1e-3), arc_center=at)))
        self.add(ring)
        self.play(left.animate(run_time=seconds, rate_func=linear).set_value(0))
        self.remove(ring)

    def clear_all(self, keep=(), run: float = 0.6) -> None:
        """Fade everything out except ``keep``."""
        gone = [m for m in self.mobjects if not any(m is k for k in keep)]
        for m in gone:
            m.clear_updaters()
        shown = [m for m in gone if not isinstance(m, ValueTracker)]
        if shown:
            self.play(*[FadeOut(m) for m in shown], run_time=run)


__all__ = [n for n in dir() if not n.startswith("_")] + [
    "CAPTION_MAX", "DOWN", "LEFT", "RIGHT", "UP", "UR", "Create", "FadeIn", "FadeOut", "Write", "np"]
