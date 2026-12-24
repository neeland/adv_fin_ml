"""Chapter 3 · Labeling: the video lecture.

Follows ``wiki/afml/chapters/ch03.md``. A few objects carry it: one real price path between barriers
that move, random walks between the same barriers, and a gate that lets bets through. Every measured
number is read from ``videos/data/ch03.json`` (written by ``scripts/wiki_figures.py ch03``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from lecture import (
    ACTIVITY,
    BLUE,
    CLOCK,
    GAIN,
    GREY,
    LIMIT,
    LOSS,
    MODEL,
    MUTED,
    NOISE,
    WARN,
    WHITE,
    YELLOW,
    Lecture,
    Math,
    T,
    axes,
    readout,
)
from manim import (
    DOWN,
    LEFT,
    PI,
    RIGHT,
    UP,
    Arrow,
    Circle,
    Create,
    CubicBezier,
    CurvedArrow,
    DashedLine,
    DashedVMobject,
    Dot,
    FadeIn,
    FadeOut,
    GrowFromEdge,
    Indicate,
    LaggedStart,
    Line,
    Polygon,
    Rectangle,
    RoundedRectangle,
    ShowPassingFlash,
    Square,
    Transform,
    TransformFromCopy,
    Triangle,
    ValueTracker,
    VGroup,
    Write,
    always_redraw,
    linear,
)

DATA = json.loads((Path(__file__).with_name("data") / "ch03.json").read_text())
K = "Chapter 3"
SIGMA = DATA["event_sigma"]
EVENT = np.array(DATA["event_path"])  # return since the event, 0 to 20 bars
CONFIGS = [tuple(c) for c in DATA["configs"]]
PLACEBO = {c: np.array(p) for c, p in zip(CONFIGS, DATA["placebo_pt"], strict=True)}
TOUCH = dict(zip(CONFIGS, DATA["touch"], strict=True))
MIX = {c: [sum(t[k]) / DATA["n_events"] for k in ("pt", "sl", "t1")] for c, t in TOUCH.items()}  # target, stop, expiry
WIDE = {"auc": 0.512, "gain": 3.7, "match": 15, "of": 40}  # notebook 03, barriers at sigma x root 20; the table is in ch03.md
OVER = 0.583  # how far a walk with normal steps overshoots a barrier, in sigma


def pct(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}"


def at(m, x: float, y: float):
    return m.move_to([x, y, 0])


def left(chart, y: float = -0.75):
    """Line the chart up with the title."""
    return chart.align_to([-6.7, 0, 0], LEFT).set_y(y)


def to(tracker: ValueTracker, value: float, seconds: float = 1.5):
    return tracker.animate(run_time=seconds).set_value(value)


def ranks(x) -> np.ndarray:
    return np.argsort(np.argsort(x)).astype(float)


def up_first(a: float, b: float, over: float = 0.0) -> float:
    return (b + over) / (a + b + 2 * over)


class Barriers(VGroup):
    """A path between three movable barriers. The part after the first touch turns grey."""

    def __init__(self, chart, path, up, dn, expiry, on=(1, 1, 1)):
        super().__init__()
        self.chart, self.path = chart, np.asarray(path, dtype=float)
        self.up, self.dn, self.h = ValueTracker(up), ValueTracker(dn), ValueTracker(expiry)
        self.on = [ValueTracker(v) for v in on]  # upper, lower, expiry
        self.live = always_redraw(self._live)
        self.lines = always_redraw(self._lines)
        self.add(self.lines, self.live)

    def first(self) -> tuple[int, str]:
        """(bar, barrier) of the first touch; ('open') if nothing ends the trade."""
        upper, lower, expiry = (t.get_value() > 0.5 for t in self.on)
        end = min(int(round(self.h.get_value())), len(self.path) - 1) if expiry else len(self.path) - 1
        for i in range(1, end + 1):
            if upper and self.path[i] >= self.up.get_value() - 1e-9:
                return i, "pt"
            if lower and self.path[i] <= -self.dn.get_value() + 1e-9:
                return i, "sl"
        return end, "t1" if expiry else "open"

    def hue(self) -> str:
        return {"pt": GAIN, "sl": LOSS, "t1": LIMIT, "open": NOISE}[self.first()[1]]

    def _live(self) -> VGroup:
        i, _ = self.first()
        x = np.arange(len(self.path))
        rest = self.chart.line(x[i:], self.path[i:], NOISE, 3, stroke_opacity=0.45) if i < x[-1] else VGroup()
        return VGroup(rest, self.chart.line(x[:i + 1], self.path[:i + 1], ACTIVITY, 5),
                      self.chart.dot(i, self.path[i], self.hue(), 0.13))

    def _lines(self) -> VGroup:
        c, end = self.chart, self.h.get_value() if self.on[2].get_value() > 0.5 else None
        g = VGroup(c.hline(self.up.get_value(), GAIN, x1=end).set_stroke(opacity=self.on[0].get_value()),
                   c.hline(-self.dn.get_value(), LOSS, x1=end).set_stroke(opacity=self.on[1].get_value()),
                   c.vline(self.h.get_value(), LIMIT).set_stroke(opacity=self.on[2].get_value()))
        return g

    def verdict(self, size: float = 34):
        """Live text: the label and the bar where the event ends."""
        words = {"pt": "label +1, target at bar {}", "sl": "label −1, stop at bar {}",
                 "t1": "label {1}, expiry at bar {0}", "open": "still open"}

        def text(_):
            i, how = self.first()
            return words[how].format(i, "+1" if self.path[i] > 0 else "−1")
        return readout("", lambda: 0, text, lambda _: self.hue(), size)


def walks(n: int, a: float, b: float, step: float, bars: int, seed: int) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Random walks until they pass +a or -b: (time in bars, position, +1 / -1 / 0 for expiry)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x = np.concatenate([[0], rng.normal(0, step, int(bars / step**2)).cumsum()])
        hit = (x >= a) | (x <= -b)
        i = int(hit.argmax()) if hit.any() else len(x) - 1
        out.append((np.arange(i + 1) * step**2, x[:i + 1], 0 if not hit.any() else 1 if x[i] >= a else -1))
    return out


def noise_share(a: float, b: float, step: float, n: int = 200000) -> tuple[float, float]:
    """Simulated share of walks that pass +a first, and the mean time to the first touch in bars."""
    rng = np.random.default_rng(1)
    x, t, up, time = np.zeros(n), np.zeros(n), 0, 0.0
    while len(x):
        x, t = x + rng.normal(0, step, len(x)), t + step**2
        done = (x >= a) | (x <= -b)
        up, time = up + (x >= a).sum(), time + t[done].sum()
        x, t = x[~done], t[~done]
    return up / n, time / n


COLOR = {1: GAIN, -1: LOSS, 0: LIMIT}


class C01OnePath(Lecture):
    def construct(self):
        chart = at(axes(x=(0, 20, 5), y=(-1, 3, 1), x_label="bars after you buy", y_label="your return, %",
                        width=10, height=4.6), 0, -0.4)
        r = 100 * EVENT
        path = chart.line(range(21), r, ACTIVITY, 5)
        zero = chart.hline(0, NOISE, dashed=False, width=1.5)
        self.say("Here is a real moment in the DOGE market: the fourth of October 2022. {go} You buy, and over the next "
                 "twenty bars, the price does this.", FadeIn(chart), FadeIn(zero),
                 go=Create(path, run_time=3, rate_func=linear))
        end = chart.dot(20, r[-1], GAIN, 0.14)
        yes = T(f"+{r[-1]:.1f}%", 34, GAIN).next_to(end, RIGHT, buff=0.2)
        self.say(f"Was that a good trade? {{end}} Look only at the end, and yes: up {r[-1]:.1f} percent.",
                 end=[FadeIn(end), FadeIn(yes)])
        s = -100 * SIGMA
        stop = chart.hline(s, LOSS)
        out = chart.dot(1, r[1], LOSS, 0.14)
        no = T("out after one bar", 30, LOSS).next_to(chart.c2p(1.2, r[1]), RIGHT, buff=0.25)
        gone = chart.line(range(1, 21), r[1:], NOISE, 4)
        self.say("But one bar in, the price had dropped. {stop} A trader who gives up after one typical move against them "
                 "{out} was already out, with a loss.", stop=Create(stop, run_time=0.8),
                 out=[FadeIn(out), FadeIn(no), FadeIn(gone, run_time=1)])
        self.say("One price path, and two opposite answers. To train a model, somebody has to decide which answer it "
                 "should learn. That decision is called the label.", Indicate(yes, color=GAIN), Indicate(no, color=LOSS),
                 pause=0.6)
        self.clear_all()

        num = T("CHAPTER 3", 28, BLUE)
        name = T("Labeling", 72, WHITE, weight="BOLD")
        sub = T("Advances in Financial Machine Learning · a lecture", 26, MUTED)
        VGroup(num, name, sub).arrange(DOWN, buff=0.35)
        self.say("Chapter three. Labeling. The label is the question you ask the model. If the question is poor, a better "
                 "model only gives you a better answer to the wrong thing.", FadeIn(num), FadeIn(name), FadeIn(sub))
        self.clear_all()

        head = self.title("What this chapter decides", K)
        qs = VGroup(*[T(s, 34) for s in ("How big is a move that counts?", "When does a trade end?",
                                         "What would pure noise score?", "Is this bet worth taking at all?")])
        qs.arrange(DOWN, buff=0.55, aligned_edge=LEFT).move_to([0, 0.2, 0])
        self.say("We will ask four things. {q1} How big must a move be before it counts? {q2} When does a trade end? {q3} What "
                 "would pure noise score on the same labels? {q4} And if somebody else picks the direction, can a model "
                 "learn when to say no?", FadeIn(head), q1=FadeIn(qs[0], shift=RIGHT * 0.3),
                 q2=FadeIn(qs[1], shift=RIGHT * 0.3), q3=FadeIn(qs[2], shift=RIGHT * 0.3),
                 q4=FadeIn(qs[3], shift=RIGHT * 0.3))
        note = T(f"measured on 6,000 dollar bars of DOGE/USDT futures, October 2022 · {DATA['n_events']:,} events", 24, MUTED)
        at(note, 0, -2.9)
        self.say(f"The measured results use real trades: six thousand dollar bars of DOGE futures, and {DATA['n_events']:,} "
                 "starting points, or events, picked by the CUSUM filter of chapter two.", FadeIn(note))
        self.clear_all()


class C02FixedHorizon(Lecture):
    def construct(self):
        head = self.title("The fixed-time horizon", f"{K} · §3.1–3.2")
        chart = left(axes(x=(0, 20, 5), y=(-3, 3, 1), x_label="bars after the event", y_label="return, %", width=7,
                        height=4.2), -0.7)
        r, tau = 100 * EVENT, 1.0
        path = chart.line(range(21), r, ACTIVITY, 5)
        band = Polygon(chart.c2p(0, tau), chart.c2p(20, tau), chart.c2p(20, -tau), chart.c2p(0, -tau), color=LIMIT,
                       stroke_width=2, fill_opacity=0.14)
        eq = Math(r"y=\begin{cases}\cssId{up}{+1} & r_h>\cssId{t1}{\tau}\\[4pt] \cssId{mid}{\phantom{+}0} & "
                  r"|r_h|\le\cssId{t2}{\tau}\\[4pt] \cssId{dn}{-1} & r_h<-\cssId{t3}{\tau}\end{cases}", scale=1.0)
        at(eq, 4.3, 0.9)
        end = chart.dot(20, r[-1], GAIN, 0.14)
        ghost = chart.vline(20, NOISE)
        self.say("Most published work labels a bar by looking a fixed number of bars ahead. Call it h. {h} Here h is twenty.",
                 FadeIn(head), FadeIn(chart), FadeIn(path), h=Create(ghost, run_time=0.8))
        self.say("Then draw a dead zone around zero, from minus tau to plus tau. {band} {up} If the return at bar h ends above it, the label is "
                 "plus one. {dn} Below it, minus one. {mid} Inside, zero.", band=FadeIn(band),
                 up=[FadeIn(eq, run_time=0.6), FadeIn(end)], dn=eq.light("dn", LOSS), mid=eq.light("mid", LIMIT))
        self.say("Our event ends above the zone, so it gets plus one. It is simple, it is everywhere, and it has three flaws.",
                 eq.light("up", GAIN), Indicate(end, scale_factor=1.6, color=GAIN))
        third = T("the label sees only this point", 26, GAIN).next_to(end, UP, buff=0.35).align_to(chart.xaxis, RIGHT).shift(LEFT * 0.15)
        self.say("The deepest one is easy to miss. {hide} The label sees the end point, and nothing before it.",
                 hide=[path.animate(run_time=0.8).set_stroke(opacity=0.15), FadeIn(third)])
        bad = np.interp(range(21), [0, 3, 9, 13, 17, 20], [0, -1.2, -2.8, -2.2, 0.4, r[-1]])
        bad += np.random.default_rng(3).normal(0, 0.22, 21) * (np.arange(21) % 20 > 0)
        worse = chart.line(range(21), bad, ACTIVITY, 5)
        toy = T("an invented path, same label", 26, ACTIVITY).move_to([4.3, -1.6, 0])
        self.say("So swap in a very different path with the same end. {swap} This one first loses almost three percent. "
                 "{same} The label is still plus one.", swap=[Transform(path, worse, run_time=1.6), FadeIn(toy)],
                 same=Indicate(eq.part("up"), color=GAIN, scale_factor=1.5))
        low = int(bad.argmin())
        trough = VGroup(chart.dot(low, bad[low], LOSS, 0.13), T("closed out here", 26, LOSS).move_to(chart.c2p(low + 1.6, -1.5)))
        self.say("Nobody is judged like that. {low} Stop losses, margin calls and risk limits act on the way down. A label that "
                 "ignores the path describes a trade that nobody could have held.", low=FadeIn(trough), pause=0.6)
        two = T("usually built on time bars", 26, CLOCK).move_to([4.3, -2.3, 0])
        one = T("one τ for calm and wild markets", 26, LIMIT).move_to([4.3, -3.0, 0])
        self.say("The second flaw: these labels are usually built on time bars, {two} and time bars bring all the changing "
                 "variance of chapter two with them. {one} And the third: one threshold for every market, calm or wild. "
                 "That one we can see in real data.", two=FadeIn(two), one=[FadeIn(one), eq.light("t", LIMIT)])
        self.clear_all()


class C03Ribbon(Lecture):
    def construct(self):
        head = self.title("One threshold, two markets", f"{K} · §3.2–3.3 · measured")
        pts = np.array(DATA["burst_time"])
        r, sig, tau, top = pts[:, 0], pts[:, 1], DATA["tau_time"], 200
        n = len(r)
        chart = left(axes(x=(0, n, 72), y=(-top, top, 100), width=9.0, height=4.3, x_label="5-minute bars, 24 to 27 October 2022",
                        y_label="return over the next hour, bp (capped at ±200)", x_ticks={72: "25 Oct", 216: "26 Oct", 360: "27 Oct"}), -0.75)
        dots = VGroup(*[chart.dot(i, np.clip(v, -top, top), WHITE, 0.035) for i, v in enumerate(r)])
        self.say("Each dot here is one five minute bar. Its height is what the price did over the next hour, in basis points: "
                 "hundredths of a percent.", FadeIn(head), FadeIn(chart), FadeIn(dots, lag_ratio=0.01, run_time=3))

        def ribbon(w):
            x = np.arange(n)
            edge = [chart.c2p(i, v) for i, v in zip(x, w, strict=True)] + [chart.c2p(i, -v) for i, v in zip(x[::-1], w[::-1], strict=True)]
            return Polygon(*edge, color=LIMIT, stroke_width=2, fill_opacity=0.18)

        def shade(w):
            return [d.animate(run_time=1.2).set_color(LIMIT if abs(v) <= t else NOISE) for d, v, t in zip(dots, r, w, strict=True)]
        flat = np.full(n, tau)
        band = ribbon(flat)
        cut = int(np.argmax(sig > 1.5 * tau))  # the first bar where volatility has clearly risen
        zero = [np.abs(r) <= flat, np.abs(r) <= sig]
        mix = ValueTracker(0)

        def share(part):
            a, b = (100 * z[part].mean() for z in zero)
            return lambda: a + (b - a) * mix.get_value()
        calm = readout("calm side", share(slice(None, cut)), "{:.0f}%", LIMIT, 30)
        wild = readout("wild side", share(slice(cut, None)), "{:.0f}%", LIMIT, 30)
        lab = T("labelled 0", 28, LIMIT)
        VGroup(lab, calm, wild).arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to([5.2, 0.6, 0])
        calm.where.move_to([calm.label.get_right()[0] + 0.2, calm.label.baseline, 0])
        split = chart.vline(cut, WHITE, width=2)
        c0, w0, c1, w1 = (100 * z[p].mean() for z in zero for p in (slice(None, cut), slice(cut, None)))
        width_ = T(f"±{tau:.0f} bp", 28, LIMIT).next_to(chart.c2p(n, 0), RIGHT, buff=0.2)
        self.say(f"Now one fixed threshold: {{band}} {tau:.0f} basis points, the typical move of one bar this month. {{zero}} Everything "
                 "inside the band gets the label zero: nothing happened.", band=[FadeIn(band), FadeIn(width_)], zero=shade(flat))
        self.say(f"{{split}} Before the market woke up, {c0:.0f} percent of the bars land inside. {{wild}} Afterwards, only {w0:.0f} "
                 "percent. The threshold did not change. The market did.", split=[Create(split), FadeOut(width_, run_time=0.3), FadeIn(lab), FadeIn(calm)],
                 wild=FadeIn(wild))
        self.say("So a model trained on these labels can score well by noticing {see} whether the market is calm. That is easy, and "
                 "it is not what we wanted to know.", see=Indicate(VGroup(calm, wild), color=YELLOW, scale_factor=1.1))
        self.say("The fix is to measure moves in units of recent volatility, sigma. {bend} The band now breathes with the "
                 f"market. {{read}} {c1:.0f} percent on the calm side, and {w1:.0f} percent on the wild side.",
                 bend=[Transform(band, ribbon(sig), run_time=2), *shade(sig), to(mix, 1, 2)],
                 read=Indicate(VGroup(calm, wild), color=LIMIT, scale_factor=1.1))
        self.say("Same bars, same rule, k times sigma. But now, one threshold means the same thing on both sides.", pause=0.6)
        self.clear_all()

        head = self.title("Predict: calm days and wild days", f"{K} · Result 1 · measured")
        ask = VGroup(T("Fixed τ on 5-minute bars, one dot per day.", 32),
                     T("Which days have more zeros: calm or wild?", 32),
                     T("And if we use dollar bars instead?", 32, ACTIVITY)).arrange(DOWN, buff=0.5)
        self.say("Your turn. Take every day of the month, and count the share of zeros. How does it change with the day's "
                 "volatility? {two} And what if we cut the same trades into dollar bars? Commit to an answer.",
                 FadeIn(head), FadeIn(ask[:2]), two=FadeIn(ask[2]))
        self.countdown(5)
        self.clear_all(keep=[head])

        chart = left(axes(x=(np.log10(4), 2, 1), y=(0, 80, 20), width=8.6, height=4.3, x_label="the day's volatility, bp per bar (log scale)",
                        y_label="labels equal to 0, %", x_ticks={np.log10(v): str(v) for v in (5, 10, 20, 50, 100)}), -0.75)
        sets = {k: np.array(DATA[f"zero_{k}"]) for k in ("5minute_fixed", "5minute_scaled", "dollar_fixed", "dollar_scaled")}
        rho = {k: np.corrcoef(ranks(v[:, 0]), ranks(v[:, 1]))[0, 1] for k, v in sets.items()}

        def place(k):
            return [chart.c2p(np.log10(v), z) for v, z in sets[k]]
        days = VGroup(*[Dot(p, color=CLOCK, radius=0.09) for p in place("5minute_fixed")])
        move = ValueTracker(rho["5minute_fixed"])
        link = readout("rank correlation", move, "{:+.2f}", WHITE, 28)
        what = T("5-minute bars, fixed τ", 28, CLOCK)
        VGroup(what, link).arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to([4.7, 0.7, 0])

        def go(k, color):
            return [*[d.animate(run_time=1.8).move_to(p).set_color(color) for d, p in zip(days, place(k), strict=True)],
                    to(move, rho[k], 1.8)]

        def rename(text, color):
            return Transform(what, T(text, 28, color).move_to(what, aligned_edge=LEFT), run_time=0.8)
        v = sets["5minute_fixed"][:, 1]
        self.play(self.retitle(head, "A fixed threshold measures volatility", f"{K} · Result 1 · measured"))
        self.say(f"Five minute bars, fixed threshold. {{dots}} The calmer the day, the more zeros: from {v.min():.0f} percent up to "
                 f"{v.max():.0f}. The label has become a volatility gauge.", FadeIn(chart),
                 dots=[FadeIn(days, lag_ratio=0.05, run_time=1.5), FadeIn(what), FadeIn(link)])
        self.say("Scale the threshold. {go} Every dot is the same day, moved to its new share. Most of the slope is gone.",
                 go=[*go("5minute_scaled", CLOCK), rename("5-minute bars, scaled τ", CLOCK)])
        self.say("Now go back to a fixed threshold, but change the clock. {go} On dollar bars, the days gather around the same "
                 "volatility per bar, and the link is weak before we scale anything.",
                 go=[*go("dollar_fixed", ACTIVITY), rename("dollar bars, fixed τ", ACTIVITY)])
        few = T("quiet days hold only\na few dozen bars", 26, MUTED).next_to(link, DOWN, buff=0.5).align_to(link, LEFT)
        self.say("Do not read much into the scatter that is left. {few} The extreme days are quiet ones, with a few dozen "
                 "overlapping labels each. So there are two cures for this flaw: scale the threshold, or change the clock.",
                 few=FadeIn(few))
        self.say("One warning. I took the fixed threshold from the whole month. That is fine for describing data. In a backtest, "
                 "it would be look ahead.", pause=0.6)
        self.clear_all()


class C04Volatility(Lecture):
    def construct(self):
        head = self.title("Recent volatility, and only recent", f"{K} · §3.3")
        r = np.array(DATA["tape_r"])[:48]
        n, span = len(r), 12
        lam = 2 / (span + 1)
        chart = left(axes(x=(0, n, 12), y=(-120, 120, 60), x_label="dollar bars (real returns, 4 October)", y_label="return of each bar, bp",
                        width=7.6, height=3.9), -0.55)
        now, peek = ValueTracker(14), ValueTracker(0)

        def weight(i):
            d = now.get_value() - i
            w = (1 - lam) ** abs(d)
            return w if d >= -0.01 else w * peek.get_value()

        def stems():
            g = VGroup()
            for i, v in enumerate(r):
                w = weight(i)
                late = i > now.get_value() + 0.01
                g.add(Line(chart.c2p(i + 0.5, 0), chart.c2p(i + 0.5, v), stroke_width=9,
                           color=WARN if late and w > 0.02 else MODEL if not late else NOISE).set_stroke(opacity=0.14 + 0.86 * w))
            return g
        bars = always_redraw(stems)
        cursor = always_redraw(lambda: chart.vline(now.get_value() + 1, WHITE, width=2))
        var, mean, path = 0.0, r[0], [0.0]
        for x in r[1:]:
            var = (1 - lam) * (var + lam * (x - mean) ** 2)
            mean = (1 - lam) * mean + lam * x
            path.append(var**0.5)
        live = readout("σ now", lambda: path[int(now.get_value())], "{:.0f} bp", MODEL, 32)
        at(live, 5.1, 1.9)
        lam_eq = Math(r"\cssId{lam}{\lambda}=\frac{2}{\text{span}+1}", scale=0.95)
        mu = Math(r"\mu_t=(1-\cssId{lam1}{\lambda})\,\mu_{t-1}+\cssId{lam2}{\lambda}\,\cssId{r}{r_t}", scale=0.8)
        s2 = Math(r"\begin{aligned}\sigma_t^2=(1-\cssId{lam1}{\lambda})\big(&\sigma_{t-1}^2\\ +\,\cssId{lam2}{\lambda}(\cssId{r}{r_t}-&\mu_{t-1})^2\big)\end{aligned}", scale=0.8)
        VGroup(lam_eq, mu, s2).arrange(DOWN, buff=0.3).move_to([4.8, -0.2, 0])
        self.say("Where does sigma come from? {fade} Here are real returns, bar by bar. The estimate remembers recent bars well, and "
                 "older ones less and less. The brightness of each stem is its weight.", FadeIn(head), FadeIn(chart),
                 fade=[FadeIn(bars), FadeIn(cursor), FadeIn(live)])
        self.say("Move forward one bar at a time, and the memory moves along, always looking back.", to(now, 34, 5))
        self.say("In symbols: each new return, r, {mu} pulls the running mean toward it by a fraction, lambda. {var} And its distance "
                 "from the old mean pulls the variance. This is the exponentially weighted estimate. A longer span means a smaller "
                 "lambda, and a longer memory.", mu=[FadeIn(lam_eq), Write(mu)], var=[Write(s2), mu.light("r", YELLOW), s2.light("r", YELLOW)])
        late = T("uses the future", 28, WARN).move_to([4.8, -2.3, 0])
        self.say("One rule matters more than the formula: use returns up to now, and never later. {peek} A window centred on today "
                 "looks like this. The orange bars have not happened yet.", peek=[to(peek, 1, 1.2), FadeIn(late)])
        self.say("An average over the whole sample does the same thing, more quietly. {back} The test is simple: change a future "
                 "return, and check that no past sigma moves.", back=[to(peek, 0, 1.0), FadeOut(late)], pause=0.6)
        warm = T("discard the first span of bars", 26, MODEL).move_to([4.6, -2.3, 0])
        first = Polygon(chart.c2p(0, 120), chart.c2p(span, 120), chart.c2p(span, -120), chart.c2p(0, -120), color=MODEL, stroke_width=2, fill_opacity=0.14)
        self.say("And at the very start {go} there is little to remember, so libraries correct the first values in different ways. "
                 "{warm} Throw away at least one span as a warm up.", go=to(now, 2, 1.5),
                 warm=[FadeIn(warm), FadeIn(first), to(now, span, 1.5)])
        self.clear_all()

        head = self.title("One sigma of what?", f"{K} · §3.3")
        day = Line([-5, 0, 0], [3, 0, 0], color=ACTIVITY, stroke_width=14)
        nxt = day.copy().shift([0.12, -0.9, 0])
        both = Rectangle(width=7.88, height=1.35, color=WARN, stroke_width=2, fill_opacity=0.12).move_to([-0.94, -0.45, 0])
        l1 = T("one-day return at bar t: 200 bars", 26, ACTIVITY).next_to(day, UP, buff=0.4).align_to(day, LEFT)
        l2 = T("199 of 200 bars are the same", 28, WARN).next_to(both, DOWN, buff=0.35)
        c = at(axes(x=(0, 20, 5), y=(-2, 6, 2), x_label="bars after the event", y_label="return, in σ of one bar", width=9, height=4), 0, -0.6)
        unit = Polygon(c.c2p(0, 1), c.c2p(20, 1), c.c2p(20, -1), c.c2p(0, -1), color=MODEL, stroke_width=2, fill_opacity=0.16)
        ut = T("1σ", 30, MODEL).next_to(c.c2p(20, 0), RIGHT, buff=0.2)
        self.say("Also ask: one sigma of what? This repo uses returns over one bar, {u} so a one sigma barrier is one bar's typical "
                 "move. That is far too tight for a trade that lasts twenty bars. We will come back to it.", FadeIn(head), FadeIn(c),
                 FadeIn(c.line(range(21), EVENT / SIGMA, ACTIVITY, 5)), u=[FadeIn(unit), FadeIn(ut)])
        self.clear_all(keep=[head])
        ticks = VGroup(*[Line([-5 + 0.04 * i, 1.35, 0], [-5 + 0.04 * i, 1.75, 0], color=NOISE, stroke_width=1.5) for i in range(1, 202)])
        tl = T("one tick per bar, about a day of trading", 26, MUTED).next_to(ticks, UP, buff=0.2).align_to(day, LEFT)
        self.say("The book uses daily returns, measured again at every bar. {day} With two hundred bars a day, today's return and "
                 "{nxt} the next one are built from almost the same trades. {both} They share 199 bars out of 200.",
                 FadeIn(ticks, lag_ratio=0.02, run_time=2), FadeIn(tl), day=[Create(day), FadeIn(l1)], nxt=FadeIn(nxt), both=[FadeIn(both), FadeIn(l2)])
        fix = T("a normal one-day move passes 1σ about one time in three", 28, MODEL).move_to([0, -2.9, 0])
        self.say("So a span of one hundred rows is not one hundred days. It is half a day. {hug} In that time these returns "
                 "hardly leave their own average, because each one shares almost every bar with the last. So their spread comes out far too small. {fix} A quick check: a daily move should pass one sigma about a third of the time. If it happens much more "
                 "often, your sigma is too small.", hug=Indicate(VGroup(day, nxt), color=YELLOW, scale_factor=1.02), fix=FadeIn(fix), pause=0.6)
        self.clear_all()


class C05TripleBarrier(Lecture):
    def construct(self):
        head = self.title("The triple-barrier method", f"{K} · §3.4")
        price = np.array([100, 101, 99.5, 102.5, 101, 97.5])
        r = price - 100
        chart = left(axes(x=(0, 5, 1), y=(-7, 7, 2), x_label="bars after the event", y_label="return, %", width=7.6, height=4.3,
                          y_ticks=[-6, -4, -2, 0, 2, 4, 6]), -0.75)
        b = Barriers(chart, r, 2, 2, 5)
        names = VGroup(T("profit-take", 26, GAIN), T("stop-loss", 26, LOSS), T("expiry", 26, LIMIT))
        names[0].add_updater(lambda m: m.next_to(chart.c2p(5, b.up.get_value()), RIGHT, buff=0.2))
        names[1].add_updater(lambda m: m.next_to(chart.c2p(5, -b.dn.get_value()), RIGHT, buff=0.2))
        names[2].next_to(chart.c2p(5, 7), UP, buff=0.12)
        up, dn, vt = b._lines()
        self.say("So how do traders really exit? With a plan. {up} A price where they take the profit. {dn} A price where they cut "
                 "the loss. {vt} And a time after which they stop waiting.", FadeIn(head), FadeIn(chart),
                 up=[Create(up), FadeIn(names[0])], dn=[Create(dn), FadeIn(names[1])], vt=[Create(vt), FadeIn(names[2])])
        self.say("Three barriers. The label is decided by the one the price touches first.")
        sig = T("σ = 2% at the start", 26, MODEL).next_to(chart.c2p(5, 0), RIGHT, buff=0.2)
        self.say("The two price barriers are set in sigmas, measured when the trade opens. {sig} Here sigma is two percent, and both "
                 "sit one sigma away. They do not move while the trade is alive.", sig=FadeIn(sig))
        self.remove(up, dn, vt)
        self.add(b.lines)
        live = [chart.line([i, i + 1], r[i:i + 2], ACTIVITY, 5) for i in range(3)]
        hit = chart.dot(3, 2.5, GAIN, 0.13)
        tag = b.verdict(30)
        at(tag, 4.9, 2.2).align_to([2.4, 0, 0], LEFT)
        tag.where.move_to([2.4, 2.1, 0])
        tag.shown = None
        tag.refresh()
        self.say("Up one percent. {b2} Down half a percent. {b3} Then up two and a half: through the upper barrier, at bar three. "
                 "{hit} The label is plus one.", Create(live[0]), b2=Create(live[1]), b3=Create(live[2]),
                 hit=[FadeIn(hit), FadeIn(tag)])
        self.remove(*live, hit)
        self.add(b.live)
        self.say("What happens next, in grey, does not matter. The position is closed.", Indicate(b.live[0], color=NOISE))
        self.say("Now keep the path, and move the barriers. {up} Raise the target to four percent. The trade survives bar three, "
                 "falls, and stops out at bar five. {neg} Minus one.", up=to(b.up, 4, 2), neg=Indicate(tag, color=LOSS))
        self.say("Push both out to six percent. {wide} Now nothing is touched, and the trade ends at the expiry. There we "
                 "take the sign of the return, or, if you prefer, a zero.", wide=[to(b.up, 6, 1.5), to(b.dn, 6, 1.5)])
        self.say("Same prices, three different trades, three different answers. The barriers are part of the question.", pause=0.6)
        self.clear_all(keep=[head])

        chart = left(axes(x=(0, 20, 5), y=(-4, 7, 2), x_label="bars after the event", y_label="return, in σ of one bar", width=8.6,
                        height=4.3, y_ticks=[-4, -2, 0, 2, 4, 6]), -0.75)
        b = Barriers(chart, EVENT / SIGMA, 1, 1, 20)
        tag = b.verdict(30)
        tag.where.move_to([2.3, 2.2, 0])
        tag.shown = None
        tag.refresh()
        life = always_redraw(lambda: Line(chart.c2p(0, -3.3), chart.c2p(b.first()[0], -3.3), color=b.hue(), stroke_width=12))
        lt = T("life of the event", 24, MUTED).next_to(chart.c2p(20, -3.3), RIGHT, buff=0.2)
        self.say("Back to our real path, now measured in sigmas. {b} With barriers at one sigma, the trade is stopped out after "
                 "a single bar.", FadeIn(chart), b=[FadeIn(b), FadeIn(tag)])

        def when(m):
            i = next(i for i, v in enumerate(EVENT / SIGMA) if abs(v) >= m)
            assert EVENT[i] > 0
            return i
        self.say(f"Slide both barriers outward, slowly. {{two}} At two sigma, it survives the dip, and takes a profit at bar {when(2)}. "
                 f"{{three}} At three, the profit comes at bar {when(3)}.", two=[to(b.up, 2, 2), to(b.dn, 2, 2)],
                 three=[to(b.up, 3, 2), to(b.dn, 3, 2)], pause=0.5)
        self.say("And the expiry matters too. {h} Pull it in to eight bars, and time runs out first.", h=to(b.h, 8, 2))
        self.say("Notice what else each event now has. {life} A life: from the moment it starts to the first touch. The label "
                 "depends on everything in between.", life=[FadeIn(life), FadeIn(lt)])
        self.clear_all(keep=[head])
        rng = np.random.default_rng(3)
        rows = VGroup()
        for i in range(9):
            x0 = -5.5 + 1.05 * i
            rows.add(Line([x0, 1.6 - 0.42 * i, 0], [x0 + rng.uniform(1.5, 4), 1.6 - 0.42 * i, 0], color=ACTIVITY, stroke_width=12))
        at4 = T("events that overlap share their outcome", 28, WARN).move_to([0, -2.9, 0])
        self.say("Start many events, and their lives overlap. {o} They share outcomes, so they are not independent. Chapter four "
                 "measures this overlap, and chapter seven removes it from cross validation. So always keep the end times.",
                 LaggedStart(*[Create(x) for x in rows], lag_ratio=0.2, run_time=2), o=FadeIn(at4))
        self.clear_all()


class C06Switches(Lecture):
    def construct(self):
        head = self.title("Barriers on, barriers off", f"{K} · §3.4")
        chart = left(axes(x=(0, 20, 5), y=(-7, 7, 2), x_label="bars after the event", y_label="return, in σ of one bar", width=7.6,
                        height=4.4, y_ticks=[-6, -4, -2, 0, 2, 4, 6]), -0.75)
        path = EVENT / SIGMA
        b = Barriers(chart, path, 2, 2, 20)
        sw = VGroup()
        for i, (s, c) in enumerate((("target", GAIN), ("stop", LOSS), ("expiry", LIMIT))):
            box = RoundedRectangle(width=1.0, height=0.46, corner_radius=0.23, color=c, stroke_width=3)
            t = T(s, 28, c).next_to(box, RIGHT, buff=0.3)
            g = VGroup(box, t).move_to([4.6, 1.7 - 0.75 * i, 0]).align_to([3.0, 0, 0], LEFT)
            knob = always_redraw(lambda g=g, c=c, k=b.on[i]: Circle(0.16, color=c, stroke_width=0, fill_opacity=0.25 + 0.75 * k.get_value())
                                 .move_to(g[0].get_center() + RIGHT * 0.54 * (k.get_value() - 0.5)))
            sw.add(VGroup(g, knob))
        verdict = {}

        def say_verdict(text, color=WHITE):
            new = T(text, 28, color).move_to([3.0, -1.2, 0], aligned_edge=LEFT)
            old, verdict["now"] = verdict.get("now"), new
            return [FadeIn(new, run_time=0.5)] + ([FadeOut(old, run_time=0.3)] if old else [])

        def flip(*state):
            return [to(t, v, 0.7) for t, v in zip(b.on, state, strict=True) if t.get_value() != v]

        def mirror():
            b.path = -b.path
        self.say("Each barrier can be on or off, which gives eight set-ups. {ask} Ask one question of each: does every trade end, "
                 "for a reason that a trader would accept?", FadeIn(head), FadeIn(chart), FadeIn(b), FadeIn(sw),
                 ask=say_verdict("does every trade end?", MUTED))
        self.say("All three on: {v} a target, a stop, and a time limit. This is the default.", v=say_verdict("the default", GAIN))
        self.say("Switch off the target. {f} The winner may now run until time is up, while the stop still protects you. A useful "
                 "set-up.", f=flip(0, 1, 1) + say_verdict("useful: lets winners run", GAIN))
        self.say("Target and stop, but no time limit. {f} It works, but you may wait a very long time.",
                 f=flip(1, 1, 0) + say_verdict("usable: no time limit", LIMIT))
        self.say("Only the expiry. {f} This is the fixed horizon again, blind to the path.",
                 f=flip(0, 0, 1) + say_verdict("the fixed horizon again", WARN))
        self.play(*flip(1, 0, 1), FadeOut(verdict.pop("now")), run_time=0.6)
        ghost = chart.line(range(21), path, ACTIVITY, 5)
        self.remove(b.live)
        self.add(ghost)
        self.say("Now a target and an expiry, with no stop. To see the problem, {turn} turn the path upside down.",
                 turn=ghost.animate(run_time=1.4).flip(axis=RIGHT, about_point=chart.c2p(0, 0)))
        mirror()
        self.remove(ghost)
        self.add(b.live)
        self.say("The loss grows and grows, and nothing reacts until time is up. {v} This set-up hides its risk.",
                 v=say_verdict("hides the risk", WARN))
        self.say("Target only: {f} hold every loser until it recovers. That can take years.",
                 f=flip(1, 0, 0) + say_verdict("holds losers forever", WARN))
        self.say("Stop only: {f} the trade can end in one way, and that way is a loss.",
                 f=flip(0, 1, 0) + say_verdict("can only end in a loss", WARN))
        self.say("And with everything off, {f} the trade never ends, so there is no label at all.",
                 f=flip(0, 0, 0) + say_verdict("no end, no label", WARN))
        self.say("In this repo's code, you choose the set-up with the inputs.", *flip(1, 1, 1), FadeOut(verdict.pop("now")))
        self.say("A multiplier of zero {f} switches off a price barrier.", f=flip(0, 1, 1) + say_verdict("multiplier 0: barrier off", GAIN))
        self.say("And [[t1 = None|t one equals none]] {f} switches off the expiry. A trade that never touches a barrier then stays open, and "
                 "gets no label.", f=flip(1, 1, 0) + say_verdict("t1 = None: expiry off", LIMIT), pause=0.6)
        self.clear_all()


class C07Noise(Lecture):
    def construct(self):
        head = self.title("What would pure noise score?", f"{K} · the geometry of barriers")
        chart = left(axes(x=(0, 12, 2), y=(-2, 3, 1), x_label="time, in bars", y_label="position, in σ of one bar", width=6.9, height=4.2), -0.75)
        a, b = 2.0, 1.0
        lines = VGroup(chart.hline(a, GAIN), chart.hline(-b, LOSS))
        names = VGroup(T("a = 2", 28, GAIN).next_to(lines[0], RIGHT, buff=0.15), T("b = 1", 28, LOSS).next_to(lines[1], RIGHT, buff=0.15))
        fine = walks(1000, a, b, 0.1, 40, 5)
        trade = Barriers(chart, (EVENT / SIGMA)[:13], a, b, 12, on=(1, 1, 0))
        real = VGroup(trade.live.copy().clear_updaters(), T("our real trade", 26, ACTIVITY).move_to([5.0, 1.0, 0]))
        t, x, _ = next(w for w in fine if w[2] == 1 and 5 < w[0][-1] < 9)
        toy = VGroup(chart.line(t, x, NOISE, 4), chart.dot(t[-1], x[-1], GAIN, 0.13), T("a random walk", 26, NOISE).move_to([5.0, 1.0, 0]))
        self.say("Before we trust any labels, we need to know what pure noise would score. {l} Keep the barriers, but replace the "
                 "price with a random walk. {n} The target is [[a|eh]] sigmas up. The stop is b sigmas down. Here a is two, and b is one.",
                 FadeIn(head), FadeIn(chart), FadeIn(real), Create(lines), l=[FadeOut(real), Create(toy[0], run_time=2.5), FadeIn(toy[2])],
                 n=[FadeIn(names), FadeIn(toy[1])])
        drawn = VGroup()
        for t, x, s in fine[:110]:
            keep = t <= 12
            drawn.add(chart.line(t[keep][::3] if len(t) > 30 else t[keep], x[keep][::3] if len(t) > 30 else x[keep], COLOR[s], 1.6,
                                 stroke_opacity=0.55))
        tally = ValueTracker(0)
        order = np.array([s for *_, s in fine])

        def share():
            k = int(tally.get_value())
            return (order[:k] == 1).mean() if k else 0.0
        count = readout("walks", tally, "{:.0f}", WHITE, 28)
        won = readout("target first", share, lambda v: f"{100 * v:.0f}%", GAIN, 28)
        VGroup(count, won).arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to([5.0, 2.0, 0])
        self.say("Release a thousand walks, and stop each one at the first barrier it meets. {go} Green for the target, red for "
                 "the stop.", FadeOut(toy), go=[LaggedStart(*[Create(m, run_time=1.2) for m in drawn], lag_ratio=0.03, run_time=5),
                                  FadeIn(count, run_time=0.3), FadeIn(won, run_time=0.3), to(tally, len(fine), 5)])
        self.say("The target is twice as far away, and it wins only about one time in three. There is no skill here, and no lack of "
                 "skill. It is geometry.", drawn.animate(run_time=1).set_stroke(opacity=0.2))

        # the seesaw
        self.play(FadeOut(VGroup(count, won)), run_time=0.3)
        beam = Line([3.3, 0.7, 0], [6.6, 0.7, 0], color=WHITE, stroke_width=5)
        zero = Triangle(color=NOISE, fill_opacity=1, stroke_width=0).scale(0.18).move_to([4.4, 0.47, 0])
        wl = Square(0.78, color=LOSS, fill_opacity=0.8, stroke_width=0).move_to([3.3, 1.13, 0])
        wr = Square(0.55, color=GAIN, fill_opacity=0.8, stroke_width=0).move_to([6.6, 1.02, 0])
        arms = VGroup(Math("b", LOSS, 1.0).move_to([3.85, 0.4, 0]), Math("a", GAIN, 1.0).move_to([5.6, 0.4, 0]))
        wt = VGroup(Math("1-p", LOSS, 0.9).next_to(wl, UP, buff=0.12), Math("p", GAIN, 0.9).next_to(wr, UP, buff=0.12))
        e1 = Math(r"\cssId{p1}{p}\,\cssId{a1}{a}-(\cssId{q}{1-p})\,\cssId{b1}{b}=0", scale=0.9).paint(p=GAIN, a=GAIN, q=LOSS, b=LOSS)
        e2 = Math(r"p=\frac{\cssId{b1}{b}}{\cssId{a}{a}+\cssId{b2}{b}}", scale=1.25).paint(a=GAIN, b=LOSS)
        at(e1, 4.8, -0.6)
        at(e2, 4.8, -2.0)
        self.say("Why one in three? A random walk has no drift, so on average, it stops where it started: at zero. {beam} Picture a "
                 "seesaw. {arms} The target sits [[a|eh]] steps to the right, the stop b steps to the left. {w} The share of walks at each end "
                 "is a weight.", beam=[Create(beam), FadeIn(zero)], arms=FadeIn(arms), w=[FadeIn(wl), FadeIn(wr), FadeIn(wt)])
        self.say("To balance, {eq} p times [[a|eh]] must equal one minus p, times b. {solve} So the chance of touching the target first is b, "
                 "over a plus b. {third} One third.",
                 eq=[FadeIn(e1, run_time=0.4), e1.grow("p", wr), e1.grow("q", wl)], solve=Write(e2),
                 third=Indicate(e2, color=YELLOW, scale_factor=1.15), pause=0.7)
        self.clear_all(keep=[head, chart, lines, names, drawn])

        t_eq = Math(r"\begin{aligned}\mathbb{E}[\tau]&=\mathbb{E}[X_\tau^2]\\ &=a^2p+b^2(1-p)\\ &=\cssId{ab}{a\,b}\ \text{bars}\end{aligned}", scale=0.85)
        at(t_eq, 4.8, 0.4)
        self.say("The same trick gives the waiting time. We measure the walk in sigmas, so each bar adds one, on average, to its square. That makes the mean square "
                 "at the stop {t} equal to the mean time. It simplifies to a times b. Here: two bars.", t=Write(t_eq))
        needs = VGroup(T("no drift", 28), T("no expiry", 28), T("stops exactly on a barrier?", 28, WARN)).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        at(needs, 4.6, -1.7)
        self.say("Mathematicians call this the optional stopping theorem. It needs a walk with {a} no drift, {b} no expiry, {c} and one more "
                 "thing, that real bars do not give us.", t_eq.light("ab", LIMIT), a=FadeIn(needs[0], run_time=0.5), b=FadeIn(needs[1], run_time=0.5),
                 c=FadeIn(needs[2]))
        self.clear_all(keep=[head, chart, lines, names])

        coarse = walks(300, a, b, 1.0, 40, 11)
        one = next(w for w in coarse if w[2] == 1 and len(w[0]) in (4, 5) and w[1][-1] > 2.5 and w[1][:-1].min() > -0.9)
        t, x, _ = one
        jump = chart.line(t, x, ACTIVITY, 5)
        marks = VGroup(*[chart.dot(i, v, ACTIVITY, 0.08) for i, v in zip(t, x, strict=True)])
        gap = Line(chart.c2p(t[-1], a), chart.c2p(t[-1], x[-1]), color=YELLOW, stroke_width=8)
        gt = T("overshoot", 26, YELLOW).next_to(gap, RIGHT, buff=0.2)
        self.say("A real trade is checked once per bar, and a bar is a big step. {j} So the walk does not stop on the barrier. "
                 "{gap} It jumps past it.", j=[Create(jump, run_time=1.6), FadeIn(marks, run_time=1.6)], gap=[Create(gap), FadeIn(gt)])
        shift = VGroup(chart.hline(a + OVER, GAIN), chart.hline(-b - OVER, LOSS))
        push = VGroup(*[Arrow(chart.c2p(6, s), chart.c2p(6, s + d), color=YELLOW, buff=0, stroke_width=5, max_tip_length_to_length_ratio=0.35)
                        for s, d in ((a, OVER), (-b, -OVER))])
        fix = Math(r"p\approx\frac{b+\cssId{o1}{0.583}}{a+b+\cssId{o2}{1.166}}", scale=0.85).paint(o=YELLOW)
        tim = Math(r"\begin{aligned}\mathbb{E}[\tau]\approx\ &(a+\cssId{o1}{0.583})\\ \times&(b+\cssId{o2}{0.583})\end{aligned}", scale=0.8).paint(o=YELLOW)
        at(fix, 4.8, 1.3)
        at(tim, 4.8, -0.3)
        self.say("On average, the jump goes about 0.583 of a sigma too far. {s} So the walk behaves as if both barriers stood that much "
                 "farther out. It is the constant that fixed the CUSUM rate in chapter two.",
                 s=[TransformFromCopy(lines, shift, run_time=1.4), FadeIn(push), FadeOut(gt), FadeOut(gap)])
        self.say("Put it into both formulas. {f} That is all the correction is.", f=[Write(fix), Write(tim)])
        sim, bars_ = noise_share(a, b, 1.0)
        res = VGroup(T(f"formula {pct(up_first(a, b, OVER))}%", 30, YELLOW), T(f"simulated {pct(sim)}%", 30, GAIN)).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        at(res, 4.8, -2.1)
        self.say(f"With one step per bar, noise hits the farther target {pct(up_first(a, b, OVER))} percent of the time, not thirty "
                 f"three. {{r}} Two hundred thousand simulated walks agree, and they last about {bars_:.0f} bars instead of two.", r=FadeIn(res))
        self.say("Five points is a big gap. Use the wrong benchmark, and geometry will look exactly like an edge.", pause=0.8)
        self.clear_all()


class C08Choosing(Lecture):
    def construct(self):
        head = self.title("Barriers that match the clock", f"{K} · choosing the barriers · measured")
        fan_c = left(axes(x=(0, 20, 5), y=(-6, 6, 2), x_label="bars after the event", y_label="random walks, in σ", width=5.2, height=4.1), -0.75)
        right = at(axes(x=(0, 21, 5), y=(0, 60, 10), x_label="bars until the first touch", y_label="real events, %", width=5.0, height=4.1),
                   3.55, -0.75)
        rng = np.random.default_rng(8)
        fan = np.concatenate([np.zeros((60, 1)), rng.normal(0, 1, (60, 20)).cumsum(axis=1)], axis=1)
        m = ValueTracker(1)

        def draw():
            g, w = VGroup(), m.get_value()
            for x in fan:
                i = int(np.argmax(np.abs(x) >= w)) if (np.abs(x) >= w).any() else 20
                c = LIMIT if abs(x[i]) < w else GAIN if x[i] > 0 else LOSS
                g.add(fan_c.line(range(i + 1), np.clip(x[:i + 1], -6, 6), c, 1.8, stroke_opacity=0.6))
            return g
        walks_ = always_redraw(draw)
        lims = always_redraw(lambda: VGroup(fan_c.hline(m.get_value(), GAIN), fan_c.hline(-m.get_value(), LOSS), fan_c.vline(20, LIMIT)))

        def hist(c):
            g, total = VGroup(), sum(sum(TOUCH[c][k]) for k in ("pt", "sl", "t1"))
            for i in range(1, 21):
                base = 0.0
                for k, col in (("pt", GAIN), ("sl", LOSS), ("t1", LIMIT)):
                    h = 100 * TOUCH[c][k][i] / total
                    lo, hi = right.c2p(i, base), right.c2p(i, base + max(h, 1e-3))
                    g.add(Rectangle(width=0.19, height=hi[1] - lo[1], stroke_width=0, fill_color=col, fill_opacity=0.9).move_to((lo + hi) / 2))
                    base += h
            return g
        h = hist((1, 1))
        exp = ValueTracker(100 * MIX[(1, 1)][2])
        gauge = readout("end at expiry", exp, lambda v: "<0.1%" if v < 0.1 else f"{v:.1f}%", LIMIT, 28)
        at(gauge, 4.9, 2.4)
        self.say("Now, how far away should the barriers be? On the left, random walks. {h} On the right, our real events, counted by how "
                 "many bars they last.", FadeIn(head), FadeIn(fan_c), FadeIn(walks_), FadeIn(lims), h=[FadeIn(right), FadeIn(h)])
        t1 = TOUCH[(1, 1)]
        q = T("What share reaches the expiry?", 28, LIMIT).move_to([3.9, 3.2, 0])
        self.say("Barriers at one sigma, expiry at bar twenty. {q} Look at the shape, and guess what share of events ever reaches the "
                 "expiry.", q=FadeIn(q))
        self.countdown(4, at=(6.3, 2.4, 0))
        assert sum(t1["t1"]) / DATA["n_events"] < 0.001
        self.say(f"Fewer than one in a thousand. {{g}} Half of the events are over within {t1['median']:.0f} bars. The third barrier "
                 "might as well not exist.", FadeOut(q), g=FadeIn(gauge))

        def widen(c, s=2.0):
            return [to(m, c[0], s), Transform(h, hist(c), run_time=s), to(exp, 100 * MIX[c][2], s)]
        self.say(f"Widen them. {{two}} Two sigma: {pct(MIX[(2, 2)][2], 1)} percent reach the expiry. {{three}} Three sigma: "
                 f"{pct(MIX[(3, 3)][2], 1)} percent.", two=widen((2, 2)), three=widen((3, 3)))
        env = VGroup(*[fan_c.line(np.linspace(0, 20, 60), s * np.sqrt(np.linspace(0, 20, 60)), YELLOW, 4) for s in (1, -1)])
        root = Math(r"\sigma\sqrt{h}", YELLOW, 1.0).move_to([0.05, 1.45, 0])
        self.say("How far is right? {env} In h bars, a random walk typically travels sigma times the square root of h. After twenty bars, that "
                 "is about four and a half sigma.", env=[Create(env, run_time=1.8), FadeIn(root)])
        self.say(f"Put the barriers there, {{go}} and all three do some work. {pct(MIX[(4.5, 4.5)][2], 1)} percent of the real events run out "
                 "of time.", go=widen((4.5, 4.5)), pause=0.8)
        self.say("{t} Tight barriers give many short labels that are nearly independent. {w} Wide ones give longer labels that overlap. Neither "
                 "is right. Choose the trade you would really make, and fix it before you see any results.", t=widen((1, 1), 1.5), w=widen((4.5, 4.5), 1.5), pause=0.6)
        self.clear_all()


class C09Placebo(Lecture):
    def construct(self):
        head = self.title("The sign-flip placebo", f"{K} · Result 2 · measured")
        r = np.array(DATA["tape_r"])
        n = len(r)
        rng = np.random.default_rng(5)
        top = left(axes(x=(0, n, 20), y=(-120, 120, 60), x_label="dollar bars", y_label="return of each bar, bp", width=5.3, height=3.7), -0.6)
        walk = np.concatenate([[0], r.cumsum()])
        bottom = at(axes(x=(0, n, 20), y=(-900, 900, 300), x_label="dollar bars", y_label="price path, bp from the start", width=5.3,
                         height=3.7), 3.6, -0.6)

        def stems(s):
            return VGroup(*[Line(top.c2p(i + 0.5, 0), top.c2p(i + 0.5, v), stroke_width=5, color=GAIN if v > 0 else LOSS)
                            for i, v in enumerate(s)])
        bars = stems(np.where(r == 0, 0.5, r))
        line = bottom.line(range(n + 1), walk, ACTIVITY, 5)
        self.say("There is a better benchmark than any formula, and it uses your own data. Here are sixty real returns, and the price "
                 "path they build.", FadeIn(head), FadeIn(top), FadeIn(bottom), FadeIn(bars), FadeIn(line))
        fake = [r * rng.choice([-1, 1], n) for _ in range(4)]
        self.say("Now toss a coin for every bar. Heads, keep it. Tails, flip its sign. {f} The sizes stay, and so does their order: "
                 "quiet spells and bursts are where they were. Only the direction is gone.",
                 f=[Transform(bars, stems(np.where(fake[0] == 0, 0.5, fake[0])), run_time=1.8),
                    TransformFromCopy(line, bottom.line(range(n + 1), np.concatenate([[0], fake[0].cumsum()]), NOISE, 3), run_time=1.8)])
        extra = VGroup(*[bottom.line(range(n + 1), np.concatenate([[0], f.cumsum()]), NOISE, 3) for f in fake[1:]])
        self.say("Do it again, and again. {x} Each one is a market that could have happened, if nobody knew anything about direction. "
                 "On each fake month, recompute the volatility, the events, and the labels.", x=Create(extra, lag_ratio=0.5, run_time=2.5))
        self.clear_all(keep=[head])

        c = (2, 1)
        ask = VGroup(T("Target at +2σ, stop at −1σ. Every event counts as long.", 32), T("Noise formula, with overshoot: 38%", 32, YELLOW),
                     T("How far does random flipping move it?", 32), T("And how far away is the real month?", 32)).arrange(DOWN, buff=0.45)
        assert pct(up_first(2, 1, OVER)) == "38"
        self.say("Predict again. A target at two sigma, a stop at one. Here we treat every event as a long trade, so the target is simply the upper "
                 "barrier. {f} The formula says thirty eight percent. {q} How far will random flipping move that share? {r} And how far away is the real month?",
                 FadeIn(ask[0]), f=FadeIn(ask[1]), q=FadeIn(ask[2]), r=FadeIn(ask[3]))
        self.countdown(5)
        self.play(FadeOut(ask), run_time=0.4)

        share = 100 * PLACEBO[c]
        chart = at(axes(x=(32, 44, 2), y=(0, 40, 10), x_label="events that hit the +2σ target before the −1σ stop, %",
                        y_label="number of placebo months", width=10.5, height=3.9), 0, -0.8)
        dots, height = VGroup(), {}
        for v in share:
            k = round(v / 0.5) * 0.5
            height[k] = height.get(k, 0) + 1
            dots.add(Dot(chart.c2p(k, height[k] - 0.5), radius=0.06, color=NOISE))
        self.say(f"Start with the placebo. {{d}} Two hundred fake months, one dot each. They gather around {share.mean():.0f} percent, and "
                 f"spread by {share.std():.1f} points or so.", FadeIn(chart), d=LaggedStart(*[FadeIn(d, shift=DOWN * 0.4) for d in dots], lag_ratio=0.03, run_time=4))
        real = 100 * MIX[c][0]

        def mark(x, y, text, color, dashed):
            ln = chart.vline(x, color, dashed, y1=y, width=5)
            return VGroup(ln, T(text, 26, color).next_to(ln, UP, buff=0.1))
        m1 = mark(100 / 3, 21, "b / (a + b)", WARN, True)
        m2 = mark(100 * up_first(2, 1, OVER), 37, "with overshoot", YELLOW, True)
        m2[1].next_to(m2[0], LEFT, buff=0.15).align_to(m2[0], UP)
        m3 = mark(real, 37, f"real month {real:.1f}%", ACTIVITY, False)
        m3[1].next_to(m3[0], RIGHT, buff=0.15).align_to(m3[0], UP)
        z = (real - share.mean()) / share.std()
        self.say(f"And the real month? {{r}} {real:.1f} percent. It is {abs(z):.1f} spreads from the middle, so it looks like one more "
                 "coin toss.", r=FadeIn(m3))
        self.say("{t} The textbook ratio, a third, is outside the whole crowd. If that were your benchmark, you would announce a six point "
                 "edge. {o} Almost five of those points are overshoot.", t=FadeIn(m1), o=FadeIn(m2), pause=0.8)
        assert round(real - 100 / 3) == 6 and 4.5 < 100 * up_first(2, 1, OVER) - 100 / 3 < 5 and share.min() > 100 / 3
        self.clear_all(keep=[head])

        chart = at(axes(x=(0, 6, 1), y=(20, 70, 10), x_label="barriers (target, stop), in σ", y_label="events that hit the target first, %", width=10.5,
                        height=4.0, x_ticks={i + 0.5: f"({a:g}, {b:g})" for i, (a, b) in enumerate(CONFIGS)}), 0, -0.75)
        g_noise, g_real = VGroup(), VGroup()
        worst = 0.0
        for i, cfg in enumerate(CONFIGS):
            p = 100 * PLACEBO[cfg]
            lo, hi = p.mean() - 2 * p.std(), p.mean() + 2 * p.std()
            worst = max(worst, abs(100 * MIX[cfg][0] - p.mean()) / p.std())
            a_, b_ = chart.c2p(i + 0.5, lo), chart.c2p(i + 0.5, hi)
            g_noise.add(RoundedRectangle(width=0.5, height=b_[1] - a_[1], corner_radius=0.1, stroke_width=0, fill_color=NOISE, fill_opacity=0.45).move_to((a_ + b_) / 2))
            g_real.add(chart.dot(i + 0.5, 100 * MIX[cfg][0], ACTIVITY, 0.11))
        key = VGroup(T("placebo, ± 2 standard deviations", 26, NOISE), T("real month", 26, ACTIVITY)).arrange(RIGHT, buff=0.7)
        at(key, 3.0, 2.35)
        self.say("Try all six barrier settings. {n} Grey bars: the range of the placebo. {r} Blue dots: the real month. Every dot sits inside its bar.",
                 FadeIn(chart), n=[FadeIn(g_noise), FadeIn(key[0])], r=[FadeIn(g_real, lag_ratio=0.3, run_time=1.5), FadeIn(key[1])])
        assert worst < 2
        self.say("They all sit a little above the middle. But the six settings share the same month of prices, so that is one small hint, "
                 "not six of them.", Indicate(g_real, color=YELLOW, scale_factor=1.02))
        def focus(*on):
            """Keep some settings bright and dim the others."""
            return [m.animate(run_time=0.8).set_fill(opacity=full if not on or CONFIGS[i] in on else 0.2 * full)
                    for g, full in ((g_noise, 0.45), (g_real, 1.0)) for i, m in enumerate(g)]

        def note(text, cfg, y, color=WHITE):
            return T(text, 26, color).move_to(chart.c2p(CONFIGS.index(cfg) + 0.5, y))
        late = note("many events expire", (4.5, 4.5), 60, LIMIT).shift(LEFT * 0.85)
        self.say("We detect no drift in these labels, even though the price rose strongly that month. The barriers and the noise explain the mix. {w} And for the two "
                 "widest settings, where many events expire, our formulas no longer apply. The placebo still does.", w=[*focus((3, 3), (4.5, 4.5)), FadeIn(late)])
        hits = pct(MIX[(1, 2)][0])
        tag = note(f"{hits}%", (1, 2), float(hits), ACTIVITY).shift(RIGHT * 0.8)
        self.say(f"So when somebody tells you that {{i}} {hits} percent of their trades hit the target, ask how many coin tosses do the same. "
                 "Always show the noise benchmark next to the label mix.", i=[*focus((1, 2)), FadeOut(late), FadeIn(tag)], pause=0.8)
        lazy = pct(MIX[(2, 1)][1])
        same = VGroup(note(f"stop first: {lazy}%", (2, 1), 31, LOSS), note(f"always say −1: right {lazy}%", (2, 1), 26, WARN))
        self.say(f"The same trap catches models. {{c}} With a far target and a near stop, {{m}} a model that always says minus one is right "
                 f"{lazy} percent of the time here, and it knows nothing.", c=[*focus((2, 1)), FadeOut(tag), FadeIn(same[0])], m=FadeIn(same[1]), pause=0.6)
        self.clear_all()


class C10Side(Lecture):
    def construct(self):
        head = self.title("No side, no asymmetry", f"{K} · §3.5")
        chart = left(axes(x=(0, 10, 2), y=(-6, 6, 2), x_label="bars after the event", y_label="price change, %", width=7.4, height=4.3), -0.75)
        x = np.array([0, 0.8, -0.6, 0.9, 1.9, 1.2, 2.5, 3.4, 2.9, 4.3, 4.0])
        path = chart.line(range(11), x, ACTIVITY, 5)
        hi, lo = chart.hline(4, WHITE), chart.hline(-2, WHITE)
        q = VGroup(T("target?", 28).next_to(hi, RIGHT, buff=0.15), T("stop?", 28).next_to(lo, RIGHT, buff=0.15))
        self.say("A price rises by four percent. Is that a target, or a stop? {q} You cannot say. It depends on whether you were long "
                 "or short.", FadeIn(head), FadeIn(chart), Create(path, run_time=2), Create(hi), q=[FadeIn(q[0]), Create(lo), FadeIn(q[1])])

        def named(top, bottom, side):
            up_good = side > 0
            return [Transform(q[0], T(top, 28, GAIN if up_good else LOSS).next_to(hi, RIGHT, buff=0.15)),
                    Transform(q[1], T(bottom, 28, LOSS if up_good else GAIN).next_to(lo, RIGHT, buff=0.15)),
                    hi.animate(run_time=1).set_color(GAIN if up_good else LOSS), lo.animate(run_time=1).set_color(LOSS if up_good else GAIN)]
        self.say("For a buyer, {l} the top line is the target. {s} For a short seller, the same line is the stop.",
                 l=named("target (long)", "stop (long)", 1), s=named("stop (short)", "target (short)", -1))
        self.say("So until somebody picks a side, the two words mean nothing, and the barriers should be equal. The uneven barriers "
                 "earlier assumed a buyer.", pause=0.6)
        self.say("Now suppose the side is given: s, plus one for long, minus one for short. {flip} Multiply the return by it. A short on this "
                 "rising price becomes a falling line: a loss.",
                 flip=[path.animate(run_time=1.6).flip(axis=RIGHT, about_point=chart.c2p(0, 0)), FadeOut(q), FadeOut(hi), FadeOut(lo),
                       FadeOut(chart.y_label), FadeIn(T("return of the bet, %", 24, MUTED).move_to(chart.y_label, aligned_edge=LEFT))])
        t, sl = chart.hline(5, GAIN), chart.hline(-3, LOSS)
        lab = VGroup(T("profit-take", 28, GAIN).next_to(t, RIGHT, buff=0.15), T("stop-loss", 28, LOSS).next_to(sl, RIGHT, buff=0.15))
        self.say("In the direction of the bet, up is always good. {b} Target and stop have a meaning again, and they may sit at different "
                 "distances, on purpose.", b=[Create(t), Create(sl), FadeIn(lab)])
        hit = int(np.argmax(-x <= -3))
        early, late = chart.line(range(hit + 1), -x[:hit + 1], ACTIVITY, 5), chart.line(range(hit, 11), -x[hit:], NOISE, 3, stroke_opacity=0.45)
        out = VGroup(chart.dot(hit, -x[hit], LOSS, 0.13))
        out.add(T(f"stopped out at bar {hit}", 26, LOSS).next_to(out[0], DOWN, buff=0.35).shift(LEFT * 1.6))
        words = {7: "seven"}
        self.say(f"This bet touches its stop first, {{x}} at bar {words[hit]}. What the price does later no longer counts.",
                 x=[FadeOut(path), FadeIn(early), FadeIn(late), FadeIn(out)])
        eq = Math(r"\cssId{y}{y}=\mathbf{1}\{\cssId{r}{r}\cdot\cssId{s}{s}>0\}", scale=1.1).move_to([4.6, 0.2, 0])
        means = T("did this bet make money?", 28, MODEL).next_to(eq, DOWN, buff=0.4).set_x(4.6)
        self.say("And the label becomes a yes or no question. {eq} Did this bet make money? One if yes, zero if no. This one lost, so zero. {m} That is a meta-label.",
                 eq=Write(eq), m=[FadeIn(means), eq.light("y", MODEL)])
        split = VGroup(T("side: long or short?", 32, ACTIVITY), T("size: how much, or nothing?", 32, MODEL)).arrange(DOWN, buff=0.5, aligned_edge=LEFT)
        self.say("The model no longer picks the direction. It learns when the direction it was given is worth acting on.", pause=0.5)
        self.clear_all(keep=[head])
        at(split, 0, 0.2)
        self.say("Every trade has these two parts. {a} The side: long or short. {b} And the size: how much, including nothing at all. "
                 "Meta-labelling gives each part its own model.", a=FadeIn(split[0]), b=FadeIn(split[1]))
        self.clear_all()


def grid(n: int, cols: int, x: float, y: float, gap: float = 0.105) -> list[np.ndarray]:
    """Places for ``n`` dots, filled column by column from the top left corner (x, y)."""
    rows = int(np.ceil(n / cols))
    return [np.array([x + gap * (i // rows), y - gap * (i % rows), 0]) for i in range(n)]


class C11Gate(Lecture):
    def construct(self):
        head = self.title("A thousand bets and a gate", f"{K} · §3.6")
        rng = np.random.default_rng(2)
        win = rng.permutation(np.arange(1000) < 520)
        dots = VGroup(*[Dot(p, radius=0.05, color=NOISE) for p in grid(1000, 40, -6.5, 1.9, 0.13)])
        w_ids, l_ids = np.flatnonzero(win), np.flatnonzero(~win)
        tp, fn, fp, tn = w_ids[:240], w_ids[240:], l_ids[:160], l_ids[160:]
        kept = T("a primary model fires 1,000 times", 28, ACTIVITY).move_to([-3.95, -1.8, 0])
        self.say("Here are a thousand bets, invented for this example. {p} A first model, the primary, picked the side of each one. Its "
                 "job is to miss nothing, so it fires often, and it is often wrong.", FadeIn(head), FadeIn(dots, lag_ratio=0.002, run_time=2),
                 p=FadeIn(kept))
        self.say("{c} Afterwards we learn the truth. Five hundred and twenty made money, in green. Four hundred and eighty lost, in red.",
                 c=[d.animate(run_time=1).set_color(GAIN if g else LOSS) for d, g in zip(dots, win, strict=True)])
        gate = VGroup(Line([-0.3, 2.1, 0], [-0.3, 0.65, 0], color=MODEL, stroke_width=8), Line([-0.3, 0.05, 0], [-0.3, -1.4, 0], color=MODEL, stroke_width=8))
        gl = T("secondary model: act or pass?", 28, MODEL).move_to([3.3, 2.3, 0])
        self.say("A second model stands at the gate. {g} It does not change the direction. For each bet, it only says: act, or pass.",
                 g=[Create(gate), FadeIn(gl)])
        spots = grid(400, 20, 1.2, 1.6, 0.13)
        order = rng.permutation(np.concatenate([tp, fp]))
        self.say("It lets four hundred through. {m} The other six hundred stay behind.",
                 m=LaggedStart(*[dots[i].animate(run_time=0.8).move_to(s) for i, s in zip(order, spots, strict=True)], lag_ratio=0.004, run_time=2.6))
        # four piles
        piles = {"TP": (tp, -5.9, 1.55, GAIN), "FP": (fp, -2.9, 1.55, LOSS), "FN": (fn, -5.9, -1.15, GAIN), "TN": (tn, -2.9, -1.15, LOSS)}
        moves, tags = [], VGroup()
        for name, (ids, x, y, col) in piles.items():
            for i, s in zip(ids, grid(len(ids), 20, x, y), strict=True):
                moves.append(dots[i].animate(run_time=1.6).move_to(s).set_opacity(1 if name[1] == "P" else 0.4))
            tags.add(T(f"{name}  {len(ids)}", 28, col).move_to([x + 1.0, y + 0.32, 0]))
        rows = VGroup(T("act", 28, MODEL).rotate(PI / 2).move_to([-6.5, 0.9, 0]), T("pass", 28, MODEL).rotate(PI / 2).move_to([-6.5, -1.9, 0]))
        self.say("Sort them into four piles. {s} On top, the bets we acted on: true positives, which made money, and false positives, which lost. "
                 "{b} Below, the ones we passed on. A false negative is a winner we gave up. A true negative is a loss we avoided.",
                 FadeOut(gate), FadeOut(gl), FadeOut(kept), s=[*moves, FadeIn(rows[0]), FadeIn(tags[:2])], b=[FadeIn(rows[1]), FadeIn(tags[2:])])
        pr = Math(r"\text{precision}=\frac{\cssId{tp1}{TP}}{\cssId{tp2}{TP}+\cssId{fp}{FP}}=\frac{240}{400}=\cssId{v}{60\%}", scale=0.74).paint(tp=GAIN, fp=LOSS)
        rc = Math(r"\text{recall}=\frac{\cssId{tp1}{TP}}{\cssId{tp2}{TP}+\cssId{fn}{FN}}=\frac{240}{520}=\cssId{v}{46\%}", scale=0.74).paint(tp=GAIN, fn=GAIN)
        f1 = Math(r"F_1=\frac{2\cdot 0.60\cdot 0.46}{0.60+0.46}=\cssId{v}{0.52}", scale=0.74)
        VGroup(pr, rc, f1).arrange(DOWN, buff=0.5, aligned_edge=LEFT).move_to([3.4, 0.4, 0])
        ring = {"act": RoundedRectangle(width=5.45, height=2.35, corner_radius=0.15, color=YELLOW).move_to([-3.35, 1.05, 0]),
                "win": RoundedRectangle(width=2.45, height=5.05, corner_radius=0.15, color=YELLOW).move_to([-4.9, -0.3, 0])}
        self.say("Precision looks along the top row. {r} Of the bets we took, how many made money? {p} 240 out of 400: sixty percent.",
                 r=Create(ring["act"]), p=Write(pr))
        self.say("Recall looks down the green column. {r} Of all the winners, how many did we take? {p} 240 out of 520: forty six percent.",
                 r=Transform(ring["act"], ring["win"], run_time=1), p=Write(rc))
        self.say("F one is their harmonic mean. {f} If either one is low, it is low. Here it is 0.52.", FadeOut(ring["act"]), f=Write(f1))
        alone = VGroup(T("no gate: precision 52%, recall 100%", 26, MUTED), T("F1 = 0.68", 30, WHITE)).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        at(alone, 3.7, -2.5).align_to(pr, LEFT)
        self.say("Compare that with no gate at all. {a} Acting on everything has a recall of one, and a precision of fifty two percent. Its F one "
                 "is 0.68. So the gate raised precision by eight points, and F one went down. {l} It threw away more than half of the winners.",
                 a=FadeIn(alone), l=Indicate(VGroup(*[dots[i] for i in fn]), color=YELLOW, scale_factor=1.03), pause=0.8)
        self.clear_all()

        head = self.title("When does a filter raise F1?", f"{K} · §3.6")
        chart = left(axes(x=(0, 1, 0.2), y=(0, 100, 20), x_label="share of bets kept, k", y_label="precision the filter needs, %", width=7, height=4.2), -0.75)
        p = ValueTracker(0.52)

        def need(k):
            q = p.get_value()
            return q * (q + k) / (k * (1 + q))

        def curve():
            k0 = p.get_value() ** 2  # below this the filter would need more than 100%
            ks = np.linspace(max(k0, 0.02), 1, 80)
            return chart.line(ks, np.minimum(100, 100 * need(ks)), LIMIT, 5)
        c_ = always_redraw(curve)
        eq = Math(r"\cssId{P}{P}>\frac{p\,(p+\cssId{k1}{k})}{\cssId{k2}{k}\,(1+p)}", scale=1.1).paint(P=MODEL)
        at(eq, 4.6, 1.4)
        base = readout("primary's precision, p", p, lambda v: f"{100 * v:.0f}%", ACTIVITY, 28)
        at(base, 4.4, 0.1)
        needs = always_redraw(lambda: chart.dot(0.4, 100 * need(0.4), LIMIT, 0.12))
        bar = readout("needed at k = 0.4", lambda: need(0.4), lambda v: f"{100 * v:.0f}%", LIMIT, 28)
        bar.shift([base.get_left()[0] - bar.get_left()[0], -0.7 - bar.get_center()[1], 0])
        got = chart.dot(0.4, 60, MODEL, 0.12)
        gt = T("our gate: 60%", 26, MODEL).next_to(got, DOWN, buff=0.15)
        self.say("How good would the gate have to be? Let small p be the primary's precision, k the share of bets it keeps, and capital P the "
                 "precision on those. {eq} F one rises only above this line.", FadeIn(head), FadeIn(chart), FadeIn(c_), FadeIn(base),
                 eq=Write(eq))
        self.say(f"Our gate keeps forty percent, {{n}} so it would need {pct(0.52 * 0.92 / 0.4 / 1.52)} percent precision. {{g}} It has sixty.",
                 n=[FadeIn(needs), FadeIn(bar)], g=[FadeIn(got), FadeIn(gt)])
        perfect = 2 * 0.5 / 1.5
        assert perfect < 2 * 0.52 / 1.52
        best = VGroup(T("perfect gate, half the winners:", 26, MUTED), T(f"F1 = {perfect:.2f}, no gate 0.68", 26, WHITE)).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        best.move_to([0, -1.9, 0]).align_to(base, LEFT)
        self.say("Even a perfect gate can fail. {b} If it never lets a loser through, but keeps only half of the winners, its F one is 0.67. Still below no gate at all.",
                 b=FadeIn(best))
        self.say(f"Now make the primary worse. {{d}} If only twenty percent of its signals are right, the bar falls to "
                 f"{pct(0.2 * 0.6 / 0.4 / 1.2)} percent.", FadeOut(got), FadeOut(gt), FadeOut(best), d=to(p, 0.2, 3))
        self.say("So filtering raises F one when the primary is noisy, and the gate removes mostly losers. When the primary is already near fifty "
                 "percent, it is a tall order.", pause=0.6)
        self.clear_all(keep=[head])
        self.play(self.retitle(head, "What recall cannot see", f"{K} · §3.6"), run_time=0.6)
        pool = RoundedRectangle(width=5.6, height=3.0, corner_radius=0.2, color=ACTIVITY).move_to([-3.4, -0.1, 0])
        seen = VGroup(*[Dot(q_, radius=0.12, color=GAIN if k % 2 else LOSS) for k, q_ in enumerate(grid(40, 8, -5.7, 0.9, 0.5))])
        seen.move_to(pool)
        gone = VGroup(*[Circle(0.12, color=GAIN, stroke_width=3).move_to(q_) for q_ in grid(20, 4, 2.6, 0.9, 0.5)])
        in_t = T("signalled by the primary", 28, ACTIVITY).next_to(pool, UP, buff=0.2)
        out_t = T("winners it never signalled", 28, GAIN).move_to([in_t.get_x() + 6.9, in_t.get_y(), 0])
        lost_t = T("not in the score", 28, WARN).move_to([out_t.get_x(), -2.0, 0])
        gone.move_to([out_t.get_x(), pool.get_y(), 0])
        self.say("And recall has a blind spot. It counts only the chances that the primary saw. {o} The ones it never signalled {x} are missing from "
                 "the score.", Create(pool), FadeIn(seen), FadeIn(in_t), o=[FadeIn(gone), FadeIn(out_t)], x=FadeIn(lost_t), pause=0.6)
        self.clear_all()


class C12RealGate(Lecture):
    def construct(self):
        head = self.title("The same gate on real bets", f"{K} · Result 3 · measured")
        p, y = np.array(DATA["meta_p"]), np.array(DATA["meta_y"])
        n, base = len(y), DATA["meta_base"]
        z = (base - 0.5) / np.sqrt(0.25 / n)
        chart = left(axes(x=(0.40, 0.62, 0.05), y=(0, 220, 50), x_label="probability of a win, from the secondary model", y_label="number of bets", width=8.4,
                        height=4.2, x_ticks={v: f"{v:.2f}" for v in (0.40, 0.45, 0.50, 0.55, 0.60)}), -0.75)
        dots, side, stack = VGroup(), [], {}
        step = 0.01
        order = np.lexsort((np.arange(n), 1 - y))
        for i in order:
            k = int(np.clip((p[i] - 0.40) // step, 0, 21))
            m = stack.get(k, 0)
            stack[k] = m + 1
            dots.add(Dot(chart.c2p(0.40 + step * (k + 0.14 + 0.18 * (m % 5)), 5 * (m // 5) + 3), radius=0.028, color=GAIN if y[i] else LOSS))
            side.append(p[i])
        side = np.array(side)
        cut = ValueTracker(0.40)

        def kept():
            return p > cut.get_value() if cut.get_value() > 0.401 else np.ones(n, bool)
        taken = readout("bets taken", lambda: kept().sum(), "{:.0f}", WHITE, 28)
        prec = readout("precision", lambda: y[kept()].mean(), lambda v: f"{100 * v:.1f}%", GAIN, 28)
        err = readout("± one std. error", lambda: np.sqrt(0.25 / kept().sum()), lambda v: f"{100 * v:.1f} pts", MUTED, 28)
        VGroup(taken, prec, err).arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to([4.75, 1.0, 0])
        homes = [d.get_center() for d in dots]
        for d, q_ in zip(dots, grid(n, 84, -5.4, 1.85, 0.13), strict=True):
            d.move_to(q_).scale(1.6)
        hues = [d.get_color() for d in dots]
        dots.set_color(NOISE)
        facts = VGroup(T(f"{n:,} bets", 30, WHITE), T(f"{100 * base:.1f}% made money", 30, GAIN),
                       T(f"{z:.1f} standard errors above a coin", 30, MUTED)).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        at(facts, 0, -2.0).align_to(dots, LEFT)
        self.say(f"Now the real thing. The primary bets in the direction of every CUSUM breakout. {{c}} That gives {n:,} bets with complete features, {{d}} and "
                 f"{100 * base:.1f} percent of them made money.", FadeIn(head), FadeIn(dots, run_time=1.5), c=FadeIn(facts[0]),
                 d=[*[d.animate(run_time=1).set_color(h_) for d, h_ in zip(dots, hues, strict=True)], FadeIn(facts[1])])
        self.say(f"That is {z:.1f} standard errors above a coin. Not enough to call it an edge.", FadeIn(facts[2]))
        self.say("The secondary is a random forest on simple bar features. {go} It gives every bet a probability of winning.", FadeOut(facts),
                 go=[*[d.animate(run_time=2).move_to(h_).scale(1 / 1.6) for d, h_ in zip(dots, homes, strict=True)], FadeIn(chart)])
        blocks = VGroup(*[Rectangle(width=1.5, height=0.32, stroke_width=0, fill_color=NOISE, fill_opacity=0.5) for _ in range(5)]).arrange(RIGHT, buff=0.08)
        at(blocks, 0, 2.4).align_to(chart.xaxis, LEFT)
        turn = ValueTracker(0)
        scored = always_redraw(lambda: Rectangle(width=1.5, height=0.32, stroke_width=0, fill_color=MODEL, fill_opacity=1).move_to(blocks[int(min(turn.get_value(), 4))]))
        b_t = T("scored", 26, MODEL).next_to(blocks, RIGHT, buff=0.25)
        self.say("To keep it honest, {b} we cut the month into five blocks of time. {t} Each block is scored by a forest trained on the other four, leaving out "
                 "any bets that overlap it.", FadeIn(taken), FadeIn(prec), FadeIn(err), b=FadeIn(blocks), t=[FadeIn(scored), FadeIn(b_t), turn.animate(run_time=5, rate_func=linear).set_value(4.99)])
        self.say("Look how the colours mix. Winners and losers sit almost on top of each other.", FadeOut(VGroup(blocks, b_t)), FadeOut(scored),
                 Indicate(chart.x_label, color=MODEL), pause=0.5)
        ask = T("At 0.55, how far will precision rise?", 30, LIMIT).move_to([-2.0, 2.3, 0])
        self.say("Your last prediction. We will close the gate from the left, until only the bets above 0.55 pass. How far does precision rise?",
                 FadeIn(ask))
        self.countdown(5)
        line = always_redraw(lambda: chart.vline(cut.get_value(), MODEL, dashed=False, width=5))

        def dim(m):
            for d, v in zip(m, side, strict=True):
                d.set_opacity(1 if v > cut.get_value() or cut.get_value() <= 0.401 else 0.13)
        dots.add_updater(dim)
        at55 = p > 0.55
        self.say(f"Half way: {{h}} above 0.5, {(p > 0.5).sum():,} bets, and {100 * y[p > 0.5].mean():.1f} percent. {{f}} Above 0.55, only {at55.sum()} bets are "
                 f"left, and {100 * y[at55].mean():.1f} percent of them win.", FadeOut(ask), FadeIn(line), h=to(cut, 0.5, 2.5), f=to(cut, 0.55, 2.5))
        self.say(f"It looks like a lift. But watch the error. {{e}} With {at55.sum()} bets, a fair coin wanders by {100 * np.sqrt(0.25 / at55.sum()):.1f} points either "
                 "way. We need a fairer test.", e=Indicate(err, color=YELLOW, scale_factor=1.04), pause=0.6)
        dots.clear_updaters()
        self.clear_all(keep=[head])

        q = np.array(DATA["meta_q"])
        chart = left(axes(x=(0.44, 0.56, 0.02), y=(40, 68, 5), x_label="the secondary model's threshold", y_label="precision of the bets taken, %", width=8.6, height=4.2,
                        x_ticks={v: f"{v:.2f}" for v in (0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56)}, y_ticks=[40, 45, 50, 55, 60, 65]), -0.75)
        lo, hi = 100 * np.array(DATA["meta_lo"]), 100 * np.array(DATA["meta_hi"])
        band = Polygon(*[chart.c2p(a, b) for a, b in zip(q, hi, strict=True)], *[chart.c2p(a, b) for a, b in zip(q[::-1], lo[::-1], strict=True)],
                       color=NOISE, stroke_width=0, fill_opacity=0.35)
        lines = VGroup(*[chart.line(q, [None if v is None else 100 * v for v in ln], ACTIVITY, 3) for ln in DATA["meta_lines"]])
        flat = chart.hline(100 * base, WHITE, width=2)
        key = VGroup(T("shuffled labels", 26, NOISE), T("5th to 95th percentile", 24, NOISE), T("real, six seeds", 26, ACTIVITY), T("no gate", 26, WHITE)
                     ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([4.7, 1.4, 0])
        self.say("Shuffle the answers, so that there is nothing to learn, and train the same forest again. A hundred times. {b} The grey band is what "
                 "luck alone reaches. It opens up on the right, where few bets remain.", FadeIn(chart), Create(flat), FadeIn(key[3]),
                 b=[FadeIn(band), FadeIn(key[:2])])
        k = int(np.argmin(np.abs(q - 0.55)))
        at_k = np.array([ln[k] for ln in DATA["meta_lines"]]) * 100
        above = int((at_k > hi[k]).sum())
        words = ("none", "one", "two", "three", "four", "five", "six")
        self.say("Now the real answers, with six random seeds. {l} At low thresholds, they stay inside the band. On the right, they climb to its top, "
                 f"and past it. At 0.55, {words[above]} of the six are above.", l=[Create(lines, lag_ratio=0.1, run_time=2.5), FadeIn(key[2])])
        ring = Circle(0.4, color=YELLOW).move_to(chart.c2p(q[k], at_k.mean())).stretch_to_fit_height(1.5)
        auc, fake = DATA["meta_auc"], DATA["meta_fake_auc"]
        self.say("Is that a discovery? {r} Slow down. We looked at thirteen thresholds, and at the best of six lines. So let us ask two fair questions.",
                 r=Create(ring), pause=0.4)
        assert len(q) == 13
        self.clear_all(keep=[head])

        auc, fake = DATA["meta_auc"], DATA["meta_fake_auc"]
        lift = (np.mean(auc) - fake[0]) / fake[1]
        assert 1.0 < lift < 1.6
        nl = at(axes(x=(0.44, 0.56, 0.02), y=(0, 3, 1), x_label="AUC: the chance that a random winner is ranked above a random loser", y_label=" · ",
                     width=10.5, height=2.4, x_ticks={v: f"{v:.2f}" for v in (0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56)}, y_ticks=[]), 0, -1.0)
        VGroup(nl.y_label, nl.yaxis).set_opacity(0)
        spread = Line(nl.c2p(fake[0] - fake[1], 1), nl.c2p(fake[0] + fake[1], 1), color=NOISE, stroke_width=16)
        f_t = T(f"shuffled: {fake[0]:.3f} ± {fake[1]:.3f}", 28, NOISE).next_to(spread, UP, buff=0.25).shift(LEFT * 1.2)
        reals = VGroup(*[nl.dot(a, 1, ACTIVITY, 0.1) for a in auc])
        r_t = T(f"real: {min(auc):.3f} to {max(auc):.3f}", 28, ACTIVITY).next_to(reals, UP, buff=0.95).align_to(reals, LEFT)
        self.say("First, does the forest rank bets well overall? {f} Take a random winner and a random loser. The AUC is the chance that the winner gets the "
                 "higher score. Shuffled answers give about a half. {r} "
                 f"The real ones give {min(auc):.3f} to {max(auc):.3f}. That is about {lift:.1f} standard deviations away. Little better than luck.",
                 FadeIn(nl), f=[FadeIn(spread), FadeIn(f_t)], r=[FadeIn(reals), FadeIn(r_t)], pause=0.6)
        self.clear_all(keep=[head])

        best, luck = 100 * np.median(DATA["meta_best"]), 100 * np.array(DATA["meta_fake_best"])
        beat = int((luck >= best).sum())
        assert len(luck) == 100 and beat == 1 and round(best) == 9
        chart = at(axes(x=(-1, 14, 2), y=(0, 24, 5), x_ticks={v: str(v) for v in range(0, 15, 2)}, x_label="best precision gain over all thresholds, points", y_label="number of shuffles", width=10.5, height=3.9), 0, -0.8)
        assert luck.min() > -1 and luck.max() < 14
        dots, height = VGroup(), {}
        for v in np.sort(luck):
            k = np.floor(v / 0.5) * 0.5 + 0.25
            height[k] = height.get(k, 0) + 1
            dots.add(Dot(chart.c2p(k, height[k] - 0.5), radius=0.075, color=YELLOW if v >= best else NOISE))
        assert max(height.values()) <= 24
        mark = chart.vline(best, ACTIVITY, False, y1=20, width=5)
        m_t = T(f"real, middle seed: +{best:.0f} points", 28, ACTIVITY).next_to(mark, RIGHT, buff=0.2).align_to(mark, UP)
        self.say("Second, what about the few most confident bets? {d} Let every shuffle pick its own best threshold, just as we did. Each dot is the "
                 "largest gain that one shuffle could find.", FadeIn(chart), d=LaggedStart(*[FadeIn(d, shift=DOWN * 0.4) for d in dots], lag_ratio=0.03, run_time=3))
        self.say(f"Now the real answers. {{m}} About {best:.0f} points. {{o}} Only one shuffle in a hundred did as well. And this test already pays for "
                 "searching through the thresholds. That looks like a discovery.", m=FadeIn(mark, m_t), o=Indicate(dots[-1], color=YELLOW, scale_factor=2.5), pause=0.6)
        self.clear_all(keep=[head])

        self.play(self.retitle(head, "Does the lead survive?", f"{K} · Result 3 · measured"))
        few = [n_ for row in DATA["meta_taken"] for n_ in row[-2:]]  # thresholds 0.55 and 0.56
        most, least = max(few), min(few)
        spots = grid(n, 84, -5.4, 1.85, 0.13)
        field = VGroup(*[Dot(q_, radius=0.045, color=NOISE) for q_ in spots])
        kept_ = VGroup(*[Dot(q_, radius=0.06, color=YELLOW if k < least else ACTIVITY) for k, q_ in enumerate(spots[:most])])
        whole = T(f"all {n:,} bets", 28, NOISE).move_to([-5.4, -1.15, 0], aligned_edge=LEFT)
        left_ = T(f"only {least} to {most} pass a high threshold", 30, YELLOW).move_to([-5.4, -1.15, 0], aligned_edge=LEFT)
        same = T("one month · one coin · six seeds that share these bets", 28, WHITE).move_to([-5.4, -1.85, 0], aligned_edge=LEFT)
        change = T("change one thing: the width of the barriers", 30, MODEL).move_to([-5.4, -2.6, 0], aligned_edge=LEFT)
        self.say(f"But look at how little it rests on. Here are all {n:,} bets, {{few}} and only {least} to {most} of them pass a high threshold. {{same}} They come from "
                 "one month of one coin, and the six seeds share them. We also ran this analysis several times while fixing it, which no test here accounts for.",
                 FadeIn(field), FadeIn(whole), few=[field.animate.set_opacity(0.3), FadeIn(kept_), FadeOut(whole), FadeIn(left_)], same=FadeIn(same))
        self.say("So before we celebrate, {c} change one thing that should not matter to a real effect: the width of the barriers.", c=FadeIn(change), pause=0.5)
        self.clear_all(keep=[head])

        chart = left(axes(x=(0, 20, 5), y=(-6, 6, 2), x_label="bars after the event", y_label="return, in σ of one bar", width=5.6, height=4.1), -0.75)
        b = Barriers(chart, EVENT / SIGMA, 1, 1, 20)

        def crowd(hits, n, x, y, cols):
            g = VGroup(*[Dot(q_, radius=0.085, color=YELLOW if k < hits else NOISE) for k, q_ in enumerate(grid(n, cols, x, y, 0.24))])
            return g
        x0 = 1.3
        a1 = VGroup(T(f"barriers at 1σ: +{best:.0f} points", 28, ACTIVITY).move_to([x0, 2.2, 0], aligned_edge=LEFT), crowd(beat, 100, x0 + 0.1, 1.7, 20),
                    T(f"matched by {beat} in 100", 26, YELLOW).move_to([x0, 0.35, 0], aligned_edge=LEFT))
        a2 = VGroup(T(f"barriers at 4.5σ: +{WIDE['gain']} points", 28, ACTIVITY).move_to([x0, -0.7, 0], aligned_edge=LEFT), crowd(WIDE["match"], WIDE["of"], x0 + 0.1, -1.2, 20),
                    T(f"matched by {WIDE['match']} in {WIDE['of']}", 26, YELLOW).move_to([x0, -1.95, 0], aligned_edge=LEFT))
        auc1 = T(f"AUC {np.mean(auc):.3f}", 26, WHITE).next_to(a1[2], RIGHT, buff=0.5)
        auc2 = T(f"AUC {WIDE['auc']:.3f}", 26, WHITE).next_to(a2[2], RIGHT, buff=0.5)
        for t_, by in ((auc1, a1[2]), (auc2, a2[2])):
            t_.shift([0, by.baseline - t_.baseline, 0])
        a1.add(auc1)
        self.say("Here is what we had. {one} With barriers at one sigma, nine points, matched by one shuffle in a hundred.", FadeIn(chart), FadeIn(b), one=FadeIn(a1))
        self.say("Now move them out {go} to sigma times the square root of twenty, the width that fits a twenty bar expiry. Label again, train again.",
                 go=[to(b.up, 4.47, 2.5), to(b.dn, 4.47, 2.5)], pause=0.5)
        self.say(f"The gain drops to {WIDE['gain']} points. {{n}} And of {WIDE['of']} sets of fake answers, made by sliding the real ones along in time so that their overlap stays intact, {WIDE['match']} do as well. "
                 f"The AUC falls too, {{auc}} to {WIDE['auc']:.3f}.", FadeIn(a2[0]), auc=FadeIn(auc2), n=[FadeIn(a2[1], lag_ratio=0.1), FadeIn(a2[2])], pause=0.8)
        end = T("no evidence that this filter works", 27, WARN).move_to([x0, -2.8, 0], aligned_edge=LEFT)
        self.say("It is gone. A promising number on one set-up, and nothing on the next, is what luck looks like. A small edge could still be hiding: this many bets "
                 "cannot rule one out. But {v} we have no evidence that the filter works.", v=FadeIn(end), pause=0.8)
        self.say("Had we stopped at the first test, we would have reported a discovery.", pause=1.0)
        self.clear_all()

        ret = DATA["meta_ret_bp"]
        head = self.title("A win rate is not a profit", f"{K} · Result 3 · measured")
        nl = at(axes(x=(-12, 12, 4), y=(0, 3, 1), x_label="basis points per bet", y_label=" · ", width=10.5, height=2.6, y_ticks=[]), 0, -1.0)
        VGroup(nl.y_label, nl.yaxis).set_opacity(0)
        zero = nl.vline(0, NOISE, dashed=False, width=2)
        wl = VGroup(T(f"average win +{ret['win']:.0f} bp", 32, GAIN), T(f"average loss −{abs(ret['loss']):.0f} bp", 32, LOSS)).arrange(RIGHT, buff=1.2)
        wide_ = 10.5
        won_ = Rectangle(width=wide_ * base, height=0.6, stroke_width=0, fill_color=GAIN, fill_opacity=0.6).move_to([wide_ * (base - 1) / 2, 2.0, 0])
        lost_ = Rectangle(width=wide_ * (1 - base), height=0.6, stroke_width=0, fill_color=LOSS, fill_opacity=0.6).move_to([wide_ * base / 2, 2.0, 0])
        rate = VGroup(won_, lost_, T(f"{100 * base:.1f}% win", 28).move_to(won_), T(f"{100 * (1 - base):.1f}% lose", 28).move_to(lost_))
        at(wl, 0, 1.2)
        self.say(f"And even a good win rate is not a profit. Take the primary alone. {{w}} The average win was {ret['win']:.0f} basis points. The average loss was {abs(ret['loss']):.0f}.",
                 FadeIn(head), FadeIn(rate), w=FadeIn(wl))
        m = nl.dot(ret["mean"], 1.9, ACTIVITY, 0.13)
        e = Line(nl.c2p(ret["mean"] - ret["se"], 1.9), nl.c2p(ret["mean"] + ret["se"], 1.9), color=ACTIVITY, stroke_width=6)
        ml = T(f"mean bet +{ret['mean']:.1f} ± {ret['se']:.1f} bp", 28, ACTIVITY).next_to(e, RIGHT, buff=0.25)
        fee = Line(nl.c2p(0, 0.6), nl.c2p(-10, 0.6), color=WARN, stroke_width=16)
        fl = T("taker fees, 5 bp in and 5 bp out", 28, WARN).next_to(fee, UP, buff=0.2).align_to(fee, RIGHT).shift(LEFT * 0.15)
        self.say(f"Together, the mean bet earned {ret['mean']:.1f} basis points, {{m}} with a standard error of {ret['se']:.1f}. {{f}} A taker fee of five basis points to get in, "
                 "and five to get out, is far larger.", FadeIn(nl), FadeIn(zero), m=[FadeIn(e), FadeIn(m), FadeIn(ml)], f=[GrowFromEdge(fee, RIGHT), FadeIn(fl)], pause=0.8)
        self.say("So whether fewer, better bets are a good trade depends on you. With the same size per bet, total profit can fall. If capital is "
                 "scarce, or costs are high, being selective pays. Judge a filter by the money left after costs, not by a single score.", pause=0.6)
        self.clear_all()


class C13Using(Lecture):
    def construct(self):
        head = self.title("Why split the decision?", f"{K} · §3.7")
        box = [RoundedRectangle(width=3.7, height=1.5, corner_radius=0.2, color=c).move_to([x, 1.1, 0]) for c, x in ((ACTIVITY, -4.4), (MODEL, 1.0))]
        lab = VGroup(T("primary: the side", 28, ACTIVITY).move_to(box[0]), T("secondary: the size", 28, MODEL).move_to(box[1]))
        arr = VGroup(Arrow(box[0].get_right(), box[1].get_left(), color=NOISE, buff=0.1), Arrow(box[1].get_right(), [4.6, 1.1, 0], color=NOISE, buff=0.1))
        bet = VGroup(T("bet", 28, WHITE).move_to([5.3, 1.1, 0]))
        self.say("Why use two models, and not one? {a} Because the side can now come from something you can explain: a rule, an economic theory, a person.",
                 FadeIn(head), FadeIn(lab), Create(box[0]), Create(box[1]), FadeIn(arr), FadeIn(bet), a=Indicate(lab[0], color=ACTIVITY))
        tb = RoundedRectangle(width=3.7, height=1.2, corner_radius=0.2, color=LIMIT).move_to([1.0, -1.5, 0])
        tb_t = T("triple barrier", 28, LIMIT).move_to(tb)
        past = DashedVMobject(CubicBezier(box[0].get_bottom(), box[0].get_bottom() + DOWN * 1.6, tb.get_left() + LEFT * 2.6, tb.get_left() + LEFT * 0.35, color=LIMIT), num_dashes=22)
        tip1 = Arrow(tb.get_left() + LEFT * 0.4, tb.get_left(), color=LIMIT, buff=0.02, max_tip_length_to_length_ratio=0.8)
        teach = DashedLine(tb.get_top(), box[1].get_bottom() + DOWN * 0.3, color=LIMIT)
        tip2 = Arrow(box[1].get_bottom() + DOWN * 0.4, box[1].get_bottom(), color=LIMIT, buff=0.02, max_tip_length_to_length_ratio=0.8)
        study = VGroup(tb, tb_t, past, tip1, teach, tip2, T("past sides", 26, LIMIT).move_to([-3.2, -2.0, 0]), T("labels, 1 or 0", 26, LIMIT).move_to([2.6, -0.3, 0]),
                       T("training only", 28, LIMIT).move_to([4.6, -1.5, 0]))
        self.say("Where is the triple barrier? {t} Only in training. It takes past sides, waits for the first touch, and tells the second model which of them made money. "
                 "{l} When a live signal arrives, it goes straight along the top. Nobody knows its first touch yet.", t=FadeIn(study),
                 l=[ShowPassingFlash(Line(box[0].get_left(), [4.6, 1.1, 0], color=YELLOW, stroke_width=8), time_width=0.4, run_time=2.5)], pause=0.5)
        self.play(FadeOut(study), run_time=0.6)
        goods = [("ML cannot flip the side,", "but it can still oversize the worst bets"),
                 ("one filter for longs, one for shorts,", "but every model is another trial"),
                 ("effort goes into size, often the costlier error,", "but the features must know something")]
        rows = VGroup(*[VGroup(T(a, 26, GAIN), T(b, 26, WARN)).arrange(RIGHT, buff=0.25, aligned_edge=UP) for a, b in goods]).arrange(DOWN, buff=0.45, aligned_edge=LEFT)
        for r in rows:
            r[1].shift([0, r[0].baseline - r[1].baseline, 0])
        at(rows, 0, -1.6)
        self.say("{a} Machine learning cannot flip the side, so when it overfits, only the size is wrong. But it can still put the largest size on the worst bets. "
                 "{b} You can train separate filters, for longs, for shorts, for each kind of market. But every extra model is another trial, as chapter "
                 "eleven will explain.", a=FadeIn(rows[0]), b=FadeIn(rows[1]))
        self.say("{c} And it puts the effort into size, where mistakes are often expensive. But a filter can only remove bad bets that it can recognise. If "
                 "the features say nothing, precision stays where it was.", c=FadeIn(rows[2]), pause=0.6)
        self.clear_all(keep=[head])

        frame, features, cells = VGroup(), VGroup(), VGroup()
        for i, s in enumerate(("coin says long", "coin says short")):
            frame.add(T(s, 26, ACTIVITY).move_to([-4.0, 0.6 - 1.4 * i, 0]))
            for j, f in enumerate(("forecast up", "forecast down")):
                ok = i == j
                sq = Rectangle(width=3.4, height=1.3, stroke_width=2, color=NOISE).move_to([-0.6 + 3.5 * j, 0.6 - 1.4 * i, 0])
                frame.add(sq)
                cells.add(VGroup(sq.copy().set_stroke(GAIN if ok else NOISE).set_fill(GAIN if ok else NOISE, 0.35 if ok else 0.08),
                                 T("agree: keep" if ok else "disagree: drop", 28, GAIN if ok else NOISE).move_to(sq)))
                if i == 0:
                    t = T(f, 26, MODEL).set_x(sq.get_x())
                    features.add(t.shift([0, sq.get_top()[1] + 0.25 - t.baseline, 0]))
        in1 = T("input 1: the side", 26, ACTIVITY).move_to([-4.0, 2.1, 0])
        in2 = T("input 2: the features", 26, MODEL).move_to([1.15, 2.1, 0])
        in2.shift([0, in1.baseline - in2.baseline, 0])
        self.say("A strange case. Suppose the side is a coin toss, {s} and we tell the filter which way it fell. {f} Suppose, too, that the features really do "
                 "forecast direction. {g} Then the filter can see where the two agree. It keeps those bets, and precision goes up.", FadeIn(frame), s=FadeIn(in1),
                 f=[FadeIn(features), FadeIn(in2)], g=FadeIn(cells, lag_ratio=0.2, run_time=1.5))
        warn = T("the filter has become the real direction model", 30, WARN).move_to([0, -2.6, 0])
        self.say("It worked, {w} but only because the filter has quietly become the real direction model. So a primary without an edge is a warning. It is "
                 "not proof that filtering is hopeless.", w=FadeIn(warn), pause=0.6)
        self.clear_all()

        head = self.title("People choose, models size", f"{K} · §3.8")
        line = Line([-5.8, -0.3, 0], [5.8, -0.3, 0], color=NOISE, stroke_width=3)
        call = VGroup(Dot([-4, -0.3, 0], color=ACTIVITY, radius=0.13), T("analyst's call: long", 28, ACTIVITY).move_to([-4, 0.3, 0]))
        end = VGroup(Dot([2.6, -0.3, 0], color=GAIN, radius=0.13), T("first touch: +1", 28, GAIN).move_to([2.6, 0.3, 0]))
        feat = VGroup(T("known at the call:", 26, MODEL), T("volatility, crowding,", 26, MODEL),
                      T("track record", 26, MODEL)).arrange(DOWN, buff=0.15, aligned_edge=LEFT).move_to([-5.2, -1.5, 0])
        size = T("P(win) sets the size", 28, MODEL).move_to([-4, 1.35, 0])
        self.say("The first model does not have to be a model. {c} Let an analyst make the call. Record it with its time, its direction, and its barriers. "
                 "{e} Later, the triple barrier says whether it made money.", FadeIn(head), Create(line), c=FadeIn(call), e=FadeIn(end))
        self.say("Then train a second model on what was known at the time of the call. {f} {s} Its probability sets the size of the next one. The person keeps "
                 "the direction. The data decides how much conviction it deserves. The book calls this quantamental.", f=FadeIn(feat), s=FadeIn(size))
        edit = CurvedArrow(end[0].get_center() + DOWN * 0.15, call[0].get_center() + DOWN * 0.15 + RIGHT * 0.2, angle=-1.1, color=WARN, stroke_width=5)
        edit_t = T("notes edited after the close", 28, WARN).move_to([-0.2, -2.0, 0])
        self.say("One danger. {x} If the analyst tidies up the notes after the trade closes, the outcome travels back into the features. Keep a log that can only "
                 "be added to.", x=[Create(edit, run_time=1.2), FadeIn(edit_t)])
        self.clear_all(keep=[head])
        folds = VGroup(*[Rectangle(width=0.95, height=0.42, stroke_width=0, fill_color=ACTIVITY if i == j else NOISE, fill_opacity=0.9 if i == j else 0.3)
                         .move_to([-5.0 + 1.03 * j, 1.0 - 0.52 * i, 0]) for i in range(5) for j in range(5)])
        diag = VGroup(*[folds[6 * i] for i in range(5)])
        rest = VGroup(*[m for m in folds if m not in diag.submobjects])
        f_t = T("five copies of the primary, one per row", 26, WHITE).next_to(folds, UP, buff=0.25).align_to(folds, LEFT)
        r_t = T("rows it trains on", 26, NOISE).next_to(folds, DOWN, buff=0.25).align_to(folds, LEFT)
        d_t = T("rows it predicts", 26, ACTIVITY).next_to(r_t, RIGHT, buff=0.5)
        d_t.shift([0, r_t.baseline - d_t.baseline, 0])
        flt = RoundedRectangle(width=3.4, height=1.2, corner_radius=0.2, color=MODEL).move_to([4.4, 0, 0])
        flow = VGroup(Arrow([-0.2, 0, 0], flt.get_left(), color=ACTIVITY, buff=0.1), flt, T("the filter", 28, MODEL).move_to(flt))
        self.say("What if the primary is itself a trained model? {o} Then feed the filter only its out of fold predictions: {d} each one made by a copy that never "
                 "trained on that row. {f} On its own training data, any model looks better than it is.", FadeIn(rest), FadeIn(f_t),
                 o=[FadeIn(r_t)], d=[FadeIn(diag, lag_ratio=0.3, run_time=1.8), FadeIn(d_t)], f=FadeIn(flow))
        calls = 300
        wide_t = T(f"{calls} calls: win rate ± {100 * np.sqrt(0.25 / calls):.1f} points", 30, WARN).move_to([0, -2.8, 0])
        self.say(f"A few hundred calls is also a small sample. {{e}} With {calls}, the standard error of the win rate alone is {100 * np.sqrt(0.25 / calls):.1f} points.",
                 e=FadeIn(wide_t), pause=0.6)
        self.clear_all()

        head = self.title("Labels too rare to learn", f"{K} · §3.9")
        share = np.array([0.60, 0.37, 0.03])

        def strip(s, cols=(GAIN, LOSS, LIMIT), y=0.9):
            g, x = VGroup(), -5.0
            for v, c in zip(s, cols, strict=True):
                g.add(Rectangle(width=max(10 * v, 1e-3), height=1.0, stroke_width=0, fill_color=c, fill_opacity=0.85).move_to([x + 5 * v, y, 0]))
                x += 10 * v
            return g
        s = strip(share)
        tags = VGroup(T("+1: 60%", 28).move_to([-2, 1.75, 0]), T("−1: 37%", 28).move_to([2.6, 1.75, 0]), T("0: 3%", 28, LIMIT).move_to([5.0, 1.75, 0]))
        self.say(f"One last problem. Suppose that in every hundred labels, {pct(share[0])} are plus one, {pct(share[1])} are minus one, {{s}} and only {pct(share[2])} are zeros. "
                 "A model can ignore the zeros completely, and lose almost nothing on accuracy.",
                 FadeIn(head), FadeIn(s), FadeIn(tags), s=Indicate(VGroup(s[2], tags[2]), color=YELLOW, scale_factor=1.3))
        kept = share[:2] / share[:2].sum()
        self.say(f"The book's cure is blunt. {{d}} Drop the rarest class, and compute the shares again. Now they are {pct(kept[0])} and {pct(kept[1])}. Repeat until every class is "
                 "common enough, or only two are left.",
                 d=[Transform(s, strip([*kept, 0])), FadeOut(tags[2]), Transform(tags[0], T(f"+1: {pct(kept[0])}%", 28).move_to([-2, 1.75, 0])),
                    Transform(tags[1], T(f"−1: {pct(kept[1])}%", 28).move_to([2.6, 1.75, 0]))])
        opts = T("or merge it · or weight it more · or redesign the barriers", 28, WHITE).move_to([0, -0.35, 0])
        self.say("You can also merge it with a neighbour, {o} or give it more weight, or ask why it is so rare.", o=FadeIn(opts))
        tight, wide = MIX[(1, 1)], MIX[(4.5, 4.5)]
        s2 = strip(tight, y=-1.9)
        lb = T("our real events, barriers at 1σ", 26, MUTED).move_to([0, -1.1, 0])
        self.say("In our data, with barriers at one sigma, almost no event reaches the expiry. {t} A label for that would be hopeless to learn. {w} Move the barriers to four "
                 f"and a half sigma, and it is {pct(wide[2], 1)} percent of the events.", t=[FadeIn(s2), FadeIn(lb)],
                 w=[Transform(s2, strip(wide, y=-1.9), run_time=1.8), Transform(lb, T("our real events, barriers at 4.5σ", 26, MUTED).move_to([0, -1.1, 0]))])
        self.say("A class that almost never happens can be a sign that you did not set up the trade you meant.", pause=0.6)
        self.clear_all()


class C14Wrap(Lecture):
    def construct(self):
        head = self.title("Check yourself", K)
        ask = VGroup(T("A random walk, checked once per bar.", 34), T("Target at +3σ, stop at −1σ.", 34),
                     T("How often does the target come first?", 34, LIMIT)).arrange(DOWN, buff=0.45).move_to([0, 0.9, 0])
        self.say("One question before you go. A random walk, checked once per bar. A target at three sigma, and a stop at one. How often does the target come first?",
                 FadeIn(head), FadeIn(ask))
        self.countdown(6)
        ans = Math(r"\frac{1+0.583}{3+1+1.166}\approx 31\%", GAIN, 1.2).move_to([0, -1.8, 0])
        assert round(100 * up_first(3, 1, OVER)) == 31
        self.say("{a} Thirty one percent. If you said a quarter, you forgot the overshoot.", a=Write(ans), pause=0.8)
        self.clear_all()

        head = self.title("What goes wrong in practice", K)
        chart = left(axes(x=(0, 20, 5), y=(-4, 7, 2), x_label="bars after the event", y_label="return, in σ of one bar", width=7.0, height=4.2, y_ticks=[-4, -2, 0, 2, 4, 6]), -0.75)
        b = Barriers(chart, EVENT / SIGMA, 2, 2, 20)
        now = {}

        def tip(text):
            new = T(text, 28, WARN).move_to([1.6, 1.8 - 0.62 * len(now), 0], aligned_edge=LEFT)
            now[text] = new
            return FadeIn(new, shift=RIGHT * 0.2)
        peek = Polygon(*[chart.c2p(x, y) for x, y in ((5, -4), (20, -4), (20, 7), (5, 7))], color=WARN, stroke_width=0, fill_opacity=0.2)
        life = Line(chart.c2p(0, -3.4), chart.c2p(5, -3.4), color=GAIN, stroke_width=12)
        self.say("Let us use our path once more, to see what goes wrong in practice. {a} First, a sigma that has seen the future.", FadeIn(head), FadeIn(chart), FadeIn(b),
                 a=[FadeIn(peek), tip("σ that knows the future")])
        self.say("{b} Barriers that move while the trade is open. {c} An end time that nobody kept.", FadeOut(peek),
                 b=[tip("barriers that move mid-trade"), b.up.animate(run_time=1.6, rate_func=lambda t: np.sin(2 * PI * t) * 0.5).set_value(4)],
                 c=[FadeIn(life), tip("end times thrown away")])
        self.say("{d} Tight barriers with a distant expiry, so the labels describe one bar of noise. {e} Uneven barriers before anyone has chosen a side.",
                 d=[to(b.up, 1, 1), to(b.dn, 1, 1), FadeOut(life), tip("tight barriers, distant expiry")],
                 e=[to(b.up, 4, 1), tip("uneven barriers without a side")])
        self.say("{f} A label mix without a noise benchmark. {g} A lift on a handful of bets, with no error bar. {h} A filter judged by its F one, instead of by the money it "
                 "makes after costs. {i} And a filter that is expected to create information, when neither the side nor the features hold any.", f=tip("no noise benchmark"), g=tip("a lift on a few bets"), h=tip("judged by F1, not by money"), i=tip("a filter with nothing to go on"), pause=0.8)
        self.clear_all()

        head = self.title("Where this goes next", K)
        nxt = VGroup(*[VGroup(T(a, 32, BLUE), T(t, 32)).arrange(RIGHT, buff=0.4) for a, t in
                       (("Chapter 4", "weight labels that overlap"), ("Chapter 7", "keep them out of cross-validation"),
                        ("Chapter 10", "turn a probability into a bet size"))]).arrange(DOWN, buff=0.5, aligned_edge=LEFT).move_to([0, 0.7, 0])
        for row in nxt:
            row[1].shift([0, row[0].baseline - row[1].baseline, 0])
            row[1].align_to([nxt.get_left()[0] + 2.6, 0, 0], LEFT)
        nxt.set_x(0)
        nb = T("Now write it yourself: notebook 03_labelling", 30, MODEL).move_to([0, -2.2, 0])
        self.say("{a} Chapter four uses the end times to weight labels that overlap. {b} Chapter seven keeps them from leaking through cross validation. {c} And chapter ten turns "
                 "the filter's probability into the size of a bet.", FadeIn(head), a=FadeIn(nxt[0]), b=FadeIn(nxt[1]), c=FadeIn(nxt[2]))
        self.say("Now it is your turn. In notebook three, you write the triple barrier yourself, and test it on these trades. {n} Before you trust any label, ask what "
                 "noise would have said. Thank you for watching.", n=FadeIn(nb), pause=1.5)
        self.clear_all()
        self.wait(0.3)

class C15Progress(Lecture):
    """Closing scene added Dec 2026: everything the repo now contains beyond this chapter."""

    def construct(self):
        head = self.title("What changed since this lecture was recorded", f"{K} · progress, December 2026")
        rows = VGroup(*[
            VGroup(T(a, 25, color), T(b, 25)).arrange(RIGHT, buff=0.35)
            for a, color, b in (
                ("Trust layer", MODEL, "30-trial hash-chained ledger · 31-symbol-month panel"),
                ("Contract", BLUE, "afml check: sections, Predict first, comparator, claim"),
                ("Data & models", ACTIVITY, "5 dataset chains · 8 models pinned by commit SHA"),
                ("Retrieval", GAIN, "12 questions · 100% source & answer · MRR 0.92"),
            )]).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        rows.set_x(0)
        for row in rows:
            row[1].shift([0, row[0].baseline - row[1].baseline, 0])
            row[1].align_to([rows.get_left()[0] + 2.9, 0, 0], LEFT)
        rows.move_to([0, 0.55, 0])
        self.say("Since these lectures were recorded, the repository grew a trust layer. {t} An append-only hash chained ledger holds thirty trials seeded from the thirty one symbol month panel. "
                 "{c} A contract checks every frontier notebook and every claim. {d} A data register names five dataset chains with checksums, and a model hub pins eight foundation models to commit hashes. "
                 "{q} A twelve question bank scores retrieval: every source and answer found, mean reciprocal rank zero point nine two.",
                 FadeIn(head), t=FadeIn(rows[0]), c=FadeIn(rows[1]), d=FadeIn(rows[2]), q=FadeIn(rows[3]))
        self.clear_all()

        head = self.title("AFML Proof: audit the backtest", f"{K} · progress, December 2026")
        card = VGroup(
            T("DOGE/USDT October 2022 · best of 48 rules", 28, MUTED),
            T("PSR 0.965  →  DSR 0.015  ·  PBO 0.42", 40, WHITE),
            T("verdict: fail · search-adjusted tests reject it", 30, LOSS),
            T("python -m afml audit --trials 48", 27, MODEL),
        ).arrange(DOWN, buff=0.38).move_to([0, 0.45, 0])
        self.say("The audit product makes that ledger useful. {p} On the best of forty eight rules on one real month, PSR alone looks good at zero point nine six five. "
                 "{d} Declaring all forty eight trials, the deflated Sharpe ratio falls to zero point zero one five and PBO is zero point four two. {v} Verdict: fail. "
                 "The command reports PSR, DSR, MinTRL, MinBTL and PBO, with its inputs and caveats.",
                 FadeIn(head), FadeIn(card[3]), p=Write(card[0]), d=FadeIn(card[1]), v=FadeIn(card[2]))
        self.clear_all()

        head = self.title("Discovery and new evidence", f"{K} · progress, December 2026")
        lines = VGroup(
            T("Citation graph · gold list of 8 papers: keyword 0/8 → citation 3/8 (38%)", 27, GAIN),
            T("Fraud graph 19x · 24,726 synthetic transfers, 851 fraud, 68 groups held out", 25, WHITE),
            T("row-only: PR-AUC 0.124 · recall@5% 26.1%", 26, GREY),
            T("row + graph: PR-AUC 0.974 · recall@5% 98.5% · placebo 0.135 / 25.0%", 26, GAIN),
        ).arrange(DOWN, buff=0.28).move_to([0, 0.45, 0])
        self.say("Discovery gained a citation graph. {g} Against eight known foundation model and limit order book papers chosen before the run, keyword search found none and citation expansion found three, thirty eight percent. "
                 "{f} Chapter nineteen tested fraud as a property of relationships on twenty four thousand transfers with whole schemes held out. {r} A row-only model reached PR-AUC zero point one two four. "
                 "{a} Adding graph features lifted it to zero point nine seven four and caught ninety eight percent at the alert budget, while a shuffled graph placebo stayed near chance. "
                 "The data is synthetic and the graph is transductive: an upper bound, not a GNN result.",
                 FadeIn(head), g=FadeIn(lines[0]), f=FadeIn(lines[1]), r=FadeIn(lines[2]), a=FadeIn(lines[3]))
        self.clear_all()

        head = self.title("Verification layer (OpenVerify-inspired)", f"{K} · progress, December 2026")
        vrows = VGroup(
            T("VCP protocol vcp-0.1 · evidence: support / contradict / missing / abstain", 27, WHITE),
            T("Code-grounded: quote located (page, span) · number tolerance and unit · source present", 25, ACTIVITY),
            T("LLM verifier: criteria × repeats, bounded tournament · fast verifier trained on the ledger", 25, MODEL),
            T("Sample-and-verify: code checks first · MCP verify_claim · deployed Lambda URL", 25, GAIN),
        ).arrange(DOWN, buff=0.3).move_to([0, 0.45, 0])
        self.say("Verification itself is now a layer. {v} A small protocol records a request, normalised evidence, a verdict, triggers and provenance. "
                 "{c} Quotes are located word for word with page and span; numbers are recomputed with a tolerance and a unit; a broken mechanism cannot pass a claim. "
                 "{l} A language model can judge fixed criteria with repeated evaluations and a bounded tournament, and a fast hashed feature verifier learns from the ledger's own outcomes. "
                 "{h} Sample and verify checks candidates in code first, then ranks the survivors. Agents call verify_claim over MCP, and a stateless Lambda endpoint is live.",
                 FadeIn(head), v=FadeIn(vrows[0]), c=FadeIn(vrows[1]), l=FadeIn(vrows[2]), h=FadeIn(vrows[3]))
        self.wait(0.4)
        self.clear_all()
        head = self.title("The repo is the proof", f"{K} · progress, December 2026")
        close = VGroup(T("claim  →  quote  →  trial ledger  →  data register  →  audit  →  verdict", 30, YELLOW),
                       T("python -m afml check  ·  afml audit  ·  afml recall  ·  afml qa", 26, MODEL)).arrange(DOWN, buff=0.45).move_to([0, 0.3, 0])
        self.say("Every number in these videos has a claim, a trial ledger, a data chain and a reproducible command. "
                 "{a} That is the progress: the repository is the proof. {b} Read the notebook, run the audit, and challenge any verdict.",
                 FadeIn(head), a=FadeIn(close[0]), b=FadeIn(close[1]), pause=1.2)
        self.clear_all()
        self.wait(0.3)
