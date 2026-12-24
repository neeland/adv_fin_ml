"""Chapter 2 · Financial Data Structures: the video lecture.

Follows ``wiki/afml/chapters/ch02.md``, but each idea is carried by one object that stays on screen
and changes. Real-data arrays come from ``videos/data/ch02.json`` (``scripts/wiki_figures.py ch02``);
anything simulated or invented for illustration says so on screen.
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
    WARN,
    WHITE,
    YELLOW,
    Lecture,
    Math,
    T,
    axes,
    fit,
    readout,
    table,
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
    DashedVMobject,
    Dot,
    Ellipse,
    FadeIn,
    FadeOut,
    GrowFromEdge,
    Indicate,
    LaggedStart,
    Line,
    Rectangle,
    ReplacementTransform,
    Transform,
    TransformFromCopy,
    Triangle,
    ValueTracker,
    VGroup,
    Write,
    always_redraw,
    linear,
)

DATA = json.loads((Path(__file__).with_name("data") / "ch02.json").read_text())
K = "Chapter 2"


def foot(text: str, color: str = WHITE, size: float = 28):
    """The one-line conclusion under a picture."""
    return fit(T(text, size, color), 12.6).move_to([0, -3.45, 0])


def tag(text: str = "illustration"):
    """Marks a picture that is not real data."""
    t = T(text, 24, GREY)
    return t.move_to([6.75 - t.width / 2, 3.45, 0])


def at(m, x: float, y: float):
    """Put ``m`` with its left edge at ``x`` and its middle at height ``y``."""
    return m.move_to([x + m.width / 2, y, 0])


def box(x0: float, x1: float, y0: float, y1: float, color: str, fill: float = 0.35, width: float = 2):
    return Rectangle(width=max(x1 - x0, 1e-3), height=max(y1 - y0, 1e-3), stroke_color=color, stroke_width=width,
                     fill_color=color, fill_opacity=fill).move_to([(x0 + x1) / 2, (y0 + y1) / 2, 0])


def tape_dots(chart, xs, scale: float = 0.4) -> VGroup:
    """The two real hours of trades: one dot per 24 seconds, area = dollars, colour = net side."""
    t = DATA["tape"]
    top = max(t["dollar"])
    return VGroup(*[Dot(chart.c2p(x, p), radius=scale * (d / top) ** 0.5, color=GAIN if s > 0 else LOSS,
                        fill_opacity=0.75, stroke_width=0)
                    for x, p, d, s in zip(xs, t["price"], t["dollar"], t["side"], strict=True)])


def tape_minutes() -> list[float]:
    t = DATA["tape"]
    return [(c + 0.5) * t["seconds"] / 60 for c in t["cell"]]


def imbalance_bars(p, seed: int, trades: int, expected: float = 1000.0, sign: float = 0.1, span: float = 20,
                   limit: int = 10**9):
    """Tick imbalance bars on simulated trades: (path of theta, [(end, wall)]). ``p(i)`` is the chance of a buy."""
    rng, a = np.random.default_rng(seed), 2 / (span + 1)
    theta, n, path, closed = 0, 0, [0], []
    for i in range(trades):
        theta += 1 if rng.random() < p(i) else -1
        n += 1
        path.append(theta)
        wall = expected * abs(sign)
        if abs(theta) >= wall:
            closed.append((i + 1, wall))
            expected, sign = (1 - a) * expected + a * n, (1 - a) * sign + a * theta / n
            theta = n = 0
            if len(closed) >= limit:
                break
    return path, closed


def run_bars(seed: int, count: int, low: float = 0.0, high: float = np.inf, expected: float = 1000.0, span: float = 20):
    """Lengths of tick run bars on fair coin flips, with the expected length kept in [low, high]."""
    rng, a = np.random.default_rng(seed), 2 / (span + 1)
    buy, out = 0.5, []
    for _ in range(count):
        flips = rng.random(int(2 * expected) + 4) < 0.5
        ups = np.cumsum(flips)
        larger = np.maximum(ups, np.arange(1, len(ups) + 1) - ups)
        n = int(np.argmax(larger >= expected * max(buy, 1 - buy))) + 1
        out.append(n)
        expected = min(max((1 - a) * expected + a * n, low), high)
        buy = (1 - a) * buy + a * ups[n - 1] / n
    return out


class C01Intro(Lecture):
    def construct(self):
        num = T("CHAPTER 2", 28, BLUE)
        name = T("Financial Data Structures", 60, WHITE, weight="BOLD")
        sub = T("Advances in Financial Machine Learning · a lecture", 26, MUTED)
        VGroup(num, name, sub).arrange(DOWN, buff=0.35)
        self.say("Chapter two. Financial data structures.", FadeIn(num), Write(name), FadeIn(sub), pause=0.5)
        self.clear_all()

        chart = axes(x=(0, 120, 30), y=(0.0588, 0.06, 0.0004), x_label="minutes", y_label="price, USDT",
                     y_fmt="{:.4f}", width=5.2, height=3.6).move_to([-3.4, -0.2, 0])
        dots = tape_dots(chart, tape_minutes(), 0.33)
        market = T("the market", 30, WHITE).move_to([-3.3, 2.7, 0])
        self.say("This is a market. Two real hours of it. {go} Every dot is a burst of trading: the bigger the dot, "
                 "the more dollars changed hands.", FadeIn(market), FadeIn(chart), go=FadeIn(dots, lag_ratio=0.02, run_time=3.5))
        rows = VGroup(*[box(1.7, 6.1, 1.6 - 0.45 * i - 0.36, 1.6 - 0.45 * i, ACTIVITY, 0.3) for i in range(8)])
        tab = T("what the model sees", 30, WHITE).move_to([3.9, 2.7, 0])
        n = len(dots)
        self.say("A model never sees that. {fall} It sees a table, which somebody built from it. And every choice made "
                 "while building the table changes what the model can learn.", FadeIn(tab),
                 fall=LaggedStart(*[ReplacementTransform(dots[n * i // 8: n * (i + 1) // 8].copy(), rows[i])
                                    for i in range(8)], lag_ratio=0.2, run_time=3.5))
        self.play(FadeOut(chart), FadeOut(dots), FadeOut(market), run_time=0.6)

        q = [T(s, 30, c) for s, c in (("1   When was this value known?", WARN), ("2   Where does each row end?", LIMIT),
                                      ("3   Is it one contract, or two?", MODEL),
                                      ("4   Which rows deserve a prediction?", GAIN))]
        for i, m in enumerate(q):
            fit(m, 7.2)
            at(m, -6.6, 1.5 - i * 0.95)
        stamp = Arrow([6.75, 1.42, 0], [6.15, 1.42, 0], color=WARN, buff=0, stroke_width=6)
        sizes = np.array([0.7, 0.2, 0.24, 1.0, 0.3, 0.55, 0.16, 0.38])
        sizes = sizes / sizes.sum() * (3.51 - 7 * 0.09)
        tops = 1.6 - np.r_[0, np.cumsum(sizes + 0.09)[:-1]]
        uneven = VGroup(*[box(1.7, 6.1, y - s, y, ACTIVITY, 0.3) for s, y in zip(sizes, tops, strict=True)])
        joined, few = uneven.copy(), uneven.copy()
        for m in (joined, few):
            m[4:].set_color(MODEL)
        for i in (0, 1, 2, 4, 6, 7):
            few[i].set_opacity(0.08)
        self.say("So this chapter asks four questions about that table. {one} When was each value really known? {two} Where "
                 "does one row end, and the next begin? {three} If a contract expires, are two instruments hiding in one "
                 "column? {four} And which of these rows is worth a prediction at all?",
                 one=[FadeIn(q[0]), FadeIn(stamp, shift=LEFT * 0.4)],
                 two=[FadeIn(q[1]), FadeOut(stamp), Transform(rows, uneven, run_time=1.2)],
                 three=[FadeIn(q[2]), Transform(rows, joined, run_time=0.8)],
                 four=[FadeIn(q[3]), Transform(rows, few, run_time=0.8)])
        self.clear_all()

        head = self.title("The data: DOGE against Tether, October 2022", K)
        days = axes(x=(1, 31, 5), y=(0.05, 0.13, 0.02), x_label="day of October 2022", y_fmt="{:.2f}",
                    y_label="average price of the day, USDT", width=10, height=3.9).move_to([0, -0.4, 0])
        price = DATA["day_price"]
        line = days.line(range(1, 32), price)
        hole = box(days.c2p(28.5, 0.05)[0], days.c2p(29.5, 0.05)[0], days.c2p(1, 0.05)[1], days.c2p(1, 0.13)[1], WARN, 0.2, 0)
        gone = T("29 October: no data", 26, WARN).next_to(hole, LEFT, buff=0.2).shift(UP * 1.4)
        self.say("The measured results all come from one month of DOGE futures: nine point seven million trade "
                 "records. {go} Three quiet weeks, then the price doubles. {hole} And one day, the twenty ninth, is simply "
                 "missing from the file. Remember that day. It will cause trouble.", FadeIn(head), FadeIn(days),
                 go=Create(line, run_time=4, rate_func=linear), hole=[FadeIn(hole), FadeIn(gone)], pause=0.8)
        self.clear_all()


class C02Known(Lecture):
    """§2.2: kinds of data, and the as-of join as a cursor on a timeline."""

    def construct(self):
        head = self.title("Four kinds of data, four traps", f"{K} · §2.2")
        lanes = [("Fundamental", "accounts, macro releases"), ("Market", "trades, quotes, order books"),
                 ("Analytics", "ratings, vendor scores"), ("Alternative", "satellites, web traffic, cards")]
        ys = [1.75, 0.55, -0.65, -1.85]
        names = VGroup(*[VGroup(at(T(a, 30, WHITE), -6.6, y + 0.18), at(T(b, 24, MUTED), -6.6, y - 0.26))
                         for (a, b), y in zip(lanes, ys, strict=True)])
        x0, x1 = -1.6, 6.5
        rails = VGroup(*[Line([x0, y, 0], [x1, y, 0], color=GREY, stroke_width=2) for y in ys])
        period = Dot([1.0, ys[0], 0], color=WHITE, radius=0.1)
        late = Dot([3.2, ys[0], 0], color=WARN, radius=0.12)
        hop = Arrow([1.0, ys[0], 0], [3.2, ys[0], 0], color=WARN, buff=0.14, stroke_width=5)
        t0 = VGroup(T("describes", 24, MUTED).next_to(period, UP, buff=0.12), T("published", 24, WARN).next_to(late, UP, buff=0.12))
        rng = np.random.default_rng(5)
        ticks = np.sort(rng.uniform(x0 + 0.1, x1 - 0.1, 120))
        ticks = VGroup(*[Line([x, ys[1] - 0.16, 0], [x, ys[1] + 0.16, 0], color=ACTIVITY, stroke_width=2)
                         for x in ticks if not 3.4 < x < 4.7])
        gap = T("gap", 24, WARN).move_to([4.05, ys[1] + 0.25, 0])
        black = Rectangle(width=2.1, height=0.62, color=GREY, fill_color="#000000", fill_opacity=1).move_to([1.4, ys[2], 0])
        inside = T("their model", 24, GREY).move_to(black)
        out = Arrow(black.get_right(), [4.4, ys[2], 0], color=MODEL, buff=0.05, stroke_width=5)
        score = T("a score", 24, MODEL).next_to(out, UP, buff=0.05).shift(RIGHT * 0.9)
        short = box(4.9, x1, ys[3] - 0.14, ys[3] + 0.14, MODEL, 0.5)
        none = T("no history", 24, MUTED).next_to(short, LEFT, buff=0.3).shift(UP * 0.3)
        self.say("Data comes in four broad kinds, and each has its own way to fool you. {a} Fundamental data, such as company "
                 "accounts, describes one date and is published on a later one. {b} Market data is huge and messy: trades "
                 "arrive unevenly, and with holes.",
                 FadeIn(head), FadeIn(names), FadeIn(rails),
                 a=[FadeIn(period), FadeIn(late), FadeIn(hop), FadeIn(t0)], b=[FadeIn(ticks, lag_ratio=0.02, run_time=2), FadeIn(gap)])
        self.say("{c} Analytics are the output of someone else's model, and you cannot see inside it. {d} And alternative data, like "
                 "satellite images, usually has a short history, costs money, and is hard to tie to one company.",
                 c=[FadeIn(black), FadeIn(inside), FadeIn(out), FadeIn(score)], d=[FadeIn(short), FadeIn(none)])
        hollow = VGroup(*[Line([x, ys[1] - 0.16, 0], [x, ys[1] + 0.16, 0], color=WARN, stroke_width=3)
                          for x in np.linspace(3.5, 4.6, 14)])
        note = foot("Filled in later: the backtest sees a history nobody had", WARN)
        self.say("One trap is quieter. {fill} A vendor fills an old hole afterwards, and the table does not tell you. Now your backtest "
                 "sees values that nobody had on the day. {end} If a data set is clean, cheap and easy, somebody has probably used it already. "
                 "Doing the cleaning is part of the edge.", fill=[FadeOut(gap), FadeIn(hollow, lag_ratio=0.1, run_time=1.5), FadeIn(note)],
                 end=Indicate(names[1], color=ACTIVITY), pause=0.6)
        self.clear_all()

        # one figure, three dates; months are counted from 1 December 2024
        head = self.title("One number, three dates", f"{K} · §2.2")
        tl = axes(x=(0, 274, 31), y=(0.4, 1.4, 0.4), x_label="2024 to 2025", y_label="earnings you could know", width=11.6, height=3.1,
                  x_ticks={0: "Dec", 62: "Feb", 121: "Apr", 182: "Jun", 243: "Aug"}, y_ticks=[0.7, 1.1], y_fmt="{:.2f}").move_to([0.1, -0.45, 0])
        rel4, end1, rel1, rev = 75, 120, 160, 250
        quarter = Line(tl.c2p(31, 1.3), tl.c2p(end1, 1.3), color=WHITE, stroke_width=8)
        qlab = T("the first quarter", 24, WHITE).next_to(quarter, DOWN, buff=0.12)
        pin_e = VGroup(tl.vline(end1, WHITE), T("Q1 ends 31 Mar", 24, WHITE).next_to(tl.c2p(end1, 1.4), UP, buff=0.12))
        pin_r = VGroup(tl.vline(rel1, GAIN), T("released 10 May", 24, GAIN).next_to(tl.c2p(rel1, 1.4), UP, buff=0.12).shift(RIGHT * 1.05))
        pin_v = VGroup(tl.vline(rev, WARN), T("revised", 24, WARN).next_to(tl.c2p(rev, 1.4), UP, buff=0.12))
        self.say("Take a single number, a quarterly profit. It has three dates. {a} The quarter it describes, which ends on the thirty "
                 "first of March. {b} The day it is released, the tenth of May. {c} And often a day in August when it is quietly revised.",
                 FadeIn(head), FadeIn(tl), FadeIn(tag()), a=[Create(quarter), FadeIn(qlab), FadeIn(pin_e)], b=FadeIn(pin_r), c=FadeIn(pin_v))
        shift = ValueTracker(rel1)

        def known(day, s):
            return None if day < rel4 else 1.10 if day < s else 0.70

        def steps(s):
            return tl.line([rel4, s, s, 274], [1.1, 1.1, 0.7, 0.7], MODEL, 6)

        path = always_redraw(lambda: steps(shift.get_value()))
        cur = ValueTracker(20)
        cursor = always_redraw(lambda: tl.vline(cur.get_value(), YELLOW, dashed=False, width=4))

        def spot():
            v = known(cur.get_value(), shift.get_value())
            wrong = shift.get_value() < rel1 - 1 and end1 <= cur.get_value() < rel1
            return Dot(tl.c2p(cur.get_value(), v if v else 0.4), radius=0.13, color=WARN if wrong else YELLOW)

        eye = always_redraw(spot)
        seen = readout("on this day you know", lambda: known(cur.get_value(), shift.get_value()) or 0,
                       lambda v: f"{v:.2f}" if v else "nothing yet", color=YELLOW, size=30)
        at(seen, 0.2, 2.35)
        self.say("Now draw what you could have known, day by day. {step} Nothing, until the first release in February. Then one point one oh. "
                 "Then nought point seven, from the tenth of May.", FadeOut(quarter), FadeOut(qlab), FadeOut(pin_v),
                 step=Create(path, run_time=3))
        self.play(FadeIn(cursor), FadeIn(eye), FadeIn(seen), run_time=0.5)
        self.say("An as-of join is just this yellow line. For any day, it reads off the latest value already published. "
                 "{a} The thirteenth of February: nothing yet. {b} The fifteenth of April: still the old figure. {c} The twelfth of May: the new one.",
                 a=cur.animate(run_time=1.2).set_value(74), b=cur.animate(run_time=1.5).set_value(135), c=cur.animate(run_time=1.5).set_value(162))
        self.play(cur.animate(run_time=1.0).set_value(135))
        sweep = always_redraw(lambda: box(tl.c2p(shift.get_value(), 0.4)[0], tl.c2p(rel1, 0.4)[0], tl.c2p(0, 0.4)[1], tl.c2p(0, 1.22)[1], WARN, 0.18, 0))
        self.add(sweep)
        bad = foot("Joined on the quarter's end: 40 days of news from the future", WARN)
        self.say("Now make the classic mistake, and join on the date the figure describes. {slide} The step slides back to the end of March. "
                 "{look} On the fifteenth of April your table already holds May's bad news. A model trained on it will seem to predict the fall.",
                 slide=shift.animate(run_time=2).set_value(end1), look=[FadeIn(bad), Indicate(seen, color=WARN)], pause=0.9)
        good = foot("Point in time: store when you could have known it, and join on that", GAIN)
        self.say("{back} So store, with every value, the time at which you could have known it, and join on nothing else. Data kept that way "
                 "is called point in time.", back=[shift.animate(run_time=1.5).set_value(rel1), ReplacementTransform(bad, good)], pause=0.6)
        self.clear_all()

        head = self.title("Same day is not same time", f"{K} · §2.2")
        rail = Line([-6, 0, 0], [6, 0, 0], color=GREY, stroke_width=3)
        day1, day2 = box(-5.4, -1.2, -0.4, 0.4, ACTIVITY, 0.35), box(2.2, 6, -0.4, 0.4, ACTIVITY, 0.35)
        l1, l2 = T("today's session", 26, ACTIVITY).next_to(day1, DOWN), T("tomorrow's session", 26, ACTIVITY).next_to(day2, DOWN)
        pin = VGroup(Line([-0.2, -0.5, 0], [-0.2, 1.1, 0], color=GAIN, stroke_width=5), T("results, after the close", 26, GAIN).move_to([-0.2, 1.4, 0]))
        wrong = Arrow([-0.2, 0.9, 0], [-3.3, 0.45, 0], color=WARN, stroke_width=6, buff=0.1)
        right = Arrow([-0.2, 0.9, 0], [2.4, 0.45, 0], color=GAIN, stroke_width=6, buff=0.1)
        wl = T("wrong", 26, WARN).move_to([-3.0, 1.1, 0])
        rl = T("first usable bar", 26, GAIN).move_to([3.4, 1.0, 0])
        self.say("One more step. {pin} If results arrive after the close, {bad} a join on dates alone gives them to today's session, which had already finished. "
                 "{ok} The first row allowed to use them is tomorrow's. So store times, not dates, and add your own system's delay.",
                 FadeIn(head), FadeIn(rail), FadeIn(day1), FadeIn(day2), FadeIn(l1), FadeIn(l2), FadeIn(tag()),
                 pin=FadeIn(pin), bad=[FadeIn(wrong), FadeIn(wl)], ok=[FadeIn(right), FadeIn(rl), wrong.animate.set_opacity(0.25), wl.animate.set_opacity(0.25)], pause=0.6)
        self.clear_all()


class C03Tape(Lecture):
    """§2.3 groundwork: six real records become dots; the tick rule."""

    def construct(self):
        head = self.title("Six real trades", f"{K} · market data")
        rec = [("06:33:22.800", 22.800, 0.06199, "56,160", 3481, 1), ("06:33:22.852", 22.852, 0.06199, "124,545", 7721, -1),
               ("06:33:22.854", 22.854, 0.06200, "5,487", 340, 1), ("06:33:28.317", 28.317, 0.06199, "855", 53, -1),
               ("06:33:29.813", 29.813, 0.06199, "9,268", 575, -1), ("06:33:29.813", 29.813, 0.06198, "45,717", 2834, -1)]
        tab = table([["10 Oct 2022", "price", "DOGE", "dollars", "side"]] +
                    [[a, f"{p:.5f}", q, f"{d:,}", "buy" if s > 0 else "sell"] for a, _, p, q, d, s in rec], size=28,
                    colors={(i + 1, 4): GAIN if r[-1] > 0 else LOSS for i, r in enumerate(rec)}, col_gap=0.8).move_to([0, 0.2, 0])
        self.say("Here are six real trades, as the exchange records them: a time, a price, a size, and who was in a hurry. Buy means the buyer "
                 "crossed the spread: took the best price a seller was offering, instead of waiting for a better one. Sell is the same, from the other side.", FadeIn(head), FadeIn(tab, lag_ratio=0.15), pause=0.5)
        chart = axes(x=(22, 31, 1), y=(0.061975, 0.062005, 0.00001), x_label="seconds after 06:33:00", y_label="price, USDT", y_ticks=[0.06198, 0.06199, 0.062],
                     y_fmt="{:.5f}", width=10.6, height=3.6).move_to([0, -0.35, 0])
        dots = VGroup(*[Dot(chart.c2p(t, p), radius=0.5 * (d / 7721) ** 0.5, color=GAIN if s > 0 else LOSS, fill_opacity=0.65,
                            stroke_width=1.5, stroke_color=WHITE) for _, t, p, _, d, s in rec])
        dots[0].set_z_index(2)
        key = T("area = dollars", 26, MUTED).move_to([5.0, 2.55, 0])
        self.say("Turn each record into a dot. {go} Across is time, up is price, and the area is the money. Three things now jump out.",
                 go=[FadeOut(tab[0]), *[ReplacementTransform(tab[i + 1], dots[i], run_time=1.6) for i in range(6)], FadeIn(chart), FadeIn(key)])
        wait = VGroup(Line(chart.c2p(22.95, 0.061983), chart.c2p(28.25, 0.061983), color=WARN, stroke_width=4))
        wl = T("5.5 seconds of silence", 26, WARN).next_to(wait, UP, buff=0.12)
        self.say("First, time is uneven. {a} Two of these trades are two thousandths of a second apart. {b} The next one takes more than five seconds. So one row back "
                 "is not a fixed time ago.", a=Indicate(dots[1:3], color=YELLOW), b=[Create(wait), FadeIn(wl)])
        ring = Ellipse(width=0.95, height=2.3, color=LIMIT, stroke_width=4).move_to((dots[4].get_center() + dots[5].get_center()) / 2)
        rl = T("same millisecond", 26, LIMIT).next_to(ring, UP, buff=0.12)
        self.say("Second, times repeat. {ring} These two sells carry the same millisecond. It looks like one order that used up the first price and carried on at the next. "
                 "Keep them in the same bar.", FadeOut(wait), FadeOut(wl), ring=[Create(ring), FadeIn(rl)])
        big, small = T("$7,721", 30, WHITE).next_to(dots[1], DOWN, buff=0.15), T("$53", 30, WHITE).next_to(dots[3], DOWN, buff=0.25)
        self.say("Third, sizes differ enormously. {a} This trade is worth seven thousand seven hundred dollars, {b} and this one, fifty three. If you only count trades, they are equal.",
                 FadeOut(ring), FadeOut(rl), a=FadeIn(big), b=FadeIn(small), pause=0.6)
        self.clear_all()

        head = self.title("Guessing the side: the tick rule", f"{K} · market data")
        prices, signs = [100.0, 100.1, 100.1, 100.0, 100.0, 100.2], [1, 1, 1, -1, -1, 1]
        ch = axes(x=(0.5, 6.5, 1), y=(99.9, 100.3, 0.1), x_label="trade", y_label="price", x_ticks=[1, 2, 3, 4, 5, 6], y_ticks=[100, 100.1, 100.2],
                  y_fmt="{:.1f}", width=9.5, height=3.5).move_to([0, -0.35, 0])
        pts = [ch.c2p(i + 1, p) for i, p in enumerate(prices)]
        ds = VGroup(*[Dot(p, radius=0.13, color=MUTED) for p in pts])
        ls = VGroup(*[Line(pts[i], pts[i + 1], color=MUTED, stroke_width=3) for i in range(5)])
        lab = VGroup(*[T("+1" if s > 0 else "−1", 32, GAIN if s > 0 else LOSS).next_to(p, UP if s > 0 else DOWN, buff=0.22) for p, s in zip(pts, signs, strict=True)])
        col = [GAIN if s > 0 else LOSS for s in signs]
        self.say("Our exchange tells us the side. Many do not, so it has to be guessed. The tick rule uses nothing but prices. Start from a buy.",
                 FadeIn(head), FadeIn(ch), FadeIn(ds), Create(ls), FadeIn(tag()), FadeIn(lab[0]), ds[0].animate.set_color(col[0]))

        def sign(i):
            return [ds[i].animate(run_time=0.5).set_color(col[i]), ls[i - 1].animate(run_time=0.5).set_color(col[i]),
                    FadeIn(lab[i], run_time=0.4) if prices[i] != prices[i - 1] else TransformFromCopy(lab[i - 1], lab[i], run_time=0.7)]

        self.say("{a} The price ticks up: call it a buy. {b} Unchanged? Copy the last answer. {c} Down: a sell. {d} Unchanged: copy again. {e} And up: a buy.",
                 a=sign(1), b=sign(2), c=sign(3), d=sign(4), e=sign(5), pause=0.6)
        self.clear_all(keep=[head])
        tr = DATA["tick_rule"]
        left, wide = -3.9, 9.6
        strips = VGroup()
        for y, share, words in ((0.95, tr["same_share"], "all trades"), (-1.05, tr["same_share_of_errors"], "wrong guesses")):
            cut = left + wide * share
            strips.add(VGroup(T(words, 28, WHITE).move_to([-5.35, y, 0]), box(left, cut, y - 0.45, y + 0.45, WARN, 0.6), box(cut, left + wide, y - 0.45, y + 0.45, ACTIVITY, 0.5)))
        keys = VGroup(T("price unchanged", 28, WARN).move_to([left + 1.15, 1.75, 0]), T("price had just moved", 28, ACTIVITY).move_to([left + 6, 1.75, 0]))
        note = T("shares of one month's trades, drawn to scale", 24, MUTED).move_to([0.6, -2.1, 0])
        lens = VGroup(*[Line(strips[0][1].get_corner(DOWN + d), strips[1][1].get_corner(UP + d), color=WARN, stroke_width=2) for d in (LEFT, RIGHT)])
        self.say("How good is the guess? We know the true side, so we can check. {a} Here are all the month's trades. In a small minority, the price did not change, and the rule had to copy. {b} And here are only its wrong guesses. "
                 "That small minority makes more than half of them.", FadeIn(note), a=[FadeIn(strips[0]), FadeIn(keys)], b=[TransformFromCopy(strips[0], strips[1], run_time=1.5), Create(lens)], pause=0.4)
        self.say("So the rule is weakest where it copies. And a copied mistake repeats. Independent errors mostly cancel when you add thousands of signs. Repeated ones pile up.")
        ask = foot("Notebook 01_data asks for the overall figure. Make your guess there first.", YELLOW)
        self.say("What is the score over all trades? Notebook one asks you to commit to a number, so I will leave it there.", FadeIn(ask), pause=0.6)
        self.clear_all()


class C04Recut(Lecture):
    """§2.3: one real tape, eight bars, four rulers."""

    def construct(self):
        t = DATA["tape"]
        head = self.title("Same trades, different scissors", f"{K} · §2.3")
        chart = axes(x=(0, 120, 15), y=(0.0588, 0.06, 0.0004), x_label="minutes after 18:00 UTC, 24 October 2022", y_label="price, USDT",
                     y_fmt="{:.4f}", width=7.1, height=3.7).move_to([-2.6, -0.45, 0])
        mins = tape_minutes()
        dots = tape_dots(chart, mins)
        self.say("A bar is one row of the table: a block of trades in a row, squeezed into a few numbers. Bar types differ in one thing only. When do you cut? "
                 "{go} Let us cut two real hours, six thousand seven hundred trades. Each dot is twenty four seconds of trading. {burst} Near the middle, "
                 "the market woke up.", FadeIn(head), FadeIn(chart), go=FadeIn(dots, lag_ratio=0.02, run_time=3),
                 burst=Indicate(dots[110:128], color=YELLOW, scale_factor=1.15))

        # one bar
        lo, hi = chart.c2p(45, 0.0588), chart.c2p(60, 0.06)
        frame = box(lo[0], hi[0], lo[1], hi[1], CLOCK, 0.15, 3)
        first, top, bottom, last = t["bar"]
        cx = 4.3
        yy = chart.c2p(0, 0.0588)[1]
        scale = (chart.c2p(0, 0.06)[1] - yy) / 0.0012

        def h(p):
            return yy + (p - 0.0588) * scale

        wick = Line([cx, h(bottom), 0], [cx, h(top), 0], color=WHITE, stroke_width=5)
        body = box(cx - 0.35, cx + 0.35, h(first), h(last), GAIN, 0.6)
        labs = VGroup(*[at(T(w, 26, WHITE), cx + 0.55, y) for w, y in (("high", h(top)), ("low", h(bottom)))],
                      *[T(w, 26, WHITE).move_to([cx - 0.95, y, 0]) for w, y in (("close", h(last)), ("open", h(first)))])
        vwap = VGroup(T("volume", 26, MUTED), T("average price", 26, MUTED), T("(volume-weighted)", 24, MUTED)).arrange(DOWN, buff=0.12).move_to([cx, h(0.0588) - 0.1, 0])
        self.say("Take one block. {b} Keep its first price, its highest, its lowest and its last. Add how much was traded, and the average price weighted by volume, called the VWAP. "
                 "That is a bar.", FadeIn(frame), b=[TransformFromCopy(frame, VGroup(wick, body)), FadeIn(labs), FadeIn(vwap)])
        close = VGroup(chart.vline(60, GAIN, dashed=False, width=5), T("known here", 26, GAIN).move_to([hi[0] + 1.0, hi[1] - 0.15, 0]))
        opened = VGroup(chart.vline(45, WARN, dashed=False, width=5), T("stamped here", 26, WARN).move_to([lo[0] - 1.2, lo[1] + 0.3, 0]))
        self.say("When do you know this row? {a} Only when it has closed. {b} But many vendors stamp a time bar with the moment it opened. Use it at that stamp, and you trade on a close "
                 "that is fifteen minutes in the future.", a=FadeIn(close), b=FadeIn(opened), pause=0.5)
        nxt = foot("Act when you know the bar is over: at the next trade, or when the interval ends", LIMIT, 26)
        self.say("There is a finer point. If a bar ends just before some trade, you learn that it ended only when that trade arrives. In live trading, act then, and not a moment earlier.",
                 FadeIn(nxt), pause=0.5)
        self.play(*[FadeOut(m) for m in (frame, wick, body, labs, vwap, close, opened, nxt)], run_time=0.6)

        # eight cuts and what each bar holds
        held = [ValueTracker(0.0) for _ in range(8)]
        tint = ValueTracker(0)
        rx, ry, dy = 3.15, 1.5, 0.45

        def bar(k):
            y = ry - k * dy
            return box(rx, rx + 0.21 * held[k].get_value() + 0.01, y - 0.15, y + 0.15, CLOCK if tint.get_value() < 0.5 else ACTIVITY, 0.65, 1)

        pile = VGroup(*[always_redraw(lambda k=k: bar(k)) for k in range(8)])
        nums = VGroup(*[at(readout("", held[k], "{:.1f}", size=26), 2.2, ry - k * dy) for k in range(8)])
        for k in range(8):  # line the figures up on one left edge
            nums[k].shift([2.2 - nums[k].get_left()[0], 0, 0])
        cap = at(T("dollars in each bar, millions", 26, MUTED), 2.1, 2.15)

        def cuts(rule, color):
            return VGroup(*[chart.vline(s / 60, color, dashed=False, width=4) for s in t[f"cut_{rule}"]])

        def hold(rule, seconds=1.8):
            return [v.animate(run_time=seconds).set_value(x) for v, x in zip(held, t[f"held_{rule}"], strict=True)]

        lines = cuts("time", CLOCK)
        rule = at(T("time bars: a cut every 15 minutes", 30, CLOCK), -6.5, 2.35)
        self.play(FadeIn(cap), FadeIn(pile), FadeIn(nums), run_time=0.4)
        self.say("Time bars first. {go} Cut every fifteen minutes, eight equal slices of the clock. {fill} Now count the dollars in each. One bar holds fourteen million. Another holds about half a million. "
                 "Yet each of them becomes one row, with one vote.", FadeIn(rule), go=Create(lines, lag_ratio=0.3, run_time=2), fill=hold("time"), pause=0.7)
        r2 = at(T("tick bars: a cut every 843 trades", 30, ACTIVITY), -6.5, 2.35)
        self.say("Same trades, and still eight bars. But count trades instead of minutes. {go} Watch the cuts crowd into the burst.",
                 go=[Transform(lines, cuts("tick", ACTIVITY), run_time=2.2), ReplacementTransform(rule, r2), tint.animate(run_time=0.2).set_value(1), *hold("tick", 2.2)], pause=0.6)
        r3 = at(T("volume bars: a cut every 54 million DOGE", 30, ACTIVITY), -6.5, 2.35)
        r4 = at(T("dollar bars: a cut every $3.2 million", 30, ACTIVITY), -6.5, 2.35)
        self.say("{v} Count coins, and the bars even out in dollars too. {d} Count dollars, and they are as equal as whole trades allow. Coins and dollars give nearly the same cuts here, because "
                 "over two hours the price hardly moved.", v=[Transform(lines, cuts("volume", ACTIVITY), run_time=1.8), ReplacementTransform(r2, r3), *hold("volume")],
                 d=[Transform(lines, cuts("dollar", ACTIVITY), run_time=1.8), ReplacementTransform(r3, r4), *hold("dollar")], pause=0.6)

        # stretch the axis instead
        total = sum(t["dollar"]) / 1e6
        warped = axes(x=(0, total, 5), y=(0.0588, 0.06, 0.0004), x_ticks=[0, 5, 10, 15, 20, 25], x_label="dollars traded so far, millions", y_label="price, USDT",
                      y_fmt="{:.4f}", width=7.1, height=3.7)
        warped.shift(chart.xaxis.get_start() - warped.xaxis.get_start())
        run = (np.cumsum(t["dollar"]) - np.array(t["dollar"]) / 2) / 1e6
        spread = tape_dots(warped, run)
        even = VGroup(*[warped.vline(total * (k + 1) / 8, ACTIVITY, dashed=False, width=4) for k in range(7)])
        end = foot("A new clock: it ticks once per dollar, not once per second")
        self.say("Here is another way to see it. Leave the scissors alone, and stretch the paper. {go} Let the axis count dollars instead of minutes. The burst opens out, the dull stretches "
                 "shrink, and the same cuts are evenly spaced. {end} The market did not change. Only the ruler did.",
                 go=[FadeOut(chart), FadeIn(warped), Transform(dots, spread, run_time=3), Transform(lines, even, run_time=3)], end=FadeIn(end), pause=1.0)
        self.clear_all()


class C05Units(Lecture):
    """§2.3: what a tick, a unit and a dollar are worth; how threshold bars are numbered."""

    def construct(self):
        head = self.title("What is one unit worth?", f"{K} · §2.3")
        base, left = -2.2, -5.6
        w, p = ValueTracker(5.0), ValueTracker(0.06)
        unit = 26.0  # scene units per dollar of price

        def order():
            return box(left, left + w.get_value(), base, base + unit * p.get_value(), ACTIVITY, 0.5 * show.get_value(), 2 * show.get_value())

        show = ValueTracker(1)
        rect = always_redraw(order)
        across = T("coins", 28, MUTED).move_to([left + 2.5, base - 0.35, 0])
        up = T("price", 28, MUTED).move_to([left - 0.55, base + 0.78, 0])
        across.add_updater(lambda m: m.set_x(left + w.get_value() / 2))
        up.add_updater(lambda m: m.set_y(base + unit * p.get_value() / 2))
        inside = T("area = dollars", 28, WHITE).move_to([left + 2.5, base + 0.78, 0])
        self.say("Why prefer dollars? Picture an order as a rectangle. Its width is the number of coins, its height is the price, so its area is the money.",
                 FadeIn(head), FadeIn(rect), FadeIn(across), FadeIn(up), FadeIn(inside), FadeIn(tag()))
        slices = VGroup(*[box(left + 5 * i / 100, left + 5 * (i + 1) / 100, base, base + unit * 0.06, ACTIVITY, 0.6, 0) for i in range(100)])
        apart = slices.copy()
        for i, s in enumerate(apart):
            s.shift(RIGHT * (i * 0.022))
        n = ValueTracker(1)
        ticks = at(readout("tick count", n, "{:.0f}", LIMIT, 34), 1.9, 1.4)
        same = at(T("coins, dollars: unchanged", 28, ACTIVITY), 1.9, 0.6)
        self.say("Tick bars count orders. {cut} But one big order may print as one trade, or as a hundred small ones. The tick count jumps, although exactly the same business was done. {same} "
                 "Volume bars do not care how an order is split.", FadeIn(ticks), FadeOut(inside),
                 cut=[show.animate(run_time=0.1).set_value(0), Transform(slices, apart, run_time=1.5), n.animate(run_time=1.5).set_value(100)], same=FadeIn(same))
        self.play(FadeOut(slices), show.animate.set_value(1), FadeOut(ticks), FadeOut(same), run_time=0.5)
        coins = at(readout("coins", ValueTracker(1000), "{:,.0f}", size=34), 1.9, 1.6)
        price = at(readout("price", p, "${:.3f}", size=34), 1.9, 0.9)
        money = at(readout("dollars", lambda: 1000 * p.get_value(), "${:.0f}", LIMIT, 34), 1.9, 0.2)
        self.say("But a coin is not a fixed amount of money. {rise} A thousand DOGE at six cents is sixty dollars. At fourteen cents it is a hundred and forty. Same number of coins, more than "
                 "twice the business. For shares, a split or a buyback changes the unit itself.", FadeIn(coins), FadeIn(price), FadeIn(money),
                 rise=p.animate(run_time=3).set_value(0.14), pause=0.5)
        for m in (coins, price, money):
            m.clear_updaters()
        self.play(FadeOut(coins), FadeOut(price), FadeOut(money), p.animate.set_value(0.06), run_time=0.8)
        need = at(readout("coins in the bar", lambda: 20 / p.get_value(), "{:.0f} million", ACTIVITY, 32), 0.8, 1.6)
        price = at(readout("price", p, "${:.3f}", size=32), 0.8, 0.9)
        money = at(T("dollars in the bar  $20 million", 32, LIMIT), 0.8, 0.2)
        w.add_updater(lambda m: m.set_value(5 * 0.06 / p.get_value()))
        self.add(w)
        self.say("A dollar bar fixes the area instead. {rise} Take twenty million dollars per bar. When the price doubles, the rectangle grows taller and narrower: three hundred and thirty three "
                 "million coins, then a hundred and sixty seven. The size of the business stays put.", FadeIn(need), FadeIn(price), FadeIn(money),
                 rise=p.animate(run_time=4).set_value(0.12), pause=0.6)
        w.clear_updaters()
        self.clear_all()

        head = self.title("A fair warning", f"{K} · §2.3")
        rows = VGroup()
        for i, (name, v) in enumerate((("tick", 1.99), ("volume", 1.74), ("dollar", 2.07))):
            y = 1.2 - i * 0.95
            rows.add(VGroup(at(T(name, 30, WHITE), -5.6, y), box(-3.6, -3.6 + 3.2 * v, y - 0.25, y + 0.25, ACTIVITY, 0.55), at(T(f"{v:.2f}", 30, WHITE), -3.4 + 3.2 * v, y)))
        cap = at(T("how much the daily number of bars varies (spread ÷ mean), whole month", 26, MUTED), -5.6, 2.1)
        self.say("That argument is about years, over which prices drift. Over one wild month it can fail. Here price and activity took off together, and {a} dollar bars had the least steady daily "
                 "count of the three.", FadeIn(head), FadeIn(cap), FadeIn(rows, lag_ratio=0.3, run_time=1.5), a=[rows[2][1].animate.set_color(LIMIT), rows[2][2].animate.set_color(LIMIT)])
        eq = Math(r"D=\frac{\text{total dollars}}{\text{number of bars you want}}", LIMIT, 1.0).move_to([0, -2.2, 0])
        self.say("To choose the size, work backwards. {eq} Total dollars, divided by the number of rows you want. In live use, take that total from the past, say the last twenty days. You cannot know this "
                 "month's total in advance.", eq=Write(eq), pause=0.6)
        self.clear_all()

        # six trades laid along a ruler
        head = self.title("Numbering the bars", f"{K} · §2.3")
        x0, u = -6.0, 12 / 3200
        rail = Line([x0, -0.4, 0], [x0 + 3200 * u, -0.4, 0], color=GREY, stroke_width=3)
        marks = VGroup(*[VGroup(Line([x0 + v * u, -0.75, 0], [x0 + v * u, 1.25, 0], color=LIMIT, stroke_width=4), T(f"{v:,}", 28, LIMIT).move_to([x0 + v * u, -1.05, 0])) for v in (1000, 2000, 3000)])
        run_lab = T("running total of dollars", 26, MUTED).move_to([x0 + 500 * u, -1.6, 0]).align_to([x0, 0, 0], LEFT)
        trades = [400, 300, 500, 200, 1500, 100]
        ends = np.cumsum(trades)
        tint = {0: ACTIVITY, 1: MODEL, 2: CLOCK, 3: WHITE}
        blocks, heads = VGroup(), VGroup()
        for v, e in zip(trades, ends, strict=True):
            k = int(e // 1000)
            blocks.add(box(x0 + (e - v) * u + 0.03, x0 + e * u - 0.03, -0.35, 0.45, tint[k], 0.55))
            word = T(f"{v:,}", 26, WHITE)
            aside = {500: -0.42, 1500: 0.6, 100: -0.3}.get(v, 0)  # keep clear of the marks
            heads.add(word.move_to([x0 + (e - v / 2) * u + aside, 0.05 if v > 100 else 0.75, 0]))
        nums = VGroup(*[T(f"bar {k}", 28, tint[k]).move_to([x0 + x * u, 1.6, 0]) for k, x in ((0, 350), (1, 1050), (2, 2150), (3, 3060))])
        self.say("Now the detail that trips people up. Lay the trades end to end along a ruler of dollars, with a mark every thousand. {a} Four hundred, then three hundred: both end inside the first thousand. "
                 "Bar zero.", FadeIn(head), FadeIn(rail), FadeIn(marks), FadeIn(run_lab), FadeIn(tag()),
                 a=[GrowFromEdge(blocks[0], LEFT), FadeIn(heads[0]), GrowFromEdge(blocks[1], LEFT), FadeIn(heads[1]), FadeIn(nums[0])])
        self.say("{b} Five hundred crosses the mark. In our convention, it opens the next bar. {b2} Two hundred stays inside that bar. {c} Then comes a trade of fifteen hundred. It is bigger than a whole bar, but a trade cannot be cut "
                 "in two, so it still makes only one. {d} And the last one lands exactly on three thousand: bar three.",
                 b=[GrowFromEdge(blocks[2], LEFT), FadeIn(heads[2]), FadeIn(nums[1])], b2=[GrowFromEdge(blocks[3], LEFT), FadeIn(heads[3])],
                 c=[GrowFromEdge(blocks[4], LEFT), FadeIn(heads[4]), FadeIn(nums[2])], d=[GrowFromEdge(blocks[5], LEFT), FadeIn(heads[5]), FadeIn(nums[3])])
        eq = Math(r"\text{bar number}=\left\lfloor\frac{C_t}{D}\right\rfloor", WHITE, 1.0).move_to([3.6, -2.4, 0])
        self.say("{eq} So the bar number is the running total, divided by the bar size, rounded down. The total never resets, so nothing is lost. Other people close the bar with the crossing trade and "
                 "start again at zero. Both are fine. Just do not mix them.", eq=Write(eq))
        task = foot("Your turn: notebook 02a_bars, section 5.2", YELLOW, 26)
        self.say("You will write this yourself in notebook two a.", FadeIn(task), pause=0.5)
        self.clear_all()


class C06Ruler(Lecture):
    """§2.3: where 3(1 + CV^2) comes from."""

    def construct(self):
        head = self.title("Fat tails can come from the ruler", f"{K} · §2.3")
        share = np.array(DATA["tape"]["held_time"])
        share = share / share.mean()
        s = ValueTracker(0.0)

        def tau():
            return 1 + s.get_value() * (share - 1)

        base, h = -2.3, 0.86
        xs = [-6.0 + 0.55 * k for k in range(8)]
        bars_ = always_redraw(lambda: VGroup(*[box(x - 0.2, x + 0.2, base, base + h * v, CLOCK, 0.6) for x, v in zip(xs, tau(), strict=True)]))
        mean = Line([-6.35, base + h, 0], [-1.8, base + h, 0], color=WHITE, stroke_width=3)
        ml = T("average", 24, WHITE).next_to(mean, UP, buff=0.08).align_to(mean, RIGHT)
        cap = T("activity in each time bar, τ", 26, MUTED).move_to([-4.0, base - 0.35, 0])
        chart = axes(x=(-5, 5, 1), y=(0, 1, 0.25), x_label="return, in typical sizes", y_label="how often", width=6.6, height=3.9).move_to([3.0, -0.35, 0])
        grid = np.linspace(-5, 5, 161)

        def bell(v, x=grid):
            return np.exp(-x**2 / (2 * v)) / np.sqrt(2 * np.pi * v)

        one = ValueTracker(1.0)
        single = always_redraw(lambda: chart.line(grid, bell(one.get_value()), MODEL, 5))
        solo = always_redraw(lambda: box(-4.3, -3.7, base, base + h * one.get_value(), CLOCK, 0.6))
        self.say("Why would the wall clock be a poor ruler? Suppose that returns really are bell-shaped, for a given amount of activity. We will call that amount tau. "
                 "{quiet} In a quiet stretch, tau is small and the bell is narrow. {busy} In a burst, tau is large and the bell is wide.",
                 FadeIn(head), FadeIn(chart), FadeIn(single), FadeIn(solo), FadeIn(cap), FadeIn(tag("model")),
                 quiet=one.animate(run_time=1.5).set_value(0.2), busy=one.animate(run_time=2).set_value(4))
        self.play(one.animate.set_value(1.0), run_time=0.8)
        bells = always_redraw(lambda: VGroup(*[chart.line(grid, bell(v), MODEL, 2.5, stroke_opacity=0.55) for v in tau()]))
        mix = always_redraw(lambda: chart.line(grid, np.mean([bell(v) for v in tau()], axis=0), YELLOW, 6))
        normal = chart.line(grid, bell(1), GREY, 5)
        normal = DashedVMobject(normal, num_dashes=60)
        k = at(readout("kurtosis", lambda: 3 * np.mean(tau() ** 2), "{:.1f}", YELLOW, 32), 4.1, 1.35)
        self.play(FadeOut(solo), FadeOut(single), FadeIn(bars_), FadeIn(mean), FadeIn(ml), FadeIn(bells), FadeIn(mix), run_time=0.8)
        self.say("A time bar does not know which it got. So take eight bars. Give them all the same activity, and their average, in yellow, is one clean bell. {k} Its kurtosis, a number that measures how heavy "
                 "the tails are, is three.", k=FadeIn(k))
        self.say("Now let activity vary, as it did in the eight time bars we just cut. {go} One is huge, most are small. The narrow bells pile up in the middle, and the wide one spreads far out. {see} Their average is not a "
                 "bell any more. Too tall in the centre, too heavy in the tails.", go=s.animate(run_time=4).set_value(1), see=FadeIn(normal), pause=0.8)
        logc = axes(x=(-5, 5, 1), y=(1e-4, 1, 1), x_label="return, in typical sizes", y_label="how often, log scale", y_ticks={1: "1", 0.1: "0.1", 0.01: "0.01", 0.001: "0.001"}, log_y=True,
                    width=6.6, height=3.9).move_to([3.0, -0.35, 0])
        inside = np.abs(grid) < 4.1
        n2 = DashedVMobject(logc.line(grid[inside], bell(1)[inside], GREY, 5), num_dashes=60)
        m2 = logc.line(grid, np.mean([bell(v) for v in share], axis=0), YELLOW, 6)
        nl, tl = T("one bell", 26, GREY).move_to(logc.c2p(0.3, 0.02)), T("mixture", 26, YELLOW).move_to(logc.c2p(4.1, 0.03))
        mix.clear_updaters()
        bells.clear_updaters()
        self.play(FadeOut(bells), FadeOut(chart), FadeIn(logc), Transform(mix, m2), ReplacementTransform(normal, n2), k.animate.shift(UP * 1.35 + LEFT * 1.0), run_time=1.5)
        self.say("On a log scale the tails are plain to see. {a} At four typical moves, one bell says almost never. The mixture says it happens. And notice: no single bar had a fat tail. "
                 "The mixing made it.", FadeIn(nl), FadeIn(tl), a=[Indicate(VGroup(logc.dot(4, 1.34e-4, GREY, 0.12)), scale_factor=1.6), FadeIn(logc.dot(4, float(np.mean([bell(v, 4.0) for v in share])), YELLOW, 0.12))], pause=0.6)
        bars_.clear_updaters()

        # squares
        cell = 0.6
        side = cell * share
        gaps = 0.12
        left = -6.4
        squares, x = VGroup(), left
        for v in side:
            squares.add(box(x, x + v, -1.9, -1.9 + v, CLOCK, 0.5))
            x += v + gaps
        cap2 = foot("eight squares, one for each bar: side = its activity τ", CLOCK, 26)
        eq = Math(r"\text{kurtosis}=\frac{\cssId{r4}{\mathbb{E}[r^4]}}{\mathbb{E}[r^2]^2}=3\,\frac{\cssId{sq}{\mathbb{E}[\tau^2]}}{\cssId{mn}{\mathbb{E}[\tau]^2}}", scale=0.95).move_to([3.4, 1.2, 0])
        self.clear_all(keep=[head, bars_, mean, cap], run=0.4)
        self.say("How heavy do the tails get? Give each bar a square, with side tau. The busy bar's square dwarfs all the rest. Why squares? Kurtosis is built on the fourth power of a return. {four} The variance, a squared return, grows in step with tau. Square it again, and you get tau squared.",
                 ReplacementTransform(bars_, squares, run_time=1.8), FadeOut(mean), FadeOut(cap), FadeIn(cap2), Write(eq, run_time=1.8), four=[eq.light("r4", CLOCK), eq.light("sq", CLOCK)])
        avg2 = cell * np.sqrt(np.mean(share**2))
        a = box(-3.4 - avg2 / 2, -3.4 + avg2 / 2, -1.6, -1.6 + avg2, YELLOW, 0.4)
        b = box(-1.1 - cell / 2, -1.1 + cell / 2, -1.6, -1.6 + cell, WHITE, 0.4)
        scale = 1.6
        a.scale(scale, about_point=[-3.4, -1.6, 0])
        b.scale(scale, about_point=[-1.1, -1.6, 0])
        al = VGroup(T("average", 26, YELLOW), T("square", 26, YELLOW)).arrange(DOWN, buff=0.1).next_to(a, DOWN, buff=0.15)
        bl = VGroup(T("square of", 26, WHITE), T("the average", 26, WHITE)).arrange(DOWN, buff=0.08).next_to(b, DOWN, buff=0.15)
        num = T(f"3 × {np.mean(share**2):.2f} ≈ {3 * np.mean(share**2):.1f}", 32, YELLOW).move_to([3.4, 0.0, 0])
        self.say("Average those squares. {b} Compare that with the square of the average bar. {eq} Kurtosis is three times their ratio. The three is what one bell gives. {num} Here the ratio is about two point eight, "
                 "so this simple model expects a kurtosis of about eight and a half.", ReplacementTransform(squares, a, run_time=1.5), FadeOut(cap2), FadeIn(al),
                 b=[FadeIn(b), FadeIn(bl)], eq=[eq.light("r4", WHITE), eq.light("sq"), eq.grow("sq", a), eq.grow("mn", b)], num=FadeIn(num), pause=0.6)
        eq2 = Math(r"=3\,\big(1+\cssId{cv}{\mathrm{CV}_\tau^2}\big)", scale=1.1).paint(cv=YELLOW).move_to([3.4, 0.0, 0])
        cv = Math(r"\mathrm{CV}_\tau=\frac{\text{spread of }\tau}{\text{average }\tau}", MUTED, 0.85).move_to([3.4, -1.3, 0])
        ratio = ValueTracker(float(np.mean(share**2)))
        a.add_updater(lambda m: m.become(box(-3.4 - ratio.get_value() ** 0.5 * cell * scale / 2, -3.4 + ratio.get_value() ** 0.5 * cell * scale / 2, -1.6, -1.6 + ratio.get_value() ** 0.5 * cell * scale, YELLOW, 0.4)))
        now = readout("kurtosis", lambda: 3 * ratio.get_value(), "{:.1f}", YELLOW, 32)
        at(now, -3.6, 1.6)
        self.say("{eq} The ratio is one, plus the coefficient of variation squared: the spread of activity, over its average. {same} If activity never varies, the two squares are equal, and kurtosis is three. {twice} If its spread equals its average, "
                 "the first square has twice the area, and kurtosis doubles to six.", eq=[FadeOut(num), Write(eq2), FadeIn(cv), FadeIn(now)], same=ratio.animate(run_time=1.5).set_value(1), twice=ratio.animate(run_time=1.5).set_value(2), pause=0.6)
        fine = foot("Assumes a zero average return, and activity independent of the bell's draw", MUTED, 26)
        a.clear_updaters()
        days = DATA["dollar_per_day"]
        strip = VGroup(*[box(-6.5 + 0.17 * i, -6.37 + 0.17 * i, -1.6, -1.6 + 2.6 * d / max(days) + 0.01, ACTIVITY, 0.7, 0) for i, d in enumerate(days)])
        strip.add(T("dollar bars per day, October 2022:", 26, ACTIVITY).move_to([-3.9, -2.0, 0]), T("busy days come together", 26, WHITE).move_to([-3.9, -2.45, 0]))
        self.say("It assumes a mean of zero, and activity that is independent of the draw. {cl} Activity also comes in clusters, so the variance of time bars clusters with it.", FadeIn(fine),
                 cl=[FadeOut(VGroup(a, b, al, bl)), FadeOut(now), FadeIn(strip, lag_ratio=0.03, run_time=1.5)])
        who = VGroup(T("prices walk in activity time", 30, WHITE), T("Mandelbrot and Taylor, 1967", 28, MUTED), T("Clark, 1973", 28, MUTED)).arrange(DOWN, buff=0.25).move_to([-3.7, 0.2, 0])
        same = VGroup(box(-3.4 - cell * scale / 2, -3.4 + cell * scale / 2, -1.6, -1.6 + cell * scale, YELLOW, 0.4), b.copy(), T("equal activity, equal squares", 26, WHITE).move_to([-2.9, -2.0, 0]), T("kurtosis 3", 32, YELLOW).move_to([-2.4, 0.2, 0]))
        claim = foot("Prediction: sample at equal activity, and returns look closer to normal", LIMIT)
        self.say("The idea that prices walk in activity time goes back to Mandelbrot and Taylor, and to Clark, half a century ago. And it makes a claim you can test. {c} Sample at equal activity, and returns should look closer "
                 "to normal. We will hold it to that.", FadeOut(strip), FadeIn(who), c=[ReplacementTransform(fine, claim), FadeOut(who), FadeIn(same)], pause=0.9)
        self.clear_all()


class C07Imbalance(Lecture):
    """§2.3.2: signed flow walking between two walls."""

    def construct(self):
        head = self.title("When flow turns one-sided", f"{K} · §2.3.2")
        chart = axes(x=(0, 1200, 200), y=(-130, 130, 50), y_ticks=[-100, 0, 100], x_label="trades since the bar opened", y_label="imbalance θ: buys minus sells",
                     width=7.5, height=3.8).move_to([-2.4, -0.3, 0])
        walls = VGroup(chart.hline(100, LIMIT, dashed=False, width=6), chart.hline(-100, LIMIT, dashed=False, width=6))
        flip = np.random.default_rng(4).random(90)
        place = [[-5.8 + 0.4 * (i % 30), 0.7 - 0.6 * (i // 30), 0] for i in range(90)]

        def crowd(p):
            return VGroup(*[Dot(q, radius=0.14, color=GAIN if f < p else LOSS) for q, f in zip(place, flip, strict=True)])

        many = crowd(0.5)
        self.say("So far, a bar closes once enough has traded. Information bars ask something else. {one} Has trading become more one-sided than expected? The thinking is that somebody who knows something "
                 "has to trade in one direction, and cannot hide it completely.", FadeIn(head), FadeIn(many, lag_ratio=0.02, run_time=2), FadeIn(tag("simulated trades")), one=Transform(many, crowd(0.8), run_time=2))
        path, closed = imbalance_bars(lambda i: 0.55, 6, 1300, limit=1)
        end = closed[0][0]
        now = ValueTracker(0)

        def walk(points):
            return always_redraw(lambda: chart.line(np.r_[np.arange(0, int(now.get_value()), 4), int(now.get_value())],
                                                    [points[i] for i in np.r_[np.arange(0, int(now.get_value()), 4), int(now.get_value())]], ACTIVITY, 4))

        first = walk(path)
        tip = always_redraw(lambda: Dot(chart.c2p(now.get_value(), path[int(now.get_value())]), color=YELLOW, radius=0.1))
        self.play(FadeOut(many), FadeIn(chart), run_time=0.7)
        self.add(first, tip)
        net = at(readout("net buys", lambda: path[int(now.get_value())], "{:+.0f}", YELLOW, 32), 3.3, 2.2)
        self.say("Let each buy step up by one, and each sell step down by one. {go} The running sum is called theta, the imbalance. Fifty five percent of these trades are buys, so it drifts upwards, "
                 "slowly and with plenty of noise.", FadeIn(net), go=[now.animate(run_time=7, rate_func=linear).set_value(end - 60)])
        hit = foot("The bar closes where the walk meets a wall", LIMIT)
        self.say("Now build two walls, one for buying and one for selling. {hit} When the walk reaches either one, the bar closes.", FadeIn(walls), hit=[now.animate(run_time=1.2).set_value(end), FadeIn(hit)], pause=0.6)

        eq = Math(r"|\theta_T|\;\ge\;\cssId{n}{\mathbb{E}_0[T]}\;\big|\cssId{u}{v^+}-\cssId{d}{v^-}\big|", scale=0.78).move_to([4.7, 1.0, 0]).paint(n=LIMIT, u=GAIN, d=LOSS)
        ex = Math(r"1000\times(0.55-0.45)=100", LIMIT, 0.72).move_to([4.7, -0.1, 0])
        words = VGroup(T("expected trades", 26, LIMIT), T("buying per trade", 26, GAIN), T("selling per trade", 26, LOSS)).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([4.7, -1.4, 0])
        self.say("Where do the walls go? At the imbalance you expected when the bar opened. {eq} The number of trades you expected, times the expected buying minus selling per trade. {ex} A thousand trades, at fifty five "
                 "against forty five percent, gives a hundred net buys.", FadeOut(hit), eq=[Write(eq), FadeIn(words)], ex=[Write(ex), Indicate(walls[0], color=YELLOW)], pause=0.5)
        self.say("Each trade can count as one, or as its size, or as its dollars. The walk then takes steps of different heights, and nothing else changes.")
        now.set_value(0)
        path2, closed2 = imbalance_bars(lambda i: 0.75, 5, 1000, span=1e12)
        old = first.copy().clear_updaters().set_stroke(GREY, opacity=0.6)
        self.add(old)
        self.remove(first, tip)
        # a closed bar ends on its wall; the next starts again from zero
        ends = [c[0] for c in closed2]
        cutx = [0, *ends]
        up = VGroup()
        rng = np.random.default_rng(5)
        steps = np.where(rng.random(1000) < 0.75, 1, -1)
        for p0, p1 in zip(cutx, cutx[1:], strict=False):
            seg = np.r_[0, np.cumsum(steps[p0:p1])]
            idx = np.r_[np.arange(0, len(seg) - 1, 4), len(seg) - 1]
            up.add(chart.line(p0 + idx, seg[idx], GAIN, 4))
        net.clear_updaters()
        five = foot("Surprise shortens the bar: about 200 trades instead of 1,000", GAIN)
        self.say("Now somebody starts buying in earnest, and three trades in four are buys. The walls stay where they were. {go} The walk climbs five times as steeply, hits the wall, starts again, and hits it again. "
                 "{end} Five bars in the time of one. That is the point: when flow surprises you, you get more rows.", FadeOut(net), go=Create(up, lag_ratio=1, run_time=5, rate_func=linear), end=FadeIn(five), pause=0.8)
        ask = VGroup(T("Two forecasts per bar:", 28, WHITE), T("length and imbalance", 28, WHITE), T("Update both after each bar", 26, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([4.7, 1.0, 0])
        more = VGroup(T("Also yours to choose:", 28, LIMIT), T("how fast to update, and", 26, LIMIT), T("the values for the first bar", 26, LIMIT)).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([4.7, -1.1, 0])
        self.say("But those walls are made of forecasts. Somebody has to guess how long a bar will be, and how one-sided. The usual way is a moving average of the bars just closed, with recent bars counting most. {more} "
                 "How fast it moves, and what it starts from, are two more choices. We use a span of a hundred bars, and start from the first two thousand trades.",
                 FadeOut(eq), FadeOut(ex), FadeOut(words), FadeIn(ask), more=FadeIn(more), pause=0.6)
        self.clear_all()


class C08Loop(Lecture):
    """§2.3.2: walls that move: stalling, collapse, run bars and their ratchet."""

    def walk(self, chart, path, closed, step, color=ACTIVITY):
        segs, p0 = VGroup(), 0
        for e in [c[0] for c in closed]:
            idx = np.unique(np.r_[np.arange(p0 + 1, e, step), e])
            segs.add(chart.line(np.r_[p0, idx], np.r_[0, [path[i] for i in idx]], color, 3))
            p0 = e
        return segs

    def walls(self, chart, closed):
        out, p0 = VGroup(), 0
        for e, h in closed:
            out.add(VGroup(*[Line(chart.c2p(p0, s * h), chart.c2p(e, s * h), color=LIMIT, stroke_width=5) for s in (1, -1)]))
            p0 = e
        return out

    def construct(self):
        head = self.title("Walls that chase the walk: stalling", f"{K} · §2.3.2")
        note = tag("simulated coin flips")
        path, closed = imbalance_bars(lambda i: 0.5, 2, 97000, limit=3)
        small = axes(x=(0, 1200, 200), y=(-300, 300, 100), x_label="trades", y_label="imbalance θ", y_ticks=[-200, -100, 0, 100, 200], width=11.2, height=4.1).move_to([0, -0.4, 0])
        near = np.arange(0, 1201, 4)
        early = small.line(near, [path[i] for i in near], ACTIVITY, 4)
        w0 = VGroup(small.hline(100, LIMIT, False, width=5), small.hline(-100, LIMIT, False, width=5))
        self.say("The walls are built from past bars. And past bars depended on past walls. That is a feedback loop, and it can go wrong in two ways. First, stalling. {go} Let the flow become perfectly balanced: a coin "
                 "flip. A thousand trades go by, the bar should be over, and the walk is nowhere near.", FadeIn(head), FadeIn(small), FadeIn(w0), FadeIn(note), go=Create(early, run_time=4, rate_func=linear))
        wide = axes(x=(0, 100000, 20000), y=(-300, 300, 100), x_label="trades", y_label="imbalance θ", y_ticks=[-200, -100, 0, 100, 200], x_fmt="{:,.0f}", width=11.2, height=4.1).move_to([0, -0.4, 0])
        segs, wl = self.walk(wide, path, closed, 60), self.walls(wide, closed)
        rule = Math(r"\text{average wait}\approx H^2=100^2=10{,}000", LIMIT, 0.8).move_to([2.0, 2.35, 0])
        self.say("A random walk needs, on average, the square of the distance. {rule} For a hundred steps, that is ten thousand trades. {zoom} So zoom out. The first bar ends after nine and a half thousand.",
                 rule=Write(rule), zoom=[FadeOut(small), FadeIn(wide), Transform(early, segs[0], run_time=2), ReplacementTransform(w0, wl[0], run_time=2)])
        self.say("That long bar raises the expected length, {a} and the walls move out. So the next bar takes longer, {b} which moves them out again. This third bar lasts more than seventy thousand trades.",
                 a=[FadeIn(wl[1]), Create(segs[1])], b=[FadeIn(wl[2]), Create(segs[2], run_time=3.5, rate_func=linear)], pause=0.8)
        self.clear_all()

        head = self.title("Walls that chase the walk: collapse", f"{K} · §2.3.2")
        path, closed = imbalance_bars(lambda i: 0.65 if (i // 1500) % 2 == 0 else 0.35, 0, 3300, limit=12)
        ch = axes(x=(0, 3300, 500), y=(-140, 140, 50), y_ticks=[-100, 0, 100], x_label="trades", y_label="imbalance θ", width=11.2, height=3.5).move_to([0, -0.05, 0])
        segs, wl = self.walk(ch, path, closed, 6), self.walls(ch, closed)
        y = ch.c2p(0, -140)[1] - 1.35
        tiles, p0 = VGroup(), 0
        for e, _ in closed:
            tiles.add(box(ch.c2p(p0, 0)[0] + 0.02, ch.c2p(e, 0)[0] - 0.02, y - 0.17, y + 0.17, ACTIVITY, 0.6, 1))
            p0 = e
        tl = T("bar lengths", 24, MUTED).next_to(tiles, DOWN, buff=0.12).align_to(tiles, LEFT)
        self.say("The second failure runs the other way. {go} Here the flow is mostly buying, then mostly selling. Bars of each kind cancel in the forecast of the imbalance, so the walls creep in. {b} Closer walls make shorter bars. Shorter bars "
                 "lower the expected length, and pull the walls in further.", FadeIn(head), FadeIn(ch), FadeIn(tag("simulated trades")), FadeIn(tl),
                 go=[Create(VGroup(*[VGroup(wl[i], segs[i], tiles[i]) for i in range(4)]), lag_ratio=1, run_time=5, rate_func=linear)],
                 b=[Create(VGroup(*[VGroup(wl[i], segs[i], tiles[i]) for i in range(4, 12)]), lag_ratio=1, run_time=5, rate_func=linear)], pause=0.5)
        eq = Math(r"H=\mathbb{E}_0[T]\;\big|\mathbb{E}_0[b_t]\big|\le 1", LIMIT, 0.8).move_to([4.2, 2.4, 0])
        self.say("There is a point of no return. {eq} The average sign can never be more than one. So once the expected length falls to one trade, the wall stands at one or less, and any single trade closes the bar. From there it cannot climb back.",
                 eq=Write(eq), pause=0.8)
        self.clear_all()

        # run bars: six trades, two rules
        head = self.title("Run bars: count the two sides apart", f"{K} · §2.3.2")
        sides = [1, 1, -1, 1, -1, 1]
        net, buys, sells = np.r_[0, np.cumsum(sides)], np.r_[0, np.cumsum(np.array(sides) > 0)], np.r_[0, np.cumsum(np.array(sides) < 0)]
        c6 = axes(x=(0, 6, 1), y=(0, 5, 1), x_label="trade", y_label="count", x_ticks=[1, 2, 3, 4, 5, 6], width=7.6, height=3.6).move_to([-2.3, -0.75, 0])
        chips = VGroup(*[VGroup(Dot(radius=0.24, color=GAIN if s > 0 else LOSS), T("+" if s > 0 else "−", 30, "#0F1821", weight="BOLD")).move_to([c6.c2p(i + 1, 0)[0], 2.1, 0]) for i, s in enumerate(sides)])
        l_net = c6.line(range(7), net, ACTIVITY, 6)
        l_buy, l_sell = c6.line(range(7), buys, GAIN, 6), c6.line(range(7), sells, LOSS, 6)
        t_net = T("net imbalance", 28, ACTIVITY).next_to(c6.c2p(6, 2), RIGHT, buff=0.2)
        t_buy, t_sell = T("buys so far", 28, GAIN).next_to(c6.c2p(6, 4), RIGHT, buff=0.2), T("sells so far", 28, LOSS).next_to(c6.c2p(6, 2), RIGHT, buff=0.2)
        self.say("Netting also hides things. Suppose one large buyer meets many small sellers. {go} Buys and sells cancel, the net goes up and down, and an imbalance bar sees nothing.",
                 FadeIn(head), FadeIn(c6), FadeIn(chips, lag_ratio=0.2, run_time=2), FadeIn(tag()), go=[Create(l_net, run_time=3, rate_func=linear), FadeIn(t_net)])
        self.say("A run bar splits that one line into two. {go} It counts the buys, and it counts the sells, and it watches the larger. {up} These lines can only climb, so a run bar cannot stall. With tick weights, one side always has at least half "
                 "the trades.", go=[ReplacementTransform(l_net.copy(), l_buy, run_time=1.5), ReplacementTransform(l_net, l_sell, run_time=1.5), ReplacementTransform(t_net, t_sell), FadeIn(t_buy)], up=Indicate(l_buy, color=YELLOW))
        rule = VGroup(Math(r"\max\{\text{buys},\,\text{sells}\}", LIMIT, 0.8), Math(r"\ge\;\mathbb{E}_0[T]\,\max\{v^+,v^-\}", LIMIT, 0.8)).arrange(DOWN, buff=0.2).move_to([4.6, -1.95, 0])
        self.play(Write(rule), run_time=1.2)
        self.say("Despite the name, a run need not be unbroken. A sell in between does not reset the buys.", pause=0.4)
        self.clear_all()

        # the ratchet
        head = self.title("But run bars collapse too", f"{K} · §2.3.2")
        eq = Math(r"\cssId{l}{\mathbb{E}\big[\max(\text{buys},\text{sells})\big]}\;\ge\;\cssId{r}{\max\big(\mathbb{E}[\text{buys}],\mathbb{E}[\text{sells}]\big)}", scale=0.9).move_to([0, 2.0, 0]).paint(l=YELLOW, r=LIMIT)
        rounds = [6, 5, 3, 8, 4, 7]
        base, u = -2.4, 0.37
        groups, tops = VGroup(), VGroup()
        for i, b in enumerate(rounds):
            x = -5.6 + i * 1.45
            groups.add(VGroup(box(x - 0.42, x - 0.05, base, base + u * b, GAIN, 0.6), box(x + 0.05, x + 0.42, base, base + u * (10 - b), LOSS, 0.6)))
            tops.add(Line([x - 0.5, base + u * max(b, 10 - b), 0], [x + 0.5, base + u * max(b, 10 - b), 0], color=YELLOW, stroke_width=6))
        five = Line([-6.3, base + 5 * u, 0], [2.4, base + 5 * u, 0], color=LIMIT, stroke_width=4)
        fl = at(T("each side's average: 5", 26, LIMIT), 2.6, base + 5 * u - 0.12)
        six = at(T("average of the larger: 6.2", 26, YELLOW), 2.6, base + 6.23 * u + 0.2)
        self.say("So are run bars safe? Toss a fair coin ten times: heads is a buy, tails is a sell. {go} Each side averages five. {top} But look at the larger of the two in each round. It is five or more every time, and it averages six point two.",
                 FadeIn(head), FadeIn(tag("ten coin flips a round")), go=[FadeIn(groups, lag_ratio=0.3, run_time=2.5), FadeIn(five), FadeIn(fl)], top=[FadeIn(tops, lag_ratio=0.3, run_time=1.5), FadeIn(six)])
        self.say("{eq} The average of the larger is at least the larger of the averages. That is Jensen's inequality. A run bar waits for the larger pile, but sets its threshold from the averages. So it stops a little early, even on pure coin flips.",
                 eq=Write(eq), pause=0.4)
        self.clear_all(keep=[head])
        ratchet = axes(x=(0, 1500, 300), y=(1, 2000, 1), log_y=True, y_ticks={1: "1", 10: "10", 100: "100", 1000: "1,000"}, x_label="bar number", y_label="trades in the bar, log scale", width=8.4, height=4.0).move_to([-1.9, -0.45, 0])
        free, clip, fixed = run_bars(0, 1500), run_bars(0, 1500, low=100, high=10000), run_bars(0, 1500, low=1000, high=1000)
        idx = np.arange(0, 1500, 5)
        lf, lc, lx = (ratchet.line(idx, [max(v[i], 1) for i in idx], c, 3) for v, c in ((free, ACTIVITY), (clip, WARN), (fixed, GAIN)))
        self.say("Then the forecast is revised down, so the next bar stops earlier still. {go} It is a ratchet. It only turns one way.", FadeIn(ratchet), FadeIn(tag("simulated coin flips")), go=Create(lf, run_time=4, rate_func=linear), pause=0.5)
        b1 = VGroup(T("Clip the length", 28, WARN), T("a floor, not a cure", 24, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        b2 = VGroup(T("Hold the length fixed", 28, GAIN), T("no longer adapts", 24, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        at(b1, 3.2, ratchet.c2p(0, 130)[1])
        at(b2, 3.2, ratchet.c2p(0, 1000)[1])
        self.say("Two remedies. {a} You can clip the expected length to a range. It then slides down, and sits on the floor. {b} Or keep the expected length fixed, and update only the imbalance. That holds steady, but it no longer adapts to activity. We will see both on real trades.",
                 lf.animate.set_stroke(opacity=0.35), a=[Create(lc, run_time=2), FadeIn(b1)], b=[Create(lx, run_time=2), FadeIn(b2)], pause=0.7)
        self.clear_all()


class C09Fund(Lecture):
    """§2.4.1: the ETF trick as a live $1 fund."""

    def construct(self):
        head = self.title("A spread is not a price", f"{K} · §2.4.1")
        vals = [0.9, 0.6, 0.75, 0.35, 0.1, -0.1, 0.05, -0.3, 0.1, 0.4]
        ch = axes(x=(0, 9, 1), y=(-0.5, 1, 0.5), x_label="day", y_label="X minus Y, dollars", width=7.4, height=3.6).move_to([-2.4, -0.4, 0])
        zero = ch.hline(0, GREY, dashed=False, width=2)
        now = ValueTracker(0)

        def value(t):
            return float(np.interp(t, range(10), vals))

        line = always_redraw(lambda: ch.line(np.r_[np.arange(0, now.get_value(), 0.1), now.get_value()], [value(x) for x in np.r_[np.arange(0, now.get_value(), 0.1), now.get_value()]], ACTIVITY, 5))
        dot = always_redraw(lambda: ch.dot(now.get_value(), value(now.get_value()), YELLOW, 0.1))
        pct = VGroup(T("percent return", 28, MUTED), T("on the day", 28, MUTED)).arrange(DOWN).move_to([4.5, 1.2, 0])

        def day():
            i = min(int(now.get_value() + 1e-6), 9)
            return 0 if i == 0 else 100 * (vals[i] / vals[i - 1] - 1)

        big = readout("", day, "{:+.0f}%", lambda v: WARN if abs(v) > 99 else WHITE, 52)
        big.shift([3.7, 0.1, 0])
        self.say("Next question: several instruments in one series. Say you hold X, and short Y. The obvious thing to model is the difference. {go} But a difference is not a price. It wanders through zero, and there its percent return "
                 "is nonsense.", FadeIn(head), FadeIn(ch), FadeIn(zero), FadeIn(line), FadeIn(dot), FadeIn(pct), FadeIn(big), FadeIn(tag()), go=now.animate(run_time=8, rate_func=linear).set_value(9))
        self.say("Change the weights, and it jumps although nothing happened. And the legs may pay dividends, or expire.")
        self.clear_all()

        head = self.title("The ETF trick: follow one dollar", f"{K} · §2.4.1")
        day = ValueTracker(0)
        px, py = [100, 102, 101], [50, 50.5, 49.5]
        cx = axes(x=(0, 2, 1), y=(99, 103, 1), x_ticks=[0, 1, 2], y_ticks=[100, 102], x_label="day", y_label="price of X, held long", width=3.5, height=1.45).move_to([-4.6, 1.1, 0])
        cy = axes(x=(0, 2, 1), y=(49, 51, 1), x_ticks=[0, 1, 2], y_ticks=[49, 50, 51], x_label="day", y_label="price of Y, held short", width=3.5, height=1.45).move_to([-4.6, -1.95, 0])

        def follow(c, ys, color):
            return always_redraw(lambda: VGroup(c.line(*(lambda d: (d, np.interp(d, range(3), ys)))(sorted({0, min(max(day.get_value(), 0.01), 1), max(day.get_value(), 0.01)})), color, 5),
                                                c.dot(day.get_value(), np.interp(day.get_value(), range(3), ys), color, 0.09)))

        lx, ly = follow(cx, px, GAIN), follow(cy, py, LOSS)
        fund = ValueTracker(1.0)
        ck = axes(x=(0, 2, 1), y=(0.995, 1.015, 0.005), x_ticks=[0, 1, 2], y_ticks=[1, 1.005, 1.01], y_fmt="{:.3f}", x_label="day", y_label="value K of the fund, dollars", width=4.4, height=3.6).move_to([4.2, -0.6, 0])
        kdots = VGroup(ck.dot(0, 1.0, YELLOW, 0.11))
        mark = tag()
        live = at(readout("fund value", fund, "${:.3f}", YELLOW, 38), 1.9, 2.35)
        self.say("So do not model the spread. Model a tiny fund. {go} Put in one dollar, run the strategy, and write down what the fund is worth each day. That gives a single price series.",
                 FadeIn(head), FadeIn(mark), go=[FadeIn(ck), FadeIn(kdots), FadeIn(live)])
        hx, hy = T("0.005 units of X", 28, GAIN).move_to([-0.6, 1.15, 0]), T("−0.010 units of Y", 28, LOSS).move_to([-0.6, -1.65, 0])
        self.say("{x} Fifty cents buys X at one hundred. That is point oh oh five units. {y} The other fifty cents is short Y at fifty: minus one hundredth of a unit. These two holdings now stay fixed.",
                 x=[FadeIn(cx), FadeIn(lx), FadeIn(hx)], y=[FadeIn(cy), FadeIn(ly), FadeIn(hy)])

        def pay(x, y, total):  # the two profits meet in the free space between the charts
            up, dn = (T(t, 32, GAIN if t[0] == "+" else LOSS, weight="BOLD").move_to([-0.6, h, 0]) for t, h in ((x, 0.6), (y, -1.05)))
            return up, dn, T(total, 34, YELLOW, weight="BOLD").move_to([-0.6, -0.22, 0])

        d1x, d1y, sum1 = pay("+0.010", "−0.005", "+0.005")
        self.say("Day one. {go} X gains two dollars, on point oh oh five units: plus one cent. Y rises by half a dollar, and we are short: minus half a cent. {add} The fund is worth one point oh oh five.",
                 go=[day.animate(run_time=1.5).set_value(1), FadeIn(d1x), FadeIn(d1y)], add=[ReplacementTransform(VGroup(d1x, d1y), sum1, run_time=1.0), fund.animate(run_time=1.1).set_value(1.005), FadeIn(ck.dot(1, 1.005, YELLOW, 0.11)), Create(ck.line([0, 1], [1, 1.005], YELLOW, 5))])
        d2x, d2y, sum2 = pay("−0.005", "+0.010", "+0.005")
        self.say("Day two. {go} X gives back a dollar: minus half a cent. But Y falls by a dollar, and the short earns a full cent. {add} One point oh one.", FadeOut(sum1),
                 go=[day.animate(run_time=1.5).set_value(2), FadeIn(d2x), FadeIn(d2y)], add=[ReplacementTransform(VGroup(d2x, d2y), sum2, run_time=1.0), fund.animate(run_time=1.1).set_value(1.01), FadeIn(ck.dot(2, 1.01, YELLOW, 0.11)), Create(ck.line([1, 2], [1.005, 1.01], YELLOW, 5))], pause=0.8)
        self.clear_all(keep=[head, mark, cx, lx, hx, cy, ly, hy, live])

        # the same picture, back at day 0, beside the two formulas
        wx, wy = T("weight ½", 24, MUTED).move_to([-3.2, 1.5, 0]), T("weight −½", 24, MUTED).move_to([-3.2, -1.55, 0])
        ux, uy = T("0.005 units", 24, GAIN).move_to([-3.2, 1.02, 0]), T("−0.010 units", 24, LOSS).move_to([-3.2, -2.03, 0])
        self.play(day.animate.set_value(0), fund.animate.set_value(1.0), live.animate.shift(RIGHT * 0.55 + UP * 0.35), ReplacementTransform(hx, ux), ReplacementTransform(hy, uy), FadeIn(wx), FadeIn(wy), run_time=1.0)
        e1 = Math(r"h_{i,t}=\frac{\cssId{w}{\omega_{i,t}}\,\cssId{k}{K_t}}{\cssId{o}{o_{i,t+1}}\,\varphi_{i,t}\,\cssId{s}{\sum_j|\omega_{j,t}|}}", scale=0.88)
        at(e1, -1.75, 1.5)
        r1 = VGroup(T("weight × fund value", 26, YELLOW), T("the next open price", 26, LIMIT), T("total weight", 26, MODEL)).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        at(r1, 3.55, 1.4)
        n1 = Math(r"\text{X:}\quad 0.005=\frac{\cssId{w}{\tfrac12\times 1.00}}{\cssId{o}{100}\times \cssId{s}{1}}", scale=0.85).paint(w=YELLOW, o=LIMIT, s=MODEL)
        at(n1, -1.8, 0.2)
        ringx, ringy = (always_redraw(lambda c=c, ys=ys: Circle(radius=0.2, color=LIMIT, stroke_width=5).move_to(c.c2p(day.get_value(), np.interp(day.get_value(), range(3), ys)))) for c, ys in ((cx, px), (cy, py)))
        self.say("Those were the only two steps. Here they are as formulas, beside the same two assets. Set the holdings: {a} the weight, {k} times what the fund is worth, {b} divided by the price you can really trade at, which is the next open, {c} and by the total weight, so that a dollar in the fund carries a dollar "
                 "of exposure. {n} For X, that is half of one dollar, over a hundred.", Write(e1), a=[e1.light("w"), wx.animate.set_color(YELLOW), wy.animate.set_color(YELLOW), FadeIn(r1[0])], k=[e1.light("k"), Indicate(live, scale_factor=1.1)],
                 b=[e1.light("o", LIMIT), FadeIn(ringx), FadeIn(ringy), FadeIn(r1[1])], c=[e1.light("s", MODEL), wx.animate.set_color(MODEL), wy.animate.set_color(MODEL), FadeIn(r1[2])], n=[Write(n1), Indicate(ux, color=GAIN)], pause=0.4)
        e2 = Math(r"K_t=K_{t-1}+\sum_i \cssId{h}{h_{i,t-1}}\,\varphi_{i,t}\,\big(\cssId{d}{\delta_{i,t}}+\cssId{c}{d_{i,t}}\big)", scale=0.95)
        at(e2, -1.8, -1.05)
        r2 = VGroup(T("units held", 26, YELLOW), T("price change", 26, LIMIT), T("carry (none here)", 26, MODEL)).arrange(RIGHT, buff=0.45)
        at(r2, -1.8, -1.95)
        n2 = Math(r"1.005=1.000+\cssId{h1}{0.005}\times\cssId{d1}{2}-\cssId{h2}{0.010}\times\cssId{d2}{0.5}", scale=0.85).paint(h=YELLOW, d=LIMIT)
        at(n2, -1.8, -2.65)
        risex, risey = (Line(c.c2p(1, ys[0]), c.c2p(1, ys[1]), color=LIMIT, stroke_width=8) for c, ys in ((cx, px), (cy, py)))
        phi = foot("φ: dollars per price point, here 1.   On a new holding's first day, δ is close minus open", MUTED, 26).shift(DOWN * 0.22)
        self.say("Then let it earn: {a} units held, {b} times the change in price, {c} plus any carry, such as a dividend. {n} On day one, that is a cent up, half a cent down. {phi} Phi turns price points into dollars. And on the first day of a new holding, count from the open you paid, not from yesterday's close.",
                 Write(e2), FadeOut(ringx), FadeOut(ringy), a=[e2.light("h"), ux.animate.set_color(YELLOW), uy.animate.set_color(YELLOW), FadeIn(r2[0])], b=[e2.light("d", LIMIT), day.animate(run_time=0.8).set_value(1), FadeIn(risex), FadeIn(risey), FadeIn(r2[1])],
                 c=[e2.light("c", MODEL), FadeIn(r2[2])], n=[Write(n2), fund.animate(run_time=1.1).set_value(1.005)], phi=FadeIn(phi), pause=0.5)
        self.clear_all()

        # costs, and failure
        head = self.title("Keep costs outside the fund", f"{K} · §2.4.1")
        cc = axes(x=(0, 10, 2), y=(-0.06, 0.06, 0.02), x_label="day", y_label="profit per dollar", y_ticks=[-0.04, 0, 0.04], y_fmt="{:+.2f}", width=8, height=3.7).move_to([-2, -0.4, 0])
        flat = cc.hline(0, GREY, dashed=False, width=2)
        cost = -0.004 * np.arange(11)
        lo = cc.line(range(11), cost, LOSS, 6)
        hi = cc.line(range(11), -cost, GAIN, 6)
        tlo = T("long the fund", 28, LOSS).next_to(cc.c2p(10, -0.04), RIGHT, buff=0.2)
        thi = T("short the fund", 28, GAIN).next_to(cc.c2p(10, 0.04), RIGHT, buff=0.2)
        bad = foot("The short 'earns' costs it would really have to pay", WARN)
        self.say("One warning. Suppose prices stand still, and you subtract trading costs inside the fund. {a} It sinks a little every day. {b} Now go short that series. The costs come back as profit. {c} Nobody earns their own costs, so keep them outside, in a series of their own.",
                 FadeIn(head), FadeIn(cc), FadeIn(flat), FadeIn(tag()), a=[Create(lo, run_time=1.5), FadeIn(tlo)], b=[TransformFromCopy(lo, hi, run_time=1.5), FadeIn(thi)], c=FadeIn(bad))
        self.play(*[FadeOut(m) for m in (cc, flat, lo, hi, tlo, thi, bad)], run_time=0.5)
        ask, bid = Line([-6.0, 0.9, 0], [-2.9, 0.9, 0], color=LOSS, stroke_width=6), Line([-6.0, -0.7, 0], [-2.9, -0.7, 0], color=GAIN, stroke_width=6)
        cross = VGroup(T("1  the cost of crossing", 30, WHITE).move_to([-3.9, 2.0, 0]), ask, bid, at(T("sellers ask 100.02", 26, LOSS), -6.0, 1.25), at(T("buyers bid 99.98", 26, GAIN), -6.0, -1.05),
                       Line([-4.4, 0.85, 0], [-4.4, -0.65, 0], color=LIMIT, stroke_width=6), at(T("buy, then sell:", 26, LIMIT), -4.15, 0.3), at(T("you lose this gap", 26, LIMIT), -4.15, -0.1), T("add it up over every leg", 26, MUTED).move_to([-4.3, -1.9, 0]))
        legs = VGroup(T("2  the capacity", 30, WHITE).move_to([3.7, 2.0, 0]), box(2.2, 3.2, -1.2, 1.3, ACTIVITY, 0.6), box(4.2, 5.2, -1.2, -0.3, ACTIVITY, 0.6), T("X", 28, WHITE).move_to([2.7, -1.5, 0]), T("Y", 28, WHITE).move_to([4.7, -1.5, 0]),
                      T("units of the fund each leg can supply", 26, MUTED).move_to([3.7, -2.0, 0]))
        cap = VGroup(Line([1.8, -0.3, 0], [5.6, -0.3, 0], color=LIMIT, stroke_width=5), T("limit", 28, LIMIT).move_to([6.1, -0.3, 0]))
        self.say("Keep two more numbers beside it. The cost of crossing the spread for one unit of the fund. {y} And its capacity: you can trade only as many units {z} as the least liquid leg allows.",
                 FadeIn(cross), y=FadeIn(legs), z=FadeIn(cap), pause=0.8)
        self.clear_all()
        head = self.title("Can the fund fail?", f"{K} · §2.4.1")
        y = ValueTracker(50)
        k = lambda: 1 - 0.01 * (y.get_value() - 50)  # noqa: E731
        x0, x1, base, u = 2.4, 4.4, -1.6, 3.2
        vessel = always_redraw(lambda: box(x0, x1, min(base, base + u * k()), max(base, base + u * k()), GAIN if k() > 0 else LOSS, 0.6))
        ground = Line([1.6, base, 0], [5.2, base, 0], color=WHITE, stroke_width=3)
        gl = T("zero", 26, MUTED).move_to([5.7, base, 0])
        ry = at(readout("price of Y", y, "{:.0f}", LOSS, 40), -5.6, 0.8)
        rk = at(readout("fund value, $", k, "{:+.2f}", lambda v: YELLOW if v > 0 else LOSS, 40), -5.6, -0.2)
        self.say("Can it still go wrong? Yes. We are short one hundredth of a unit of Y. {go} If Y runs from fifty to a hundred and sixty before the next rebalance, the short loses a dollar ten, and the fund is below zero. {end} Rebalance before a short leg can do that.",
                 FadeIn(head), FadeIn(vessel), FadeIn(ground), FadeIn(gl), FadeIn(ry), FadeIn(rk), FadeIn(tag("X unchanged")), go=y.animate(run_time=5).set_value(160), end=Indicate(ry), pause=0.7)
        self.clear_all()


class C10Weights(Lecture):
    """§2.4.2: PCA weights by turning an arrow."""

    def construct(self):
        head = self.title("Which weights? Turn the arrow", f"{K} · §2.4.2")
        cov = np.array([[0.04, 0.03], [0.03, 0.04]])
        o = np.array([-3.1, -0.45, 0])
        cloud = np.random.default_rng(3).multivariate_normal([0, 0], cov, 260)
        unit = 4.4
        pts = VGroup(*[Dot(o + unit * np.array([a, b, 0]), radius=0.035, color=ACTIVITY, fill_opacity=0.55) for a, b in cloud if max(abs(a), abs(b)) < 0.62])
        ax = VGroup(Line(o + LEFT * 2.9, o + RIGHT * 2.9, color=GREY, stroke_width=2), Line(o + DOWN * 2.6, o + UP * 2.6, color=GREY, stroke_width=2))
        lx, ly = T("asset 1", 26, MUTED).move_to(o + RIGHT * 3.0 + DOWN * 0.3), T("asset 2", 26, MUTED).move_to(o + UP * 2.55 + RIGHT * 0.75)
        ang, size = ValueTracker(0.0), ValueTracker(1.0)

        def vec():
            return size.get_value() * np.array([np.cos(ang.get_value()), np.sin(ang.get_value())])

        arrow = always_redraw(lambda: Arrow(o, o + 1.35 * np.r_[vec(), 0], color=YELLOW, buff=0, stroke_width=8, max_tip_length_to_length_ratio=0.15).set_z_index(3))
        self.say("What weights should the fund use? Take two similar assets, each with twenty percent volatility, that mostly move together. Every dot is one period's pair of returns. {go} This arrow is a portfolio. It points right to hold the first asset, up to hold the second.",
                 FadeIn(head), FadeIn(ax), FadeIn(lx), FadeIn(ly), FadeIn(pts, lag_ratio=0.01, run_time=2), FadeIn(tag("simulated returns")), go=FadeIn(arrow), pause=0.4)

        def vol():
            w = vec()
            return float(np.sqrt(w @ cov @ w))

        rr = at(readout("volatility", vol, "{:.0%}", YELLOW, 34), 1.7, 2.3)
        wt = at(readout("weights", vec, lambda v: f"{v[0]:+.2f}, {v[1]:+.2f}", WHITE, 30), 1.7, 1.65)
        gross = at(readout("gross exposure", lambda: float(np.abs(vec()).sum()), "${:.2f}", LIMIT, 30), 1.7, 1.08)
        lam = np.array([0.07, 0.01])
        axis = np.array([[1, 1], [1, -1]]) / np.sqrt(2)

        def shares():
            b = axis @ vec()
            r = b**2 * lam
            return r / r.sum()

        bx, bw, by = 1.7, 4.6, -0.2
        split = always_redraw(lambda: VGroup(box(bx, bx + bw * shares()[0], by - 0.25, by + 0.25, ACTIVITY, 0.6), box(bx + bw * shares()[0], bx + bw, by - 0.25, by + 0.25, MODEL, 0.6)))
        sl = VGroup(at(T("together", 26, ACTIVITY), 1.7, 0.45), T("apart", 26, MODEL).move_to([0, 0.45, 0]).align_to([6.3, 0, 0], RIGHT))
        s1, s2 = at(readout("", lambda: shares()[0], "{:.0%}", ACTIVITY, 28), 1.7, by - 0.6), at(readout("", lambda: shares()[1], "{:.0%}", MODEL, 28), 5.4, by - 0.6)
        self.say("Now turn it, and watch the risk. The arrow keeps a length of one. {a} Halfway between the two, that puts seventy one cents in each asset, {g} or a dollar forty one of exposure in all. That is why volatility reaches twenty six percent, above either asset alone. {b} Long one and short the other, across the cloud, and it falls to ten.",
                 FadeIn(rr), FadeIn(wt), g=FadeIn(gross), a=ang.animate(run_time=2.5).set_value(PI / 4), b=ang.animate(run_time=3.5).set_value(-PI / 4), pause=0.6)
        d1, d2 = o + 2.65 * np.r_[axis[0], 0], o + 2.65 * np.r_[axis[1], 0]
        e1, e2 = Line(2 * o - d1, d1, color=ACTIVITY, stroke_width=4), Line(2 * o - d2, d2, color=MODEL, stroke_width=4)
        split.update()
        s1.refresh()
        s2.refresh()
        self.say("Those two directions are special. {a} They are perpendicular, and moves along one say nothing, on average, about moves along the other. Finding them is called principal component analysis, or PCA. {b} So the risk of any portfolio splits cleanly in two: "
                 "a share from moving together, and a share from moving apart.", a=[Create(e1), Create(e2)], b=[FadeIn(split), FadeIn(sl), FadeIn(s1), FadeIn(s2)])
        self.say("{turn} Turn the arrow, and the shares trade places.", turn=[ang.animate(run_time=4).set_value(PI / 4)])
        e = VGroup(*[Math(x, scale=0.72) for x in (r"\sigma^2=\sum_n\beta_n^2\,\lambda_n", r"\beta_n=\sigma\sqrt{R_n/\lambda_n}", r"\boldsymbol\omega=\mathbf{W}\boldsymbol\beta")])
        e.arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        at(e, 1.5, -2.35)
        key = at(VGroup(T("σ: volatility", 24, MUTED), T("W: directions", 24, MUTED), T("ω: weights", 24, MUTED)).arrange(DOWN, buff=0.3, aligned_edge=LEFT), 4.6, -2.35)
        self.say("{eq} In symbols: beta is how far the arrow reaches along each direction, and lambda is the variance there. So you can work backwards. Choose the risk shares R, solve for beta, and turn it back into weights.", eq=[Write(e), FadeIn(key)], pause=0.5)
        self.play(FadeOut(e), FadeOut(key), run_time=0.4)
        self.say("Say you want all the risk in the quiet direction. {a} The arrow turns there, and the pair is nearly immune to the common move. {b} But it is too quiet. To match the volatility of a single asset, stretch it. {c} That takes two point eight dollars of positions for every dollar of capital.",
                 a=ang.animate(run_time=2).set_value(-PI / 4), b=size.animate(run_time=2.5).set_value(2.0), c=Indicate(gross), pause=0.7)
        warn = foot("Aim for 100% volatility and it takes 14 units. The price of quiet is leverage.", WARN)
        self.say("{w} Aim for a volatility of a hundred percent, and it takes fourteen. And the smallest directions are the worst estimated, so these weights are fragile on new data.", w=FadeIn(warn))
        one = foot("Rescaled to 1 unit of exposure, volatility is only 7%", LIMIT)
        self.say("Notice what the ETF trick does here. It scales the arrow back to one dollar of exposure. {go} The risk shares survive. The volatility you chose does not.", go=[size.animate(run_time=2).set_value(1 / np.sqrt(2)), ReplacementTransform(warn, one)], pause=0.5)
        flip = foot("Fix the sign yourself, for example: asset 1 is always long", LIMIT)
        self.say("Two traps remain. {flip} The opposite arrow has the same risk, so next month the software may hand you the opposite trade. Fix the sign by a rule.", size.animate(run_time=0.6).set_value(1.2),
                 flip=[ang.animate(run_time=2.5).set_value(3 * PI / 4), ReplacementTransform(one, flip)], pause=0.4)
        eq = foot("Half and half: all of the risk is the common move", ACTIVITY)
        self.say("And weighting each asset by one over its variance sounds neutral. {go} Here that means half and half, and all of its risk is the common move.", go=[ang.animate(run_time=2).set_value(PI / 4), size.animate(run_time=2).set_value(1 / np.sqrt(2)), ReplacementTransform(flip, eq)], pause=0.7)
        self.clear_all()


class C11Roll(Lecture):
    """§2.4.3: the futures roll."""

    def construct(self):
        head = self.title("When a contract expires", f"{K} · §2.4.3")
        ch = axes(x=(0.8, 3.2, 1), y=(98, 105, 1), x_ticks=[1, 2, 3], y_ticks=[98, 100, 102, 104], x_label="day", y_label="price", width=7, height=4).move_to([-2.4, -0.45, 0])
        up = ValueTracker(0.0)  # how far the old contract is lifted
        down = ValueTracker(0.0)  # how far the new one is lowered
        old = always_redraw(lambda: VGroup(ch.line([1, 2], [100 + up.get_value(), 101 + up.get_value()], ACTIVITY, 6), ch.dot(1, 100 + up.get_value(), ACTIVITY, 0.11), ch.dot(2, 101 + up.get_value(), ACTIVITY, 0.11)))
        new = always_redraw(lambda: VGroup(ch.line([2, 3], [104 - down.get_value(), 102.96 - down.get_value()], MODEL, 6), ch.dot(2, 104 - down.get_value(), MODEL, 0.11), ch.dot(3, 102.96 - down.get_value(), MODEL, 0.11)))
        lo, ln = T("old contract", 28, ACTIVITY).move_to(ch.c2p(1.5, 99.3)), T("new contract", 28, MODEL).move_to(ch.c2p(2.62, 104.3))
        self.say("Futures expire. To keep a position, you sell the old contract and buy the next one, usually at another price. {a} Here the old one closes at a hundred and one. {b} You switch into the new one at a hundred and four, and the next day it falls by one percent.",
                 FadeIn(head), FadeIn(ch), FadeIn(tag()), a=[FadeIn(old), FadeIn(lo)], b=[FadeIn(new), FadeIn(ln)])
        splice = ch.line([2, 3], [101, 102.96], WARN, 6)
        w1 = VGroup(T("glued together: +1.94%", 30, WARN), T("a holder earned: −1.00%", 30, WHITE)).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        at(w1, 1.8, 1.3)
        self.say("Glue the two series together, {a} and the table shows a gain of nearly two percent. {b} But whoever held the position lost one percent. A model will happily learn that jump, because rolls happen on a known calendar.",
                 a=[Create(splice), FadeIn(w1[0])], b=FadeIn(w1[1]), pause=0.6)
        gap = VGroup(Line(ch.c2p(2, 101.15), ch.c2p(2, 103.85), color=LIMIT, stroke_width=6), T("gap: 3", 28, LIMIT).move_to(ch.c2p(1.72, 102.6)))
        self.say("The fix is to measure the gap between the two contracts, at the same moment, {g} and remove it. There are two ways to slide.", FadeOut(splice), FadeOut(w1), g=FadeIn(gap))
        m1 = VGroup(T("Match the start", 32, WHITE), T("lower everything new", 26, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        m2 = VGroup(T("Match the end", 32, WHITE), T("lift everything old", 26, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        at(m1, 2.4, 1.0)
        at(m2, 2.4, -0.6)
        self.say("{a} Lower the new one, and the early prices stay real. {b} Or lift the old one, so that today's price stays real. The shape is the same. Daily changes in points are identical, but percent changes are not.",
                 a=[FadeOut(gap), FadeOut(lo), ln.animate(run_time=1.5).move_to(ch.c2p(2.62, 101.4)), down.animate(run_time=1.5).set_value(3), FadeIn(m1)],
                 b=[ln.animate(run_time=1.5).move_to(ch.c2p(2.62, 104.3)), down.animate(run_time=1.5).set_value(0), up.animate(run_time=1.5).set_value(3), FadeIn(m2)], pause=0.6)
        self.clear_all()

        head = self.title("Forty rolls later", f"{K} · §2.4.3")
        c2 = axes(x=(0, 40, 10), y=(-40, 240, 40), y_ticks=[0, 100, 200], x_label="number of rolls, each with a gap of 3", y_label="adjusted price; the real one stays at 100", width=8.4, height=4.0).move_to([-1.9, -0.25, 0])
        n = ValueTracker(0.01)
        zero, real = c2.hline(0, GREY, dashed=False, width=2), c2.hline(100, WHITE, width=3)

        def stairs(end: bool):
            r = n.get_value()
            xs = np.linspace(0, r, 60)
            gaps = 3 * xs
            return c2.line(xs, 100 - gaps + (3 * r if end else 0), ACTIVITY if end else MODEL, 6)

        s0, s1 = always_redraw(lambda: stairs(False)), always_redraw(lambda: stairs(True))
        t0 = VGroup(T("start matched", 28, MODEL), T("ends at −20", 26, MODEL)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        t1 = VGroup(T("end matched", 28, ACTIVITY), T("the past was lifted", 26, ACTIVITY), T("to 220", 26, ACTIVITY)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        at(t0, 3.0, c2.c2p(0, -5)[1])
        at(t1, 3.0, c2.c2p(0, 175)[1])
        self.add(s0)
        self.say("Now let the real price stand still at a hundred, and keep rolling, with a gap of three every time. {go} Matched at the start, the series sinks, and after thirty four rolls it is below zero. Log returns of that mean nothing. "
                 "{b} Matched at the end, look at the left hand side. Every new roll lifts the whole past.", FadeIn(head), FadeIn(c2), FadeIn(zero), FadeIn(real), FadeIn(tag()),
                 go=[n.animate(run_time=6, rate_func=linear).set_value(40), FadeIn(t0)], b=[FadeIn(t1), n.animate(run_time=0.4).set_value(0.01)])
        self.add(s1)
        self.play(n.animate(run_time=4, rate_func=linear).set_value(40))
        rew = foot("Matched at the end, history is rewritten: the level knows the future", WARN)
        self.say("History is rewritten, so the level contains the future. Use differences as features, never that level.", FadeIn(rew), pause=0.7)
        self.clear_all()

        head = self.title("A rolled series that stays positive", f"{K} · §2.4.3")
        eq = Math(r"r_t=\frac{\cssId{n}{\Delta\tilde p_t}}{\cssId{d}{p^{c}_{t-1}}}\qquad I_t=\prod_{s\le t}(1+r_s)", scale=0.95).move_to([0, 1.65, 0]).paint(n=GAIN, d=LIMIT)
        a, b = T("real profit, from rolled prices", 28, GAIN), T("real capital: yesterday's price of the contract held today", 28, LIMIT)
        VGroup(a, b).arrange(DOWN, buff=0.18).move_to([0, 0.35, 0])
        self.say("There is a cleaner series. {a} Take the profit from the rolled prices, {b} and divide it by the capital you really used: yesterday's price of the contract you hold today. Then compound.",
                 FadeIn(head), Write(eq), a=FadeIn(a), b=FadeIn(b))
        ci = axes(x=(1, 3, 1), y=(0.99, 1.035, 0.01), x_ticks=[1, 2, 3], y_ticks=[1, 1.03], y_fmt="{:.2f}", x_label="day", y_label="value of $1", width=6, height=1.7).move_to([-1.6, -2.05, 0])
        li, lg = ci.line([1, 2, 3], [1, 1.01, 0.9999], GAIN, 6), ci.line([1, 2, 3], [1, 1.01, 1.0296], WARN, 5)
        ti, tg = T("index: −0.01%", 28, GAIN).next_to(ci.c2p(3, 0.9999), RIGHT, buff=0.25), T("glued: +2.96%", 28, WARN).next_to(ci.c2p(3, 1.0296), RIGHT, buff=0.25)
        self.say("In our example the capital on day three is a hundred and four, not a hundred and one. {i} The holder ends almost exactly flat. {g} The glued series claims three percent. As long as the real prices are positive, so is this index.",
                 FadeIn(ci), i=[Create(li), FadeIn(ti)], g=[Create(lg), FadeIn(tg)], pause=0.6)
        self.clear_all(keep=[head])
        cp = axes(x=(0, 56, 8), y=(97, 103, 1), x_ticks=list(range(0, 57, 8)), y_ticks=[98, 100, 102], x_label="hours", y_label="price", width=8.6, height=4.0).move_to([-2.1, -0.2, 0])
        hrs = np.linspace(0, 56, 225)
        spot = 100 + 0.9 * np.sin(hrs / 11) + 0.35 * np.sin(hrs / 3.1)
        perp = spot + 1.35 * np.sin(2 * np.pi * (hrs + 4) / 32) * (1 + 0.15 * np.sin(hrs / 2.3))
        ls, lp = cp.line(hrs, spot, WHITE, 4), cp.line(hrs, perp, ACTIVITY, 5)
        pay = VGroup()
        for t in range(8, 56, 8):
            a, b = float(np.interp(t, hrs, perp)), float(np.interp(t, hrs, spot))
            pay.add(Arrow(cp.c2p(t, a), cp.c2p(t, b), color=LOSS if a > b else GAIN, buff=0, stroke_width=6, max_tip_length_to_length_ratio=0.35))
        words = VGroup(T("perpetual price", 28, ACTIVITY), T("spot price", 28, WHITE), T("funding, every 8 hours:", 26, MUTED), T("longs pay shorts", 28, LOSS), T("shorts pay longs", 28, GAIN)).arrange(DOWN, aligned_edge=LEFT, buff=0.26)
        at(words, 2.9, 0.3)
        cash = foot("Funding is cash: it belongs in the fund's carry, and prices alone do not show it", LIMIT, 26)
        self.say("Our own data avoids all this, and has another catch. A perpetual future never expires, so nothing ties it to the spot price at the end. {f} Instead, funding payments pull it back. {l} When it trades above spot, longs usually pay shorts. {s} Below, shorts usually pay longs. "
                 "{cash} These payments are cash, so they belong in the fund's carry. Prices alone do not show them.",
                 self.retitle(head, "Perpetual futures: funding instead of rolls", f"{K} · our data"), FadeIn(cp), FadeIn(ls), FadeIn(lp), FadeIn(pay), FadeIn(words), FadeIn(tag()),
                 f=Indicate(pay, scale_factor=1.05, color=YELLOW), l=Indicate(words[3], color=LOSS), s=Indicate(words[4], color=GAIN), cash=FadeIn(cash), pause=0.6)
        self.clear_all()


class C12Cusum(Lecture):
    """§2.5: which rows, and the CUSUM filter as two levels that fill and drain."""

    def construct(self):
        head = self.title("Which rows deserve a prediction?", f"{K} · §2.5")
        close = np.array(DATA["cusum_close"][:120])
        side = np.array(DATA["cusum3_side"][:120])
        lo, hi = close.min(), close.max()
        pad = (hi - lo) * 0.12
        step = 0.001
        ch = axes(x=(0, 120, 20), y=(lo - pad, hi + pad, step), y_ticks=list(np.arange(np.ceil(lo / step) * step, hi, step)), x_label="dollar bar", y_label="price, USDT", y_fmt="{:.3f}", width=11, height=3.7).move_to([0, -0.35, 0])
        line = ch.line(range(120), close, ACTIVITY, 3)
        beads = VGroup(*[ch.dot(i, c, ACTIVITY, 0.05) for i, c in enumerate(close)])
        spans = VGroup(*[Line(ch.c2p(40 + i, lo - pad) + UP * (0.25 + 0.16 * i), ch.c2p(60 + i, lo - pad) + UP * (0.25 + 0.16 * i), color=YELLOW, stroke_width=5) for i in range(5)])
        self.say("You now have clean bars. Should every one be a row to learn from? Here are a hundred and twenty real dollar bars. {near} Suppose each row predicts the next twenty bars. Neighbouring rows describe almost the same future.",
                 FadeIn(head), FadeIn(ch), FadeIn(line), FadeIn(beads), near=FadeIn(spans, lag_ratio=0.2, run_time=1.5))

        def pick(chosen):
            return [b.animate(run_time=0.8).set_color(YELLOW if i in chosen else GREY).set(width=0.2 if i in chosen else 0.06) for i, b in enumerate(beads)]

        rng = np.random.default_rng(1)
        lab = [foot(s, c) for s, c in (("one bar in ten: chosen by position", MUTED), ("random bars: dull and important alike", MUTED), ("events: something has just happened", YELLOW))]
        self.say("You could thin them. {a} Keep one bar in ten, and you choose by position, which can also build in a seasonal pattern. {b} Keep random ones, and important moments are thrown away as readily as dull ones. "
                 "{c} Or keep a bar only when something has happened.", FadeOut(spans), a=[*pick(set(range(5, 120, 10))), FadeIn(lab[0])], b=[*pick(set(rng.choice(120, 12, replace=False))), ReplacementTransform(lab[0], lab[1])],
                 c=[*pick(set(np.flatnonzero(side))), ReplacementTransform(lab[1], lab[2])], pause=0.5)
        self.say("What counts as something? A large move, a structural break, a jump in order flow. The question for the model changes. No longer: where does price go next? But: now that this has happened, what usually follows?")
        self.say("One caution. A model trained on events is only good on events. {g} Trade it on the grey bars, and your backtest no longer describes what you do.", g=[line.animate(run_time=1).set_color(GREY).set_stroke(opacity=0.35), *[b.animate(run_time=1).set(width=0.13).set_color(MUTED) for i, b in enumerate(beads) if not side[i]], ReplacementTransform(lab[2], foot("grey bars: the model never learned from these", MUTED))], pause=0.5)
        self.clear_all()

        # two levels
        head = self.title("Two levels that fill and drain", f"{K} · §2.5.2")
        r = [0.6, 0.5, -0.3, 0.4, -0.9, -0.7, 0.2]
        price = np.r_[0, np.cumsum(r)]
        pc = axes(x=(0, 7, 1), y=(-1, 1.5, 0.5), y_ticks=[-1, 0, 1], x_ticks=[1, 2, 3, 4, 5, 6, 7], x_label="bar", y_label="price change so far, %", width=6.2, height=3.7).move_to([-3.1, -0.25, 0])
        mid, u, xa, xb = -0.45, 1.25, 3.0, 5.0
        up, dn = ValueTracker(0), ValueTracker(0)
        t_up = always_redraw(lambda: box(xa - 0.55, xa + 0.55, mid, mid + u * up.get_value(), GAIN, 0.65))
        t_dn = always_redraw(lambda: box(xb - 0.55, xb + 0.55, mid + u * dn.get_value(), mid, LOSS, 0.65))
        zero = Line([1.9, mid, 0], [6.3, mid, 0], color=WHITE, stroke_width=3)
        h1, h2 = Line([xa - 0.9, mid + u, 0], [xa + 0.9, mid + u, 0], color=LIMIT, stroke_width=6), Line([xb - 0.9, mid - u, 0], [xb + 0.9, mid - u, 0], color=LIMIT, stroke_width=6)
        hl = VGroup(T("+1%", 26, LIMIT).next_to(h1, RIGHT, buff=0.12), T("−1%", 26, LIMIT).next_to(h2, LEFT, buff=0.12))
        nu = readout("", up, "{:.1f}", GAIN, 30)
        nd = readout("", dn, "{:.1f}", LOSS, 30)
        nu.shift([xa - 0.25, mid - 0.42, 0])
        nd.shift([xb - 0.3, mid + 0.35, 0])
        names = VGroup(T("rises", 28, GAIN).move_to([xa, mid - 2.2, 0]), T("falls", 28, LOSS).move_to([xb, mid - 2.2, 0]))
        self.say("The CUSUM filter finds such moments. It was invented for factories, to raise an alarm when a measurement has drifted too far, even if no single step was large. Picture two tanks. {a} One fills when price rises. {b} The other fills, "
                 "downwards, when it falls. {c} Each has a mark, here at one percent.", FadeIn(head), FadeIn(pc), FadeIn(tag()), FadeIn(zero),
                 a=[FadeIn(t_up), FadeIn(names[0]), FadeIn(nu)], b=[FadeIn(t_dn), FadeIn(names[1]), FadeIn(nd)], c=[FadeIn(h1), FadeIn(h2), FadeIn(hl)])
        segs = VGroup(*[pc.line([i, i + 1], price[i:i + 2], ACTIVITY, 5) for i in range(7)])
        dots = VGroup(*[pc.dot(i, p, ACTIVITY, 0.08) for i, p in enumerate(price)])

        def go(i, a, b):
            return [Create(segs[i], run_time=0.7), FadeIn(dots[i + 1], run_time=0.7), up.animate(run_time=0.7).set_value(a), dn.animate(run_time=0.7).set_value(b)]

        e1 = Triangle(color=GAIN, fill_opacity=1, stroke_width=0).scale_to_fit_height(0.26).move_to(pc.c2p(2, price[2]) + UP * 0.32)
        e2 = Triangle(color=LOSS, fill_opacity=1, stroke_width=0).rotate(PI).scale_to_fit_height(0.26).move_to(pc.c2p(6, price[6]) + DOWN * 0.32)
        drain = [up.animate(run_time=0.8).set_value(0), dn.animate(run_time=0.8).set_value(0)]
        self.say("{a} Up point six. The first tank fills. {b} Up another half: one point one. That is over the mark. {e} An event! {d} Both tanks drain, and we start again.",
                 FadeIn(dots[0]), a=go(0, 0.6, 0), b=go(1, 1.1, 0), e=[FadeIn(e1, scale=2), Indicate(h1, color=YELLOW)], d=drain, pause=0.3)
        self.say("{a} Down point three: the second tank starts to fill. {b} Up point four: that empties it again, and the first tank holds point four. {c} Down point nine. The first tank is wiped out, and the second holds point nine. Not quite. {d} Down point seven more, and it is through. {e} An event, the other way. {f} And drain.",
                 a=go(2, 0, -0.3), b=go(3, 0.4, 0), c=go(4, 0, -0.9), d=go(5, 0, -1.6), e=[FadeIn(e2, scale=2), Indicate(h2, color=YELLOW)], f=[up.animate(run_time=0.8).set_value(0), dn.animate(run_time=0.8).set_value(0)], pause=0.4)
        n1 = foot("No single step was larger than 1%")
        self.say("{n} No single return was larger than one percent. The filter reacts to moves that build up.", n=[FadeIn(n1), *go(6, 0.2, 0)], pause=0.5)
        self.play(FadeOut(n1), *[FadeOut(m) for m in (t_up, t_dn, nu, nd, zero, h1, h2, hl, names)], run_time=0.5)
        eq = VGroup(Math(r"S_t^+=\max(0,\;S_{t-1}^++r_t)", GAIN, 0.9), Math(r"S_t^-=\min(0,\;S_{t-1}^-+r_t)", LOSS, 0.9), Math(r"\text{event if } S_t^+>h \text{ or } S_t^-<-h", LIMIT, 0.9)).arrange(DOWN, buff=0.4).move_to([3.7, 0.9, 0])
        brace = VGroup(Line(pc.c2p(5.1, price[4]), pc.c2p(5.1, price[6]), color=LOSS, stroke_width=6), Line(pc.c2p(4, price[4]), pc.c2p(5.2, price[4]), color=LOSS, stroke_width=3), Line(pc.c2p(5.0, price[6]), pc.c2p(6, price[6]), color=LOSS, stroke_width=3))
        mean = VGroup(T("how far price has fallen", 26, LOSS), T("from its highest point", 26, LOSS), T("since the last event", 26, LOSS)).arrange(DOWN, buff=0.1).move_to([3.7, -1.2, 0])
        rise = VGroup(Line(pc.c2p(2, price[0]), pc.c2p(2, price[2]), color=GAIN, stroke_width=6), Line(pc.c2p(0, price[0]), pc.c2p(2.1, price[0]), color=GAIN, stroke_width=3))
        mean2 = VGroup(T("how far it has risen", 26, GAIN), T("from its lowest point", 26, GAIN)).arrange(DOWN, buff=0.1).move_to([3.7, -2.4, 0])
        self.say("In symbols, each total adds the new return, but may never cross zero. {m} And that gives them a simple meaning. The second tank is how far price has fallen from its highest point since the last event. {up} The first is how far it has risen from its lowest.",
                 Write(eq), m=[Create(brace), FadeIn(mean)], up=[Create(rise), FadeIn(mean2)])
        self.say("The book resets only the tank that fired. We reset both. With a constant mark, the events are identical, because when one fires, the other is already empty.", FadeIn(foot("After an event, the book empties the tank that fired. We empty both.", LIMIT, 26)), pause=0.4)
        self.clear_all()

        head = self.title("What you feed it decides what an event is", f"{K} · §2.5.2")
        ab = np.array([0.4, -0.5, 0.5, -0.4, 0.45, -0.5, 0.4, -0.45, 0.5, -0.4, 0.45, -0.5])
        cs = np.r_[0, np.cumsum(ab)]
        a1 = axes(x=(0, 12, 2), y=(-1.2, 1.2, 1), y_ticks=[-1, 0, 1], x_label="bar", y_label="returns: rises and falls cancel, %", width=5.2, height=3.4).move_to([-3.6, -0.35, 0])
        a2 = axes(x=(0, 12, 2), y=(0, 2.4, 1), x_label="bar", y_label="absolute returns: only fills, %", width=5.2, height=3.4).move_to([3.5, -0.35, 0])
        saw, level, xs, ys = [], 0.0, [0], [0.0]
        for i, v in enumerate(np.abs(ab)):
            level += v
            xs.append(i + 1)
            ys.append(level)
            if level > 1.2:
                saw.append(i + 1)
                xs.append(i + 1)
                ys.append(0)
                level = 0
        sur = Math(r"\text{surprise}\quad e_t=y_t-\mathbb{E}_{t-1}[y_t]", LIMIT, 0.8).move_to([0, 2.35, 0])
        g = VGroup(a1.hline(1.0), a1.hline(-1.0), a2.hline(1.2))
        self.say("You can feed it any series, by giving it {s} the surprise: the new value minus what you expected. {a} Feed it returns, and it finds moves in one direction. Chop that goes nowhere never fires. {b} Feed it the size of each return, and nothing cancels. It fires again and again, "
                 "faster when the market is wild.", FadeIn(head), FadeIn(a1), FadeIn(a2), FadeIn(g), FadeIn(tag()), s=FadeIn(sur), a=Create(a1.line(range(13), cs, ACTIVITY, 5), run_time=2.5), b=Create(a2.line(xs, ys, MODEL, 5), run_time=4), pause=0.5)
        self.clear_all()

        head = self.title("Compare: a Bollinger band", f"{K} · real dollar bars")
        full, fires = np.array(DATA["cusum_close"]), np.array(DATA["cusum3_side"])
        first, last = 98, 122
        idx = np.arange(first, last + 1)
        avg, dev = (np.array([f(full[i - 19:i + 1]) for i in idx]) for f in (np.mean, np.std))
        w = full[idx]
        lo, hi = min(w.min(), (avg - 2 * dev).min()) - 0.0003, max(w.max(), (avg + 2 * dev).max()) + 0.0005
        bc = axes(x=(first, last, 4), y=(lo, hi, 0.001), y_ticks=list(np.arange(np.ceil(lo / 0.001) * 0.001, hi, 0.001)), y_fmt="{:.3f}", x_label="dollar bar", y_label="price, USDT", width=8.6, height=4.2).move_to([-1.9, -0.35, 0])
        price = VGroup(bc.line(idx, w, ACTIVITY, 4), *[bc.dot(i, v, ACTIVITY, 0.05) for i, v in zip(idx, w, strict=True)])
        band = VGroup(bc.line(idx, avg, GREY, 3), bc.line(idx, avg + 2 * dev, MODEL, 4), bc.line(idx, avg - 2 * dev, MODEL, 4))
        out = VGroup(*[bc.dot(i, v, WARN, 0.12) for i, v, m, d in zip(idx, w, avg, dev, strict=True) if abs(v - m) > 2 * d])
        fired = VGroup(*[Triangle(color=YELLOW, fill_opacity=1, stroke_width=0).scale_to_fit_height(0.26).rotate(0 if fires[i] > 0 else PI).move_to(bc.c2p(i, full[i]) + (UP if fires[i] > 0 else DOWN) * 0.4) for i in idx if fires[i]])
        words = VGroup(T("20-bar average", 28, GREY), T("± 2 standard", 28, MODEL), T("deviations", 28, MODEL), T("outside the band", 28, WARN), T("CUSUM event", 28, YELLOW)).arrange(DOWN, aligned_edge=LEFT, buff=0.24)
        at(words, 3.2, 0.2)
        self.say("Compare a Bollinger band: {b} a moving average, plus and minus two standard deviations. {o} It signals on every bar while price sits outside the band. {c} The CUSUM filter speaks once, then waits for something new.",
                 FadeIn(head), FadeIn(bc), FadeIn(price), b=[FadeIn(band), FadeIn(words[:3])], o=[FadeIn(out, lag_ratio=0.3), FadeIn(words[3])], c=[FadeIn(fired, lag_ratio=0.3), FadeIn(words[4])], pause=0.8)
        self.clear_all()


class C13Rate(Lecture):
    """§2.5.2: how often will CUSUM fire, on a random walk and on real bars."""

    def construct(self):
        head = self.title("The filter on real bars", f"{K} · measured, threshold 3σ")
        close, side = np.array(DATA["cusum_close"]), np.array(DATA["cusum3_side"])
        up, dn, h = np.array(DATA["cusum3_up"]), np.array(DATA["cusum3_down"]), np.array(DATA["cusum3_h"])
        lo, hi = np.floor(close.min() * 500) / 500, np.ceil(close.max() * 500) / 500
        cp = axes(x=(0, 400, 100), y=(lo, hi, (hi - lo) / 2), x_ticks=[], x_label=" .", y_label="price, USDT", y_fmt="{:.3f}", width=11.2, height=1.75)
        cp.x_label.set_opacity(0)
        lim = 1.05 * float(max(h.max(), up.max(), -dn.min()))
        cs = axes(x=(0, 400, 100), y=(-lim, lim, 1), y_ticks=[-1, 0, 1], x_label="dollar bar", y_label="the two totals and their marks, %", width=11.2, height=2.0)
        cs.move_to([0.1, -2.05, 0])
        cp.shift([cs.xaxis.get_start()[0] - cp.xaxis.get_start()[0], 0.2 - cp.xaxis.get_start()[1], 0])
        now = ValueTracker(1)

        def part(chart, ys, color, width):
            def draw():
                n = int(now.get_value())
                return chart.line(range(n + 1), ys[:n + 1], color, width)
            return always_redraw(draw)

        moving = [part(cp, close, ACTIVITY, 3), part(cs, up, GAIN, 3), part(cs, dn, LOSS, 3), part(cs, h, LIMIT, 3), part(cs, -h, LIMIT, 3)]
        tri = VGroup()
        for i in np.flatnonzero(side):
            p = cp.c2p(i, close[i])
            m = Triangle(color=GAIN if side[i] > 0 else LOSS, fill_opacity=1, stroke_width=0).scale_to_fit_height(0.2)
            m = m if side[i] > 0 else m.rotate(PI)
            m.move_to(p + (UP if side[i] > 0 else DOWN) * 0.2).set_opacity(0)
            m.add_updater(lambda t, i=i: t.set_opacity(1 if now.get_value() >= i else 0))
            tri.add(m)
        count = readout("events", lambda: int((side[:int(now.get_value()) + 1] != 0).sum()), "{:.0f}", YELLOW, 30)
        at(count, 4.2, 2.6)
        self.say("Now the same two tanks on four hundred real dollar bars. {go} The price is above, the two totals below. The gold marks breathe, because we set them at three times recent volatility. Each time a total crosses its mark, a triangle appears on the price, and both totals drop to zero. Notice where they sit: after a move, not at its turning point. A triangle says that something has happened, not what comes next.",
                 FadeIn(head), FadeIn(cp), FadeIn(cs), *[FadeIn(m) for m in moving], FadeIn(tri), FadeIn(count), go=now.animate(run_time=13, rate_func=linear).set_value(399), pause=0.8)
        for m in [*moving, *tri]:
            m.clear_updaters()
        self.clear_all()

        head = self.title("How often would pure noise fire it?", f"{K} · §2.5.2")
        rng = np.random.default_rng(12)
        k = 5.0
        walk = np.r_[0, np.cumsum(rng.normal(0, 1, 60))]
        stop = int(np.argmax(np.maximum(walk - np.minimum.accumulate(walk), np.maximum.accumulate(walk) - walk) > k))
        low, high = walk[:stop + 1].min(), walk[:stop + 1].max()
        c = axes(x=(0, max(stop + 3, 12), 5), y=(np.floor(low) - 1, np.ceil(high) + 1, 2), x_label="bars since the last event", y_label="random walk, in σ", width=6.4, height=3.8).move_to([-3.2, -0.4, 0])
        t = ValueTracker(0)

        def seen():
            return walk[:int(t.get_value()) + 1]

        wl = always_redraw(lambda: c.line(range(len(seen())), seen(), GREY, 5))
        band = always_redraw(lambda: box(c.c2p(0, 0)[0], c.c2p(max(t.get_value(), 0.05), 0)[0], c.c2p(0, seen().min())[1], c.c2p(0, seen().max())[1], LIMIT, 0.18, 1))
        rng_ = at(readout("range so far", lambda: seen().max() - seen().min(), "{:.1f} σ", LIMIT, 32), 1.3, 2.1)
        self.say("Before trusting an event, ask how often pure noise would cause one. Take a random walk. {go} The filter fires when price has moved h from an extreme. That is when its whole range, high to low, first reaches h.", FadeIn(head), FadeIn(c), FadeIn(wl), FadeIn(band), FadeIn(rng_), FadeIn(tag("simulated walk, h = 5σ")),
                 go=t.animate(run_time=5, rate_func=linear).set_value(stop), pause=0.4)
        e1 = Math(r"\text{bars per event}\approx\tfrac12k^2", LIMIT, 0.85).move_to([3.9, 0.9, 0])
        e2 = Math(r"\text{bars per event}\approx\tfrac12(k+\cssId{o}{1.17})^2", LIMIT, 0.8).move_to([3.9, 0.9, 0]).paint(o=WARN)
        w = VGroup(T("the walk moves in steps,", 26, WARN), T("so it overshoots each end", 26, WARN), T("by about 0.58 σ", 26, WARN)).arrange(DOWN, buff=0.1).move_to([3.9, -0.7, 0])
        self.say("With a threshold of k volatilities, a smooth walk needs half of k squared bars. {two} But bars come in steps, and steps overshoot. A standard correction adds point five eight at each end of the range, about one point one seven in all.",
                 Write(e1), two=[ReplacementTransform(e1, e2), FadeIn(w)], pause=0.4)
        for m in (wl, band):
            m.clear_updaters()
        self.clear_all(keep=[head, e2])
        rate = DATA["event_rate"]
        f = axes(x=(0.5, 5.5, 1), y=(0, 50, 10), x_ticks=[1, 2, 3, 4, 5], x_label="threshold k, in volatilities", y_label="bars that are events, %", width=7.6, height=3.9).move_to([-2.5, -0.25, 0])

        def curve(a, b):
            xs = np.linspace(a, b, 40)
            return f.line(xs, 200 / (xs + 1.17) ** 2, GREY, 5)

        cur = VGroup(curve(0.9, 1.5), curve(2.5, 5.4))
        pts = VGroup(*[f.dot(int(a), 100 * b, ACTIVITY, 0.12) for a, b in rate.items()])
        q = T("?", 60, YELLOW, weight="BOLD").move_to(f.c2p(2, 21))
        leg = VGroup(T("grey: random walk", 28, GREY), T("blue: real dollar bars", 28, ACTIVITY)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        at(leg, 1.9, -0.8)
        self.say("{c} Turn that over, and you get the share of bars that become events. {p} And here are the real dollar bars. They land almost on the curve.", e2.animate(run_time=0.8).move_to([4.2, 0.6, 0]).scale(0.85), FadeIn(f), FadeIn(leg[0]),
                 c=Create(cur, run_time=2), p=[FadeIn(pts, lag_ratio=0.3, run_time=1.5), FadeIn(leg[1])], pause=0.5)
        self.say("{q} I left out two, on purpose. Notebook two b asks you to predict it. Pause here, and write down your number.", q=FadeIn(q))
        self.countdown(5)
        first = foot("Pure noise explains the count, so the count is not evidence", WARN)
        end = foot("CUSUM chooses when to ask. It does not give an answer.", LIMIT)
        self.say("{w} A fit this good is also a warning. If a random walk explains how often events come, then their number is no evidence of a pattern. {e} CUSUM tells you when to ask a question. It does not answer it.", w=[FadeIn(first), Indicate(cur, scale_factor=1.0, color=WARN)], e=ReplacementTransform(first, end), pause=0.8)
        self.clear_all()


class C14Activity(Lecture):
    """Results 1 and 2: where the rows are, and how normal the returns are."""

    def construct(self):
        head = self.title("Pause: write down a guess", f"{K} · results")
        big = VGroup(T("Time bars or dollar bars, equal in number:", 34, WHITE), T("whose returns are closer to normal?", 34, WHITE), T("And by how much: a little, ten times, a hundred times?", 30, YELLOW)).arrange(DOWN, buff=0.3).move_to([0, 1.2, 0])
        rulers = VGroup()
        for y, cuts, word, color in ((-1.3, DATA["tape"]["cut_time"], "time bars", CLOCK), (-2.3, DATA["tape"]["cut_dollar"], "dollar bars", ACTIVITY)):
            rulers.add(VGroup(T(word, 28, color).move_to([-5.4, y, 0]), Line([-4.2, y, 0], [6, y, 0], color=color, stroke_width=4),
                              *[Line([-4.2 + 10.2 * c / 7200, y - 0.25, 0], [-4.2 + 10.2 * c / 7200, y + 0.25, 0], color=color, stroke_width=5) for c in cuts]))
        note = foot("First do the 'Predict first' cell in notebook 02a_bars", MUTED, 26)
        self.say("Now the results, all on real trades. From here on, guess first. It is worth more than hearing the answer. If you have not done the predict first cell of notebook two a, stop and do it now. {q} The first question. Time bars against dollar bars, with the same number of each. Whose returns are closer "
                 "to normal, and by how much?", FadeIn(head), FadeIn(rulers), FadeIn(note), q=FadeIn(big))
        self.countdown(6)
        self.clear_all()

        head = self.title("Result 1: activity bars go where the action is", f"{K} · measured")
        ch = axes(x=(1, 31, 5), y=(1, 1000, 1), log_y=True, y_ticks={1: "1", 10: "10", 100: "100", 1000: "1,000"}, x_label="day of October 2022", y_label="bars per day, log scale", width=9, height=4).move_to([-1.4, -0.45, 0])
        tb = [v or None for v in DATA["time_per_day"]]
        db = [v or None for v in DATA["dollar_per_day"]]
        hole = box(ch.c2p(28.5, 1)[0], ch.c2p(29.5, 1)[0], ch.c2p(1, 1)[1], ch.c2p(1, 1000)[1], WARN, 0.2, 0)
        lt, ld = ch.line(range(1, 32), tb, CLOCK, 5), ch.line(range(1, 32), db, ACTIVITY, 5)
        tt, td = T("time bars", 28, CLOCK).next_to(ch.c2p(31, 48), RIGHT, buff=0.2), T("dollar bars", 28, ACTIVITY).next_to(ch.c2p(31, 344), RIGHT, buff=0.2)
        quiet = VGroup(ch.dot(16, 3, YELLOW, 0.12), T("3", 32, YELLOW).next_to(ch.c2p(16, 3), DOWN, buff=0.15))
        wild = VGroup(ch.dot(30, 392, YELLOW, 0.12), at(T("392", 32, YELLOW), ch.c2p(31.2, 1)[0] + 0.12, ch.c2p(1, 392)[1] + 0.42))
        self.say("First, where do the rows fall? {t} Half-hour bars give forty eight on every day that has data. {d} Dollar bars follow the market. {q} Three on the sixteenth. {w} Three hundred and ninety two on the thirtieth.",
                 FadeIn(head), FadeIn(ch), FadeIn(hole), t=[Create(lt, run_time=1.5), FadeIn(tt)], d=[Create(ld, run_time=2.5), FadeIn(td)], q=FadeIn(quiet), w=FadeIn(wild), pause=0.5)
        late = box(ch.c2p(25.5, 1)[0], ch.c2p(31.2, 1)[0], ch.c2p(1, 1)[1], ch.c2p(1, 1000)[1], YELLOW, 0.1, 2)
        self.say("{l} So most dollar bars come from the last few days. Neither choice is neutral. Choosing a bar also chooses which market your model mostly studies.", l=FadeIn(late), pause=0.6)
        self.clear_all()

        head = self.title("Result 2: closer to normal?", f"{K} · measured, 1 to 28 October")
        edges = np.array(DATA["hist_edges"])
        mid = (edges[1:] + edges[:-1]) / 2
        c = axes(x=(-10, 10, 2), y=(1e-3, 1, 1), log_y=True, y_ticks={0.001: "0.001", 0.01: "0.01", 0.1: "0.1", 1: "1"}, x_label="return, in standard deviations", y_label="how often, log scale", width=9, height=4).move_to([-1.4, -0.45, 0])
        g = np.linspace(-3.4, 3.4, 90)
        normal = DashedVMobject(c.line(g, np.exp(-g**2 / 2) / np.sqrt(2 * np.pi), WHITE, 5), num_dashes=50)

        def cloud(d, color):
            return VGroup(*[c.dot(x, y, color, 0.075) for x, y in zip(mid, d, strict=True) if y > 0])

        ta, da = cloud(DATA["time_density"], CLOCK), cloud(DATA["dollar_density"], ACTIVITY)
        leg = VGroup(T("a perfect normal", 28, WHITE), T("time bars", 28, CLOCK), T("dollar bars", 28, ACTIVITY)).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        at(leg, 3.5, 0.9)
        self.say("Now the returns. Thirteen hundred and forty four bars of each kind, before the missing day. {n} This dashed curve is a perfect normal. {t} Here are the time bars. Too many tiny moves, and far too many huge ones. {d} And here are the dollar bars.",
                 FadeIn(head), FadeIn(c), n=[Create(normal), FadeIn(leg[0])], t=[FadeIn(ta, lag_ratio=0.03, run_time=2), FadeIn(leg[1])], d=[FadeIn(da, lag_ratio=0.03, run_time=2), FadeIn(leg[2])], pause=1.2)
        self.clear_all()

        head = self.title("How far from normal? One ruler", f"{K} · measured, 1 to 28 October")
        base = DATA["before_gap"]
        x0, x1, y0 = -5.0, 6.0, -1.6

        def px(v):
            return x0 + (x1 - x0) * (np.log10(v) + 1) / (np.log10(30000) + 1)

        rail = Line([x0, y0, 0], [x1, y0, 0], color=GREY, stroke_width=3)
        tk = VGroup(*[VGroup(Line([px(v), y0 - 0.1, 0], [px(v), y0, 0], color=GREY), T(f"{v:,}", 26, MUTED).move_to([px(v), y0 - 0.38, 0])) for v in (0.1, 1, 10, 100, 1000, 10000)])
        lab = T("Jarque–Bera statistic, log scale: further right is less normal", 26, MUTED).move_to([0.5, y0 - 0.95, 0])
        ok = VGroup(box(x0, px(6), y0, 2.0, GAIN, 0.12, 0), T("normal data: below 6", 26, GAIN).move_to([(x0 + px(6)) / 2, 2.3, 0]), T("19 times in 20", 26, GAIN).move_to([(x0 + px(6)) / 2, 1.72, 0]))
        rows = {"tick": 0.95, "volume": 0.25, "dollar": -0.45, "time": -1.15}
        nm = VGroup(*[T(n, 28, CLOCK if n == "time" else ACTIVITY).move_to([x0 - 0.2, y, 0]).align_to([x0 - 0.2, 0, 0], RIGHT) for n, y in rows.items()])
        big = {n: Dot([px(base[n]["jarque_bera"]), y, 0], radius=0.13, color=CLOCK if n == "time" else ACTIVITY) for n, y in rows.items()}
        val = {n: T(f"{base[n]['jarque_bera']:,.0f}", 28, WHITE).next_to(big[n], RIGHT, buff=0.15) for n in rows}
        jb = Math(r"\mathrm{JB}=\frac{n}{6}\Big(S^2+\frac{(K-3)^2}{4}\Big)", scale=0.75).move_to([4.4, 1.75, 0])
        self.say("To put a number on it, use the Jarque-Bera statistic. {f} It combines skewness, S, and kurtosis, K, into one distance from normal. {g} For truly normal returns it averages about two, and passes six only one time in twenty.",
                 FadeIn(head), FadeIn(rail), FadeIn(tk), FadeIn(lab), f=Write(jb), g=FadeIn(ok))
        self.say("{t} Time bars score almost thirteen thousand. {d} Dollar bars, fifty nine. {v} Volume bars, sixteen. {k} Tick bars, nine. Still not perfectly normal, but hundreds of times closer.",
                 t=[FadeIn(nm[3]), FadeIn(big["time"]), FadeIn(val["time"])], d=[FadeIn(nm[2]), FadeIn(big["dollar"]), FadeIn(val["dollar"])], v=[FadeIn(nm[1]), FadeIn(big["volume"]), FadeIn(val["volume"])], k=[FadeIn(nm[0]), FadeIn(big["tick"]), FadeIn(val["tick"])], pause=1.0)
        ghosts = VGroup()
        for row in DATA["jb_offsets"]:
            for n, v in zip(("tick", "volume", "dollar"), row, strict=True):
                ghosts.add(Dot([px(v), rows[n], 0], radius=0.11, color=YELLOW, fill_opacity=0.8))
        sh = foot("yellow: the same data, with the first bar shifted by ¼, ½ or ¾ of a bar", YELLOW, 26)
        sh.shift(DOWN * 0.2)
        self.say("So tick bars win? Be careful. {s} Shift where the first bar starts, by a quarter of a bar, a half, three quarters, on exactly the same data. The scores scatter, and each type wins somewhere. The order among those three is noise. The gulf to time bars is not.",
                 FadeOut(VGroup(*[val[n] for n in ("tick", "volume", "dollar")])), s=[FadeIn(ghosts, lag_ratio=0.15, run_time=2.5), FadeIn(sh)], pause=0.8)
        self.clear_all()

        head = self.title("Two more checks", f"{K} · measured, 1 to 28 October")
        vv = {n: base[n]["ret_var_of_var"] for n in rows}
        u = 1.35
        cols = VGroup(*[VGroup(at(T(n, 30, CLOCK if n == "time" else ACTIVITY), -6.4, 1.2 - 0.75 * i), box(-4.8, -4.8 + u * vv[n], 1.0 - 0.75 * i, 1.4 - 0.75 * i, CLOCK if n == "time" else ACTIVITY, 0.6),
                                 at(T(f"{vv[n]:.2f}", 30, WHITE), -4.6 + u * vv[n], 1.2 - 0.75 * i)) for i, n in enumerate(("time", "dollar", "volume", "tick"))])
        t1 = at(T("how much variance differs between 20 blocks", 26, MUTED), -6.4, 1.95)
        nx = -4.8 + u * 2 / 67
        noise = VGroup(DashedVMobject(Line([nx, 1.55, 0], [nx, -1.65, 0], color=LIMIT, stroke_width=4), num_dashes=24), at(T("0.03: noise alone", 26, LIMIT), nx - 0.05, -1.95))
        ks = DATA["kurtosis"]
        pred = 3 * (1 + ks["cv"] ** 2)
        kb = 0.17
        two = VGroup(*[VGroup(box(x - 0.6, x + 0.6, -2.2, -2.2 + kb * v, col, 0.6), T(f"{v:.1f}", 32, WHITE).move_to([x, -1.9 + kb * v, 0]), T(w, 26, col).move_to([x, -2.55, 0])) for x, v, w, col in ((2.4, 3, "one bell", GREY), (4.1, pred, "predicted", YELLOW), (5.8, ks["measured"], "measured", CLOCK))])
        t2 = T("kurtosis of half-hour returns", 26, MUTED).move_to([4.1, 1.95, 0])
        self.say("{v} Volatility is steadier too. Cut the month into twenty blocks, divide each block's variance by the overall one, and ask how much those ratios vary. Zero would mean the same volatility all month. {t} Time bars jump from block to block, and activity bars hardly do. {z} Sampling noise alone would give about point oh three.", FadeIn(head), FadeIn(t1), z=FadeIn(noise), t=Indicate(cols[0], color=CLOCK), v=FadeIn(cols, lag_ratio=0.3, run_time=2.5))
        self.say("And our formula? {p} From the uneven number of trades per half hour, it predicts a kurtosis of fifteen. {m} The returns show eighteen. So the ruler explains most of the fat tails here. Not all of them.", FadeIn(t2), FadeIn(two[0]), p=FadeIn(two[1]), m=FadeIn(two[2]), pause=0.9)
        self.clear_all()


class C15MissingDay(Lecture):
    """Result 3: the missing day inside one dollar bar."""

    def construct(self):
        head = self.title("One day is missing. Who notices?", f"{K} · results")
        q = VGroup(T("29 October is not in the file.", 34, WHITE), T("Which bars will hide that, and which will show it?", 32, YELLOW)).arrange(DOWN, buff=0.35).move_to([0, 0.4, 0])
        self.say("Second question. All of that stopped before the missing day. Now use the whole month. Which bars will hide the hole, and which will show it?", FadeIn(head), FadeIn(q))
        self.countdown(5)
        self.play(FadeOut(q), run_time=0.4)
        g = DATA["gap_bar"]
        price = [np.nan if v is None else v for v in DATA["gap_price"]]
        hrs = np.arange(len(price)) / 6
        ch = axes(x=(0, 48, 12), y=(0.07, 0.15, 0.02), x_ticks={0: "28 Oct 12:00", 12: "29 Oct", 36: "30 Oct", 48: "12:00"}, y_fmt="{:.2f}", x_label="time, UTC", y_label="price, USDT", width=7.6, height=3.9).move_to([-2.25, -0.4, 0])
        x_ = [ch.c2p(v, 0.07)[0] for v in (12, 36)]
        yy = ch.c2p(0, 0.07)[1], ch.c2p(0, 0.15)[1]
        hole = box(x_[0], x_[1], *yy, WARN, 0.13, 0)
        hl = T("no trades recorded", 26, WARN).move_to([(x_[0] + x_[1]) / 2, yy[1] - 0.35, 0])
        now = ValueTracker(0.2)

        def path():
            m = hrs <= now.get_value()
            return ch.line(hrs[m], np.array(price)[m], ACTIVITY, 4)

        line = always_redraw(path)
        self.say("Here is the price around the hole. {go} The record stops at midnight on the twenty eighth, at eight point four cents. It starts again a day later, above twelve.", FadeIn(head), FadeIn(ch), FadeIn(line), FadeIn(hole), FadeIn(hl), go=now.animate(run_time=4, rate_func=linear).set_value(48), pause=0.4)
        cuts = VGroup(*[Line([ch.c2p(v, 0.07)[0], yy[0], 0], [ch.c2p(v, 0.07)[0], yy[0] + 0.45, 0], color=CLOCK, stroke_width=3) for v in np.r_[np.arange(0, 12.1, 0.5), np.arange(36, 48.1, 0.5)]])
        self.say("{t} Time bars close with the clock. So the last one ends before the hole, and the next one starts after it. The hole falls between two bars, where a simple check of start against end will find it.", t=FadeIn(cuts, lag_ratio=0.05, run_time=2))
        # the tank
        full = g["before"] + g["after"]
        tx0, tx1, tb, tu = 3.15, 4.25, -2.35, 3.9 / full
        fill = ValueTracker(0)
        tank = always_redraw(lambda: box(tx0, tx1, tb, tb + tu * fill.get_value(), ACTIVITY, 0.6, 1))
        rim = VGroup(Line([tx0, tb + 3.9, 0], [tx0, tb, 0], color=WHITE, stroke_width=4), Line([tx0, tb, 0], [tx1, tb, 0], color=WHITE, stroke_width=4), Line([tx1, tb, 0], [tx1, tb + 3.9, 0], color=WHITE, stroke_width=4))
        lid = Line([tx0 - 0.15, tb + 3.9, 0], [tx1 + 0.15, tb + 3.9, 0], color=LIMIT, stroke_width=6)
        ll = T("$20.1 million", 26, LIMIT).move_to([(tx0 + tx1) / 2, tb + 4.2, 0])
        amount = readout("", fill, "${:.1f}m", WHITE, 30)
        amount.shift([4.75 - amount.where.get_x(), 0.2, 0])
        clock = VGroup(T("28 Oct, 23:56", 28, YELLOW).move_to([5.65, -0.8, 0]))
        c2, c3 = T("29 Oct: nothing", 28, WARN).move_to([5.65, -0.8, 0]), T("30 Oct, 00:01", 28, YELLOW).move_to([5.65, -0.8, 0])
        cursor = ValueTracker(11.94)
        pin = always_redraw(lambda: Line([ch.c2p(cursor.get_value(), 0.07)[0], yy[0], 0], [ch.c2p(cursor.get_value(), 0.07)[0], yy[1], 0], color=YELLOW, stroke_width=4))
        fit(VGroup(clock, c2, c3), 2.4)
        self.play(FadeOut(cuts), FadeIn(rim), FadeIn(lid), FadeIn(ll), FadeIn(tank), FadeIn(amount), run_time=0.6)
        self.say("A dollar bar is a tank that fills with dollars. {a} This one opens four minutes before midnight, and takes in almost eight million. {b} Then the data stops. A whole day passes, and the tank just waits, still open. {c} On the thirtieth trading resumes, twelve million more pour in, and it closes.",
                 a=[FadeIn(clock), FadeIn(pin), fill.animate(run_time=2).set_value(g["before"])], b=[ReplacementTransform(clock, c2), cursor.animate(run_time=3, rate_func=linear).set_value(36)],
                 c=[ReplacementTransform(c2, c3), fill.animate(run_time=1.8).set_value(full), cursor.animate(run_time=1.8).set_value(36.02)], pause=0.5)
        jump = Line(ch.c2p(11.94, g["open"]), ch.c2p(36.02, g["close"]), color=WARN, stroke_width=8)
        move = 100 * (g["close"] / g["open"] - 1)
        jt = T(f"one bar, +{move:.0f}%", 32, WARN, weight="BOLD").move_to([(x_[0] + x_[1]) / 2 + 0.25, ch.c2p(0, 0.079)[1], 0])
        self.say("So the hole is inside the bar. {j} To every check that looks between bars, this is an ordinary row, which opened at eight point four cents, closed at twelve point two, and moved forty six percent.", j=[Create(jump), FadeIn(jt)], pause=0.8)
        for m in (line, tank, pin):
            m.clear_updaters()
        self.clear_all()

        head = self.title("One row against 1,487", f"{K} · measured, whole month")
        ret = np.array(g["returns"])
        c = axes(x=(-20, 20, 10), y=(-5, 40, 10), y_ticks=[0, 10, 20, 30, 40], x_label="dollar bars before and after the hole", y_label="log return of the bar, %", width=6.6, height=3.9).move_to([-3.1, -0.25, 0])
        z = c.c2p(0, 0)[1]
        bs = VGroup(*[box(c.c2p(i - 20 - 0.35, 0)[0], c.c2p(i - 20 + 0.35, 0)[0], min(z, c.c2p(0, v)[1]), max(z, c.c2p(0, v)[1]), WARN if i == 20 else ACTIVITY, 0.8, 0) for i, v in enumerate(ret)])
        spike = VGroup(T("the same +46% bar:", 26, WARN), T(f"log return {ret[20]:.0f}%", 26, WARN)).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        at(spike, c.c2p(1.2, 0)[0], c.c2p(0, 32)[1])
        jb = DATA["jb_month"]
        lt = at(T("Jarque–Bera, whole month", 28, MUTED), 1.2, 2.0)
        r1 = at(T(f"time bars     {jb['time_clean']:,.0f}", 32, CLOCK), 1.2, 1.2)
        r2 = at(T("dollar bars  17 million", 32, ACTIVITY), 1.2, 0.45)
        r3 = at(T("dollar bars  5", 32, ACTIVITY), 1.2, 0.45)
        w = at(T("checking only between bars", 26, WARN), 1.2, -0.5)
        w2 = at(T("checking inside each bar too", 26, GAIN), 1.2, -0.5)
        self.say("See what one row does. {b} These are the forty returns around it. {sp} The tall one is our forty six percent bar. As a log return, that is thirty eight percent. {n} With the obvious check, which compares one bar's start with the last one's end, time bars score about eight thousand. Dollar bars, with their hidden hole, score seventeen million. It looks as if the theory has failed.",
                 FadeIn(head), FadeIn(c), b=FadeIn(bs, lag_ratio=0.05, run_time=2), sp=FadeIn(spike), n=[FadeIn(lt), FadeIn(r1), FadeIn(r2), FadeIn(w)], pause=0.8)
        self.say("{x} Now look for the longest silence inside each bar, and leave that one return out. {n} Seventeen million becomes five. Whatever the clock, a return across a silent day is not a return.", x=[bs[20].animate(run_time=0.8).set_opacity(0.12), FadeOut(spike), Indicate(w, color=YELLOW)],
                 n=[ReplacementTransform(r2, r3), ReplacementTransform(w, w2)], pause=1.0)
        end = foot("Wrong by a factor of thousands? Suspect the data before the theory.", WARN)
        self.say("{e} When a result contradicts the theory by a factor of thousands, it is more often a fault in the data than a discovery.", e=FadeIn(end), pause=0.8)
        self.clear_all()


class C16InfoReal(Lecture):
    """Result 4: information bars on the real tape."""

    def construct(self):
        head = self.title("Imbalance bars, let loose on real trades", f"{K} · results")
        q = VGroup(T("Aim for 2,000 trades a bar. Put no limits on the forecast.", 32, WHITE), T("After a month, how long is the typical bar?", 32, WHITE), T("Thousands of trades, hundreds, or one?", 32, YELLOW)).arrange(DOWN, buff=0.3).move_to([0, 0.4, 0])
        self.say("Third question. Build imbalance bars on the real tape, aiming at two thousand trades each, and leave the forecasts free. After a month, how long is the typical bar? Thousands of trades, hundreds, or one?", FadeIn(head), FadeIn(q))
        self.countdown(5)
        self.play(FadeOut(q), run_time=0.4)
        day, n, mid = DATA["free_day"], DATA["free_ticks"], DATA["free_median"]
        c = axes(x=(1, 6, 1), y=(1, 30000, 1), log_y=True, y_ticks={1: "1", 10: "10", 100: "100", 1000: "1,000", 10000: "10,000"}, x_ticks=[1, 2, 3, 4, 5], x_label="day of October 2022", y_label="trades in the bar, log scale", width=8.4, height=4.0).move_to([-1.5, -0.4, 0])
        sel = [i for i, d in enumerate(day) if d < 5.9]
        dots = VGroup(*[c.dot(day[i], n[i], ACTIVITY, 0.045) for i in sel])
        med = c.line([day[i] for i in sel], [mid[i] for i in sel], YELLOW, 6)
        goal = c.hline(2000, LIMIT)
        gl = T("the aim: 2,000", 26, LIMIT).next_to(c.c2p(6, 2000), RIGHT, buff=0.1)
        x = c.vline(DATA["free_collapse_day"], WARN)
        xl = T("4 October, evening", 26, WARN).move_to([c.c2p(DATA["free_collapse_day"], 1)[0] + 1.6, c.c2p(1, 12000)[1], 0])
        self.say("Watch the first few days. {go} Each dot is a bar, and the yellow line is a running median. It begins in the hundreds and thousands. {fall} And by the evening of the fourth of October, the typical bar is a single trade.", FadeIn(head), FadeIn(c), FadeIn(goal), FadeIn(gl),
                 go=[Create(med, run_time=6, rate_func=linear), FadeIn(dots, lag_ratio=0.02, run_time=6)], fall=[FadeIn(x), FadeIn(xl)], pause=0.8)
        self.say("It never recovers. Nine point seven million trades turn into seven million bars. That is the collapse from before, on a real market.", pause=0.6)
        self.clear_all()

        head = self.title("Six ways to set the same forecast", f"{K} · measured, aim: 2,000 trades")
        edges = np.array(DATA["length_edges"])
        L = DATA["lengths"]  # noqa: N806
        h = axes(x=(0, 6.5, 1), y=(0, 100, 25), x_ticks={0: "1", 1: "10", 2: "100", 3: "1,000", 4: "10,000", 5: "100,000", 6: "1 million"}, x_label="trades in the bar", y_label="share of bars, %", width=8.6, height=3.6).move_to([-2.0, -0.55, 0])
        aim = h.vline(np.log10(2000), LIMIT)
        al = T("aim", 26, LIMIT).next_to(h.c2p(np.log10(2000), 100), UP, buff=0.05)

        def hist(name, color):
            return VGroup(*[box(h.c2p(a, 0)[0] + 0.02, h.c2p(a + 0.25, 0)[0] - 0.02, h.c2p(0, 0)[1], h.c2p(0, 100 * s)[1] + 0.005, color, 0.65, 1) for a, s in zip(edges[:26], L[name]["share"][:26], strict=True)])

        def facts(name, title, color):
            d = L[name]
            return at(VGroup(T(title[0], 30, color, weight="BOLD"), T(title[1], 26, color), T(f"median  {d['median']:,.0f}", 30, WHITE), T(f"longest  {d['longest']:,}", 28, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.2), 2.95, 1.0)

        b = hist("imbalance_free", ACTIVITY)
        f = facts("imbalance_free", ("Imbalance bars", "forecast free"), ACTIVITY)

        def swap(name, title, color):
            nonlocal f
            new, old = facts(name, title, color), f
            f = new
            return [Transform(b, hist(name, color), run_time=1.5), FadeOut(old, run_time=0.5), FadeIn(new, run_time=1.0)]

        self.say("Here are all the bar lengths in one picture. The aim is the gold line. Left free, imbalance bars pile up at a single trade.", FadeIn(head), FadeIn(h), FadeIn(aim), FadeIn(al), FadeIn(b), FadeIn(f))
        self.say("Clip the forecast to between two hundred and twenty thousand trades. {go} The bars are longer, but the typical one still has just forty seven. And one bar stalled, and swallowed two point three million trades. That is nearly a quarter of the month.",
                 go=swap("imbalance_clipped", ("Imbalance bars", "clipped, 200 to 20,000"), ACTIVITY))
        self.say("Hold the expected length fixed, and update only the imbalance. {go} Better, though still far from the aim, and very uneven.", go=swap("imbalance_fixed", ("Imbalance bars", "length held at 2,000"), ACTIVITY), pause=0.5)
        self.say("Now run bars. {go} Left free, they do not stall: none is longer than about two thousand two hundred. But they collapse just the same, to three trades.", go=swap("run_free", ("Run bars", "forecast free"), MODEL))
        fl = h.vline(np.log10(200), WARN)
        flt = T("the clip's floor", 26, WARN).next_to(h.c2p(np.log10(200), 90), LEFT, buff=0.12)
        self.say("Clip them, {go} and the median is a hundred and ninety. That looks like a measurement. {f} It is just the floor we set. The clip hides the collapse. It does not cure it.", go=swap("run_clipped", ("Run bars", "clipped, 200 to 20,000"), MODEL), f=[FadeIn(fl), FadeIn(flt)], pause=0.6)
        self.say("{go} And with the expected length held fixed, run bars finally land on the aim. The price is that they no longer adapt to activity.", FadeOut(fl), FadeOut(flt), go=swap("run_fixed", ("Run bars", "length held at 2,000"), GAIN), pause=0.6)
        note = foot("Always plot your bar lengths, and look for a pile at a limit you set yourself", LIMIT, 26)
        self.say("{n} So before you use any information bar, plot the lengths. If they pile up against a limit, check whether it is one you set yourself.", n=FadeIn(note), pause=0.8)
        self.clear_all()


class C17Memory(Lecture):
    """Result 5: the missing day corrupts the volatility estimate and reverses the CUSUM conclusion."""

    def construct(self):
        head = self.title("Should the threshold follow volatility?", f"{K} · results")
        q = VGroup(T("CUSUM on dollar bars, threshold about 3σ.", 32, WHITE), T("Fixed, or following recent volatility:", 32, WHITE), T("which gives the steadier rate of events per bar?", 32, YELLOW)).arrange(DOWN, buff=0.3).move_to([0, 0.4, 0])
        self.say("Last question. A CUSUM threshold can be fixed, or it can follow recent volatility. Which gives the steadier rate of events per bar?", FadeIn(head), FadeIn(q))
        self.countdown(5)
        self.play(FadeOut(q), run_time=0.4)
        c = axes(x=(1, 20, 1), y=(0, 18, 5), x_ticks=[1, 5, 10, 15, 20], x_label="block of 300 dollar bars", y_label="bars that are events, %", width=8.6, height=3.8).move_to([-2.0, -0.45, 0])

        def line(key, color):
            return c.line(range(1, 21), 100 * np.array(DATA[key]), color, 5)

        fixed, scaled = line("rate_raw_fixed", GREY), line("rate_raw_scaled", ACTIVITY)
        leg = VGroup(T("fixed", 30, GREY), T("follows volatility", 30, ACTIVITY)).arrange(DOWN, aligned_edge=LEFT, buff=0.95)
        at(leg, 3.0, 0.9)

        def spread(key):
            v = np.array(DATA[key])
            return v.std(ddof=1) / v.mean()

        sf, ss = at(T(f"uneven by {spread('rate_raw_fixed'):.2f}", 28, WHITE), 3.0, 0.95), at(T(f"uneven by {spread('rate_raw_scaled'):.2f}", 28, WHITE), 3.0, -0.3)
        cap = at(T("(spread ÷ mean)", 24, MUTED), 3.0, -0.8)
        self.say("Split six thousand dollar bars into twenty blocks, and count the events in each. {f} Fixed. {s} Following volatility. {n} And the one that follows volatility comes out slightly less even. An earlier version of these notes published that as a finding.",
                 FadeIn(head), FadeIn(c), f=[Create(fixed, run_time=1.5), FadeIn(leg[0])], s=[Create(scaled, run_time=1.5), FadeIn(leg[1])], n=[FadeIn(sf), FadeIn(ss), FadeIn(cap)], pause=0.7)
        ring = Circle(radius=0.4, color=WARN, stroke_width=6).move_to(c.c2p(11, 100 * DATA["rate_raw_scaled"][10]))
        self.say("{r} But look at block eleven. The events almost stop. What happened there?", r=Create(ring), pause=0.8)
        keep = VGroup(c, fixed, scaled, leg, sf, ss, cap, ring)
        self.play(FadeOut(keep), run_time=0.6)

        v = axes(x=(-200, 400, 100), y=(0, 600, 100), x_label="dollar bars since the missing day", y_label="estimated volatility per bar, basis points (0.01%)", width=10.6, height=4.0).move_to([-0.4, -0.45, 0])
        raw, clean = np.array(DATA["vol_raw"]), np.array(DATA["vol_clean"])
        xs = np.arange(-200, 400)
        b0, b1, b2 = v.line(xs[:200], raw[:200], ACTIVITY, 5), v.line(xs[199:], raw[199:], WARN, 5), v.line(xs[199:], clean[199:], GAIN, 5)
        p1 = VGroup(v.dot(0, raw[200], WARN, 0.11), T(f"{raw[200]:.0f}", 30, WARN).next_to(v.c2p(0, raw[200]), RIGHT, buff=0.2))
        p2 = VGroup(v.dot(100, raw[300], WARN, 0.11), T(f"{raw[300]:.0f}, a hundred bars later", 30, WARN).next_to(v.c2p(100, raw[300]), UP, buff=0.2).shift(RIGHT * 2.7))
        p3 = VGroup(v.dot(100, clean[300], GAIN, 0.11), T(f"{clean[300]:.0f} without that return", 30, GAIN).move_to(v.c2p(290, 135)))
        new = self.retitle(head, "One bad return, remembered", f"{K} · measured")
        self.say("The missing day. {a} Volatility had been around forty basis points, that is, forty hundredths of a percent. {b} Then comes that one enormous return, and the estimate leaps to over five hundred. {c} And a moving average forgets slowly. A hundred bars later it still says two hundred. {d} Without that one return, it would say fifty four.",
                 new, FadeIn(v), a=Create(b0, run_time=1.5), b=[Create(b1, run_time=3), FadeIn(p1)], c=FadeIn(p2), d=[Create(b2, run_time=1.5), FadeIn(p3)], pause=0.7)
        self.say("The threshold is three times that number. So for hundreds of bars the marks stood far too wide, and the filter went deaf.", pause=0.6)
        gone = VGroup(v, b0, b1, b2, p1, p2, p3)
        self.play(FadeOut(gone), FadeIn(keep), run_time=0.7)
        cf, cs = line("rate_clean_fixed", GREY), line("rate_clean_scaled", ACTIVITY)
        nf, ns = at(T(f"uneven by {spread('rate_clean_fixed'):.2f}", 28, WHITE), 3.0, 0.95), at(T(f"uneven by {spread('rate_clean_scaled'):.2f}", 28, GAIN), 3.0, -0.3)
        self.say("Leave that single return out of the estimate, {go} and the dip disappears. {n} Now following volatility gives a much steadier rate. The conclusion has turned round.", self.retitle(head, "The conclusion turns round", f"{K} · measured"), FadeOut(ring),
                 go=[Transform(fixed, cf, run_time=2), Transform(scaled, cs, run_time=2)], n=[ReplacementTransform(sf, nf), ReplacementTransform(ss, ns)], pause=0.8)
        five = foot("On 5-minute time bars the gain is far larger: 0.98 falls to 0.11", CLOCK, 26)
        self.say("{t} On five minute bars, where volatility swings much more, the gain is about ninefold.", t=FadeIn(five))
        les = foot("Remove a bad row from every estimate that remembers it, not only from the table", WARN, 26)
        self.say("{l} So a bad row can poison a result long after it has passed, through a feature that remembers it. Deleting the row from your final table is not enough. Take it out of every estimate that saw it.", l=ReplacementTransform(five, les), pause=1.0)
        self.clear_all()


class C18Wrap(Lecture):
    """The chapter replayed on its own tape, then two questions."""

    def construct(self):
        head = self.title("The whole chapter on one tape", f"{K} · checklist")
        t = DATA["tape"]
        ch = axes(x=(0, 120, 15), y=(0.0588, 0.06, 0.0004), x_label="minutes after 18:00 UTC, 24 October 2022", y_label="price, USDT", y_fmt="{:.4f}", width=7.8, height=3.8).move_to([-2.2, -0.45, 0])
        mins = tape_minutes()
        dots = tape_dots(ch, mins)
        names = ["1  audit", "2  align", "3  clock", "4  size", "5  gaps", "6  events", "7  freeze"]
        steps = VGroup(*[at(T(s, 30, GREY), 3.6, 1.75 - 0.62 * i) for i, s in enumerate(names)])

        def lit(i):
            out = [steps[i].animate(run_time=0.4).set_color(YELLOW)]
            return out + ([steps[i - 1].animate(run_time=0.4).set_color(WHITE)] if i else [])

        y0, y1 = ch.c2p(0, 0.0588)[1], ch.c2p(0, 0.06)[1]
        hole = box(ch.c2p(82, 0)[0], ch.c2p(100, 0)[0], y0, y1, WARN, 0.25, 2)
        hl = T("a gap?", 26, WARN).move_to([hole.get_x(), y1 - 0.3, 0])
        self.say("Let us build one training table, in order, and name the usual mistake at each step. {a} One. Audit the raw data: gaps, duplicates, tied times. Is any silence longer than one of your bars?",
                 FadeIn(head), FadeIn(ch), FadeIn(dots), FadeIn(steps), a=[*lit(0), FadeIn(hole), FadeIn(hl)])
        close = ch.vline(60, GAIN, dashed=False, width=5)
        wrong = ch.vline(45, WARN, dashed=False, width=5)
        cl, wl = T("known", 26, GAIN).move_to([ch.c2p(60, 0)[0] + 0.55, y0 + 0.3, 0]), T("too early", 26, WARN).move_to([ch.c2p(45, 0)[0] - 0.7, y0 + 0.3, 0])
        self.say("{b} Two. Align. Stamp each value with the moment you could know it. {m} The mistake is to stamp a bar with its opening time, and then use its close.", FadeOut(hole), FadeOut(hl), b=[*lit(1), FadeIn(close), FadeIn(cl)], m=[FadeIn(wrong), FadeIn(wl)])
        cuts = VGroup(*[ch.vline(s / 60, CLOCK, dashed=False, width=4) for s in t["cut_time"]])
        dol = VGroup(*[ch.vline(s / 60, ACTIVITY, dashed=False, width=4) for s in t["cut_dollar"]])
        self.say("{c} Three. Choose a clock. Start with dollar bars, try the others, and compare them with equal numbers of bars. Longer bars look more normal whatever their clock.", FadeOut(close), FadeOut(wrong), FadeOut(cl), FadeOut(wl), FadeIn(cuts), c=[*lit(2), Transform(cuts, dol, run_time=1.5)])
        fewer = VGroup(*[ch.vline(t["cut_dollar"][k] / 60, ACTIVITY, dashed=False, width=4) for k in (1, 1, 3, 3, 3, 5, 5)])
        self.say("{d} Four. Set the size from past turnover, and the number of rows you need. Using the whole sample's total, and calling the result a backtest, is look-ahead.", d=[*lit(3), Transform(cuts, fewer, run_time=1.2)])
        self.say("{e} Five. Leave out any return that spans a gap, everywhere it is used. The same goes for the jump at a futures roll.", e=[*lit(4), Transform(cuts, dol, run_time=0.8), FadeIn(hole), FadeIn(hl)])
        pins = VGroup(*[Triangle(color=YELLOW, fill_opacity=1, stroke_width=0).scale_to_fit_height(0.26).move_to([ch.c2p(t["cut_dollar"][k] / 60, 0)[0], y1 - 0.15, 0]) for k in (1, 4)])
        self.say("{f} Six. Pick your events, and compare their number with what a random walk would give. Many events are not evidence of a signal.", FadeOut(hole), FadeOut(hl), f=[*lit(5), FadeIn(pins)])
        lock = box(ch.c2p(0, 0)[0] - 0.1, ch.c2p(120, 0)[0] + 0.1, y0 - 0.06, y1 + 0.06, YELLOW, 0.0, 5)
        self.say("{g} And seven. Freeze it. Write every choice down before you fit a model, because each one you tune later is one more trial. Chapter eleven shows what that costs.", g=[*lit(6), Create(lock)], pause=0.6)
        self.clear_all()

        head = self.title("Two questions before you go", K)
        q1 = VGroup(T("Activity per time bar averages 100, with a spread of 150.", 30, WHITE), T("Given activity, returns are normal. What is the kurtosis?", 30, YELLOW)).arrange(DOWN, buff=0.2).move_to([0, 1.6, 0])
        self.say("Two quick questions. Activity in a time bar averages a hundred, with a standard deviation of a hundred and fifty. Given the activity, returns are normal. What is their kurtosis?", FadeIn(head), FadeIn(q1))
        self.countdown(6)
        a1 = Math(r"3\,(1+1.5^2)=9.75", GAIN, 1.1).move_to([0, 0.3, 0])
        self.say("{a} The spread over the average is one and a half. So three, times one plus two and a quarter: nine point seven five.", a=Write(a1), pause=0.5)
        q2 = VGroup(T("You roll from a contract at 80 into one at 78. Next day it closes at 78.78.", 30, WHITE), T("What did you earn, and what does the glued series say?", 30, YELLOW)).arrange(DOWN, buff=0.2).move_to([0, -1.0, 0])
        self.say("A future rolls from eighty to seventy eight. The next day the new contract closes at seventy eight point seven eight. What did you earn that day, and what does the glued series show?", FadeIn(q2))
        self.countdown(6)
        a2 = T("You earned +1.0%. The glued series shows about −1.5%.", 32, GAIN).move_to([0, -2.4, 0])
        self.say("{a} You held the new contract, from seventy eight: plus one percent. The glued series compares it with eighty, and shows a loss of one and a half.", a=FadeIn(a2), pause=0.6)
        self.clear_all()
        ch3 = axes(x=(0, 120, 30), y=(0.0588, 0.06, 0.0004), x_label="minutes", y_label="price, USDT", y_fmt="{:.4f}", width=6, height=3.6).move_to([-3.2, 0.5, 0])
        again = tape_dots(ch3, mins, 0.34)
        rows = VGroup(*[box(1.9, 6.1, 2.4 - 0.45 * i - 0.36, 2.4 - 0.45 * i, ACTIVITY, 0.3) for i in range(8)])
        nxt = VGroup(T("Now build it: notebooks 02a_bars and 02b_event_sampling", 30, WHITE), T("Next, chapter 3: what is each event asked to predict?", 30, YELLOW)).arrange(DOWN, buff=0.15).move_to([0, -3.15, 0])
        n = len(again)
        self.say("A model never sees the market. {a} It sees the table you built. Now you know how much of what it learns was decided before it ever ran. {b} Build these bars yourself in notebooks two a and two b. Then, in chapter three, we give every event a label.", FadeIn(ch3), FadeIn(again),
                 a=LaggedStart(*[TransformFromCopy(again[n * i // 8: n * (i + 1) // 8], rows[i]) for i in range(8)], lag_ratio=0.2, run_time=3), b=FadeIn(nxt), pause=1.5)
        self.clear_all()

class C19Progress(Lecture):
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
