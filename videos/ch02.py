"""Chapter 2 · Financial Data Structures: the video lecture.

Follows ``wiki/afml/chapters/ch02.md`` section by section. Real-data arrays come from
``videos/data/ch02.json`` (written by ``scripts/wiki_figures.py``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from lecture import (
    BLUE,
    GOLD,
    GREEN,
    GREY,
    PURPLE,
    RED,
    TEAL,
    WHITE,
    YELLOW,
    Lecture,
    T,
    Tex,
    bullets,
    table,
)
from manim import (
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UP,
    Arrow,
    Axes,
    Brace,
    Create,
    DashedLine,
    Dot,
    Ellipse,
    FadeIn,
    GrowFromCenter,
    Indicate,
    Line,
    NumberLine,
    Rectangle,
    ReplacementTransform,
    RoundedRectangle,
    SurroundingRectangle,
    Triangle,
    VGroup,
    Write,
)

DATA = json.loads((Path(__file__).with_name("data") / "ch02.json").read_text())
K = "Chapter 2"


class C01Intro(Lecture):
    def construct(self):
        num = T("CHAPTER 2", 26, BLUE)
        name = T("Financial Data Structures", 60, WHITE, weight="BOLD")
        sub = T("Advances in Financial Machine Learning · a lecture", 24, GREY)
        VGroup(num, name, sub).arrange(DOWN, buff=0.35)
        self.say("Chapter two. Financial data structures.", FadeIn(num), Write(name), FadeIn(sub), lag=0.3)
        self.say(
            "A model never sees the market. It sees a table that somebody built from the market. "
            "And every choice made in building that table changes what the model is able to learn."
        )
        self.clear_all()

        market = RoundedRectangle(width=3, height=1.6, color=BLUE).shift(LEFT * 4.3)
        mlab = T("the market", 28, BLUE).move_to(market)
        tab = VGroup(*[Rectangle(width=2.6, height=0.32, color=GREY, stroke_width=1.5) for _ in range(5)]
                     ).arrange(DOWN, buff=0).move_to(ORIGIN)
        model = RoundedRectangle(width=3, height=1.6, color=GREEN).shift(RIGHT * 4.3)
        molab = T("the model", 28, GREEN).move_to(model)
        a1 = Arrow(market.get_right(), tab.get_left(), color=GREY)
        a2 = Arrow(tab.get_right(), model.get_left(), color=GREY)
        hands = T("your choices", 22, GOLD).next_to(tab, DOWN, buff=0.3)
        self.say(
            "Between the market and the model sits a table, and the table is yours to design.",
            FadeIn(market, mlab), Create(a1), FadeIn(tab), Create(a2), FadeIn(model, molab), FadeIn(hands),
            lag=0.25,
        )
        self.clear_all()

        head = self.title("Four questions, in the order you meet them", K)
        rows = table([
            ["Question", "Section", "You will be able to"],
            ["What kind of data is this, and when was it known?", "2.2", "join slow data to fast data without look-ahead"],
            ["How do I turn trades into rows?", "2.3", "build six kinds of bars and say why they differ"],
            ["Several instruments, or one that expires?", "2.4", "turn a roll or a spread into one honest series"],
            ["Which rows deserve a prediction?", "2.5", "pick events with a CUSUM filter"],
        ], size=21).next_to(head, DOWN, buff=0.6).set_x(0)
        self.say("This chapter answers four questions.", FadeIn(head))
        for i, text in enumerate([
            "First: what kind of data is this, and when could anybody actually have known it?",
            "Second: how do I turn a stream of trades into rows of comparable size?",
            "Third: what do I do with several instruments at once, or with a contract that expires?",
            "And fourth: which of those rows deserve a prediction at all?",
        ]):
            self.say(text, FadeIn(rows[0]) if i == 0 else Indicate(rows[i], color=GOLD, scale_factor=1.02),
                     FadeIn(rows[i + 1], shift=UP * 0.2))
        note = T("Every number marked 'measured' comes from 9,662,943 real DOGE/USDT futures trades, October 2022",
                 20, TEAL).to_edge(DOWN, buff=0.6)
        self.say(
            "Every result in this lecture is measured on real data: nine point seven million trades in a "
            "DOGE to US dollar perpetual future, during October 2022. Three quiet weeks, then the price doubled. "
            "And one day, the twenty ninth, is missing from the file. Remember that: it matters later.",
            FadeIn(note),
        )
        self.clear_all()


class C02DataTypes(Lecture):
    def construct(self):
        head = self.title("Four kinds of data, four ways to be fooled", f"{K} · §2.2")
        rows = table([
            ["Type", "Examples", "The trap"],
            ["Fundamental", "accounts, macro releases", "stamped with the period, not the publication; later restated"],
            ["Market", "trades, quotes, order books", "huge and messy: ties, gaps, bad prints"],
            ["Analytics", "ratings, estimates, vendor scores", "someone else's model, hidden from you"],
            ["Alternative", "satellites, web traffic, card spend", "short history, costly, hard to link"],
        ], size=21).next_to(head, DOWN, buff=0.6).set_x(0)
        self.say("Financial data comes in four broad kinds, and each one fools you in its own way.",
                 FadeIn(head), FadeIn(rows[0]))
        lines = [
            "Fundamental data, such as company accounts and economic releases, is stamped with the period it "
            "describes, not the day it was published. And it is often revised later.",
            "Market data, trades, quotes and order books, is huge and messy: tied timestamps, gaps and bad prints.",
            "Analytics, such as credit ratings or analyst estimates, is somebody else's model. Its method, its biases "
            "and its changes over time are hidden from you.",
            "And alternative data, satellite images, web traffic, card spending, has a short history, costs a lot, "
            "and is hard to link to a security.",
        ]
        for i, text in enumerate(lines):
            self.say(text, FadeIn(rows[i + 1], shift=UP * 0.2))
        self.say(
            "Data that is cheap, clean and easy to use has usually been used already. The work of cleaning a "
            "messy source is part of the edge.", Indicate(rows[4], color=GOLD, scale_factor=1.02))
        self.clear_all()

        head = self.title("Three dates, not one", f"{K} · §2.2.1")
        line = NumberLine(x_range=[0, 160, 30], length=11, include_ticks=False, color=GREY).shift(DOWN * 0.3)
        pts = {"period end\n31 March": (0, BLUE), "release\n10 May": (40, GREEN), "revision\nAugust": (130, PURPLE)}
        marks = VGroup()
        for label, (x, c) in pts.items():
            d = Dot(line.n2p(x), color=c, radius=0.1)
            t = T(label, 22, c).next_to(d, DOWN, buff=0.3)
            marks.add(VGroup(d, t))
        self.say("Take one quarterly profit figure. It has at least three dates.", FadeIn(head), Create(line))
        self.say("The end of the period it describes, the thirty first of March.", FadeIn(marks[0]))
        self.say("The day it was released, say the tenth of May.", FadeIn(marks[1]))
        self.say("And perhaps a revision, months later.", FadeIn(marks[2]))
        gap = Brace(VGroup(marks[0][0], marks[1][0]), UP, color=RED)
        gl = T("40 days of news nobody had", 22, RED).next_to(gap, UP)
        self.say(
            "A backtest that uses this number from the thirty first of March is trading on forty days of news "
            "that nobody had yet.", GrowFromCenter(gap), FadeIn(gl))
        rule = T("Store every value with the time you could have known it. Join on that time only.", 24, GOLD
                 ).to_edge(DOWN, buff=0.7)
        self.say(
            "So the rule is: store every value with the time at which you could have known it, and join on that "
            "time only. Data kept this way is called point in time.", Write(rule))
        self.clear_all()

        head = self.title("The as-of join", f"{K} · §2.2.1")
        days = ["13 Feb", "15 Apr", "12 May"]
        right = table([["day", "join on release", "join on period end"],
                       ["13 Feb", "nothing yet", "1.10"], ["15 Apr", "1.10", "0.70  ✗"], ["12 May", "0.70", "0.70"]],
                      size=26, colors={(2, 2): RED, (1, 1): GREY}).shift(DOWN * 0.2)
        self.say(
            "An as-of join gives each row the latest value already published. Here a company reports earnings "
            "per share of one ten, released on the fourteenth of February, and then a weak seventy cents, "
            "released on the tenth of May.", FadeIn(head), FadeIn(right[0]))
        self.say(
            "Join on the release date and on the fifteenth of April you still hold the old one ten. Join on the "
            "period end, and on the fifteenth of April you already know about the fall to seventy cents, almost "
            "a month before the market did.", FadeIn(right[1:], lag_ratio=0.3))
        box = SurroundingRectangle(right[2][2], color=RED)
        self.say("A model trained on that column will appear to predict the fall. It is reading the future.",
                 Create(box))
        self.say(
            "When results come out after the close, the first bar that may use them is the next session's. "
            "Use timestamps, not dates, and add whatever delay your own system needs.")
        self.clear_all()
        del days


class C03Tape(Lecture):
    def construct(self):
        head = self.title("What a trade record holds", f"{K} · §2.2.2")
        rows = table([
            ["time, 10 Oct 2022", "price", "size, DOGE", "dollars", "side"],
            ["06:33:22.800", "0.06199", "56,160", "3,481", "+1"],
            ["06:33:22.852", "0.06199", "124,545", "7,721", "−1"],
            ["06:33:22.854", "0.06200", "5,487", "340", "+1"],
            ["06:33:28.317", "0.06199", "855", "53", "−1"],
            ["06:33:29.813", "0.06199", "9,268", "575", "−1"],
            ["06:33:29.813", "0.06198", "45,717", "2,834", "−1"],
        ], size=24).next_to(head, DOWN, buff=0.5).set_x(0)
        self.say(
            "Here are seven real trades from our data. Each row is one aggressive order meeting resting orders at "
            "one price: a time, a price, a size, its value in dollars, and the side of the aggressor, plus one for "
            "a buyer and minus one for a seller.", FadeIn(head), FadeIn(rows, lag_ratio=0.1))
        b1 = SurroundingRectangle(VGroup(rows[2][0], rows[3][0]), color=YELLOW)
        self.say(
            "Three things here break naive programs. First, trades are irregular. These two are two milliseconds "
            "apart, and the next one comes more than five seconds later.", Create(b1))
        b2 = SurroundingRectangle(VGroup(rows[5][0], rows[6][0]), color=RED)
        self.say(
            "Second, timestamps repeat. These last two rows look like one sell order that used up the bids at one "
            "price and carried on at the next. Split them across two bars and you get two bars that close at the "
            "same instant.", ReplacementTransform(b1, b2))
        b3 = SurroundingRectangle(VGroup(rows[2][3], rows[4][3]), color=GOLD)
        self.say(
            "Third, sizes vary enormously. Counting trades treats a fifty three dollar trade and a seven thousand "
            "dollar trade as equal.", ReplacementTransform(b2, b3))
        self.clear_all()

        head = self.title("The tick rule: guessing who was the aggressor", f"{K} · §2.3.2")
        rule = Tex(r"b_t=\begin{cases}\operatorname{sign}(p_t-p_{t-1}) & p_t\neq p_{t-1}\\ b_{t-1} & p_t=p_{t-1}"
                   r"\end{cases}", scale=1.1).next_to(head, DOWN, buff=0.5).set_x(0)
        self.say(
            "Many markets do not publish the side. Then you have to guess it. A trade above the last price was "
            "probably a buyer lifting the offer. One below, a seller hitting the bid. And if the price did not "
            "change, carry the last sign forward. That is the tick rule.", FadeIn(head), Write(rule))
        prices = [100.0, 100.1, 100.1, 100.0, 100.0, 100.2]
        signs = [1, 1, 1, -1, -1, 1]
        ax = Axes(x_range=[0.5, 6.5, 1], y_range=[99.95, 100.25, 0.1], x_length=8, y_length=2.6,
                  axis_config={"color": GREY}, tips=False).shift(DOWN * 1.9)
        dots = VGroup(*[Dot(ax.c2p(i + 1, p), color=WHITE) for i, p in enumerate(prices)])
        self.say("Take six trades, starting from a buy.", Create(ax), FadeIn(dots, lag_ratio=0.2))
        labels = VGroup()
        for i, s in enumerate(signs):
            c = GREEN if s > 0 else RED
            lab = T("+1" if s > 0 else "−1", 24, c).next_to(dots[i], UP, buff=0.2)
            labels.add(lab)
        self.say(
            "Up a tick: plus one. Unchanged: keep plus one. Down: minus one. Unchanged: keep minus one. "
            "Up again: plus one.", *[FadeIn(lab, shift=DOWN * 0.1) for lab in labels], lag=0.8)
        self.clear_all()

        head = self.title("How good is the guess?  (measured)", f"{K} · §2.3.2")
        ax = Axes(x_range=[0, 3, 1], y_range=[0, 100, 25], x_length=7, y_length=4,
                  axis_config={"color": GREY}, tips=False,
                  y_axis_config={"numbers_to_include": [0, 25, 50, 75, 100], "font_size": 22}).shift(DOWN * 0.4)
        vals = [("all trades", 91.1, BLUE), ("price moved", 95.3, GREEN), ("price unchanged", 73.2, RED)]
        bars = VGroup()
        for i, (lab, v, c) in enumerate(vals):
            r = Rectangle(width=1.4, height=ax.c2p(0, v)[1] - ax.c2p(0, 0)[1], color=c, fill_opacity=0.7)
            r.move_to(ax.c2p(i + 0.5, 0), aligned_edge=DOWN)
            bars.add(VGroup(r, T(f"{v}%", 26, c).next_to(r, UP), T(lab, 20, GREY).next_to(r, DOWN)))
        self.say(
            "Our exchange does publish the true side, so we can check the rule. Over all trades it is right "
            "ninety one percent of the time.", FadeIn(head), Create(ax), GrowFromCenter(bars[0]))
        self.say(
            "When the price moved, it is right ninety five percent of the time. When the price did not move, "
            "only seventy three. The errors sit exactly where the rule has no information and simply copies the "
            "past.", GrowFromCenter(bars[1]), GrowFromCenter(bars[2]), lag=0.5)
        self.say(
            "That matters for what comes next. Imbalance bars add up these signs over thousands of trades. "
            "Independent errors mostly cancel, but a wrong sign copied through a run of unchanged prices repeats, "
            "and repeated errors add up.")
        self.clear_all()


class C04Clocks(Lecture):
    def construct(self):
        head = self.title("From trades to bars", f"{K} · §2.3")
        self.say(
            "Models need rows of comparable size. A bar summarises a block of consecutive trades: open, high, low, "
            "close, volume, and usually the volume weighted average price.", FadeIn(head))
        rows = table([
            ["Bar", "Ends when…", "Clock"],
            ["Time", "a fixed interval has passed", "the wall"],
            ["Tick", "n trades have printed", "activity"],
            ["Volume", "V units have traded", "quantity"],
            ["Dollar", "D dollars have traded", "value"],
            ["Imbalance", "signed flow is further from zero than expected", "net one-sidedness"],
            ["Run", "one side's flow is larger than expected", "gross one-sidedness"],
        ], size=22).next_to(head, DOWN, buff=0.5).set_x(0)
        self.say(
            "Bar types differ in one thing only: the rule that ends the block. Time bars end on the wall clock. "
            "Tick, volume and dollar bars end after a fixed amount of activity. Imbalance and run bars end when "
            "trading becomes more one sided than expected.", FadeIn(rows, lag_ratio=0.15))
        warn = T("A bar exists only once it has closed: stamp it with its LAST trade", 24, RED).to_edge(DOWN, buff=0.5)
        self.say(
            "One rule applies to all of them. A bar exists only once it has closed, so stamp it with the time of "
            "its last trade. Many vendors stamp a time bar with its opening time. Use that bar at its stamp and "
            "you trade on a close that has not happened yet: a look ahead of one whole bar.", Write(warn))
        self.clear_all()

        head = self.title("Two rulers for the same trades", f"{K} · §2.3.1")
        rng = np.random.default_rng(3)
        rate = np.concatenate([np.full(30, 0.4), np.full(15, 4.0), np.full(30, 0.6)])
        times = np.sort(np.concatenate([i + rng.random(rng.poisson(r)) for i, r in enumerate(rate)]))
        top = NumberLine(x_range=[0, 75, 15], length=12, include_ticks=False, color=GREY).shift(UP * 0.9)
        bot = top.copy().shift(DOWN * 2.4)
        tdots = VGroup(*[Dot(top.n2p(t), radius=0.035, color=WHITE) for t in times])
        bdots = tdots.copy().shift(DOWN * 2.4)
        self.say(
            "Here is one stream of trades. Quiet, then a burst, then quiet again. Let us cut it into bars "
            "with two different rulers.", FadeIn(head), Create(top), Create(bot), FadeIn(tdots), FadeIn(bdots))
        tl = T("time bars: one cut every 7.5 minutes", 22, GOLD).next_to(top, UP, buff=0.35)
        cuts = VGroup(*[Line(top.n2p(x) + UP * 0.3, top.n2p(x) + DOWN * 0.3, color=GOLD)
                        for x in np.arange(0, 76, 7.5)])
        self.say(
            "Time bars cut at fixed intervals. The burst, where nearly everything happened, gets the same two rows "
            "as a quiet stretch.", FadeIn(tl), Create(cuts, lag_ratio=0.1))
        every = max(len(times) // 10, 1)
        acts = VGroup(*[Line(bot.n2p(times[i]) + UP * 0.3, bot.n2p(times[i]) + DOWN * 0.3, color=BLUE)
                        for i in range(every, len(times), every)])
        bl = T(f"activity bars: one cut every {every} trades", 22, BLUE).next_to(bot, UP, buff=0.35)
        self.say(
            "Activity bars cut after a fixed number of trades. Now the cuts crowd together where the action is, "
            "and spread out when nothing happens.", FadeIn(bl), Create(acts, lag_ratio=0.1))
        self.clear_all()

        head = self.title("Why the wall clock gives fat tails", f"{K} · §2.3.1")
        e1 = Tex(r"r\mid\tau\;\sim\;\mathcal{N}(0,\;\sigma^2\tau)", scale=1.2)
        e2 = Tex(r"\mathbb{E}[r^2]=\sigma^2\,\mathbb{E}[\tau],\qquad \mathbb{E}[r^4]=3\sigma^4\,\mathbb{E}[\tau^2]",
                 scale=1.1)
        e3 = Tex(r"\text{kurtosis}=\frac{\mathbb{E}[r^4]}{\mathbb{E}[r^2]^2}=3\,\frac{\mathbb{E}[\tau^2]}"
                 r"{\mathbb{E}[\tau]^2}=3\left(1+\mathrm{CV}_\tau^2\right)", scale=1.1)
        VGroup(e1, e2, e3).arrange(DOWN, buff=0.6).next_to(head, DOWN, buff=0.6).set_x(0)
        self.say(
            "Why should the ruler matter? Suppose that per unit of activity, returns are perfectly normal. A time "
            "bar holds a random amount of activity, tau. So given tau, the return is normal with variance sigma "
            "squared times tau.", FadeIn(head), Write(e1))
        self.say(
            "Then the second moment of the return is sigma squared times the average activity. And since a "
            "standard normal has fourth moment three, the fourth moment is three sigma to the fourth times the "
            "average of tau squared.", Write(e2))
        self.say(
            "Divide one by the square of the other. Kurtosis is three, times one plus the squared coefficient of "
            "variation of activity.", Write(e3))
        box = SurroundingRectangle(e3, color=GOLD)
        self.say(
            "Read the result. If activity never varies, kurtosis is three, which is normal. If activity varies "
            "as much as its own mean, kurtosis doubles to six. Fat tails can come from the ruler, not the market.",
            Create(box))
        pred = T("Prediction: sample at equal activity, and returns look closer to normal", 24, TEAL
                 ).to_edge(DOWN, buff=0.6)
        self.say(
            "This idea goes back to Mandelbrot and Taylor in 1967, and to Clark in 1973. It makes a prediction "
            "we can test: sample at equal activity, and returns should look closer to normal. We will test it on "
            "the real trades shortly.", FadeIn(pred))
        self.clear_all()


class C05StandardBars(Lecture):
    def construct(self):
        head = self.title("Tick, volume and dollar bars", f"{K} · §2.3.1")
        rows = VGroup(
            VGroup(T("Tick", 30, BLUE, weight="BOLD"), T("one order may print as one trade or a hundred", 24)),
            VGroup(T("Volume", 30, BLUE, weight="BOLD"), T("one unit is worth more when the price rises", 24)),
            VGroup(T("Dollar", 30, GREEN, weight="BOLD"), T("keeps the economic size of a row constant", 24)),
        )
        for r in rows:
            r.arrange(RIGHT, buff=0.5, aligned_edge=DOWN)
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.55).next_to(head, DOWN, buff=0.7).to_edge(LEFT, buff=1)
        self.say(
            "Tick bars close every n trades. They follow activity, but a trade is not a stable unit: one order "
            "for ten thousand may print as one trade or as a hundred, depending on how it was split.",
            FadeIn(head), FadeIn(rows[0]))
        self.say(
            "Volume bars close every V units, so splitting no longer matters. But a unit changes in value. A "
            "thousand DOGE at six cents is sixty dollars of business. At fourteen cents it is a hundred and forty.",
            FadeIn(rows[1]))
        self.say(
            "Dollar bars close every D dollars. Set D to twenty million, roughly our threshold for forty eight "
            "bars a day. At six cents, a bar needs three hundred and thirty three million coins. At twelve cents, "
            "half that. Either way each row holds the same twenty million dollars of business.", FadeIn(rows[2]))
        choose = Tex(r"D=\frac{\text{total dollars}}{\text{number of bars}}", scale=1.2).to_edge(DOWN, buff=1.0)
        self.say(
            "To choose D, work backwards from the number of rows you want. But in live use, take it from past "
            "turnover, say a twenty day average, because the total for the period is not known in advance.",
            Write(choose))
        self.clear_all()

        head = self.title("Building threshold bars: the detail that trips people up", f"{K} · §2.3.1")
        dollars = [400, 300, 500, 200, 1500, 100]
        cum = np.cumsum(dollars)
        ax = Axes(x_range=[0, 6.6, 1], y_range=[0, 3200, 1000], x_length=8, y_length=4.2,
                  axis_config={"color": GREY}, tips=False,
                  y_axis_config={"numbers_to_include": [1000, 2000, 3000], "font_size": 20}).shift(DOWN * 0.5 + LEFT)
        thresholds = VGroup(*[DashedLine(ax.c2p(0, y), ax.c2p(6.6, y), color=GOLD, stroke_width=2)
                              for y in (1000, 2000, 3000)])
        self.say(
            "Here is how a dollar bar is actually built. Keep a running total of dollars, and give each trade "
            "the bar number: the running total divided by D, rounded down. Take D equal to one thousand.",
            FadeIn(head), Create(ax), Create(thresholds))
        colors = [BLUE, BLUE, GREEN, GREEN, PURPLE, RED]
        steps = VGroup()
        prev = 0
        for i, c in enumerate(cum):
            r = Rectangle(width=0.8, height=ax.c2p(0, c)[1] - ax.c2p(0, prev)[1], color=colors[i], fill_opacity=0.7)
            r.move_to(ax.c2p(i + 1, prev), aligned_edge=DOWN)
            n = T(str(int(c // 1000)), 24, colors[i]).next_to(r, UP, buff=0.1)
            steps.add(VGroup(r, n))
            prev = c
        self.say("Four hundred, then three hundred: seven hundred so far, bar zero.",
                 FadeIn(steps[0]), FadeIn(steps[1]), lag=0.5)
        self.say(
            "Five hundred more takes the total to twelve hundred, past the line. So this crossing trade opens "
            "the next bar, bar one. The other common convention closes the bar with the crossing trade. Both "
            "are valid; they give different bars, so never mix them.", FadeIn(steps[2]))
        self.say(
            "Two hundred: still bar one. Then a single trade of fifteen hundred dollars. It is worth one and a "
            "half bars, but a trade cannot be cut in half, so it makes just one bar, number two.",
            FadeIn(steps[3]), FadeIn(steps[4]), lag=0.6)
        self.say(
            "The last hundred takes the total to exactly three thousand: bar three. Because the running total "
            "never resets, leftovers carry forward, and the number of bars stays close to the total divided by D.",
            FadeIn(steps[5]))
        tie = T("And trades in the same millisecond must stay in the same bar.", 24, TEAL).to_edge(DOWN, buff=0.4)
        self.say(
            "One more detail: trades with the same timestamp must stay together, or two bars could share a "
            "closing time. You will write this yourself in notebook two a.", FadeIn(tie))
        self.clear_all()


class C06InfoBars(Lecture):
    def construct(self):
        head = self.title("Information-driven bars", f"{K} · §2.3.2")
        e1 = Tex(r"\theta_T=\sum_{t=1}^{T} b_t\,w_t", scale=1.3)
        e2 = Tex(r"\mathbb{E}_0[\theta_T]=\mathbb{E}_0[T]\;\mathbb{E}_0[b_t w_t]=\mathbb{E}_0[T]\,(v^+-v^-)", scale=1.1)
        e3 = Tex(r"|\theta_T|\;\ge\;\mathbb{E}_0[T]\,\left|v^+-v^-\right|", scale=1.3, color=GOLD)
        VGroup(e1, e2, e3).arrange(DOWN, buff=0.6).next_to(head, DOWN, buff=0.6).set_x(0)
        self.say(
            "Tick, volume and dollar bars ask how much traded. Information driven bars ask something else: was "
            "the trading more one sided than expected? The idea is that someone who knows something must trade "
            "in one direction, and cannot completely hide it.", FadeIn(head))
        self.say(
            "Give each trade a signed weight: its side times one, or its size, or its dollar value. The imbalance "
            "after T trades is the sum of those signed weights.", Write(e1))
        self.say(
            "If a bar is expected to last E zero of T trades, its expected imbalance is that length times the "
            "average signed weight: average buying per trade, v plus, minus average selling, v minus.", Write(e2))
        self.say("An imbalance bar closes as soon as the actual imbalance reaches that expected size.", Write(e3))
        ex = T("55% buys, 1,000 trades expected → threshold 100.  At 75% buys → closes after ~200 trades.", 22, TEAL
               ).to_edge(DOWN, buff=0.5)
        self.say(
            "For example, with fifty five percent buys and a thousand trades expected, the threshold is a hundred "
            "net buys. If buying jumps to seventy five percent, the net grows by half a trade each trade, and the "
            "bar closes after about two hundred trades. Five times sooner. Surprise shortens the bar.", FadeIn(ex))
        self.clear_all()

        head = self.title("Imbalance versus run", f"{K} · §2.3.2")
        sides = [1, 1, -1, 1, -1, 1]
        imb = np.cumsum(sides)
        run = [max(sum(1 for s in sides[:i + 1] if s > 0), sum(1 for s in sides[:i + 1] if s < 0)) for i in range(6)]
        ax = Axes(x_range=[0, 6.5, 1], y_range=[0, 4.5, 1], x_length=8, y_length=4, tips=False,
                  axis_config={"color": GREY}, y_axis_config={"numbers_to_include": [1, 2, 3, 4], "font_size": 20}
                  ).shift(DOWN * 0.6)
        e = Tex(r"\theta^{\text{run}}_T=\max\Big\{\sum_{b_t=1}w_t,\;\sum_{b_t=-1}w_t\Big\}", scale=0.95
                ).next_to(head, DOWN, buff=0.3).set_x(0)
        self.say(
            "Netting can hide something. If one large buyer works an order while many small sellers respond, buys "
            "and sells cancel out, and the imbalance sees nothing. A run bar keeps the two sides apart and "
            "watches the larger total.", FadeIn(head), Write(e))
        g1 = ax.plot_line_graph(list(range(1, 7)), list(imb), line_color=BLUE, vertex_dot_style={"color": BLUE})
        g2 = ax.plot_line_graph(list(range(1, 7)), run, line_color=GOLD, vertex_dot_style={"color": GOLD})
        l1 = T("imbalance", 24, BLUE).next_to(ax.c2p(6, imb[-1]), RIGHT)
        l2 = T("run", 24, GOLD).next_to(ax.c2p(6, run[-1]), RIGHT)
        self.say(
            "Take six trades: buy, buy, sell, buy, sell, buy. The imbalance goes up and down: one, two, one, two, "
            "one, two.", Create(ax), Create(g1), FadeIn(l1))
        self.say(
            "The run total, the larger of the two sides, goes one, two, two, three, three, four. It can only grow. "
            "So a run bar always closes. That one property explains most of how the two behave on real data.",
            Create(g2), FadeIn(l2))
        self.clear_all()

        head = self.title("Why imbalance bars break in practice", f"{K} · §2.3.2")
        self.say(
            "The expected bar length and expected imbalance are not known. They are usually estimated with an "
            "exponentially weighted average of past bars. So each threshold depends on earlier bars, which "
            "depended on earlier thresholds. That is a feedback loop, and it can fail in two ways.", FadeIn(head))
        rng = np.random.default_rng(7)
        walk = np.concatenate([[0], np.cumsum(rng.choice([-1, 1], 900))])
        ax = Axes(x_range=[0, 900, 300], y_range=[-60, 60, 30], x_length=6, y_length=3.2, tips=False,
                  axis_config={"color": GREY}).to_edge(LEFT, buff=0.6).shift(DOWN * 0.6)
        path = ax.plot_line_graph(list(range(901)), list(walk), line_color=BLUE, add_vertex_dots=False,
                                  stroke_width=2)
        hlines = VGroup(DashedLine(ax.c2p(0, 50), ax.c2p(900, 50), color=GOLD),
                        DashedLine(ax.c2p(0, -50), ax.c2p(900, -50), color=GOLD))
        t1 = T("Stalling: balanced flow needs ~H² trades", 22, GOLD).next_to(ax, UP, buff=0.2)
        self.say(
            "Failure one: stalling. When flow becomes balanced, the imbalance is a random walk. A random walk "
            "needs on average H squared steps to first reach plus or minus H. A threshold of a hundred, meant to "
            "take a thousand trades, now takes about ten thousand. Then the expected length is revised up, the "
            "threshold rises, and the next bar takes longer still.", Create(ax), Create(hlines), Create(path),
            FadeIn(t1))
        ax2 = Axes(x_range=[0, 10, 5], y_range=[0, 4, 1], x_length=5, y_length=3.2, tips=False,
                   axis_config={"color": GREY}).to_edge(RIGHT, buff=0.6).shift(DOWN * 0.6)
        decay = ax2.plot(lambda x: 3.5 * np.exp(-0.6 * x) + 0.1, color=RED)
        t2 = T("Collapse: threshold ≤ 1 → one-trade bars", 22, RED).next_to(ax2, UP, buff=0.2)
        self.say(
            "Failure two: collapse. If the estimated imbalance drifts close to zero, so does the threshold. Once "
            "it falls to one, every single trade closes a bar. The average length is dragged down to one, the "
            "threshold stays tiny, and the estimator rarely recovers.", Create(ax2), Create(decay), FadeIn(t2))
        fix = T("Remedies: clip the expected length (0.1 to 10 × target) · hold it fixed · or use run bars", 22, TEAL
                ).to_edge(DOWN, buff=0.4)
        self.say(
            "The remedies each cost something. Clip the expected length to a range, as this repo does, from a "
            "tenth to ten times the target. Hold it fixed and update only the imbalance. Or use run bars, which "
            "measure gross flow instead of net.", FadeIn(fix))
        self.clear_all()


class C07MultiProduct(Lecture):
    def construct(self):
        head = self.title("The ETF trick", f"{K} · §2.4.1")
        self.say(
            "Section two point four is about instruments that do not form one clean price series. A spread, "
            "long A and short B, can go negative, so its returns are undefined. Its weights change, so its level "
            "jumps when nothing happened. And legs pay dividends or expire.", FadeIn(head))
        idea = T("Don't model the spread. Model the value K of $1 invested in the strategy.", 26, GOLD
                 ).next_to(head, DOWN, buff=0.5).set_x(0)
        self.say(
            "The trick: do not model the spread. Model the value of one dollar invested in the strategy, as if "
            "it were a fund. That is a single, positive price series, and every method in the book can use it.",
            Write(idea))
        h = Tex(r"h_{i,t}=\frac{\omega_{i,t}\,K_t}{o_{i,t+1}\,\varphi_{i,t}\,\sum_i|\omega_{i,t}|}", scale=1.1)
        k = Tex(r"K_t=K_{t-1}+\sum_i h_{i,t-1}\,\varphi_{i,t}\,\big(\delta_{i,t}+d_{i,t}\big),\qquad K_0=1", scale=1.0)
        VGroup(h, k).arrange(DOWN, buff=0.6).next_to(idea, DOWN, buff=0.6)
        self.say(
            "At each rebalance, turn the target weights omega into holdings, using the next open: the first "
            "price you can actually trade at. Phi is the dollar value of one price point. Dividing by the sum of "
            "absolute weights caps gross exposure at one, so there is no hidden leverage.", Write(h))
        self.say(
            "Between rebalances holdings stay fixed, and the fund earns the price changes, delta, plus any carry, "
            "d: dividends, coupons, or funding payments on a perpetual future.", Write(k))
        self.clear_all()

        head = self.title("The ETF trick, worked through", f"{K} · §2.4.1")
        rows = table([
            ["", "A", "B", "fund K"],
            ["weight", "+0.5", "−0.5", ""],
            ["next open", "100", "50", "1.000"],
            ["holding", "0.005", "−0.01", ""],
            ["day 1 close", "102", "50.5", "1.005"],
            ["day 2 close", "101", "49.5", "1.010"],
        ], size=28, colors={(4, 3): GREEN, (5, 3): GREEN}).next_to(head, DOWN, buff=0.6).set_x(0)
        self.say(
            "Long A and short B, half each, one dollar in the fund. A opens at a hundred, B at fifty. So we hold "
            "half a dollar over a hundred, point zero zero five units of A, and minus point zero one units of B.",
            FadeIn(head), FadeIn(rows[:4], lag_ratio=0.2))
        self.say(
            "Day one: A gains two on point zero zero five units, plus a cent. B rises by half a point, which "
            "costs half a cent on the short. The fund is worth one point zero zero five.", FadeIn(rows[4]))
        self.say(
            "Day two: A loses one, minus half a cent. B falls a whole point, plus a cent on the short. One point "
            "zero one.", FadeIn(rows[5]))
        keep = bullets("rebalancing costs: subtract them inside K and a short 'earns' them",
                       "bid-ask cost of one unit of the fund", "capacity: set by the least liquid leg",
                       size=22).to_edge(DOWN, buff=0.4)
        self.say(
            "Keep three things outside K. Rebalancing costs: subtract them inside K and a short position in the "
            "fund would earn them as profit. The bid ask cost of trading one unit of the fund. And capacity, which "
            "is set by the least liquid leg.", FadeIn(keep, lag_ratio=0.3))
        self.clear_all()

        head = self.title("Choosing the weights: PCA", f"{K} · §2.4.2")
        e1 = Tex(r"\mathbf{V}=\mathbf{W}\mathbf{\Lambda}\mathbf{W}^\top", scale=1.2)
        e2 = Tex(r"\sigma^2=\boldsymbol{\omega}^\top\mathbf{V}\boldsymbol{\omega}=\boldsymbol{\beta}^\top\mathbf{\Lambda}"
                 r"\boldsymbol{\beta}=\sum_n \beta_n^2\Lambda_{nn},\qquad \boldsymbol\beta=\mathbf{W}^\top\boldsymbol\omega",
                 scale=1.0)
        e3 = Tex(r"\beta_n=\sigma\sqrt{R_n/\Lambda_{nn}},\qquad \boldsymbol\omega=\mathbf{W}\boldsymbol\beta", scale=1.1,
                 color=GOLD)
        VGroup(e1, e2, e3).arrange(DOWN, buff=0.45).next_to(head, DOWN, buff=0.4).to_edge(LEFT, buff=0.7)
        self.say(
            "How should the weights be chosen? Suppose you want your risk to come from chosen, independent "
            "sources. Decompose the covariance matrix into eigenvectors W and eigenvalues lambda.",
            FadeIn(head), Write(e1))
        self.say(
            "Write the weights in those directions as beta. Then portfolio variance splits into separate terms, "
            "one per direction: beta n squared times lambda n. So direction n supplies a share R n of the risk.",
            Write(e2))
        self.say("Choose the shares, then solve for the weights.", Write(e3))
        el = Ellipse(width=4.2, height=1.4, color=BLUE).rotate(np.pi / 4).to_edge(RIGHT, buff=1.2).shift(DOWN * 0.6)
        big = Arrow(el.get_center(), el.get_center() + 1.5 * np.array([1, 1, 0]) / np.sqrt(2), buff=0, color=GREY)
        small = Arrow(el.get_center(), el.get_center() + 0.5 * np.array([1, -1, 0]) / np.sqrt(2), buff=0, color=GOLD)
        self.say(
            "Two similar assets, correlation point seven five, give eigenvalues point zero seven and point zero "
            "one. The large one is the common move. Put all the risk into the small one, and you get a long "
            "short pair, nearly immune to the common move.", Create(el), GrowFromCenter(big), GrowFromCenter(small))
        cost = T("Price: 14 units of gross exposure for 1 unit of risk", 22, RED).to_edge(DOWN, buff=0.5)
        self.say(
            "The price is leverage: about fourteen units of gross exposure for one unit of risk. And small "
            "eigenvalues are the worst estimated, so these weights are fragile out of sample. Chapter sixteen "
            "returns to this.", FadeIn(cost))
        self.clear_all()

        head = self.title("One future that expires: the roll", f"{K} · §2.4.3")
        ax = Axes(x_range=[0.5, 3.5, 1], y_range=[99, 105, 1], x_length=7, y_length=4, tips=False,
                  axis_config={"color": GREY}, y_axis_config={"numbers_to_include": [100, 102, 104], "font_size": 20}
                  ).shift(DOWN * 0.5 + LEFT * 1.5)
        old = ax.plot_line_graph([1, 2], [100, 101], line_color=BLUE, vertex_dot_style={"color": BLUE})
        new = ax.plot_line_graph([2, 3], [104, 102.96], line_color=GREEN, vertex_dot_style={"color": GREEN})
        splice = ax.plot_line_graph([2, 3], [101, 102.96], line_color=RED, add_vertex_dots=False)
        self.say(
            "Futures expire. To keep a position you sell the old contract and buy the next one, usually at a "
            "different price. Here the old contract goes from a hundred to a hundred and one, and we roll into "
            "the new one at a hundred and four.", FadeIn(head), Create(ax), Create(old), Create(new))
        lab = VGroup(T("splice: +1.94%", 24, RED), T("holder: −1.00%", 24, GREEN)).arrange(DOWN, aligned_edge=LEFT
                                                                                          ).next_to(ax, RIGHT)
        self.say(
            "The next day the new contract closes at one oh two ninety six. A spliced series compares that with "
            "the old contract's hundred and one and reports a gain of almost two percent. The holder actually "
            "lost one percent, from a hundred and four.", Create(splice), FadeIn(lab, lag_ratio=0.5))
        self.say(
            "Rolls happen on a known calendar, so a model will happily learn to predict these jumps. The fix: "
            "measure the gap on each roll day, accumulate the gaps, and subtract them.")
        self.clear_all()

        head = self.title("A rolled series that cannot go negative", f"{K} · §2.4.3")
        e = Tex(r"r_t=\frac{\Delta\tilde p_t}{p_{t-1}},\qquad I_t=\prod_{s\le t}\left(1+r_s\right)", scale=1.3
                ).next_to(head, DOWN, buff=0.7).set_x(0)
        self.say(
            "There is a catch. Gap adjusted prices can go negative: forty rolls of three points each subtract a "
            "hundred and twenty from a price of a hundred. So divide the rolled price change, which is the true "
            "profit, by the raw previous price, which is the true capital, and compound.", FadeIn(head), Write(e))
        rules = bullets("profit from rolled prices; size and returns from raw prices",
                        "our data is a perpetual future: no expiry, but funding payments every few hours",
                        "funding is a cash flow: it belongs in the carry term d", size=24).next_to(e, DOWN, buff=0.8)
        self.say(
            "Measure profit from rolled prices, but size positions and compute returns from raw prices. Our own "
            "data dodges this: a perpetual future never expires. Instead longs and shorts pay each other "
            "funding, typically every eight hours. Funding is a cash flow, so it belongs in the carry term of the "
            "ETF trick, and price data alone does not include it.", FadeIn(rules, lag_ratio=0.3))
        self.clear_all()


class C08Events(Lecture):
    def construct(self):
        head = self.title("Which rows deserve a prediction?", f"{K} · §2.5")
        self.say(
            "Bars give you a clean series. That does not mean each bar should be a training row. Most bars hold "
            "no decision worth making, and neighbouring rows describe almost the same future.", FadeIn(head))
        b = bullets("every k-th row: simple, but keeps rows by position, not relevance",
                    "random rows: discard important moments as readily as dull ones",
                    "events: keep a row only when something has happened", size=26).next_to(head, DOWN, buff=0.7).set_x(0)
        self.say(
            "You can downsample: every k th row, or random rows. Both throw away the important moments as readily "
            "as the dull ones. Or you can sample on events: keep a row only when something has happened. A large "
            "cumulative move, a structural break, a jump in order flow.", FadeIn(b, lag_ratio=0.4))
        q = T("“Now that this has happened, what usually follows?”", 28, GOLD).to_edge(DOWN, buff=1.0)
        self.say(
            "The question put to the model changes. Not: where does the price go next? But: now that this has "
            "happened, what usually follows? And note the model's accuracy is then accuracy on events. Trade it "
            "on any other row and your backtest no longer describes what you are doing.", Write(q))
        self.clear_all()

        head = self.title("The symmetric CUSUM filter", f"{K} · §2.5.2.1")
        e = Tex(r"S^+_t=\max\!\big(0,\,S^+_{t-1}+r_t\big),\qquad S^-_t=\min\!\big(0,\,S^-_{t-1}+r_t\big)", scale=1.05
                ).next_to(head, DOWN, buff=0.4).set_x(0)
        self.say(
            "The cumulative sum filter comes from factory quality control: raise an alarm when a measurement has "
            "drifted far enough, even if no single step was large. Keep one total for rises and one for falls. "
            "Neither may cross zero. Fire when either passes h, then reset.", FadeIn(head), Write(e))
        r = [0.6, 0.5, -0.3, 0.4, -0.9, -0.7, 0.2]
        sp, sn, P, N = 0.0, 0.0, [], []
        for x in r:
            sp, sn = max(0, sp + x), min(0, sn + x)
            P.append(sp)
            N.append(sn)
            if sp > 1 or sn < -1:
                sp = sn = 0.0
        ax = Axes(x_range=[0, 7.5, 1], y_range=[-2, 1.5, 1], x_length=9, y_length=3.8, tips=False,
                  axis_config={"color": GREY}, y_axis_config={"numbers_to_include": [-1, 1], "font_size": 20}
                  ).shift(DOWN * 1.2)
        hs = VGroup(DashedLine(ax.c2p(0, 1), ax.c2p(7.5, 1), color=GOLD),
                    DashedLine(ax.c2p(0, -1), ax.c2p(7.5, -1), color=GOLD))
        self.say("Returns in percent, with h equal to one.", Create(ax), Create(hs))
        pd_ = VGroup(*[Dot(ax.c2p(i + 1, v), color=GREEN) for i, v in enumerate(P)])
        nd_ = VGroup(*[Dot(ax.c2p(i + 1, v), color=RED) for i, v in enumerate(N)])
        self.say(
            "Point six, then point five: the up total reaches one point one, past the line. An up event, and both "
            "totals reset.", FadeIn(pd_[:2], lag_ratio=0.5), FadeIn(nd_[:2]))
        self.say(
            "Minus point three, plus point four, minus point nine, minus point seven. The down total reaches minus "
            "one point six: a down event.", FadeIn(pd_[2:6], lag_ratio=0.3), FadeIn(nd_[2:6], lag_ratio=0.3))
        ev = VGroup(Triangle(color=GREEN, fill_opacity=1).scale(0.15).move_to(ax.c2p(2, 1.35)),
                    Triangle(color=RED, fill_opacity=1).scale(0.15).rotate(np.pi).move_to(ax.c2p(6, -1.85)))
        self.say(
            "Neither event needed a single return above one percent. And because the totals restart, a price "
            "that merely stays high does not fire again. A Bollinger band, by contrast, signals on every bar "
            "while price sits outside it.", FadeIn(ev), FadeIn(pd_[6:]), FadeIn(nd_[6:]))
        conv = T("This repo resets both totals; AFML's snippet resets only the one that fired.", 20, GREY
                 ).to_edge(DOWN, buff=0.3)
        self.say("A small convention to know: this repo resets both totals after any event. The book's code "
                 "resets only the one that fired.", FadeIn(conv))
        self.clear_all()

        head = self.title("How often will CUSUM fire?", f"{K} · §2.5.2.1")
        e = Tex(r"\text{bars per event}\;\approx\;\tfrac12\,(k+1.17)^2,\qquad h=k\,\sigma", scale=1.2
                ).next_to(head, DOWN, buff=0.6).set_x(0)
        self.say(
            "You can predict the event rate before running anything. The filter fires when the price has moved h "
            "from an extreme since the last event, that is, when its range first reaches h. For a random walk "
            "that takes h squared over two sigma squared. Correcting for the discrete steps, a result due to "
            "Siegmund, gives one half of k plus one point one seven, squared, bars per event.", FadeIn(head), Write(e))
        rows = table([["k", "formula", "measured, DOGE dollar bars"], ["1", "42%", "43%"], ["3", "12%", "11%"],
                      ["4", "7.5%", "7.5%"], ["5", "5.3%", "5.1%"]], size=26).next_to(e, DOWN, buff=0.6)
        self.say("Against the real data it fits closely.", FadeIn(rows, lag_ratio=0.2))
        warn = T("An event rate a random walk explains is not evidence of a pattern.", 24, RED).to_edge(DOWN, buff=0.5)
        self.say(
            "That is also a warning. An event rate that a random walk explains is no evidence of a pattern. "
            "CUSUM chooses when to ask the question. It does not provide the answer.", FadeIn(warn))
        self.clear_all()


class C09Results(Lecture):
    def construct(self):
        head = self.title("Pause: predict before you look", K)
        qs = bullets("Time vs dollar bars: whose returns are closer to normal, and by how much?",
                     "One day is missing. Which bar types will notice?",
                     "Imbalance bars without the clip: median length after a month?",
                     "Volatility-scaled vs fixed CUSUM threshold: which gives the steadier rate?", size=25
                     ).next_to(head, DOWN, buff=0.7).set_x(0)
        self.say(
            "Before the results, pause the video and commit to a guess for each of these four questions. A "
            "prediction you wrote down is worth far more than an answer you read.", FadeIn(head),
            FadeIn(qs, lag_ratio=0.3))
        self.wait(3)
        self.clear_all()

        head = self.title("Result 1: activity bars move the rows to where the action is", f"{K} · measured")
        days = list(range(1, 32))
        ax = Axes(x_range=[0, 32, 5], y_range=[0, 2.8, 1], x_length=11, y_length=4.4, tips=False,
                  axis_config={"color": GREY}, x_axis_config={"numbers_to_include": [5, 10, 15, 20, 25, 30],
                                                               "font_size": 20}).shift(DOWN * 0.6)
        ylab = VGroup(*[T(s, 18, GREY).next_to(ax.c2p(0, y), LEFT) for y, s in ((0, "1"), (1, "10"), (2, "100"))])

        def series(key, color):
            xs = [d for d, v in zip(days, DATA[key], strict=True) if v > 0]
            ys = [np.log10(v) for v in DATA[key] if v > 0]
            return ax.plot_line_graph(xs, ys, line_color=color, vertex_dot_style={"color": color}, vertex_dot_radius=0.05)

        t_line, d_line = series("time_per_day", GREY), series("dollar_per_day", BLUE)
        gap = Rectangle(width=ax.c2p(29.5, 0)[0] - ax.c2p(28.5, 0)[0], height=4.4, color=RED, fill_opacity=0.15,
                        stroke_width=0).move_to(ax.c2p(29, 1.4))
        self.say(
            "Result one. Bars per day, on a log scale, with about fourteen hundred and ninety bars of each type "
            "over the month. Thirty minute time bars give forty eight every single day.", FadeIn(head), Create(ax),
            FadeIn(ylab), Create(t_line))
        self.say(
            "Dollar bars give three on the sixteenth of October, and nearly four hundred on the thirtieth, after "
            "the price took off. The red band is the missing day.", Create(d_line), FadeIn(gap))
        self.say(
            "Neither choice is neutral. On dollar bars, most of your rows come from the last few days of the month. "
            "Choosing a bar also chooses which regime dominates your training set.")
        self.clear_all()

        head = self.title("Result 2: returns in activity time are much closer to normal", f"{K} · measured, 1–28 Oct")
        rows = table([["Bars", "Jarque–Bera", "variance of variance", "lag-1 autocorr."],
                      ["Time, 30 min", "12,956", "2.70", "+0.027"], ["Tick", "9", "0.06", "−0.012"],
                      ["Volume", "16", "0.12", "−0.045"], ["Dollar", "59", "0.23", "−0.041"]], size=22,
                     colors={(2, 1): GREEN, (2, 2): GREEN}).next_to(head, DOWN, buff=0.4).set_x(0)
        self.say(
            "Result two, on the first twenty eight days, before the gap, with about thirteen hundred bars of each "
            "type. Closer to zero is better in every column. Time bars have a Jarque Bera statistic of nearly "
            "thirteen thousand. Tick bars: nine.", FadeIn(head), FadeIn(rows, lag_ratio=0.2))
        edges = np.array(DATA["hist_edges"])
        mid = (edges[1:] + edges[:-1]) / 2
        ax = Axes(x_range=[-8, 8, 4], y_range=[-3.5, 0.3, 1], x_length=6, y_length=3.0, tips=False,
                  axis_config={"color": GREY}).to_corner(DOWN + RIGHT, buff=0.5)

        def dens(key, color):
            d = np.array(DATA[key])
            m = (d > 0) & (np.abs(mid) < 8)
            return ax.plot_line_graph(list(mid[m]), list(np.log10(d[m])), line_color=color,
                                      vertex_dot_style={"color": color}, vertex_dot_radius=0.03)

        normal = ax.plot(lambda x: np.log10(np.exp(-x * x / 2) / np.sqrt(2 * np.pi)), x_range=[-3.7, 3.7],
                         color=WHITE, stroke_width=2)
        key = VGroup(T("time bars", 20, RED), T("dollar bars", 20, BLUE), T("normal", 20, WHITE)
                     ).arrange(DOWN, aligned_edge=LEFT).next_to(ax, LEFT, buff=0.6)
        self.say(
            "Here are the return distributions on a log scale, against the normal curve in white. The time bars, "
            "in red, have far heavier tails. The prediction from the activity clock holds strongly.",
            Create(ax), Create(normal), Create(dens("time_density", RED)), Create(dens("dollar_density", BLUE)),
            FadeIn(key))
        self.say(
            "But the usual ranking does not. Here tick bars win, not dollar bars. And autocorrelation is within "
            "noise for all four, so this month gives no support to the claim that activity bars reduce it.")
        self.clear_all()

        head = self.title("Result 3: one missing day can reverse the conclusion", f"{K} · measured, 1–31 Oct")
        rows = table([["Bars", "Jarque–Bera", "variance of variance"], ["Time", "8,140", "3.04"],
                      ["Dollar", "15,470,510", "6.46"]], size=28, colors={(2, 1): RED}).next_to(head, DOWN, buff=0.6).set_x(0)
        self.say(
            "Result three. Repeat the comparison on the whole month, with a filter that drops any return across a "
            "gap longer than an hour. Now dollar bars look two thousand times worse. Why?", FadeIn(head),
            FadeIn(rows, lag_ratio=0.3))
        line = NumberLine(x_range=[0, 3, 1], length=10, include_ticks=False, color=GREY).shift(DOWN * 1.4)
        miss = Rectangle(width=line.n2p(2)[0] - line.n2p(1)[0], height=0.6, color=RED, fill_opacity=0.2,
                         stroke_width=0).move_to(line.n2p(1.5))
        days_l = VGroup(*[T(s, 20, GREY).next_to(line.n2p(x), DOWN) for x, s in ((0.5, "28 Oct"), (1.5, "29 Oct: no data"),
                                                                                  (2.5, "30 Oct"))])
        tb = VGroup(*[Line(line.n2p(x) + UP * 0.5, line.n2p(x) + UP * 0.9, color=GOLD) for x in (0.6, 0.8, 1.0, 2.0, 2.2)])
        db = Rectangle(width=line.n2p(2.0)[0] - line.n2p(0.97)[0], height=0.35, color=BLUE, fill_opacity=0.4
                       ).move_to((line.n2p(0.97) + line.n2p(2.0)) / 2 + DOWN * 0.0 + UP * 0.0).shift(UP * 1.2)
        self.say(
            "For time bars, the gap falls between two bars. The filter sees it, and drops that one return.",
            Create(line), FadeIn(miss), FadeIn(days_l), Create(tb))
        dl = T("one dollar bar: 0.084 → 0.121, a 44% 'move'", 22, BLUE).next_to(db, UP)
        self.say(
            "For dollar bars, the bar that opened at ten to midnight on the twenty eighth had not reached its "
            "threshold when the data stopped. It closed just after midnight on the thirtieth. The gap is inside "
            "the bar, and that bar looks like a single forty four percent move.", FadeIn(db), FadeIn(dl))
        lesson = T("Cut the data at every gap; build bars separately on each side.", 24, GOLD).to_edge(DOWN, buff=0.4)
        self.say(
            "So checking for gaps between bars is not enough for activity bars. Cut the data at every gap and "
            "build bars separately on each side. And remember: a result that contradicts the theory by a factor of "
            "thousands is more often a data fault than a discovery.", Write(lesson))
        self.clear_all()

        head = self.title("Result 4: information bars on a real tape", f"{K} · measured, target 2,000 trades")
        rows = table([["Bar", "bars", "median", "99th pct", "longest"],
                      ["Imbalance, tick rule", "14,206", "47", "2,288", "2,255,765"],
                      ["Imbalance, true side", "10,283", "67", "3,245", "1,637,666"],
                      ["Run, tick rule", "43,803", "190", "1,530", "2,246"]], size=22,
                     colors={(1, 4): RED, (2, 4): RED}).next_to(head, DOWN, buff=0.4).set_x(0)
        self.say(
            "Result four: information bars, aiming for two thousand trades each. Both failures appear. Stalling: "
            "one clipped imbalance bar swallowed two point three million trades, nearly a quarter of the month.",
            FadeIn(head), FadeIn(rows, lag_ratio=0.2))
        ticks = np.array(DATA["imbalance_free_ticks"], dtype=float)
        ax = Axes(x_range=[0, len(ticks), max(len(ticks) // 4, 1)], y_range=[0, 4.2, 1], x_length=9, y_length=2.6,
                  tips=False, axis_config={"color": GREY}).to_edge(DOWN, buff=0.5)
        dots = VGroup(*[Dot(ax.c2p(i, np.log10(v)), radius=0.012, color=BLUE) for i, v in enumerate(ticks) if v > 0])
        self.say(
            "Collapse: remove the clip, and bar lengths, shown here on a log scale, fall to a single trade by the "
            "fourth of October. Nine point seven million trades become seven million bars.", Create(ax),
            FadeIn(dots, lag_ratio=0.002))
        self.say(
            "Run bars stay bounded, as the argument predicted, but their median, a hundred and ninety, is far below "
            "the target. Always plot bar lengths before you use information bars.", Indicate(rows[3], color=GOLD))
        self.clear_all()

        head = self.title("Result 5: CUSUM on real dollar bars", f"{K} · measured")
        close = np.array(DATA["cusum_close"])
        side = np.array(DATA["cusum_side"])
        lo, hi = close.min(), close.max()
        ax = Axes(x_range=[0, len(close), 100], y_range=[lo, hi, (hi - lo) / 4], x_length=11, y_length=3.4,
                  tips=False, axis_config={"color": GREY}).next_to(head, DOWN, buff=0.4).set_x(0)
        price = ax.plot_line_graph(list(range(len(close))), list(close), line_color=GREY, add_vertex_dots=False,
                                   stroke_width=2)
        marks = VGroup()
        for i in np.flatnonzero(side):
            tri = Triangle(color=GREEN if side[i] > 0 else RED, fill_opacity=1).scale(0.06)
            if side[i] < 0:
                tri.rotate(np.pi)
            marks.add(tri.move_to(ax.c2p(i, close[i])))
        self.say(
            "Result five. Four hundred real dollar bars, with CUSUM events at two volatilities. Events land "
            "where the price has actually travelled, and flat stretches produce none.", FadeIn(head), Create(ax),
            Create(price), FadeIn(marks, lag_ratio=0.02))
        rows = table([["threshold", "events", "spread of event rate"], ["fixed, 2 × median vol", "1,247", "0.146"],
                      ["follows volatility, 2σ̂", "1,192", "0.169"]], size=22, colors={(1, 2): GREEN}
                     ).to_edge(DOWN, buff=0.5)
        self.say(
            "Should the threshold follow volatility? The usual advice says yes, so quiet periods are not starved of "
            "events. We split six thousand bars into twenty blocks and measured how much the event rate varies. "
            "On this month, scaling did not make it steadier.", FadeIn(rows, lag_ratio=0.3))
        self.say(
            "The likely reason is result two: dollar bars had already removed most of the swings in volatility, so "
            "there was little left to fix, and the volatility estimate adds noise of its own. One month of one coin "
            "does not settle it. On time bars, expect scaling to matter more. Test it.")
        self.clear_all()


class C10Wrap(Lecture):
    def construct(self):
        head = self.title("A sampling checklist", K)
        rows = table([
            ["Step", "Do", "Check"],
            ["1 Audit", "find gaps, duplicates, tied timestamps", "does any silence exceed a bar?"],
            ["2 Align", "stamp inputs with when they were knowable", "joins still work with future deleted?"],
            ["3 Clock", "start with dollar bars; try tick, volume", "normality on YOUR data"],
            ["4 Size", "from past turnover", "bars per day, quiet and busy"],
            ["5 Gaps", "build bars on each side of a gap", "longest bar, hours and trades"],
            ["6 Events", "CUSUM, h = kσ or fixed", "rate against ½(k+1.17)²"],
            ["7 Freeze", "write choices down before modelling", "each later tweak is a trial"],
        ], size=20).next_to(head, DOWN, buff=0.45).set_x(0)
        self.say(
            "Let us put it together as a checklist. Audit the data for gaps, duplicates and tied timestamps. Align "
            "every input to when it was knowable. Choose a clock, and compare on your own data. Size bars from past "
            "turnover. Cut at gaps. Pick events, and check their rate against the random walk formula.",
            FadeIn(head), FadeIn(rows, lag_ratio=0.15))
        self.say(
            "And freeze every choice before you start modelling. Each one you tune afterwards is another trial, "
            "and chapter eleven shows what too many trials do to a backtest.", Indicate(rows[7], color=GOLD))
        self.clear_all()

        head = self.title("Common mistakes", K)
        b = bullets("stamping a bar with its opening time, then using its close",
                    "computing bar size or volatility from the full sample, then calling it a backtest",
                    "splicing futures without removing the roll gap",
                    "reading a high event count as evidence of a signal",
                    "comparing bar types with very different numbers of bars", size=26).next_to(head, DOWN, buff=0.7).set_x(0)
        self.say(
            "The common mistakes. Stamping a bar with its opening time. Computing thresholds from the whole sample "
            "and calling it a backtest. Splicing futures without removing the roll gap. Reading a high event count "
            "as a signal. And comparing bar types with very different numbers of bars: longer bars look more "
            "normal whatever their clock.", FadeIn(head), FadeIn(b, lag_ratio=0.4))
        self.clear_all()

        head = self.title("Where this goes next", K)
        nxt = bullets("Chapter 3 gives each event a label", "Chapter 4 weights events that overlap",
                      "Chapter 17 replaces CUSUM with tests for structural breaks",
                      "Chapter 19 returns to signed order flow", size=28).next_to(head, DOWN, buff=0.7).set_x(0)
        nb = T("Now build it yourself: notebooks 02a_bars and 02b_event_sampling", 26, GOLD).to_edge(DOWN, buff=0.8)
        self.say(
            "Chapter three gives each event a label. Chapter four weights events that overlap. Chapter seventeen "
            "replaces CUSUM with formal tests for structural breaks, and chapter nineteen returns to signed order "
            "flow.", FadeIn(head), FadeIn(nxt, lag_ratio=0.3))
        self.say(
            "Now build it yourself, in notebooks two a and two b, and try the test yourself questions in the "
            "chapter text. Thanks for watching.", Write(nb))
        self.wait(1)
