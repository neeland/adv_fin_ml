"""Chapter 3 · Labeling: the video lecture.

Follows ``wiki/afml/chapters/ch03.md``. Real-data arrays come from ``videos/data/ch03.json``
(written by ``scripts/wiki_figures.py ch03``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from lecture import BLUE, GOLD, GREEN, GREY, RED, TEAL, WHITE, Lecture, T, Tex, bullets, table
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Axes,
    Create,
    DashedLine,
    Dot,
    FadeIn,
    GrowFromCenter,
    Indicate,
    Line,
    Rectangle,
    RoundedRectangle,
    VGroup,
    Write,
)

DATA = json.loads((Path(__file__).with_name("data") / "ch03.json").read_text())
K = "Chapter 3"


def below(m, head, buff=0.5):
    return m.next_to(head, DOWN, buff=buff).set_x(0)


class C01Intro(Lecture):
    def construct(self):
        num = T("CHAPTER 3", 26, BLUE)
        name = T("Labeling", 64, WHITE, weight="BOLD")
        sub = T("Advances in Financial Machine Learning · a lecture", 24, GREY)
        VGroup(num, name, sub).arrange(DOWN, buff=0.35)
        self.say("Chapter three. Labeling.", FadeIn(num), Write(name), FadeIn(sub), lag=0.3)
        self.say(
            "Supervised learning needs a target. Chapter two turned trades into rows. This chapter decides what "
            "each row is asked to predict. And that choice matters more than the model, because the label is the "
            "question.")
        self.clear_all()

        head = self.title("Five questions", K)
        rows = below(table([
            ["Question", "Section"],
            ["Why is 'the return over the next h bars' a poor target?", "3.1–3.2"],
            ["How big a move is 'big'?", "3.3"],
            ["How do traders actually exit?", "3.4"],
            ["Can a model learn whether to bet, given a direction?", "3.5–3.7"],
            ["Where do humans fit, and what about rare classes?", "3.8–3.9"],
        ], size=24), head, 0.6)
        self.say(
            "We will answer five questions. Why the usual target, the return over the next h bars, is a poor one. "
            "How big a move has to be to count. How traders actually exit a position. Whether a model can learn "
            "when to bet, if somebody else picks the direction. And where people and rare classes fit in.",
            FadeIn(head), FadeIn(rows, lag_ratio=0.25))
        note = T("Data: 6,000 dollar bars of DOGE/USDT, October 2022 · events from a CUSUM filter at 1.5σ", 20, TEAL
                 ).to_edge(DOWN, buff=0.6)
        self.say(
            "As before, everything measured comes from real trades: six thousand dollar bars of DOGE futures from "
            "October twenty twenty two, with events picked by the CUSUM filter of chapter two.", FadeIn(note))
        self.clear_all()


class C02FixedHorizon(Lecture):
    def construct(self):
        head = self.title("The fixed-time horizon method", f"{K} · §3.2")
        eq = below(Tex(r"y_i=\begin{cases}-1 & r_{i,h}<-\tau\\ \phantom{-}0 & |r_{i,h}|\le\tau\\ \phantom{-}1 & "
                       r"r_{i,h}>\tau\end{cases}", scale=1.2), head, 0.6)
        self.say(
            "Most published work labels each bar by its return over a fixed horizon, h bars ahead. Above a "
            "threshold tau: plus one. Below minus tau: minus one. In between: zero. It is simple, and it is "
            "everywhere. It has three flaws.", FadeIn(head), Write(eq))
        flaws = bullets("1  one threshold for every regime", "2  usually built on time bars",
                        "3  ignores the path", size=28).next_to(eq, DOWN, buff=0.6).set_x(0)
        self.say(
            "First, one threshold for every regime. Tau stays fixed while volatility changes. Second, it is usually "
            "built on time bars, which carry the fat tails of chapter two into the labels. Third, and deepest, it "
            "ignores the path.", FadeIn(flaws, lag_ratio=0.5))
        self.clear_all()

        head = self.title("Flaw 3: the path matters", f"{K} · §3.2")
        ax = Axes(x_range=[0, 20, 5], y_range=[-12, 4, 4], x_length=10, y_length=4.4, tips=False,
                  axis_config={"color": GREY}, y_axis_config={"numbers_to_include": [-12, -8, -4, 0, 4],
                                                              "font_size": 20}).shift(DOWN * 0.5)
        xs = np.arange(21)
        ys = np.concatenate([np.linspace(0, -10, 11), np.linspace(-10, 1, 10)[1:], [1]])
        path = ax.plot_line_graph(list(xs), list(ys), line_color=BLUE, add_vertex_dots=False)
        end = Dot(ax.c2p(20, 1), color=GREEN)
        lab = T("label +1", 26, GREEN).next_to(end, UP)
        self.say(
            "Take a trade that falls ten percent, then recovers to end one percent up. The fixed horizon label "
            "only looks at the end point. It says plus one.", FadeIn(head), Create(ax), Create(path), FadeIn(end),
            FadeIn(lab))
        stop = DashedLine(ax.c2p(0, -5), ax.c2p(20, -5), color=RED)
        sl = T("a real stop-loss", 22, RED).next_to(stop, DOWN, buff=0.1).align_to(stop, RIGHT)
        cross = Dot(ax.c2p(5, -5), color=RED, radius=0.12)
        self.say(
            "But no real trader would have collected that. A stop loss, a margin call or a risk limit would have "
            "closed the position on the way down. A label that looks only at the end describes a trade nobody "
            "could hold.", Create(stop), FadeIn(sl), GrowFromCenter(cross))
        self.clear_all()


class C03Dynamic(Lecture):
    def construct(self):
        head = self.title("Dynamic thresholds", f"{K} · §3.3")
        e1 = Tex(r"\lambda=\frac{2}{\text{span}+1}", scale=1.1)
        e2 = Tex(r"\mu_t=(1-\lambda)\,\mu_{t-1}+\lambda\,r_t", scale=1.1)
        e3 = Tex(r"\sigma_t^2=(1-\lambda)\left(\sigma_{t-1}^2+\lambda\,(r_t-\mu_{t-1})^2\right)", scale=1.1)
        below(VGroup(e1, e2, e3).arrange(DOWN, buff=0.45), head, 0.5)
        self.say(
            "The fix for the first flaw is to measure moves in units of recent volatility. A common estimate is "
            "the exponentially weighted standard deviation of past returns.", FadeIn(head), Write(e1))
        self.say(
            "Each new return nudges the running mean, and the running variance, by a fraction lambda. Recent "
            "returns count most, old ones fade away.", Write(e2), Write(e3))
        rule = T("A threshold of kσ means 'k typical moves', in a quiet week and a wild one alike", 24, GOLD
                 ).to_edge(DOWN, buff=1.2)
        rule2 = T("σ at time t may use returns up to t only: never a centred window, never the whole sample", 24, RED
                  ).to_edge(DOWN, buff=0.6)
        self.say(
            "A threshold of k sigma then means k typical moves, whatever the regime. One rule is essential: sigma "
            "at time t may use returns up to t only. A centred window, or a volatility from the whole sample, puts "
            "the future into every threshold.", FadeIn(rule), FadeIn(rule2))
        self.say(
            "And mind the unit. The book uses daily returns; this repo uses bar returns. A one sigma barrier on bar "
            "returns is one bar's typical move. That will turn out to matter a great deal.")
        self.clear_all()


class C04TripleBarrier(Lecture):
    def construct(self):
        head = self.title("The triple-barrier method", f"{K} · §3.4")
        ax = Axes(x_range=[0, 6, 1], y_range=[-4, 4, 2], x_length=9, y_length=4.4, tips=False,
                  axis_config={"color": GREY}, y_axis_config={"numbers_to_include": [-2, 2], "font_size": 20}
                  ).shift(DOWN * 0.6)
        up = DashedLine(ax.c2p(0, 2), ax.c2p(5, 2), color=GREEN)
        dn = DashedLine(ax.c2p(0, -2), ax.c2p(5, -2), color=RED)
        vt = DashedLine(ax.c2p(5, -4), ax.c2p(5, 4), color=GOLD)
        labs = VGroup(T("profit-take  +πσ", 22, GREEN).next_to(up, RIGHT, buff=0.1),
                      T("stop-loss  −ςσ", 22, RED).next_to(dn, RIGHT, buff=0.1),
                      T("expiry", 22, GOLD).next_to(vt, UP, buff=0.1))
        self.say(
            "The triple barrier method labels each event by which of three barriers its price path touches first. "
            "An upper barrier, a profit take. A lower barrier, a stop loss. And a vertical barrier: an expiry after "
            "a number of bars.", FadeIn(head), Create(ax), Create(up), Create(dn), Create(vt), FadeIn(labs))
        self.say(
            "The horizontal barriers are set in units of the volatility at the start of the event, and they stay "
            "fixed for the event's whole life.")
        returns = [0, 1.0, -0.5, 2.5, 1.0, -2.5]
        pts = [ax.c2p(i, r) for i, r in enumerate(returns)]
        path = VGroup(*[Line(pts[i], pts[i + 1], color=BLUE) for i in range(3)])
        rest = VGroup(*[Line(pts[i], pts[i + 1], color=GREY, stroke_opacity=0.4) for i in range(3, 5)])
        hit = Dot(pts[3], color=GREEN, radius=0.12)
        self.say(
            "A worked example. Price one hundred, sigma two percent, expiry after five bars. One percent up, half a "
            "percent down, then two and a half percent up: through the upper barrier at bar three.",
            Create(path, lag_ratio=1), GrowFromCenter(hit))
        res = T("label +1, end time = bar 3", 26, GREEN).to_edge(DOWN, buff=0.3)
        self.say(
            "Label plus one, and the event ends at bar three. The fall at bar five never happens as far as this "
            "trade is concerned. The position is already closed.", Create(rest), FadeIn(res))
        self.clear_all()

        head = self.title("Same path, other barriers", f"{K} · §3.4")
        rows = below(table([["barriers", "first touch", "label"], ["± 2%", "+2.5% at bar 3", "+1"],
                            ["+4%, −2%", "−2.5% at bar 5", "−1"], ["± 6%", "none: expiry at bar 5", "sign(−2.5%) = −1"]],
                           size=28), head, 0.8)
        self.say(
            "Change the barriers and the same path gets a different label. With a four percent profit take and a "
            "two percent stop, the trade survives bar three, and stops out at bar five: minus one. With six percent "
            "either way, nothing is touched. At expiry we take the sign of the return: minus one again.",
            FadeIn(head), FadeIn(rows, lag_ratio=0.3))
        t1 = T("Every event now has an end time: the moment of first touch", 26, GOLD).to_edge(DOWN, buff=1.2)
        self.say(
            "Notice that every event now also has an end time, the moment of first touch. The label depends on "
            "everything in between. Chapter four uses those intervals to measure overlap, and chapter seven purges "
            "them from cross validation.", FadeIn(t1))
        self.clear_all()

        head = self.title("A real event", f"{K} · measured")
        path = np.array(DATA["example_path"]) * 100
        tgt = DATA["example_target"] * 100
        touch = int(np.argmax(np.abs(path) >= tgt))
        n = len(path) - 1
        lo, hi = min(path.min(), -tgt) * 1.25, max(path.max(), tgt) * 1.25
        ax = Axes(x_range=[0, n, 5], y_range=[lo, hi, (hi - lo) / 4], x_length=9, y_length=4, tips=False,
                  axis_config={"color": GREY}, x_axis_config={"numbers_to_include": list(range(0, n + 1, 5)),
                                                               "font_size": 20}).shift(DOWN * 0.5)
        bars_ = VGroup(DashedLine(ax.c2p(0, tgt), ax.c2p(n, tgt), color=GREEN),
                       DashedLine(ax.c2p(0, -tgt), ax.c2p(n, -tgt), color=RED),
                       DashedLine(ax.c2p(n, lo), ax.c2p(n, hi), color=GOLD))
        live = ax.plot_line_graph(list(range(touch + 1)), list(path[:touch + 1]), line_color=BLUE,
                                  vertex_dot_style={"color": BLUE}, vertex_dot_radius=0.05)
        after = ax.plot_line_graph(list(range(touch, n + 1)), list(path[touch:]), line_color=GREY,
                                   add_vertex_dots=False, stroke_opacity=0.35)
        hit = Dot(ax.c2p(touch, path[touch]), color=RED if path[touch] < 0 else GREEN, radius=0.12)
        xl = T("bars after the event", 20, GREY).next_to(ax, DOWN, buff=0.15)
        self.say(
            f"Here is a real event from the twenty eighth of October. Barriers at one bar's volatility, about "
            f"{tgt:.2f} percent, and an expiry twenty bars later. The price touches the "
            f"{'lower' if path[touch] < 0 else 'upper'} barrier after just {touch} "
            f"{'bar' if touch == 1 else 'bars'}.", FadeIn(head), Create(ax), Create(bars_), FadeIn(xl),
            Create(live), GrowFromCenter(hit))
        self.say(
            "Everything after that, in grey, does not count: the trade is closed. Twenty bars of expiry, and the "
            "event lasted only a moment.", Create(after))
        self.say("Hold on to that observation. It is the key to the next section.")
        self.clear_all()


class C05Geometry(Lecture):
    def construct(self):
        head = self.title("What would pure noise give?", f"{K} · the geometry of barriers")
        self.say(
            "Before trusting any label distribution, ask what pure noise would give. Let the price be a random walk "
            "with volatility sigma per bar. Put an upper barrier a sigmas above, and a lower barrier b sigmas below.",
            FadeIn(head))
        rng = np.random.default_rng(4)
        ax = Axes(x_range=[0, 60, 10], y_range=[-1.3, 2.3, 1], x_length=10, y_length=4, tips=False,
                  axis_config={"color": GREY}).shift(DOWN * 0.6)
        up = DashedLine(ax.c2p(0, 2), ax.c2p(60, 2), color=GREEN)
        dn = DashedLine(ax.c2p(0, -1), ax.c2p(60, -1), color=RED)
        walks = VGroup()
        wins = 0
        for _ in range(12):
            x = np.concatenate([[0], np.cumsum(rng.normal(0, 0.25, 400))])
            stop = np.argmax((x >= 2) | (x <= -1))
            wins += x[stop] >= 2
            xs = np.arange(stop + 1) * 60 / 400 * 4
            walks.add(ax.plot_line_graph(list(np.minimum(xs, 60)), list(x[:stop + 1]), add_vertex_dots=False,
                                         line_color=GREEN if x[stop] >= 2 else RED, stroke_width=2))
        labs = VGroup(T("a = 2", 22, GREEN).next_to(up, RIGHT), T("b = 1", 22, RED).next_to(dn, RIGHT))
        self.say(
            "Here a is two and b is one. Let us run a dozen random walks and colour each by the barrier it touches "
            "first.", Create(ax), Create(up), Create(dn), FadeIn(labs), Create(walks, lag_ratio=0.3))
        self.clear_all()

        head = self.title("Optional stopping", f"{K} · the geometry of barriers")
        e1 = Tex(r"\mathbb{E}[X_\tau]=a\,\mathbb{P}[\text{up first}]-b\,\big(1-\mathbb{P}[\text{up first}]\big)=0",
                 scale=1.0)
        e2 = Tex(r"\mathbb{P}[\text{up first}]=\frac{b}{a+b}", scale=1.3, color=GOLD)
        e3 = Tex(r"\mathbb{E}[\tau]=\mathbb{E}[X_\tau^2]=a^2\frac{b}{a+b}+b^2\frac{a}{a+b}=a\,b", scale=1.0)
        below(VGroup(e1, e2, e3).arrange(DOWN, buff=0.5), head, 0.5)
        self.say(
            "The walk has mean zero at every step. The optional stopping theorem says its expected value when it "
            "stops is still zero. At the stop it sits at plus a, or at minus b.", FadeIn(head), Write(e1))
        self.say(
            "Solve for the probability of touching the upper barrier first. It is b over a plus b. With a equal to "
            "two and b equal to one: one in three.", Write(e2))
        self.say(
            "X squared minus t is also a martingale. That gives the expected time to the first touch: a times b, "
            "measured in bars.", Write(e3))
        read = bullets("symmetric barriers: 50/50 from noise alone",
                       "profit-take twice the stop: 1 win in 3, with no skill at all",
                       "barriers 1σ away: first touch after about 1 bar", size=24).to_edge(DOWN, buff=0.4)
        self.say(
            "Read the results. Symmetric barriers give fifty fifty labels from noise alone. A profit take twice as "
            "far as the stop wins only one time in three, and that says nothing about skill. And with barriers one "
            "sigma away, the first touch comes after about one bar. A vertical barrier twenty bars away will almost "
            "never be reached.", FadeIn(read, lag_ratio=0.4))
        self.clear_all()

        head = self.title("Choosing the barriers", f"{K} · the geometry of barriers")
        rows = below(table([["barriers, in σ of one bar", "first touch ≈ a·b", "expiry at 20 bars"],
                            ["1 × 1", "about 1 bar", "almost never reached"], ["2 × 2", "about 4 bars", "rarely"],
                            ["4.5 × 4.5", "about 20 bars", "a real exit"]], size=26), head, 0.7)
        self.say(
            "So match the barriers to the horizon. Over h bars a random walk moves about sigma times the square "
            "root of h. For a twenty bar expiry that is about four and a half sigma. Barriers that wide put the "
            "typical first touch near twenty bars, and then all three barriers come into play.", FadeIn(head),
            FadeIn(rows, lag_ratio=0.3))
        warn = T("Choose the trade you would actually run, and fix it before you look at results", 24, GOLD
                 ).to_edge(DOWN, buff=0.8)
        self.say(
            "Asymmetric barriers change the base rate: with a two to one profit take, a model can be sixty seven "
            "percent accurate by always predicting a loss. Tight barriers give many short labels; wide ones give "
            "fewer, longer, overlapping labels. Neither is right. Choose the trade you would actually run, and fix "
            "it before looking at the results.", Write(warn))
        self.clear_all()


class C06Meta(Lecture):
    def construct(self):
        head = self.title("Learning side and size", f"{K} · §3.5")
        rows = below(table([["part", "question", "example source"], ["side", "long or short?", "a model, a rule, a view"],
                            ["size", "how much, including zero?", "confidence the side is right"]], size=28), head, 0.7)
        self.say(
            "A trading decision has two parts: the side, long or short, and the size, how much, including nothing "
            "at all.", FadeIn(head), FadeIn(rows, lag_ratio=0.3))
        e = Tex(r"y_i=\mathbf{1}\{\,r_{i,t_{i,1}}\;s_i>0\,\}", scale=1.3).next_to(rows, DOWN, buff=0.7).set_x(0)
        self.say(
            "If the side is already known, measure returns in the direction of the bet: a short that falls is a "
            "profit. And the label becomes binary: one if the bet made money, zero if not. The model no longer "
            "chooses a direction. It learns when the direction it is given is worth acting on.", Write(e))
        self.clear_all()

        head = self.title("Meta-labelling: two models, two jobs", f"{K} · §3.6")
        p = RoundedRectangle(width=4, height=1.5, color=BLUE).shift(LEFT * 3.5 + UP * 0.3)
        s = RoundedRectangle(width=4, height=1.5, color=GREEN).shift(RIGHT * 3.5 + UP * 0.3)
        pl = VGroup(T("primary model", 28, BLUE), T("picks the side · high recall", 20)).arrange(DOWN).move_to(p)
        sl = VGroup(T("secondary model", 28, GREEN), T("act or pass · high precision", 20)).arrange(DOWN).move_to(s)
        arr = Arrow(p.get_right(), s.get_left(), color=GREY)
        out = T("bet size from ℙ[y = 1 | x]  →  Chapter 10", 24, GOLD).next_to(VGroup(p, s), DOWN, buff=0.9)
        self.say(
            "Meta labelling splits the work. The primary model picks the side. It should catch most opportunities, "
            "accepting many false alarms: high recall.", FadeIn(head), Create(p), FadeIn(pl))
        self.say(
            "The secondary model, trained on meta labels, decides whether to act on each signal. Its job is to "
            "remove the false alarms: high precision. And its probability is a natural input to bet size, which "
            "chapter ten develops.", Create(arr), Create(s), FadeIn(sl), FadeIn(out))
        self.clear_all()

        head = self.title("Precision, recall and F1", f"{K} · §3.6")
        grid = below(table([["", "bet made money", "bet lost"], ["act", "TP", "FP"], ["pass", "FN", "TN"]], size=30,
                           colors={(1, 1): GREEN, (1, 2): RED, (2, 1): GOLD, (2, 2): GREY}), head, 0.5)
        f = Tex(r"\text{precision}=\frac{TP}{TP+FP},\quad \text{recall}=\frac{TP}{TP+FN},\quad "
                r"F_1=\frac{2\,\text{precision}\cdot\text{recall}}{\text{precision}+\text{recall}}", scale=0.95
                ).next_to(grid, DOWN, buff=0.6).set_x(0)
        self.say(
            "Every primary signal lands in one cell. Acted on and profitable: a true positive. Acted on and lost: "
            "a false positive. Passed but would have won: a false negative.", FadeIn(head), FadeIn(grid))
        self.say(
            "Precision is the share of bets taken that made money. Recall is the share of winners that were "
            "taken. F one, their harmonic mean, is low if either is low.", Write(f))
        base = Tex(r"\text{primary alone: recall}=1,\;\;F_1=\frac{2\bar y}{1+\bar y}", scale=1.0, color=TEAL
                   ).to_edge(DOWN, buff=0.5)
        self.say(
            "The primary alone acts on everything. Its recall is one, and its precision is its base rate, y bar. "
            "A secondary model is useful only if it trades some recall for more precision.", Write(base))
        self.clear_all()

        head = self.title("Worked example", f"{K} · §3.6")
        rows = below(table([["", "bets", "winners", "precision", "recall", "F1"],
                            ["primary", "1,000", "520", "52.0%", "100%", "0.684"],
                            ["after the filter", "400", "240", "60.0%", "46.2%", "0.522"]], size=28,
                           colors={(2, 3): GREEN, (2, 5): RED}), head, 0.8)
        self.say(
            "A primary model fires a thousand times, and five hundred and twenty bets make money. A secondary model "
            "passes four hundred, of which two hundred and forty made money. Precision rose from fifty two to sixty "
            "percent. But F one fell, because the filter threw away more than half the winners.", FadeIn(head),
            FadeIn(rows, lag_ratio=0.3))
        noise = T("Few bets → noisy precision: 110 bets ⇒ standard error ≈ 4.8 points", 24, RED).to_edge(DOWN, buff=1)
        self.say(
            "Whether that is good depends on costs, capital and sizing, so judge a meta model by money after costs, "
            "not by one score. And beware precision on few bets. With a hundred and ten bets, the standard error of "
            "a coin flip is almost five percentage points.", FadeIn(noise))
        self.clear_all()


class C07Use(Lecture):
    def construct(self):
        head = self.title("How to use meta-labelling", f"{K} · §3.7")
        rows = below(table([["benefit", "caution"],
                            ["the side can be explained", "the secondary is still a black box deciding size"],
                            ["less overfitting: ML sizes, it does not reverse", "less is not none"],
                            ["separate models for longs, shorts, regimes", "more models, more trials (Ch. 11)"],
                            ["focus on sizing, often the costlier error", "no filter rescues a side with no edge"]],
                           size=22), head, 0.6)
        self.say(
            "Why split one model in two? The side can come from something you can explain: a rule, an economic "
            "theory, a person. Machine learning only decides how much, so a wrong model sizes down instead of "
            "reversing the trade. You can build separate secondary models for longs and shorts. And it focuses "
            "effort on sizing.", FadeIn(head), FadeIn(rows, lag_ratio=0.25))
        self.say(
            "Each benefit comes with a caution, and the last is the most important. A meta model can only remove "
            "bad bets that it can recognise from its features. If the features hold no information, precision stays "
            "at the base rate, whatever the model.", Indicate(rows[4], color=GOLD))
        self.clear_all()

        head = self.title("The quantamental way", f"{K} · §3.8")
        steps = below(bullets("people choose the side, as usual", "record every call: time, direction, barriers",
                              "label each call with the triple barrier",
                              "train a secondary model on features known at the time",
                              "size each new call by its probability", size=26), head, 0.6)
        self.say(
            "Meta labelling also gives a clean way to combine people with models. Analysts make their calls. Each "
            "call is recorded, then labelled with the triple barrier. A secondary model learns, from conditions at "
            "the time of the call, when calls tend to work, and sizes each new one.", FadeIn(head),
            FadeIn(steps, lag_ratio=0.3))
        warn = T("The record of calls must be point in time: an edited spreadsheet leaks the outcome", 22, RED
                 ).to_edge(DOWN, buff=0.6)
        self.say(
            "The model never overrides the person's direction. But the record must be point in time. Notes edited "
            "after a call closes will leak the outcome into the features.", FadeIn(warn))
        self.clear_all()

        head = self.title("Dropping unnecessary labels", f"{K} · §3.9")
        self.say(
            "Finally, classes that are very rare. With three examples in a hundred, a classifier can ignore a class "
            "and lose almost nothing on accuracy. The book's remedy is blunt: drop classes below a minimum share.",
            FadeIn(head))
        b = below(bullets("drop the rare class", "merge it into a neighbour", "reweight classes",
                          "or redesign the barriers so it is not rare", size=28), head, 0.8)
        self.say(
            "You can also merge it into a neighbour, or reweight the classes. Often the honest fix is to redesign the "
            "set up. A class that almost never happens may come from barriers you did not intend.",
            FadeIn(b, lag_ratio=0.3))
        self.clear_all()


class C08Results(Lecture):
    def construct(self):
        head = self.title("Pause: predict before you look", K)
        qs = below(bullets("One fixed τ: share of 0 labels on the quietest and busiest day?",
                           "Barriers at ±1σ of one bar, expiry at 20: share ending at expiry?",
                           "π = 2, ς = 1: share hitting the profit-take first?",
                           "A forest filtering CUSUM breakouts: how much does precision improve?", size=25), head, 0.7)
        self.say("Pause here, and commit to a number for each of these four questions.", FadeIn(head),
                 FadeIn(qs, lag_ratio=0.3))
        self.wait(3)
        self.clear_all()

        head = self.title("Result 1: a fixed threshold labels the regime", f"{K} · measured")
        z = np.array(DATA["fh_zero_share"]) * 100
        days = DATA["fh_days"]
        ax = Axes(x_range=[0, 32, 5], y_range=[0, 50, 10], x_length=10.5, y_length=4.2, tips=False,
                  axis_config={"color": GREY}, x_axis_config={"numbers_to_include": [5, 10, 15, 20, 25, 30],
                                                               "font_size": 20},
                  y_axis_config={"numbers_to_include": [10, 20, 30, 40, 50], "font_size": 20}).shift(DOWN * 0.6)
        bars = VGroup(*[Rectangle(width=0.22, height=max(ax.c2p(0, v)[1] - ax.c2p(0, 0)[1], 0.001), color=GREY,
                                  fill_opacity=0.8, stroke_width=0).move_to(ax.c2p(d, 0), aligned_edge=DOWN)
                        for d, v in zip(days, z, strict=True)])
        yl = T("% of the day's labels that are 0", 20, GREY).next_to(ax, UP, buff=0.1).align_to(ax, LEFT)
        self.say(
            "Result one. Fixed horizon labels over twenty bars, with tau set to the median volatility of the month. "
            "Each bar of this chart is one day: the share of labels that are zero. It runs from none at all to forty "
            "percent.", FadeIn(head), Create(ax), FadeIn(yl), GrowFromCenter(bars))
        self.say(
            "On quiet days, many bars are nothing happened. On wild days, almost none are. A classifier trained on "
            "these labels can score well by recognising the regime, which is easy, instead of the direction, which "
            "is the point. Scaling tau by volatility removes most of this.")
        self.clear_all()

        head = self.title("Result 2: noise decides most of the label mix", f"{K} · measured, 1,707 events")
        rows = below(table([["barriers (π, ς)", "profit-take", "stop-loss", "expiry", "noise predicts"],
                            ["(1, 1)", "50.4%", "49.4%", "0.2%", "50%"], ["(2, 1)", "38.7%", "60.6%", "0.8%", "33%"],
                            ["(1, 2)", "62.4%", "36.8%", "0.8%", "67%"], ["(2, 2)", "49.7%", "47.0%", "3.3%", "50%"]],
                           size=26, colors={(1, 3): RED}), head, 0.6)
        self.say(
            "Result two. With one sigma barriers, only four of seventeen hundred events reach the twenty bar expiry. "
            "The median event lasts two bars, just as a times b predicted. The vertical barrier is decoration in "
            "this set up.", FadeIn(head), FadeIn(rows, lag_ratio=0.2))
        self.say(
            "And the label shares sit within a few points of the coin flip geometry. So report the noise benchmark "
            "next to every label distribution. Sixty two percent of trades hit the target means nothing until you "
            "know that a random walk scores sixty seven.", Indicate(rows[3], color=GOLD))
        self.clear_all()

        head = self.title("Result 3: meta-labelling on real data", f"{K} · measured, purged 5-fold CV")
        q = np.array(DATA["meta_q"])
        prec = [None if v is None else 100 * v for v in DATA["meta_precision"]]
        taken = np.array(DATA["meta_taken"]) * 100
        base = 100 * DATA["meta_base"]
        ax = Axes(x_range=[0.4, 0.6, 0.05], y_range=[45, 65, 5], x_length=9, y_length=4, tips=False,
                  axis_config={"color": GREY}, x_axis_config={"numbers_to_include": [0.4, 0.45, 0.5, 0.55, 0.6],
                                                               "font_size": 20, "decimal_number_config":
                                                                   {"num_decimal_places": 2}},
                  y_axis_config={"numbers_to_include": [45, 50, 55, 60, 65], "font_size": 20}).shift(DOWN * 0.5)
        pts = [(x, y) for x, y in zip(q, prec, strict=True) if y is not None]
        curve = ax.plot_line_graph([p[0] for p in pts], [p[1] for p in pts], line_color=BLUE,
                                   vertex_dot_style={"color": BLUE}, vertex_dot_radius=0.05)
        base_line = DashedLine(ax.c2p(0.4, base), ax.c2p(0.6, base), color=GREY)
        key = VGroup(T("precision of bets taken", 20, BLUE), T(f"primary alone: {base:.1f}%", 20, GREY)
                     ).arrange(DOWN, aligned_edge=LEFT).next_to(ax, UP, buff=0.1).align_to(ax, LEFT)
        self.say(
            f"Result three. The primary model bets in the direction of each breakout. Of sixteen hundred bets, "
            f"{base:.1f} percent made money: one point four standard errors above a coin flip. Not evidence of an "
            f"edge.", FadeIn(head), Create(ax), Create(base_line), FadeIn(key))
        share = VGroup(*[T(f"{t:.0f}%", 16, RED).next_to(ax.c2p(x, 46), UP, buff=0)
                         for x, t in zip(q[::4], taken[::4], strict=True)])
        lab = T("share of bets taken", 18, RED).next_to(ax.c2p(0.6, 46), RIGHT)
        self.say(
            "A random forest on simple bar features, scored with purged cross validation, then filters the bets. "
            "As its threshold rises, it keeps fewer bets, shown in red along the bottom. Precision barely moves "
            "until only a handful of bets remain, and there the numbers are within noise.", Create(curve),
            FadeIn(share), FadeIn(lab))
        self.say(
            "On this data, meta labelling adds nothing we can tell apart from luck. It cannot: the primary has no "
            "edge, and the features cannot tell good breakouts from bad. The method is sound. It needs informative "
            "features, which later chapters build.")
        self.clear_all()


class C09Wrap(Lecture):
    def construct(self):
        head = self.title("Common mistakes", K)
        b = below(bullets("volatility from the whole sample, or a centred window",
                          "barriers updated during the event",
                          "throwing away each label's end time",
                          "no noise benchmark beside the label mix",
                          "tight barriers with a long expiry",
                          "precision lifts reported on a handful of bets",
                          "meta-labelling a primary with no edge", size=25), head, 0.6)
        self.say(
            "The common mistakes. Volatility computed with the future. Barriers that move during the trade. "
            "Throwing away the end time of each label. No noise benchmark. Tight barriers with a long expiry. "
            "Precision lifts on a handful of bets. And meta labelling a primary model with no edge.", FadeIn(head),
            FadeIn(b, lag_ratio=0.3))
        self.clear_all()

        head = self.title("Where this goes next", K)
        nxt = below(bullets("Chapter 4 weights labels by how much they overlap",
                            "Chapter 7 purges overlapping labels from cross-validation",
                            "Chapter 10 turns the meta-model's probability into a bet size", size=28), head, 0.8)
        nb = T("Now build it yourself: notebook 03_labelling", 26, GOLD).to_edge(DOWN, buff=0.8)
        self.say(
            "Chapter four uses the end times to weight labels that overlap. Chapter seven purges them from cross "
            "validation. And chapter ten turns the meta model's probability into a bet size.", FadeIn(head),
            FadeIn(nxt, lag_ratio=0.3))
        self.say(
            "Now build it yourself, in notebook three, where you write the triple barrier from scratch. Thanks for "
            "watching.", Write(nb))
        self.wait(1)

