"""Chapter 1 · Financial Machine Learning as a Distinct Subject: the video lecture.

Follows the chapter's summary (wiki/afml/src/ch01-financial-ml.md) and originals from the book:
the Sisyphus paradigm, the six-station assembly line, table 1.2 pitfalls, backtest overfitting,
the concave allocation lifecycle, the real DOGE/USDT October 2022 data audit, and the
quantamental centaur. Real audit numbers come from videos/data/ch01.json (written from the
default month's trades by scripts/wiki_figures-style code; this file records the counts).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from lecture import (
    ACTIVITY,
    BLUE,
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
    fit,
    table,
)
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Circle,
    Create,
    FadeIn,
    Indicate,
    LaggedStart,
    Line,
    Rectangle,
    RoundedRectangle,
    VGroup,
    Write,
)

DATA = json.loads((Path(__file__).with_name("data") / "ch01.json").read_text())
K = "Chapter 1"


def at(m, x: float, y: float):
    return m.move_to([x + m.width / 2, y, 0])


def tag(text: str = "simulation"):
    t = T(text, 24, GREY)
    return t.move_to([6.75 - t.width / 2, 3.45, 0])


def left(chart, y: float = -0.75):
    return chart.align_to([-6.7, 0, 0], LEFT).set_y(y)


class C01Intro(Lecture):
    def construct(self):
        head = self.title("Financial ML is a distinct subject", K)
        sub = T("A different problem, not a different algorithm", 30, MUTED).move_to([0, 1.7, 0])
        tiles = VGroup(*[VGroup(T(big, 44, color), T(small, 24, MUTED)).arrange(DOWN, buff=0.15)
                         for big, small, color in (
                             ("low", "signal to noise", ACTIVITY),
                             ("non-IID", "overlapping labels", MODEL),
                             ("short", "one history to learn from", WARN),
                         )]).arrange(RIGHT, buff=0.75).move_to([0, 0.15, 0])
        truth = T("Most projects fail from how they are organised, not from the model.", 28, WHITE).move_to([0, -2.1, 0])
        self.say("Chapter one is not about one algorithm. Financial machine learning is a different problem: low signal to noise, overlapping labels, and only one history to learn from. "
                 "{t} The book's claim is that most projects fail from how they are organised, not from the model.",
                 FadeIn(head), FadeIn(sub), FadeIn(tiles), t=FadeIn(truth))
        self.clear_all()

        head = self.title("What this chapter gives you", K)
        tiles2 = VGroup(*[VGroup(T(n, 48, YELLOW), T(label, 26, MUTED)).arrange(DOWN, buff=0.2)
                          for n, label in (("6", "assembly-line stations"),
                                           ("10", "core pitfalls (Table 1.2)"),
                                           ("8", "chapter exercises"))]).arrange(RIGHT, buff=0.9).move_to([0, 0.4, 0])
        self.say("Six stations on a research assembly line, ten pitfalls the book names, and eight exercises. By the end you should know why a lone researcher becomes Sisyphus, and what to build instead. "
                 "{a} The repo's notebook zero one is your first station.",
                 FadeIn(head), FadeIn(tiles2), a=Indicate(tiles2[0], color=YELLOW))
        self.clear_all()


class C02Sisyphus(Lecture):
    def construct(self):
        head = self.title("The Sisyphus paradigm", f"{K} · §1.2")
        dots = VGroup(*[Circle(radius=0.12, color=GREY, fill_opacity=0.65, stroke_width=1.5)
                        .move_to([-5.3 + 1.08 * (i % 10), 1.05 - 0.52 * (i // 10), 0]) for i in range(50)])
        winners = VGroup(*[dots[i] for i in (7, 18, 24, 35, 41)])
        label = T("50 researchers · each asked to find a strategy alone", 27, MUTED).move_to([0, -2.45, 0])
        self.say("Put fifty PhDs in fifty isolated silos, each asked to discover a strategy alone. {w} Each will search until something looks good. Some find real edges; most find noise. "
                 "Even five winners cannot carry fifty salaries, and the winner is often a crowded, well-known factor.",
                 FadeIn(head), LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.015), FadeIn(label),
                 w=winners.animate.set_color(GAIN))
        self.clear_all()

        head = self.title("Why the model is not the problem", f"{K} · §1.1")
        rows = VGroup(
            T("Everyone repeats the same heavy data and infrastructure work.", 28, WHITE),
            T("Searching alone produces false positives or crowded factors.", 28, WHITE),
            T("A backtest is used to promote strategies, not to discard them.", 28, WHITE),
        ).arrange(DOWN, buff=0.45, aligned_edge=LEFT)
        fit(rows, 12.2).move_to([0, 0.55, 0])
        rock = Circle(radius=0.32, color=LOSS, fill_opacity=0.35).move_to([-5.6, -1.8, 0])
        slope = Line([-6.5, -2.4, 0], [6.5, -0.7, 0], color=NOISE, stroke_width=3)
        self.say("The book calls this the Sisyphus paradigm: everyone rolls the same rock up the hill. {r} The same data cleaning, the same feature code, the same lucky backtest. "
                 "The cure is not a better model. It is a different way of working.",
                 FadeIn(head), FadeIn(rows), Create(slope), FadeIn(rock), r=rock.animate.shift(UP * 1.2 + RIGHT * 2.8))
        self.clear_all()


class C03Assembly(Lecture):
    def construct(self):
        head = self.title("The meta-strategy assembly line", f"{K} · §1.3 · six stations")
        stations = table([
            ["Station", "What it owns", "Notebooks"],
            ["1 · Data curators", "audit, clean, structure feeds", "01–02"],
            ["2 · Feature analysts", "labels, weights, fracdiff, importance", "03–05, 08"],
            ["3 · Strategists", "white-box theory: who loses, and why", "06–10"],
            ["4 · Backtesters", "trial count, PBO, DSR; report to management", "11–15"],
            ["5 · Deployment", "scale the model on HPC", "20–22"],
            ["6 · Oversight", "fund with proof, cut as alpha decays", "16–19"],
        ], size=24).move_to([0, -0.15, 0])
        self.say("The cure is division of labour: a research assembly line with six stations. {d} Data curators audit and structure the feeds. {f} Feature analysts maintain a reusable library of labels, weights and features. "
                 "{s} Strategists propose a white-box economic theory: who is losing, and why. {b} Backtesters keep the trial count and report honestly, only to management. "
                 "{o} Deployment and oversight raise or cut the allocation as the evidence changes.",
                 FadeIn(head), FadeIn(stations),
                 d=Indicate(stations[1], color=ACTIVITY), f=Indicate(stations[2], color=MODEL),
                 s=Indicate(stations[3], color=GAIN), b=Indicate(stations[4], color=YELLOW),
                 o=Indicate(stations[5], color=WARN))
        note = T("Strategy factory: each station does one thing well, and the chain is auditable.", 26, MUTED).move_to([0, -2.55, 0])
        self.say("Simple econometric regressions mined out macroscopic alpha. Machine learning finds abundant microscopic alpha; strategists then turn it into testable economic theories. {n}",
                 n=FadeIn(note))
        self.clear_all()


class C04Pitfalls(Lecture):
    def construct(self):
        head = self.title("Ten pitfalls the book names", f"{K} · Table 1.2")
        items = [
            ("Survivorship bias", "dead funds vanish from the data"),
            ("Look-ahead bias", "today's data teaches yesterday"),
            ("Storytelling", "a narrative instead of evidence"),
            ("Data snooping", "the same data, tried again"),
            ("Ignoring costs", "paper trades have no spread"),
            ("Outlier reliance", "one trade carries the P&L"),
            ("Free shorting", "shorting costs and limits"),
            ("Multiple testing", "many trials, one report"),
            ("Overfitting", "the backtest is the model"),
            ("Non-IID labels", "overlapping outcomes"),
        ]
        cols = [VGroup(*[VGroup(T(a, 24, WARN), T(b, 24, MUTED)).arrange(DOWN, buff=0.05, aligned_edge=LEFT)
                         for a, b in items[k::2]]).arrange(DOWN, buff=0.22, aligned_edge=LEFT) for k in (0, 1)]
        grid = VGroup(*cols).arrange(RIGHT, buff=0.75).move_to([0, 0.15, 0])
        fit(grid, 12.2)
        self.say("The book lists ten common pitfalls. {t} Survivorship and look-ahead bias, storytelling, data snooping and ignoring costs. {u} Reliance on outliers, free shorting, multiple testing, overfitting and non-IID labels. "
                 "Any one of them breaks a backtest; and a backtest with none of them can still be overfit. Knowingly overfitting is scientific fraud.",
                 FadeIn(head), FadeIn(grid[0]), t=Indicate(grid[0][0], color=YELLOW), u=Indicate(grid[1][0], color=YELLOW))
        self.clear_all()

        head = self.title("Two different questions", f"{K} · §1.3.2.6")
        rows = VGroup(
            VGroup(T("Backtest as research", 28, LOSS), T("tweak until the equity curve looks good", 26, WHITE)).arrange(RIGHT, buff=0.5),
            VGroup(T("Backtest as proof", 28, GAIN), T("discard bad models before they cost money", 26, WHITE)).arrange(RIGHT, buff=0.5),
        ).arrange(DOWN, buff=0.55, aligned_edge=LEFT)
        fit(rows, 12.0).move_to([0, 0.4, 0])
        self.say("The essential distinction: {r} research through backtesting tweaks the model until the curve looks good. {p} A backtest is meant to discard bad models, not to improve them. "
                 "That flips the incentive: the backtester works for management, not for the researcher who wants a promotion.",
                 FadeIn(head), r=FadeIn(rows[0]), p=FadeIn(rows[1]))
        self.clear_all()


class C05Trials(Lecture):
    def construct(self):
        rng = np.random.default_rng(20261224)
        noise = rng.normal(0, 1, (400, 100))
        sr = (noise.mean(axis=0) / noise.std(axis=0, ddof=1)) * np.sqrt(noise.shape[0])
        best = np.maximum.accumulate(sr)
        head = self.title("Backtest: the best of many tries", f"{K} · multiple testing")
        chart = left(axes(x=(0, 100, 20), y=(0, 4, 1), x_label="strategies tried, N", y_label="best Sharpe ratio, in std devs",
                          width=7.6, height=4.1), -0.55)
        curve = chart.line(np.arange(1, 101), best, color=ACTIVITY, width=5)
        cutoff = chart.vline(20, color=LIMIT, dashed=True)
        cutlabel = T("≈ 20 tries → 5% fluke", 24, LIMIT).move_to([-1.5, 1.25, 0])
        self.say("Why is this hard? {c} Draw one hundred strategies that have no skill at all. The best of them looks better and better as the count grows. "
                 "{f} At about twenty tries, a five percent result is likely by luck alone.", FadeIn(head), FadeIn(chart), Create(curve), c=Indicate(curve), f=[Create(cutoff), FadeIn(cutlabel)])
        right = VGroup(
            fit(Math(r"\sqrt{2\ln N}", GAIN, 1.3), 3.4),
            T("best of N noise", 24, MUTED),
            T("expected max of N tries", 24, MUTED),
            T("simulation · seed fixed", 24, GREY),
        ).arrange(DOWN, buff=0.3).move_to([4.4, 0.5, 0])
        fit(right, 5.2)
        self.say("The dashed line is the expected maximum Sharpe from the false strategy theorem. {s} This is a simulation, not market data: no skill, just selection. The backtester's job is to count every try and report that number honestly.",
                 s=FadeIn(right))
        self.clear_all()


class C06Lifecycle(Lecture):
    def construct(self):
        head = self.title("The allocation lifecycle is concave", f"{K} · §1.3.1.6 · cursus honorum")
        chart = left(axes(x=(0, 4, 1), y=(0, 100, 25), x_label="stage, left to right", y_label="allocation, % of target",
                          width=11.6, height=4.2, x_ticks={}), -0.65)
        stages = ["Embargo", "Paper trading", "Graduation", "Re-allocation", "Decommission"]
        values = [0, 5, 25, 90, 12]
        curve = chart.line([0, 1, 2, 3, 4], values, color=MODEL, width=5)
        labels = VGroup()
        for i, name in enumerate(stages):
            x = chart.c2p(i, 0)[0]
            labels.add(T(name, 24, MUTED).move_to([x, -2.85, 0]))
        self.say("A strategy is not switched on at full size. The allocation lifecycle is concave. {e} It starts with an embargo and paper trading. {g} At graduation it gets small real size. "
                 "{r} Re-allocation grows the book as live evidence accumulates, and decommission cuts it as the edge decays. "
                 "{d} No single backtest can earn the big allocation.",
                 FadeIn(head), FadeIn(chart), FadeIn(labels), Create(curve), e=FadeIn(labels[0]), g=Indicate(labels[2], color=MODEL),
                 r=Indicate(labels[3], color=GAIN), d=Indicate(labels[4], color=LOSS))
        self.clear_all()


class C07RealAudit(Lecture):
    def construct(self):
        head = self.title("Station 1: audit the real tape", f"{K} · notebook 01_data")
        chart = left(axes(x=(0, 743, 168), y=(0.055, 0.14, 0.025), x_label="hour of October 2022, UTC", y_label="DOGE/USDT price, USDT",
                          width=7.0, height=3.7, x_ticks={0: "1 Oct", 168: "8 Oct", 336: "15 Oct", 504: "22 Oct", 672: "29 Oct"}), -0.55)
        prices = DATA["hour_price"]
        curve = chart.line(list(range(DATA["hours"])), prices, color=ACTIVITY, width=3)
        gap_a = chart.c2p(672, 0.14)
        gap_b = chart.c2p(696, 0.055)
        gap = Rectangle(width=abs(gap_b[0] - gap_a[0]), height=abs(gap_a[1] - gap_b[1]),
                        stroke_width=0, fill_color=WARN, fill_opacity=0.25).move_to([(gap_a[0] + gap_b[0]) / 2, (gap_a[1] + gap_b[1]) / 2, 0])
        gap_t = T("29 Oct: 24 hours missing", 24, WARN).move_to([3.1, 2.05, 0])
        stats = VGroup(
            T("9,662,943 trades", 26, WHITE),
            T("744 hours · 31 days", 24, MUTED),
            T("23.7% share ms timestamp", 24, WARN),
            T("tick rule: 95.3% moved", 24, GAIN),
            T("73.2% unchanged", 24, LOSS),
        ).arrange(DOWN, buff=0.26, aligned_edge=LEFT).move_to([4.2, 0.35, 0])
        self.say("Station one is data curation. We audit nine million six hundred sixty two thousand trades of DOGE USDT in October twenty twenty two. {g} One whole day is missing: the twenty ninth of October, twenty four hours in the middle of the pump. "
                 "{m} Two hundred and thirty seven in a thousand trades share a millisecond timestamp, so the index is not unique. {t} The tick rule recovers the aggressor side ninety five percent of the time when price moves, but only seventy three percent when it does not.",
                 FadeIn(head), FadeIn(chart), Create(curve), FadeIn(stats), g=[FadeIn(gap), FadeIn(gap_t)],
                 m=Indicate(stats[2], color=YELLOW), t=Indicate(stats[4], color=LOSS))
        self.clear_all()


class C08Quantamental(Lecture):
    def construct(self):
        head = self.title("The quantamental centaur", f"{K} · §1.1, §1.6")
        human = VGroup(RoundedRectangle(width=4.6, height=1.8, corner_radius=0.2, color=MODEL).move_to([-3.5, 0.6, 0]),
                       T("Human", 28, MODEL).move_to([-3.5, 1.2, 0]),
                       T("economic theory: who is on the other side?", 23, WHITE).move_to([-3.5, 0.4, 0]))
        machine = VGroup(RoundedRectangle(width=4.6, height=1.8, corner_radius=0.2, color=ACTIVITY).move_to([3.5, 0.6, 0]),
                         T("Machine", 28, ACTIVITY).move_to([3.5, 1.2, 0]),
                         T("non-linear features no regression finds", 23, WHITE).move_to([3.5, 0.4, 0]))
        arrow = Arrow([-1.0, 0.6, 0], [1.0, 0.6, 0], color=YELLOW, buff=0.1)
        centre = T("white-box strategy, open to audit", 30, YELLOW).move_to([0, -1.1, 0])
        self.say("The book's answer is not humans out and machines in. It is quantamental. {h} The person supplies an economic theory: who is on the other side, and why they lose. "
                 "{m} The machine searches non-linear features no regression would find. {c} Together they form a white-box strategy that can be audited.",
                 FadeIn(head), FadeIn(human), FadeIn(machine), Create(arrow),
                 h=Indicate(human, color=MODEL), m=Indicate(machine, color=ACTIVITY), c=FadeIn(centre))
        foot = VGroup(T("Dismissing machines as a black box while trusting a discretionary manager", 25, MUTED),
                      T("is a paradox.", 25, MUTED)).arrange(DOWN, buff=0.12).move_to([0, -2.35, 0])
        self.say("Machine learning discovers the pattern, like Kepler; economic theory explains it, like Newton. And an algorithm can be inspected, logged and challenged, which a discretionary manager's intuition cannot. {f}",
                 f=FadeIn(foot))
        self.clear_all()


class C09Wrap(Lecture):
    def construct(self):
        head = self.title("Check yourself", K)
        ask = VGroup(T("Fifty PhDs, fifty isolated silos, each searching alone.", 32),
                     T("What does that guarantee?", 34, LIMIT)).arrange(DOWN, buff=0.45).move_to([0, 0.9, 0])
        self.say("One question before you go. Fifty PhDs in fifty isolated silos, each searching alone. What does that guarantee?", FadeIn(head), FadeIn(ask))
        self.countdown(6)
        ans = VGroup(T("False positives, or crowded factors.", 34, LOSS),
                     T("Not alpha: five winners cannot carry fifty salaries.", 28, MUTED)).arrange(DOWN, buff=0.4).move_to([0, -1.6, 0])
        self.say("{a} False positives, or crowded factors: the Sisyphus paradigm. The cure is the assembly line, the trial ledger, and honest reporting.", a=FadeIn(ans))
        self.clear_all()

        head = self.title("Where this goes next", K)
        nxt = VGroup(*[VGroup(T(a, 32, BLUE), T(t, 32)).arrange(RIGHT, buff=0.4) for a, t in
                       (("Chapter 2", "bars and event sampling"),
                        ("Chapter 3", "labelling and meta-labeling"),
                        ("Notebook 01", "audit the tape and write the tick rule"))]).arrange(DOWN, buff=0.5, aligned_edge=LEFT).move_to([0, 0.7, 0])
        for row in nxt:
            row[1].shift([0, row[0].baseline - row[1].baseline, 0])
            row[1].align_to([nxt.get_left()[0] + 2.6, 0, 0], LEFT)
        nxt.set_x(0)
        nb = T("Run notebooks/01_data.ipynb · then ask: quiz me on chapter 1", 27, MODEL).move_to([0, -2.2, 0])
        self.say("{a} Chapter two cuts the tape into bars and events. {b} Chapter three builds labels that match a real trade. {c} And notebook zero one starts with an audit of the data. "
                 "{n} Run it, write the tick rule yourself, and ask to be quizzed on chapter one. Thank you for watching.",
                 FadeIn(head), a=FadeIn(nxt[0]), b=FadeIn(nxt[1]), c=FadeIn(nxt[2]), n=FadeIn(nb), pause=1.4)
        self.clear_all()
        self.wait(0.3)


class C10Progress(Lecture):
    """Closing scene: everything the repo now contains beyond this chapter."""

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
