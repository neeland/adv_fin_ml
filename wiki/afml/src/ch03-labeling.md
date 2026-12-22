---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 3 · Labeling"
footer: "adv_fin_ml · AFML Learning Wiki · built 2026-12-22 from frozen 31-month sweeps"
style: |
  section { font-family: Inter, ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif;
    color: #191919; background: #ffffff; padding: 48px 64px; font-size: 24px; }
  section h1 { color: #191919; font-size: 44px; font-weight: 750; letter-spacing: -0.02em;
    margin: 0 0 16px; }
  section h2 { font-size: 32px; font-weight: 700; letter-spacing: -0.01em; margin: 0 0 14px; }
  section.lead { justify-content: center; }
  section.lead h1 { font-size: 54px; }
  section .kicker { font-size: 16px; text-transform: uppercase; letter-spacing: .12em;
    color: #257de0; font-weight: 700; margin-bottom: 6px; }
  section p, section li { line-height: 1.42; }
  section small, section .note { color: #666666; font-size: 17px; }
  section code { font-size: .84em; background: #f3f5f8; padding: 1px 6px; border-radius: 4px; }
  section table { font-size: 15.5px; border-collapse: collapse; width: 100%; }
  section th, section td { padding: 6px 10px; }
  section th { text-align: left; border-bottom: 2px solid #c2c2c2; background: none; }
  section td { border-bottom: 1px solid #e7e7e7; background: none; }
  section blockquote { border-left: 4px solid #257de0; color: #191919; font-size: 20px;
    margin: 10px 0; padding: 4px 16px; background: #f8fafd; }
  .tiles { display: flex; gap: 16px; margin: 16px 0; }
  .tile { flex: 1; border: 1.5px solid #e7e7e7; border-radius: 12px; padding: 16px 18px; }
  .tile b { display: block; font-size: 38px; font-weight: 750; letter-spacing: -0.02em; }
  .tile span { color: #666666; font-size: 16px; }
  .cols { display: flex; gap: 28px; align-items: flex-start; }
  .cols > div { flex: 1; }
  .ok { color: #006c10; font-weight: 700; }
  .bad { color: #dc3c3d; font-weight: 700; }
  .mix { color: #b56500; font-weight: 700; }
  .pill { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 14px;
    font-weight: 700; }
  .pill-ok { background: #e8f5e9; color: #006c10; }
  .pill-bad { background: #fdecea; color: #dc3c3d; }
  .pill-mix { background: #fff4e0; color: #b56500; }
  .pill-open { background: #eef2f7; color: #4a5568; }
  section.text { padding: 34px 60px 44px; font-size: 19px; place-content: start; }
  section.text h2 { font-size: 29px; margin: 0 0 8px; }
  section.text .kicker { font-size: 13px; margin-bottom: 2px; }
  section.text p, section.text li { line-height: 1.38; }
  section.text p, section.text ul, section.text ol { margin: 0 0 9px; }
  section.text table { font-size: 16px; margin: 4px 0 10px; }
  section.text th, section.text td { padding: 4px 10px; }
  section.text blockquote { font-size: 18px; margin: 6px 0; }
  section.text pre { font-size: 15px; line-height: 1.34; margin: 4px 0 10px; padding: 10px 14px; }
  section.text .katex-display { margin: 8px 0; }
  section.text img { max-height: 235px; }
  section.dense { padding-top: 32px; font-size: 20px; }
  section.dense h2 { font-size: 28px; }
  section.dense table { font-size: 14px; }
  section.dense th, section.dense td { padding: 3px 10px; }
  section.dense img { max-height: 340px; }
  section img { max-height: 410px; display: block; margin: 8px auto; }
  footer { color: #9c9c9c; font-size: 13px; }
---
<!-- _class: lead -->
<div class="kicker">Part 1 · Data Analysis · Chapter 3 Summary · Audible PDF pp. 26-34</div>

# Ch. 3 · Labeling

Replace path-blind fixed-horizon labels with volatility-scaled triple barriers, and decouple bet direction from bet sizing via meta-labelling.

<div class="tiles">
  <div class="tile"><b>8</b><span>barrier configs [pt,sl,t1]</span></div>
  <div class="tile"><b>F1</b><span>precision/recall lever</span></div>
  <div class="tile"><b>5</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §3.1–3.9 · Snippets 3.1–3.8 · Notebooks: <code>03_labelling</code> · <code>03x_bars_and_labels</code> ✅</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch02-financial-data-structures.html">← Ch. 2</a> · <b>Chapter 3 of 22</b> · <a href="ch04-sample-weights.html">Ch. 4 →</a></div>

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 1 of 37</div>

## What this chapter teaches

Supervised learning needs a target. Chapter 2 turned trades into rows; this chapter decides **what each row is asked to predict**. That choice matters more than the model, because the label *is* the question.

| Question | Section | What you will be able to do |
|---|---|---|
| Why is "the return over the next $h$ bars" a poor target? | §3.1–3.2 | Name its three flaws and see them in real data |
| How big a move is "big"? | §3.3 | Scale thresholds by recent volatility, without look-ahead |
| How do traders actually exit? | §3.4 | Label by the first of three barriers to be touched |
| Can a model learn *whether* to bet, given a direction? | §3.5–3.7 | Build meta-labels and measure them with precision, recall and F1 |
| Where do humans fit, and what about rare classes? | §3.8–3.9 | Put a model on top of discretionary calls; drop classes too rare to learn |

**Notation.** Event $i$ starts at bar $t_{i,0}$ with price $p_{t_{i,0}}$. Its return after $j$ bars is $r_{i,j} = p_{t_{i,0}+j} / p_{t_{i,0}} - 1$. $\sigma_{t}$ is the volatility estimate known at bar $t$. A label is $y_i \in \{-1, 0, 1\}$, or $\{0, 1\}$ for a meta-label.

**Data.** As in Chapter 2: 9.7 million DOGE/USDT perpetual-futures trades from October 2022, here as 6,000 dollar bars, with events from a CUSUM filter at $1.5\,\sigma$.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 2 of 37</div>

## The fixed-time horizon method (§3.2)

Most published work labels each bar by its return over a fixed horizon $h$, with a dead zone from $-\tau$ to $+\tau$:

$$y_i = \begin{cases} -1 & r_{i,h} < -\tau \\ \phantom{-}0 & |r_{i,h}| \le \tau \\ \phantom{-}1 & r_{i,h} > \tau \end{cases}$$

It is simple and it is everywhere. It has three flaws.

| Flaw | Why it hurts |
|---|---|
| **1. One threshold for all regimes** | $\tau$ stays fixed while volatility changes. In quiet periods most labels are 0; in busy ones almost none are |
| **2. Usually built on time bars** | Time bars carry the fat tails and changing variance of Chapter 2 straight into the labels |
| **3. Ignores the path** | A trade that fell 10% before ending up 1% gets label +1. No real trader would have survived to collect it |

The third flaw is the deepest. A strategy is judged on what happens *during* the trade: stop-losses, margin calls, risk limits. A label that looks only at the end point describes a trade nobody could hold.

**Result 1** at the end of the chapter shows flaw 1 on our data, and how much of it changing the clock already cures.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 3 of 37</div>

## Dynamic thresholds (§3.3)

The fix for flaw 1 is to measure moves in units of **recent volatility**. A common estimate is the exponentially weighted standard deviation of past returns. With $\lambda = 2/(\text{span}+1)$, the weighted mean and variance update as each return arrives:

$$\mu_t = (1-\lambda)\,\mu_{t-1} + \lambda\,r_t, \qquad \sigma_t^2 = (1-\lambda)\big(\sigma_{t-1}^2 + \lambda\,(r_t - \mu_{t-1})^2\big)$$

Then a threshold of $k\,\sigma_t$ means "$k$ typical moves", in a quiet week and a wild one alike.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 4 of 37</div>

## Dynamic thresholds in code

```python
import numpy as np
import pandas as pd

r = pd.Series([0.010, -0.012, 0.008, -0.011, 0.030, -0.025])
vol = r.ewm(span=3).std()
assert np.isnan(vol.iloc[0])                # one return gives no spread yet

mean, var = r.iloc[0], 0.0                   # the recursion above, with lambda = 2 / (3 + 1)
for x in r.iloc[1:]:
    var = 0.5 * (var + 0.5 * (x - mean) ** 2)
    mean = 0.5 * mean + 0.5 * x
assert np.isclose(var**0.5, r.ewm(span=3, adjust=False).std(bias=True).iloc[-1])

shocked = r.copy()
shocked.iloc[-1] = 0.5                       # change only the last return...
assert np.allclose(shocked.ewm(span=3).std().iloc[:-1], vol.iloc[:-1], equal_nan=True)  # past unchanged
```

The last assert is the property that matters: $\sigma_t$ uses returns up to $t$ only. A rolling window centred on $t$, or a volatility from the whole sample, would put the future into every threshold.

**A detail that bites early on.** The recursion matches pandas with `adjust=False` and `bias=True`. The default `.std()` reweights the first observations and corrects for bias. The two converge after a long run but differ a lot at the start, so discard a warm-up of at least one span.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 5 of 37</div>

## Which volatility? Bars, days and overlap

The book measures daily returns. This repo uses bar-to-bar *log* returns. Either works, but the unit sets the scale of everything that follows.

| Choice | A $1\sigma$ barrier means | Watch for |
|---|---|---|
| Returns over one bar | one *bar's* typical move | Far too tight for a 20-bar trade: scale by $\sqrt{h}$ |
| Returns over one day, sampled at every bar | roughly one *day's* move | Neighbouring returns share almost all their data |

The second row hides a trap. With 200 bars a day, two neighbouring one-day returns overlap by 199 bars, so a span of 100 *rows* covers half a day, not 100 days. The estimator sees a slowly drifting series, subtracts its local mean, and reports a spread far below the true daily one.

**Two safe habits.** Choose the span in units of independent observations, not rows. And check the estimate: a one-day move should exceed $1\sigma$ about a third of the time if returns are near normal. If it happens far more often, $\sigma$ is too small.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 6 of 37</div>

## The triple-barrier method (§3.4)

Label each event by **which of three barriers its price path touches first**:

| Barrier | Where | Label if touched first |
|---|---|---|
| Upper (profit-take) | $r_{i,j} \ge \pi\,\sigma_{t_{i,0}}$ | $+1$ |
| Lower (stop-loss) | $r_{i,j} \le -\varsigma\,\sigma_{t_{i,0}}$ | $-1$ |
| Vertical (expiry) | $j = h$ bars, or a clock time | $\text{sign}(r_{i,h})$, or 0 if you prefer |

The horizontal barriers are set in units of the volatility **at the start of the event**, $\sigma_{t_{i,0}}$, and stay fixed for the event's life. The vertical barrier limits how long a position may be held.

Each event now also has an **end time** $t_{i,1}$: the moment of first touch. The label depends on everything between $t_{i,0}$ and $t_{i,1}$. That interval is what Chapter 4 uses to measure overlap between labels, and what Chapter 7 purges from cross-validation.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 7 of 37</div>

## Switching barriers on and off

Each barrier can be used or not, so there are $2^3 = 8$ set-ups. Ask one question of each: **does every trade end, for a reason a trader would accept?**

| Upper | Lower | Expiry | What the trade does | Verdict |
|---|---|---|---|---|
| ✓ | ✓ | ✓ | Target, stop and time limit | The default |
| – | ✓ | ✓ | Runs until stopped or out of time | Useful: lets winners run |
| ✓ | ✓ | – | Waits for target or stop, however long | Usable; holding time has no limit |
| – | – | ✓ | Exits at a fixed time | The fixed horizon again; ignores the path |
| ✓ | – | ✓ | Takes profit, tolerates any loss until expiry | Hides risk |
| ✓ | – | – | Holds a loser until it recovers | Can wait for years |
| – | ✓ | – | Can only end in a loss | Makes no sense as a trade |
| – | – | – | Never ends | No label at all |

In this repo, a multiplier of 0 switches a horizontal barrier off. Pass `t1=None` to switch the expiry off. An event that never touches a barrier then stays open and gets no label.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 8 of 37</div>

## Triple barriers, worked through

One event at bar 0, price 100, $\sigma = 2\%$, vertical barrier after 5 bars:

| bar $j$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| price | 100 | 101 | 99.5 | 102.5 | 101 | 97.5 |
| return $r_{0,j}$ | 0 | +1.0% | −0.5% | **+2.5%** | +1.0% | −2.5% |

![The worked price path between barriers at plus and minus two percent. It touches the upper barrier at bar 3; the later fall to minus 2.5 percent comes after the trade is closed](../html/img/ch03-triple-barrier.svg)

With barriers at $\pm 2\%$, bar 3 touches the upper barrier first: label $+1$, end time bar 3. The fall at bar 5 never happens as far as this trade is concerned: the position is already closed.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 9 of 37</div>

## The same path, other barriers

Change the barriers and the same path gets a different label:

| Barriers | First touch | Label |
|---|---|---|
| $\pm 2\%$ | +2.5% at bar 3 | $+1$ |
| $+4\%$, $-2\%$ | −2.5% at bar 5 | $-1$ |
| $\pm 6\%$ | none: expiry at bar 5 | sign(−2.5%) $= -1$ |

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 10 of 37</div>

## Triple barriers in code

The repo's reference implementation, `afml.labeling.triple_barrier`, applied to the path on the previous slide:

```python
import pandas as pd

from afml import labeling

idx = pd.date_range("2024-01-01", periods=7, freq="h")
close = pd.Series([100, 101, 99.5, 102.5, 101, 97.5, 103.0], idx)
start, sigma = idx[[0]], pd.Series(0.02, idx)
t1 = labeling.vertical_barrier(start, close, n_bars=5)

def label(pt_sl, side=None):
    out = labeling.triple_barrier(close, start, sigma, t1, pt_sl=pt_sl, side=side)
    return out["barrier"].iloc[0], int(out["label"].iloc[0])

assert label((1, 1)) == ("pt", 1)       # +2.5% at bar 3 beats everything
assert label((2, 1)) == ("sl", -1)      # profit needs +4% now; -2.5% at bar 5 stops out
assert label((3, 3)) == ("t1", -1)      # neither 6% barrier: sign of the bar-5 return
assert label((1, 1), side=pd.Series(-1, idx)) == ("sl", 0)  # a short loses: meta-label 0
```

The last line previews §3.6: given a *side*, returns are measured in the direction of the bet, and the label becomes "did this bet make money?"

Notebook `03_labelling` asks you to write this function yourself (§5.2) and checks your version against this one.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 11 of 37</div>

## The geometry behind the labels

Before trusting a label distribution, ask what **pure noise** would give. Let price follow a random walk with per-bar volatility $\sigma$, an upper barrier $a\sigma$ above and a lower barrier $b\sigma$ below. The walk $X_t$ has mean zero at every step, so it is a **martingale**, a fair game. The **optional stopping theorem** says no rule for when to stop can make a fair game profitable, so its expected value when it stops is still zero:

$$\begin{aligned}
\mathbb{E}[X_\tau] &= a\,\mathbb{P}[\text{up first}] - b\,\big(1 - \mathbb{P}[\text{up first}]\big) = 0 &&(3.1\text{a})\\
\Rightarrow\quad \mathbb{P}[\text{up first}] &= \frac{b}{a+b} &&(3.1\text{b})
\end{aligned}$$

Measure $X$ in units of $\sigma$. Each step then adds 1 to the expected square, so $X_t^2 - t$ also has a constant mean, which gives the expected time to the first touch:

$$\mathbb{E}[\tau] = \mathbb{E}[X_\tau^2] = a^2\,\frac{b}{a+b} + b^2\,\frac{a}{a+b} = a\,b \quad\text{bars} \qquad (3.1\text{c})$$

These hold for a walk with mean zero that always stops at a barrier *exactly*, with no expiry.

**Read the results.** Symmetric barriers give 50/50 labels from noise alone. A profit-take twice as far as the stop gives only one win in three, and that says nothing about skill. And with barriers $1\sigma$ away the first touch comes after only a bar or two: a vertical barrier 20 bars away will almost never be reached.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 12 of 37</div>

## Checking the geometry by simulation

Four thousand random walks, with fine steps so that overshooting a barrier is small, and barriers at $+2\sigma$ and $-1\sigma$:

```python
import numpy as np

rng = np.random.default_rng(0)
a, b, step = 2.0, 1.0, 0.1                    # barriers in sigma; fine steps approximate a continuous walk
paths = rng.normal(0, step, (4000, 3000)).cumsum(axis=1)
hit = (paths >= a) | (paths <= -b)
first = hit.argmax(axis=1)
assert hit.any(axis=1).all()
up = paths[np.arange(len(paths)), first] >= a
assert abs(up.mean() - b / (a + b)) < 0.03    # about one in three
assert abs((first.mean() + 1) * step**2 / (a * b) - 1) < 0.15  # time to touch close to a*b
```

The simulation gives about 34% upper touches against the 33.3% of (3.1b), and a mean time about 10% above $a\,b$. Both gaps come from the discrete steps: a walk that crosses a barrier overshoots it a little, which (3.1b) and (3.1c) ignore.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 13 of 37</div>

## Overshoot: the correction for real bars

Real bars are coarse: with $1\sigma$ barriers, one step can be as large as the barrier. A walk with normal steps behaves as if each barrier were about $0.583\sigma$ further away. It is the same constant that corrected the CUSUM event rate in Chapter 2.

$$\mathbb{P}[\text{up first}] \approx \frac{b + 0.583}{a + b + 1.166}, \qquad \mathbb{E}[\tau] \approx (a + 0.583)(b + 0.583) \qquad (3.1\text{d})$$

| Barriers $(a, b)$ | Continuous walk: up first, time | One step per bar: up first, time |
|---|---|---|
| (1, 1) | 50%, 1 bar | 50%, 2.5 bars |
| (2, 1) | 33%, 2 bars | 38%, 4.1 bars |
| (1, 2) | 67%, 2 bars | 62%, 4.1 bars |
| (3, 1) | 25%, 3 bars | 31%, 5.7 bars |

**Use the right-hand column as the noise benchmark for bar data.** The left one is off by about 5 points for (2, 1), which is easily mistaken for an edge.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 14 of 37</div>

## Choosing the barriers

The geometry gives practical rules.

**Match the barriers to the horizon.** Over $h$ bars a random walk moves about $\sigma\sqrt{h}$. For the vertical barrier to matter, the horizontal ones should be of that order. With $h = 20$ bars: about $4.5\sigma$. Equation (3.1c) then puts the mean first touch near $4.5^2 \approx 20$ bars, or 26 with overshoot, so all three barriers come into play.

| Barriers (in $\sigma$ of one bar) | Mean first touch, simulated | Still open after 20 bars |
|---|---|---|
| $1 \times 1$ | 2.8 bars | almost none |
| $2 \times 2$ | 7 bars | 3% |
| $3 \times 3$ | 13 bars | 18% |
| $4.5 \times 4.5$ | 26 bars | about half |

(For $1 \times 1$, (3.1d) says 2.5 bars. It leaves out how much the overshoot varies, which matters only for tight barriers.)

**Asymmetric barriers change the base rate.** With $\pi = 2$, $\varsigma = 1$, expect about 38% wins from noise on bar data. A model scored by accuracy against such labels can reach 62% by always predicting −1.

**Barriers set the trade you study.** Tight barriers give many short, nearly independent labels. Wide ones give the same number of labels, but longer and overlapping, so fewer *independent* ones. Neither is "right"; choose the trade you would actually run, then fix it **before** looking at the results (Chapter 11).

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 15 of 37</div>

## Learning side and size (§3.5)

So far a label answers one question: up or down? In practice a trading decision has two parts:

| Part | Question | Example source |
|---|---|---|
| **Side** | Long or short? | A model, a rule, a fundamental view |
| **Size** | How much, including zero? | Confidence that the side is right |

> **No side, no asymmetry.** For a long, +4% is a target; for a short, the same move is a loss. Until the side is known, "profit-take" and "stop-loss" have no meaning, so use equal barriers. The asymmetric examples in this chapter without a side assume a long position.

If the side is already known, the triple barrier changes in two ways.

1. **Returns are measured in the bet's direction**: $r_{i,j}\,s_i$, where $s_i = \pm 1$ is the side. A short that falls is a profit.
2. **Barriers can be asymmetric on purpose**: profit-take and stop-loss now mean something definite, because we know which way the trade runs.

And the label becomes binary: $y_i = 1$ if the bet made money (its return at the first touch, times $s_i$, is above 0), else 0. The model no longer chooses a direction. It learns **when the direction it is given is worth acting on**.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 16 of 37</div>

## Meta-labelling (§3.6)

![Flow of meta-labelling. Live: an event goes to the primary model, which gives a side, then to the secondary model, which gives the chance of success and so the size. In training only: the triple barrier turns past sides into labels of 1 or 0 for the secondary model](../html/img/ch03-meta-flow.svg)

Split the work between two models:

- The **primary model** picks the side. It should catch most opportunities (**high recall**), accepting many false alarms.
- The **secondary model**, trained on meta-labels, decides whether to act on each primary signal. Its job is to remove false alarms (**raise precision**).

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 17 of 37</div>

## Precision and recall

Every primary signal ends up in one cell:

| | bet made money ($y = 1$) | bet lost ($y = 0$) |
|---|---|---|
| **secondary says act** | true positive, TP | false positive, FP |
| **secondary says pass** | false negative, FN | true negative, TN |

$$\text{precision} = \frac{TP}{TP + FP}, \qquad \text{recall} = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2\cdot\text{precision}\cdot\text{recall}}{\text{precision} + \text{recall}}$$

Precision is the share of bets taken that made money. Recall is the share of profitable opportunities that were taken. $F_1$, their harmonic mean, is low if either is low.

The primary model alone acts on everything: recall 1, precision equal to its base rate $\bar y$, so $F_1 = 2\bar y / (1 + \bar y)$. The secondary model is useful only if it can trade some recall for **more** precision.

The secondary model's probability $\mathbb{P}[y = 1 \mid \mathbf{x}]$ is also a natural input to **bet size**: act more on confident signals, less on doubtful ones. Chapter 10 turns it into positions.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 18 of 37</div>

## Precision, recall and F1, worked through

A primary model fires 1,000 times; 520 of the bets make money. A secondary model takes 400 of them, of which 240 made money.

```python
tp_primary, n = 520, 1000
precision_p, recall_p = tp_primary / n, 1.0
f1_p = 2 * precision_p * recall_p / (precision_p + recall_p)

taken, tp = 400, 240
precision_s, recall_s = tp / taken, tp / tp_primary
f1_s = 2 * precision_s * recall_s / (precision_s + recall_s)

assert round(precision_s, 3) == 0.600 and round(recall_s, 3) == 0.462
assert round(f1_p, 3) == 0.684 and round(f1_s, 3) == 0.522
```

Precision rose from 52% to 60%, but $F_1$ **fell**: the filter threw away more than half the winners.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 19 of 37</div>

## When does filtering raise F1?

Let $p$ be the primary's precision, $k$ the share of its bets that are kept, and $P$ the precision on those. The filter keeps $kP$ winners out of $p$, so recall is $kP/p$, and

$$\begin{aligned}
F_1 &= \frac{2 \cdot P \cdot kP/p}{P + kP/p} = \frac{2kP}{p + k} &&(3.2\text{a})\\
F_1 > \frac{2p}{1+p} \quad&\Longleftrightarrow\quad P > \frac{p\,(p + k)}{k\,(1 + p)} &&(3.2\text{b})
\end{aligned}$$

With $p = 0.52$ and $k = 0.4$ the filter needs $P > 79\%$. And whatever the precision, recall must exceed $p$: a *perfect* filter ($P = 1$) that keeps half the winners scores $F_1 = 0.67$, still below the primary's 0.68. Meta-labelling is often sold as a way to raise $F_1$. That is realistic when the primary is *imprecise* and the filter discards mostly losers; it is a tall order when the primary is already near 50%.

Recall here counts only opportunities the primary signalled. Those it never saw are missing from the score.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 20 of 37</div>

## Which score should you trust?

Whether fewer, better bets are a good trade depends on what you do next.

- **Same size per bet:** profit per bet rises; total profit may fall, because there are fewer bets.
- **Risk-limited book:** if capital is the constraint, not ideas, fewer and better bets win.
- **Costs:** each bet you skip also saves its trading cost, which favours precision.

So judge a meta-model by the money it makes after costs (Chapters 14–15), not by any single score. 

> **Precision on few bets is noisy.** If a filter keeps 100 bets, a fair coin has a standard error of $\sqrt{0.25/100} = 5$ percentage points. A "precision lift" smaller than about 10 points on so few bets is within noise.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 21 of 37</div>

## How to use meta-labelling (§3.7)

Why split one model into two? The chapter gives several reasons. Here they are, with the caution each needs.

| Benefit | Why | Caution |
|---|---|---|
| **The side can be explained** | The primary can be a simple rule, an economic theory or a human view | The secondary is still a black box deciding size |
| **Less overfitting** | ML cannot choose or flip the side, so what it overfits can only distort the size | It can still put the largest size on the worst bets |
| **More flexible structure** | Separate secondary models for longs and shorts, or per regime | More models, more trials to count (Chapter 11) |
| **Focus on what matters** | Sizing errors are often costlier than direction errors | Needs information somewhere: in the side, or in features that say when the side is right |

The last caution is the important one. A meta-model can only remove bad bets that it can *recognise*. If the features say nothing about which bets win, precision stays at the base rate, whatever the model.

**A subtle case.** Suppose the side is a coin flip but the features do forecast direction, and the side is one of the inputs. The secondary can then keep the bets where the side agrees with the forecast, and precision rises. It has quietly become the real direction model. So a primary with no edge is a warning, not a proof that filtering is hopeless.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 22 of 37</div>

## The quantamental way (§3.8)

Many firms combine discretionary judgement ("fundamental") with quantitative methods. Meta-labelling gives a clean way to do it:

1. **People choose the side.** Analysts or portfolio managers make their calls as usual.
2. **Record every call** with its time, direction and the barriers that define success.
3. **Label each call** with the triple barrier: did it make money before its stop or expiry?
4. **Train a secondary model** on features available *at the time of the call*: market conditions, the analyst's recent record, crowding, volatility.
5. **Size each new call** by the secondary model's probability.

The same recipe works for *any* source of sides: a moving-average rule, an econometric model or another ML model. If the primary is itself fitted, give the secondary its **out-of-fold** predictions: each one made by a copy of the model that did not train on that row. Sides predicted on the primary's own training data look better than they will ever look live, and the secondary learns to trust them.

The model never overrides the human's direction; it only decides how much conviction the data supports. This uses the people's knowledge and the model's discipline, and it is easy to explain to both.

Two cautions. The record of calls must be **point in time** (Chapter 2): an analyst's notes edited after the fact will leak the outcome into the features. And a few hundred calls is a small sample: purge and embargo the cross-validation (Chapter 7), and expect wide error bars.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 23 of 37</div>

## Dropping unnecessary labels (§3.9)

Classifiers learn poorly from classes that are very rare. With 3 examples of a class among 100, a model can ignore it and lose almost nothing on accuracy, yet the rare class may be the costly one. The book's remedy is blunt: discard the rarest class, recompute the shares, and repeat until every class is common enough or only two are left.

```python
import pandas as pd

from afml import labeling

labels = pd.DataFrame({"label": [1] * 60 + [-1] * 37 + [0] * 3})
kept = labeling.drop_rare_labels(labels, min_share=0.05)
assert sorted(kept["label"].unique()) == [-1, 1]
assert len(kept) == 97

two = pd.DataFrame({"label": [1] * 97 + [0] * 3})
assert len(labeling.drop_rare_labels(two)) == 100   # never leaves a single class
```

Triple-barrier labels can hit this case. If the horizontal barriers are tight, few events survive to the vertical one. Any class built from those, such as "label 0 at expiry", would be far too rare to learn.

Dropping is not the only option. You can also **merge** a rare class into a neighbour, **reweight** classes (`class_weight="balanced"` in scikit-learn), or **redesign the barriers** so the class is not rare. That last option is often the honest one: a class that almost never happens may come from a set-up you did not intend.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 24 of 37</div>

## Pause: predict before you look

**Do the "Predict first" cell of notebook `03_labelling` before turning the page.** Commit to a number for each:

1. On 5-minute bars with one fixed $\tau$ for the month, how does a day's share of 0 labels change with its volatility? And on dollar bars?
2. Barriers at $+2\sigma$ and $-1\sigma$ on real bars. Will the profit-take share differ from the random-walk benchmark (3.1d), and by how many points?
3. Flip the sign of every bar's return at random and label again. How far would you expect the shares to move?
4. A random forest is trained on simple bar features to filter CUSUM breakouts. How much does precision improve?

**Set-up,** as in notebook `03_labelling`: 6,000 dollar bars; $\sigma$ an EWM standard deviation of bar returns, span 100; events from a CUSUM filter at $1.5\sigma$, which also gives each event a side (the direction of the breakout); vertical barrier after 20 bars.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 25 of 37</div>

## Result 1: a fixed threshold labels the regime

![Share of labels equal to 0 on each day against that day's volatility. On 5-minute bars a fixed threshold falls steeply with volatility and a scaled one is flat. On dollar bars neither shows a clear trend](../html/img/ch03-fixed-horizon.svg)

*Measured:* fixed-horizon labels with $\tau$ equal to one bar's volatility: the month's median (fixed) or the current estimate (scaled). Each dot is a day.

| Bars, horizon | $\tau$ | Zeros by day | Rank correlation with the day's volatility |
|---|---|---|---|
| 5-minute, 12 bars | fixed | 3% to 55% | **−0.84** |
| 5-minute, 12 bars | scaled | 20% to 44% | −0.18 |
| Dollar, 20 bars | fixed | 0% to 40% | −0.14 |
| Dollar, 20 bars | scaled | 3% to 72% | +0.15 |

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 26 of 37</div>

## Reading Result 1

**On time bars, a fixed threshold is a volatility gauge.** The calmer the day, the more zeros. A classifier can score well on these labels by recognising the *regime*, which is easy, instead of the *direction*, which is the point. Scaling $\tau$ removes most of the link and more than halves the spread between days.

**On dollar bars the link is already weak.** Sampling by value traded has done much of the work. So there are two separate remedies for flaw 1: scale the threshold, or change the clock.

**Do not over-read the dollar-bar range.** The extreme days (0%, 40% and 72%) are quiet ones with a few dozen bars at most; the 72% day has 18. Each label shares most of its 20-bar window with the next. A handful of independent observations can land anywhere.

One more caution: a month-wide median $\tau$ is itself look-ahead. It is fine for describing data, not for a backtest.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 27 of 37</div>

## Result 2: noise decides the label mix

*Measured* on 1,766 CUSUM events, **all treated as long**, so "profit-take" simply means the upper barrier. (Result 3 uses the breakout's direction.) The one bar whose return spans the missing day is left out of the volatility, the events and the labels (Chapter 2, Result 3). The **placebo** flips the sign of every bar return at random, then recomputes volatility, events and labels, 200 times. It keeps the size and order of the moves and destroys any direction.

| Barriers $(\pi, \varsigma)$ | profit-take | stop-loss | expiry | (3.1b) | (3.1d) | Placebo profit-take |
|---|---|---|---|---|---|---|
| (1, 1) | 51.0% | 49.0% | 0.0% | 50% | 50% | 50.0 ± 1.2% |
| (2, 1) | 39.5% | 60.2% | 0.3% | 33% | 38% | 37.8 ± 1.4% |
| (1, 2) | 62.7% | 36.9% | 0.4% | 67% | 62% | 61.8 ± 1.4% |
| (2, 2) | 50.2% | 47.1% | 2.7% | 50% | 50% | 48.4 ± 1.8% |
| (3, 3) | 43.3% | 39.2% | 17.5% | – | – | 40.6 ± 2.2% |
| (4.5, 4.5) | 27.5% | 25.0% | 47.5% | – | – | 25.7 ± 2.1% |

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 28 of 37</div>

## Real tape against 200 placebo tapes

Barriers at $+2\sigma$ and $-1\sigma$. Each grey count is one sign-flipped tape.

![Histogram of the profit-take share for barriers two and one over 200 placebo tapes. The real tape and the overshoot formula fall inside it; the uncorrected formula falls outside](../html/img/ch03-placebo.svg)

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 29 of 37</div>

## Reading Result 2

**No detectable drift.** Every measured share is within 1.5 placebo standard deviations of the placebo mean, even though the price rose strongly that month. Compared with the uncorrected (3.1b), the (2, 1) row looks like a 6-point edge. Almost 5 of those points are overshoot.

**With $1\sigma$ barriers the expiry is decoration.** The median event lasts 2 bars, and fewer than 1 in 1,000 reach bar 20. At $4.5\sigma$, as the $\sqrt{h}$ rule suggests, about half do.

**Formulas (3.1b) and (3.1d) ignore the expiry**, so they do not apply to the last two rows. The placebo still does, which is why it is the better tool.

**Lesson:** report a noise benchmark next to every label distribution. "62% of our trades hit the profit target" means nothing until you know that sign-flipped data scores the same.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 30 of 37</div>

## Result 3: meta-labelling on real data

![Precision of bets taken against the secondary model's threshold, for six random seeds, with a band from shuffled labels. The lines sit inside the band at low thresholds and near or above its top at high ones](../html/img/ch03-meta.svg)

*Measured:* the primary bets in the direction of each CUSUM breakout. Of 1,657 bets with complete features, **51.8%** made money, 1.5 standard errors above a coin flip. The secondary is a random forest on simple bar features, scored with purged 5-fold cross-validation (five blocks in time order; training labels that overlap the test block are removed, Chapter 7).

| Six random seeds | Bets taken | Precision | Shuffled labels, 5th to 95th percentile |
|---|---|---|---|
| no filter | 100% | 51.8% | |
| threshold 0.50 | 55% to 57% | 52.0% to 53.7% | 49.6% to 54.1% |
| threshold 0.55 | 7% to 8% | 57.6% to 62.4% | 42.1% to 58.0% |
| threshold 0.56 | 3% to 5% | 58.6% to 64.8% | 42.0% to 60.3% |

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 31 of 37</div>

## Reading Result 3

**Two fair tests, two answers.**

| Test against 100 shuffles of the labels | Real | Shuffled |
|---|---|---|
| AUC: chance that a random winner is ranked above a random loser | 0.519 to 0.526 | 0.499 ± 0.017 |
| Best precision gain over *all* thresholds, median seed | about 9 points | as large in 1 of 100 |

Over all bets, the ranking is little better than luck: about 1.3 standard deviations. Among the few most confident bets, the gain is larger than luck usually gives, and the second test already allows for having looked at thirteen thresholds.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 32 of 37</div>

## Does the lead survive?

The gain rests on 54 to 132 bets, in one month of one coin. The six seeds share those bets, so they are not six pieces of evidence. And we re-ran this analysis several times while fixing it, which no test above accounts for.

So change one thing that should not matter to a real effect: **the barrier width.** Notebook `03_labelling` sets barriers at $\sigma\sqrt{20}$, matched to the 20-bar expiry, and repeats the exercise.

| Barriers | AUC | Best precision gain | Shuffled or shifted labels that match the gain |
|---|---|---|---|
| $1\sigma$ (Result 3) | 0.519 to 0.526 | about 9 points | 1 of 100 |
| $\sigma\sqrt{20} \approx 4.5\sigma$ | 0.512 | 3.7 points | **15 of 40** |

**It does not survive.** A promising number on one set-up, gone on the next, is what luck looks like. A small edge could still hide here: this many bets cannot rule one out.

> Had we stopped at the first table, we would have reported a discovery.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 33 of 37</div>

## Result 3 in money

**A win rate is not a profit.** For the primary alone, the average win was 61 basis points and the average loss 63, so the mean bet earned 1.3 basis points before costs, with a standard error of 1.6. A taker fee of 5 basis points on each side is far larger.

> **The missing day again.** With that single bar left in, the same calculation says the mean bet *loses* 1.7 basis points. One bad row changed the sign of the answer.

Notebook `03x_bars_and_labels` asks the same question over 31 symbol-months.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 34 of 37</div>

## Common mistakes

| Mistake | What goes wrong | Fix |
|---|---|---|
| Volatility from the whole sample, or a centred window | Every threshold knows the future | EWM or trailing windows only; check that changing the future leaves the past unchanged |
| Barriers updated during the event | The label uses volatility measured after entry | Fix barriers at $t_{i,0}$ |
| Ignoring the end time $t_{i,1}$ | Overlapping labels leak across train and test | Keep $t_{i,1}$; use it in Chapters 4 and 7 |
| No noise benchmark | Geometry mistaken for skill | Report (3.1d), or a sign-flip placebo, beside every label mix |
| Asymmetric barriers without a side | "Target" and "stop" have no meaning | Equal barriers until a side is known |
| Tight barriers with a long expiry | Vertical barrier never binds; labels describe one-bar noise | Scale barriers with $\sqrt{h}$ |
| Judging a meta-model by accuracy or F1 alone | A score up, money down | Evaluate profit after costs |
| Precision lifts on a handful of bets | Noise reported as edge | Give the number of bets and a standard error |
| Expecting the filter to create information | Neither side nor features predict the outcome | Test the primary; compare the filter with shuffled labels |

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 35 of 37</div>

## Test yourself

1. Write the fixed-horizon label of a bar whose 20-bar return is +0.3%, with $\tau = 0.5\%$. Name the flaw the example shows if volatility doubles next week.
2. Why must the horizontal barriers use $\sigma_{t_{i,0}}$, and not $\sigma$ at the moment of touch?
3. Barriers at $+3\sigma$ and $-1\sigma$, price a random walk. What share of events hit the profit-take first, and after how long on average, in continuous time? And with one step per bar?
4. You use 30-bar expiry and want all three barriers to matter. Roughly how wide should symmetric barriers be?
5. A primary model has 45% precision. A meta-model keeps 30% of its bets with 55% precision. What is the meta-model's recall?
6. The primary model's side is a coin flip. When can meta-labelling still raise precision?
7. Analysts' calls are stored in a spreadsheet that they update when a call is closed. What goes wrong if you build quantamental features from it?

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 36 of 37</div>

## Answers

1. $|0.3\%| \le 0.5\%$, so label **0**. If volatility doubles, the same $\tau$ marks far fewer bars as 0: flaw 1, one threshold for all regimes.
2. The barriers must be known when the trade opens. $\sigma$ at the touch uses data from after entry, which is look-ahead, and it makes the barriers move during the trade.
3. Continuous: $b/(a+b) = 1/4$, so **25%**, after $a\,b = 3$ bars. One step per bar, from (3.1d): about **31%**, after about 5.7 bars.
4. About $\sigma\sqrt{30} \approx 5.5\sigma$, so that (3.1c) gives roughly 30 bars.
5. Per 100 primary bets: 45 winners. The meta-model keeps 30 bets, of which $0.55 \times 30 = 16.5$ win. Recall $= 16.5 / 45 \approx$ **37%**.
6. Only if the features help predict the outcome *given the side*. If they forecast direction, the secondary can keep the bets where the coin agrees with the forecast. If they carry no information, precision stays at the base rate.
7. The sheet is not point in time: closing notes, revised targets or the outcome itself can enter the features, so the model "predicts" results it was told. Keep an append-only log of each call as made.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 37 of 37</div>

## Further reading

- **Joubert (2022)**, ["Meta-labeling: theory and framework"](https://doi.org/10.3905/jfds.2022.1.098), *Journal of Financial Data Science*: a careful treatment of what meta-labelling can and cannot improve.
- **Meyer, Joubert and Alfeus (2022)**, ["Meta-labeling architecture"](https://doi.org/10.3905/jfds.2022.1.108), *Journal of Financial Data Science*: ways to arrange primary and secondary models.
- **Thumm, Barucca and Joubert (2022)**, ["Ensemble meta-labeling"](https://doi.org/10.3905/jfds.2022.1.114), *Journal of Financial Data Science*: combining several secondary models.
- The gambler's-ruin results (3.1b) and (3.1c) are in any first course on random walks and martingales, under "optional stopping".

**In this repo:** notebook `03_labelling` builds the labels and the meta-model step by step, with a `✏️ Your turn` triple barrier to write yourself. Notebook `03x_bars_and_labels` tests the ideas over 31 symbol-months.

**Where the ideas go next:** Chapter 4 weights labels by how much they overlap, using the end times $t_{i,1}$. Chapter 7 purges them from cross-validation. Chapter 10 turns the meta-model's probability into a bet size.

---

<div class="kicker">Ch. 3 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 3)

**Selected AFML Chapter 3 Exercises:**
- **Ex 3.1–3.3:** Run CUSUM + daily-vol triple barriers (`ptSl=[1,1]`), apply `dropLabels` (Snippet 3.8), and test labelling vertical-barrier touches as `0` vs. `sign(ret)`.
- **Ex 3.4 & 3.5:** Pair a trend-following MA primary (`ptSl=[1,2]`) and a Bollinger mean-reversion primary (`ptSl=[0,2]`) with a random-forest meta-labeller and compare precision, recall, and $F_1$ before vs. after.

**Action loop:** run `03_labelling` and `03x_bars_and_labels` → implement `triple_barrier` and `edge`.

- **YouTube:** [Meta-Labeling (2026)](https://youtu.be/XkchUyk6eOI)
- **Slides:** [ORIE 5256 Lecture 3/10: Data Analysis](https://ssrn.com/abstract=3257419)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch02-financial-data-structures.html">← Ch. 2</a> · <b>Chapter 3 of 22</b> · <a href="ch04-sample-weights.html">Ch. 4 →</a></div>
