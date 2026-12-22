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
<div class="kicker">Chapter 3 · 1 of 23</div>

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
<div class="kicker">Chapter 3 · 2 of 23</div>

## The fixed-time horizon method (§3.2)

Most published work labels each bar by its return over a fixed horizon $h$, with a dead zone of width $\tau$:

$$y_i = \begin{cases} -1 & r_{i,h} < -\tau \\ \phantom{-}0 & |r_{i,h}| \le \tau \\ \phantom{-}1 & r_{i,h} > \tau \end{cases}$$

It is simple and it is everywhere. It has three flaws.

| Flaw | Why it hurts |
|---|---|
| **1. One threshold for all regimes** | $\tau$ stays fixed while volatility changes. In quiet periods most labels are 0; in busy ones almost none are |
| **2. Usually built on time bars** | Time bars carry the fat tails and changing variance of Chapter 2 straight into the labels |
| **3. Ignores the path** | A trade that fell 10% before ending up 1% gets label +1. No real trader would have survived to collect it |

The third flaw is the deepest. A strategy is judged on what happens *during* the trade: stop-losses, margin calls, risk limits. A label that looks only at the end point describes a trade nobody could hold.

**Result 1** at the end of the chapter shows flaw 1 on our data: with one fixed $\tau$, the share of 0 labels swings from none to 40% of a day's bars.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 3 of 23</div>

## Dynamic thresholds (§3.3)

The fix for flaw 1 is to measure moves in units of **recent volatility**. A common estimate is the exponentially weighted standard deviation of past returns. With $\lambda = 2/(\text{span}+1)$, the weighted mean and variance update as each return arrives:

$$\mu_t = (1-\lambda)\,\mu_{t-1} + \lambda\,r_t, \qquad \sigma_t^2 = (1-\lambda)\big(\sigma_{t-1}^2 + \lambda\,(r_t - \mu_{t-1})^2\big)$$

Then a threshold of $k\,\sigma_t$ means "$k$ typical moves", in a quiet week and a wild one alike.

```python
import numpy as np
import pandas as pd

r = pd.Series([0.010, -0.012, 0.008, -0.011, 0.030, -0.025])
vol = r.ewm(span=3).std()
assert np.isnan(vol.iloc[0])                # one return gives no spread yet

shocked = r.copy()
shocked.iloc[-1] = 0.5                       # change only the last return...
assert np.allclose(shocked.ewm(span=3).std().iloc[:-1], vol.iloc[:-1], equal_nan=True)  # past unchanged
```

The second assert is the property that matters: $\sigma_t$ uses returns up to $t$ only. A rolling window centred on $t$, or a volatility from the whole sample, would put the future into every threshold.

**Which returns?** The book uses daily returns. This repo uses bar-to-bar returns. Either works, but the unit sets the scale of everything that follows: a $1\sigma$ barrier on bar returns is one *bar's* typical move, as Result 2 shows.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 4 of 23</div>

## The triple-barrier method (§3.4)

Label each event by **which of three barriers its price path touches first**:

| Barrier | Where | Label if touched first |
|---|---|---|
| Upper (profit-take) | $r_{i,j} \ge \pi\,\sigma_{t_{i,0}}$ | $+1$ |
| Lower (stop-loss) | $r_{i,j} \le -\varsigma\,\sigma_{t_{i,0}}$ | $-1$ |
| Vertical (expiry) | $j = h$ bars, or a clock time | $\text{sign}(r_{i,h})$, or 0 if you prefer |

The horizontal barriers are set in units of the volatility **at the start of the event**, $\sigma_{t_{i,0}}$, and stay fixed for the event's life. The vertical barrier limits how long a position may be held.

Each event now also has an **end time** $t_{i,1}$: the moment of first touch. The label depends on everything between $t_{i,0}$ and $t_{i,1}$. That interval is what Chapter 4 uses to measure overlap between labels, and what Chapter 7 purges from cross-validation.

Write a configuration as $[\text{upper}, \text{lower}, \text{vertical}]$, with 1 for "on". Three are common:

- $[1,1,1]$: the standard set-up. Take profit, stop out, or give up after $h$.
- $[0,1,1]$: no profit target, so exit on the stop or at expiry: a trend follower's rule.
- $[1,1,0]$: no time limit, so wait for either barrier. Holding periods can become very long.

The other five are rarely useful. $[0,0,1]$ is the fixed-horizon method again, without the dead zone.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 5 of 23</div>

## Triple barriers, worked through

One event at bar 0, price 100, $\sigma = 2\%$, vertical barrier after 5 bars:

| bar $j$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| price | 100 | 101 | 99.5 | 102.5 | 101 | 97.5 |
| return $r_{0,j}$ | 0 | +1.0% | −0.5% | **+2.5%** | +1.0% | −2.5% |

With barriers at $\pm 2\%$, bar 3 touches the upper barrier first: label $+1$, end time bar 3. The fall at bar 5 never happens as far as this trade is concerned: the position is already closed.

Change the barriers and the same path gets a different label:

| Barriers | First touch | Label |
|---|---|---|
| $\pm 2\%$ | +2.5% at bar 3 | $+1$ |
| $+4\%$, $-2\%$ | −2.5% at bar 5 | $-1$ |
| $\pm 6\%$ | none: expiry at bar 5 | sign(−2.5%) $= -1$ |

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 6 of 23</div>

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
<div class="kicker">Chapter 3 · 7 of 23</div>

## The geometry behind the labels

Before trusting a label distribution, ask what **pure noise** would give. Let price follow a random walk with per-bar volatility $\sigma$, an upper barrier $a\sigma$ above and a lower barrier $b\sigma$ below. The walk $X_t$ has mean zero at every step, so by the **optional stopping theorem** its expected value when it stops is still zero:

$$\begin{aligned}
\mathbb{E}[X_\tau] &= a\,\mathbb{P}[\text{up first}] - b\,\big(1 - \mathbb{P}[\text{up first}]\big) = 0 &&(3.1\text{a})\\
\Rightarrow\quad \mathbb{P}[\text{up first}] &= \frac{b}{a+b} &&(3.1\text{b})
\end{aligned}$$

$X_t^2 - t$ is also a martingale (in units of $\sigma^2$), which gives the expected time to the first touch:

$$\mathbb{E}[\tau] = \mathbb{E}[X_\tau^2] = a^2\,\frac{b}{a+b} + b^2\,\frac{a}{a+b} = a\,b \quad\text{bars} \qquad (3.1\text{c})$$

**Read the results.** Symmetric barriers give 50/50 labels from noise alone. A profit-take twice as far as the stop gives only one win in three, and that says nothing about skill. And with barriers $1\sigma$ away, the first touch comes after about **one bar**: a vertical barrier 20 bars away will almost never be reached.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 8 of 23</div>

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
assert abs(first.mean() * step**2 / (a * b) - 1) < 0.15  # time to touch close to a*b
```

The simulation gives about 34% upper touches against the 33.3% of (3.1b), and a mean time about 10% above $a\,b$. Both gaps come from the discrete steps: a walk that crosses a barrier overshoots it a little, which (3.1b) and (3.1c) ignore. With daily or bar data, steps are coarse and the overshoot is larger, which is one reason the measured shares in Result 2 differ from the formula by a few points.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 9 of 23</div>

## Choosing the barriers

The geometry gives practical rules.

**Match the barriers to the horizon.** Over $h$ bars a random walk moves about $\sigma\sqrt{h}$. For the vertical barrier to matter, the horizontal ones should be of that order. With $h = 20$ bars: about $4.5\sigma$. Equation (3.1c) then puts the typical first touch near $4.5^2 \approx 20$ bars, so all three barriers come into play.

| Barriers (in $\sigma$ of one bar) | First touch, from (3.1c) | Vertical barrier at 20 bars |
|---|---|---|
| $1 \times 1$ | about 1 bar | almost never reached |
| $2 \times 2$ | about 4 bars | rarely |
| $4.5 \times 4.5$ | about 20 bars | a real exit |

**Asymmetric barriers change the base rate.** With $\pi = 2$, $\varsigma = 1$, expect about 33% wins from noise. A model scored by accuracy against such labels can reach 67% by always predicting −1.

**Barriers set the trade you study.** Tight barriers give many short, nearly independent labels. Wide ones give fewer, longer labels that overlap. Neither is "right"; choose the trade you would actually run, then fix it **before** looking at the results (Chapter 11).

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 10 of 23</div>

## Learning side and size (§3.5)

So far a label answers one question: up or down? In practice a trading decision has two parts:

| Part | Question | Example source |
|---|---|---|
| **Side** | Long or short? | A model, a rule, a fundamental view |
| **Size** | How much, including zero? | Confidence that the side is right |

If the side is already known, the triple barrier changes in two ways.

1. **Returns are measured in the bet's direction**: $r_{i,j}\,s_i$, where $s_i = \pm 1$ is the side. A short that falls is a profit.
2. **Barriers can be asymmetric on purpose**: profit-take and stop-loss now mean something definite, because we know which way the trade runs.

And the label becomes binary: $y_i = 1$ if the bet made money ($r_{i,t_{i,1}}\,s_i > 0$), else 0. The model no longer chooses a direction. It learns **when the direction it is given is worth acting on**.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 11 of 23</div>

## Meta-labelling (§3.6)

Split the work between two models:

- The **primary model** picks the side. It should catch most opportunities (**high recall**), accepting many false alarms.
- The **secondary model**, trained on meta-labels, decides whether to act on each primary signal. Its job is to remove false alarms (**raise precision**).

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
<div class="kicker">Chapter 3 · 12 of 23</div>

## Precision, recall and F1, worked through

A primary model fires 1,000 times; 520 of the bets make money. A secondary model passes 400 of them, of which 240 made money.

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

Precision rose from 52% to 60%, but $F_1$ **fell**: the filter threw away more than half the winners. Whether that is a good trade depends on what you do next.

- **Same size per bet:** profit per bet rises; total profit may fall, because there are fewer bets.
- **Risk-limited book:** if capital is the constraint, not ideas, fewer and better bets win.
- **Costs:** each bet you skip also saves its trading cost, which favours precision.

So judge a meta-model by the money it makes after costs (Chapters 14–15), not by any single score. And beware the trap on the next line.

> **Precision on few bets is noisy.** If 7% of 1,600 bets are kept, about 110 remain, and a 50% coin has a standard error of $\sqrt{0.25/110} \approx 4.8$ percentage points. A "precision lift" smaller than about 10 points on so few bets is within noise.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 13 of 23</div>

## How to use meta-labelling (§3.7)

Why split one model into two? The chapter gives several reasons. Here they are, with the caution each needs.

| Benefit | Why | Caution |
|---|---|---|
| **The side can be explained** | The primary can be a simple rule, an economic theory or a human view | The secondary is still a black box deciding size |
| **Less overfitting** | ML decides only *how much*, so a wrong model sizes down instead of reversing the trade | Less is not none: the secondary can still learn noise |
| **More flexible structure** | Separate secondary models for longs and shorts, or per regime | More models, more trials to count (Chapter 11) |
| **Focus on what matters** | Sizing errors are often costlier than direction errors | Needs a decent primary: no filter rescues a side with no edge |

The last caution is the important one. A meta-model can only remove bad bets that it can *recognise* from its features. If the features hold no information about which bets win, precision stays at the base rate, whatever the model. Result 3 is exactly that case.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 14 of 23</div>

## The quantamental way (§3.8)

Many firms combine discretionary judgement ("fundamental") with quantitative methods. Meta-labelling gives a clean way to do it:

1. **People choose the side.** Analysts or portfolio managers make their calls as usual.
2. **Record every call** with its time, direction and the barriers that define success.
3. **Label each call** with the triple barrier: did it make money before its stop or expiry?
4. **Train a secondary model** on features available *at the time of the call*: market conditions, the analyst's recent record, crowding, volatility.
5. **Size each new call** by the secondary model's probability.

The model never overrides the human's direction; it only decides how much conviction the data supports. This uses the people's knowledge and the model's discipline, and it is easy to explain to both.

Two cautions. The record of calls must be **point in time** (Chapter 2): an analyst's notes edited after the fact will leak the outcome into the features. And a few hundred calls is a small sample: purge and embargo the cross-validation (Chapter 7), and expect wide error bars.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 15 of 23</div>

## Dropping unnecessary labels (§3.9)

Classifiers learn poorly from classes that are very rare. With 3 examples of a class among 100, a model can ignore it and lose almost nothing on accuracy, yet the rare class may be the costly one. The book's remedy is blunt: drop classes below a minimum share and relabel or discard their events.

```python
import pandas as pd

from afml import labeling

labels = pd.DataFrame({"label": [1] * 60 + [-1] * 37 + [0] * 3})
kept = labeling.drop_rare_labels(labels, min_share=0.05)
assert sorted(kept["label"].unique()) == [-1, 1]
assert len(kept) == 97
```

Our triple-barrier labels hit this case. Of 1,707 events, only 4 end at the vertical barrier (Result 2). Any class built from those, such as "label 0 at expiry", would be far too rare to learn.

Dropping is not the only option. You can also **merge** a rare class into a neighbour, **reweight** classes (`class_weight="balanced"` in scikit-learn), or **redesign the barriers** so the class is not rare. That last option is often the honest one: a class that almost never happens may come from a set-up you did not intend.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 16 of 23</div>

## Pause: predict before you look

Commit to a number for each, then read on.

1. With one fixed $\tau$ for the whole month, what share of a day's bars get label 0, on the quietest and on the busiest day?
2. Barriers at $\pm 1\sigma$ of one bar, expiry after 20 bars. What share of events ends at the expiry?
3. With $\pi = 2$, $\varsigma = 1$, what share of events hits the profit-take first?
4. A random forest is trained on simple bar features to filter CUSUM breakouts. How much does precision improve?

**Set-up,** as in notebook `03_labelling`: 6,000 dollar bars; $\sigma$ an EWM standard deviation of bar returns, span 100; events from a CUSUM filter at $1.5\sigma$, which also gives each event a side (the direction of the breakout); vertical barrier after 20 bars.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 17 of 23</div>

## Result 1: a fixed threshold labels the regime

![Share of fixed-horizon labels equal to 0, by day, October 2022. It ranges from zero to 40 percent](../html/img/ch03-fixed-horizon.svg)

*Measured:* fixed-horizon labels over 20 bars, with $\tau$ set to the median bar volatility for the whole month. Over the month 16% of labels are 0. By day, the share of zeros runs **from 0% to 40%**.

On a quiet day a large share of bars is "nothing happened". On a wild day nearly every bar is +1 or −1. A classifier trained on these labels can score well by recognising the **regime**, which is easy, instead of the **direction**, which is the point. Scaling $\tau$ by $\sigma_t$ removes most of this, which is why every later method in the chapter is volatility-scaled.

Two qualifications. Days with few bars give noisy shares, so read the pattern, not each bar. And a month-wide $\tau$ is itself look-ahead: in a backtest it would have to come from past data.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 18 of 23</div>

## Result 2: noise decides most of the label mix

*Measured* on 1,707 CUSUM events, with the random-walk prediction from (3.1b):

| Barriers $(\pi, \varsigma)$ | profit-take | stop-loss | expiry | Noise predicts profit-take |
|---|---|---|---|---|
| (1, 1) | 50.4% | 49.4% | **0.2%** | 50% |
| (2, 1) | 38.7% | 60.6% | 0.8% | 33% |
| (1, 2) | 62.4% | 36.8% | 0.8% | 67% |
| (2, 2) | 49.7% | 47.0% | 3.3% | 50% |

With $1\sigma$ barriers, the median event lasts **2 bars** and only 4 of 1,707 reach the 20-bar expiry, just as (3.1c) predicted. The vertical barrier is decoration in this set-up.

The label shares sit within a few points of the coin-flip geometry. The gaps for (2, 1) and (1, 2) are in the direction of a small *momentum* effect after a breakout, but they are also what discrete steps and overshoot do to (3.1b). Separating the two would need a test against shuffled paths, not a reading of this table.

**Lesson:** report the noise benchmark next to every label distribution. "62% of our trades hit the profit target" is meaningless until you know that a random walk scores 67% with the same barriers.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 19 of 23</div>

## Result 3: meta-labelling on real data

![Precision of bets taken as the meta-model threshold rises, against the primary model's base rate, with the share of bets taken falling](../html/img/ch03-meta.svg)

*Measured:* the primary model bets in the direction of each CUSUM breakout. Of 1,598 bets with complete features, **51.8%** made money. That is 1.4 standard errors above a coin flip, so it is not evidence of an edge.

A random forest on simple bar features, scored out of sample with purged 5-fold cross-validation:

| Threshold | Bets taken | Precision | |
|---|---|---|---|
| none (primary) | 100% | 51.8% | $F_1 = 0.682$ |
| 0.50 | 57% | 52.8% | $F_1 = 0.552$ |
| 0.55 | 7% | 57.6% | about 118 bets: within noise |

**Here meta-labelling adds nothing distinguishable from luck**: the primary has no edge, and the features cannot tell good breakouts from bad. It needs informative features (Chapters 5, 8, 17–19). Notebook `03x_bars_and_labels` finds the same over 31 symbol-months.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 20 of 23</div>

## Common mistakes

| Mistake | What goes wrong | Fix |
|---|---|---|
| Volatility from the whole sample, or a centred window | Every threshold knows the future | EWM or trailing windows only; check that changing the future leaves the past unchanged |
| Barriers updated during the event | The label uses volatility measured after entry | Fix barriers at $t_{i,0}$ |
| Ignoring the end time $t_{i,1}$ | Overlapping labels leak across train and test | Keep $t_{i,1}$; use it in Chapters 4 and 7 |
| No noise benchmark | Geometry mistaken for skill | Report $b/(a+b)$ beside every label mix |
| Tight barriers with a long expiry | Vertical barrier never binds; labels describe one-bar noise | Scale barriers with $\sqrt{h}$ |
| Judging a meta-model by accuracy or F1 alone | A score up, money down | Evaluate profit after costs |
| Precision lifts on a handful of bets | Noise reported as edge | Give the number of bets and a standard error |
| Meta-labelling a primary with no edge | Nothing to filter | Test the primary first |

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 21 of 23</div>

## Test yourself

1. Write the fixed-horizon label of a bar whose 20-bar return is +0.3%, with $\tau = 0.5\%$. Name the flaw the example shows if volatility doubles next week.
2. Why must the horizontal barriers use $\sigma_{t_{i,0}}$, and not $\sigma$ at the moment of touch?
3. Barriers at $+3\sigma$ and $-1\sigma$, price a random walk. What share of events hit the profit-take first, and after how many bars on average?
4. You use 30-bar expiry and want all three barriers to matter. Roughly how wide should symmetric barriers be?
5. A primary model has 45% precision. A meta-model keeps 30% of its bets with 55% precision. What is the meta-model's recall?
6. Why can't meta-labelling make a profitable strategy out of a primary model whose side is random?
7. Analysts' calls are stored in a spreadsheet that they update when a call is closed. What goes wrong if you build quantamental features from it?

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 22 of 23</div>

## Answers

1. $|0.3\%| \le 0.5\%$, so label **0**. If volatility doubles, the same $\tau$ marks far fewer bars as 0: flaw 1, one threshold for all regimes.
2. The barriers must be known when the trade opens. $\sigma$ at the touch uses data from after entry, which is look-ahead, and it makes the barriers move during the trade.
3. $b/(a+b) = 1/4$, so **25%**; expected time $a\,b = 3$ bars.
4. About $\sigma\sqrt{30} \approx 5.5\sigma$, so that (3.1c) gives roughly 30 bars.
5. Per 100 primary bets: 45 winners. The meta-model keeps 30 bets, of which $0.55 \times 30 = 16.5$ win. Recall $= 16.5 / 45 \approx$ **37%**.
6. If the side is random, wins and losses do not depend on anything the features can see, so no filter can select the winners. Precision stays at the base rate (Result 3).
7. The sheet is not point in time: closing notes, revised targets or the outcome itself can enter the features, so the model "predicts" results it was told. Keep an append-only log of each call as made.

---

<!-- _class: text -->
<div class="kicker">Chapter 3 · 23 of 23</div>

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
