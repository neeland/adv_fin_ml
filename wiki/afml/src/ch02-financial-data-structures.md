---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 2 · Financial Data Structures"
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
<div class="kicker">Part 1 · Data Analysis · Chapter 2 Summary · Audible PDF pp. 13-25</div>

# Ch. 2 · Financial Data Structures

Replace arbitrary clock-time slices with activity/information clocks, handle multi-product rolls cleanly via the ETF trick, and sample structural events with CUSUM.

<div class="tiles">
  <div class="tile"><b>4</b><span>data categories (§2.2)</span></div>
  <div class="tile"><b>6</b><span>bar families (§2.3)</span></div>
  <div class="tile"><b>5</b><span>chapter exercises</span></div>
</div>

<div class="note">Sections: §2.1–2.5 · Snippets 2.1–2.4 · Notebooks: <code>01_data</code> · <code>02a_bars</code> · <code>02b_event_sampling</code> ✅</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch01-financial-ml.html">← Ch. 1</a> · <b>Chapter 2 of 22</b> · <a href="ch03-labeling.html">Ch. 3 →</a></div>

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 1 of 47</div>

## What this chapter teaches

A model never sees the market. It sees a table that somebody built from the market, and every choice in building that table changes what the model can learn. This chapter covers four of those choices, in the order you meet them:

| Question | Section | What you will be able to do |
|---|---|---|
| **What kind of data is this**, and when was it really known? | §2.2 | Join slow data to fast data without looking ahead |
| **How do I turn trades into rows?** | §2.3 | Build time, tick, volume, dollar, imbalance and run bars, and say why they differ |
| **How do I handle several instruments, or one that expires?** | §2.4 | Turn a futures roll or a spread into one honest price series |
| **Which rows deserve a prediction?** | §2.5 | Pick events with a CUSUM filter instead of using every bar |

**Notation.** Trade $t$ has price $p_t$, size $v_t$ and aggressor side $b_t \in \{-1, +1\}$ (+1 when the buyer crossed the spread). Log return: $r_t = \ln(p_t / p_{t-1})$. $\mathbb{E}_0[\cdot]$ is an expectation formed when a bar opens.

**Data.** Every number marked *measured* comes from 9,662,943 trade records in DOGE/USDT perpetual futures, October 2022: three quiet weeks, then a doubling in price. The exchange has already merged the fills of one order at one price into one record (36 million fills in all). 29 October is missing from the file.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 2 of 47</div>

## Four kinds of data, four ways to be fooled (§2.2)

| Type | Examples | The trap |
|---|---|---|
| **Fundamental** | Accounts, macro releases | Stamped with the period it *describes*, not the day it was *published*; later restated |
| **Market** | Trades, quotes, order books | Huge and messy: tied timestamps, gaps, bad prints |
| **Analytics** | Ratings, analyst estimates, vendor scores | Someone else's model: its method, biases and changes are hidden from you |
| **Alternative** | Satellite images, web traffic, card spending | Short history, costly, privacy limits, hard to link to a security |

**Filled-in history** is a quieter trap: a vendor adds a value that was missing at the time, and the table does not say so. A backtest then sees a completeness nobody had.

Data that is cheap, clean and easy to use has usually been used already. The work of cleaning a messy or unfamiliar source is part of the edge, which is why alternative data attracts so much effort.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 3 of 47</div>

## Three dates, not one

A quarterly profit figure has a *period end* (31 March), a *release date* (say 10 May) and possibly a *revision date* (August). A backtest that uses the figure from 31 March trades on news nobody had for 40 days. One that uses the August value on 10 May trades on a number that did not exist yet.

![Timeline of one earnings figure. It describes the quarter ending 31 March, is released on 10 May and revised in August. A trade on 15 April may use only the previous figure](../html/img/ch02-dates.svg)

> **Rule.** Store every value with the time at which *you could have known it*, and join on that time only. Data kept this way is called **point in time**.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 4 of 47</div>

## Joining slow data to fast data without look-ahead

An **as-of join** gives each row the latest value *already published*. The key is `release`, never `period_end`:

```python
import pandas as pd

earnings = pd.DataFrame({
    "period_end": pd.to_datetime(["2024-12-31", "2025-03-31"]),
    "release":    pd.to_datetime(["2025-02-14", "2025-05-10"]),
    "eps":        [1.10, 0.70],
})
days = pd.DataFrame({"day": pd.to_datetime(["2025-02-13", "2025-04-15", "2025-05-12"])})

right = pd.merge_asof(days, earnings, left_on="day", right_on="release")
wrong = pd.merge_asof(days, earnings, left_on="day", right_on="period_end")

assert right["eps"].isna().tolist() == [True, False, False]  # 13 Feb: nothing published yet
assert right["eps"].tolist()[1:] == [1.10, 0.70]
assert wrong["eps"].tolist() == [1.10, 0.70, 0.70]           # 15 Apr already "knows" May's news
```

On 15 April the wrong join already holds the weak 0.70 that the market learned on 10 May. A model trained on it will appear to predict the fall.

**Same-day releases** need one more step. If results come out after the close, the first bar that may use them is the *next* session's. Use timestamps, not dates, and add the delay your own system would need.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 5 of 47</div>

## Market data: what a trade record holds

Each row of the tape is one aggressive order meeting resting orders at one price:

| time (10 Oct 2022) | price | size (DOGE) | dollars | side |
|---|---|---|---|---|
| 06:33:22.800 | 0.06199 | 56,160 | 3,481 | +1 |
| 06:33:22.852 | 0.06199 | 124,545 | 7,721 | −1 |
| 06:33:22.854 | 0.06200 | 5,487 | 340 | +1 |
| 06:33:28.317 | 0.06199 | 855 | 53 | −1 |
| 06:33:29.813 | 0.06199 | 9,268 | 575 | −1 |
| 06:33:29.813 | 0.06198 | 45,717 | 2,834 | −1 |

Three things to notice, because each breaks a naive program:

1. **Trades are irregular.** Two trades are 2 milliseconds apart; the next comes more than 5 seconds later. "The previous row" is not a fixed amount of time ago.
2. **Timestamps repeat.** The last two rows look like one sell order that used up the bids at 0.06199 and carried on at 0.06198. Split them across two bars and you get two bars with the same closing time.
3. **Sizes vary enormously.** Counting trades treats a \$53 trade and a \$7,721 trade as equal.

A futures exchange like this one publishes the true side. Many markets do not, and then it has to be estimated.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 6 of 47</div>

## The tick rule: guessing who was the aggressor

A trade above the last price was probably a buyer lifting the ask; one below, a seller hitting the bid. When the price has not changed, carry the last sign forward:

$$b_t = \begin{cases} \text{sign}(p_t - p_{t-1}) & p_t \ne p_{t-1} \\ b_{t-1} & p_t = p_{t-1} \end{cases}$$

**Worked example.** Start from $b = +1$:

| trade | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| price | 100.0 | 100.1 | 100.1 | 100.0 | 100.0 | 100.2 |
| change | | + | 0 | − | 0 | + |
| $b_t$ | +1 | +1 | +1 | −1 | −1 | +1 |

**How good is the guess?** Our data has the true side, so we can check. *Measured:* the rule is far more accurate when the price has just moved. (Notebook `01_data` asks you to predict its overall accuracy, then measure it.) It is weakest where it copies the past: unchanged prices are a small minority of trades but cause more than half of the errors.

**Why it matters.** Imbalance bars add up $b_t$ over thousands of trades. Errors that are independent mostly cancel, but a wrong sign carried through a run of unchanged prices repeats, and repeated errors add up.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 7 of 47</div>

## From trades to bars (§2.3)

Models need rows of comparable size. A **bar** summarises a block of consecutive trades: open, high, low, close, volume, and usually the **VWAP**, $\sum p_t v_t / \sum v_t$. Bar types differ in one thing only: **the rule that ends the block**.

| Bar | Ends when… | Clock |
|---|---|---|
| Time | a fixed interval has passed | the wall |
| Tick | $n$ trades have printed | activity |
| Volume | $\sum v_t \ge V$ units have traded | quantity |
| Dollar | $\sum p_t v_t \ge D$ dollars have traded | value |
| Imbalance | signed flow is further from zero than expected | one-sidedness, net |
| Run | one side's flow is larger than expected | one-sidedness, gross |

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 8 of 47</div>

## When does a bar become known?

**A bar exists only once it has closed.** Stamp it with the time of its *last* trade. Many data vendors stamp a time bar with its *opening* time. Use such a bar at its stamp and you trade on its close before it has happened: a look-ahead of one full bar.

There is a subtler version. Suppose a bar ends just *before* the trade that would exceed its limit. You learn that it ended only when that next trade arrives. The same goes for a time bar whose last trade came ten seconds before the interval ran out.

> **In live trading,** act from the moment the bar is *known* to be closed: the next trade, or the end of the interval. The last-trade stamp is right for ordering rows, and slightly early for acting on them.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 9 of 47</div>

## Why the wall clock is a poor ruler

Suppose returns are Gaussian *per unit of activity*, and that a time bar contains a random amount of activity $\tau$ (quiet nights, busy openings). Given $\tau$, the return is $r \mid \tau \sim \mathcal{N}(0, \sigma^2 \tau)$. Then, using $\mathbb{E}[z^4] = 3$ for a standard normal:

$$\mathbb{E}[r^2] = \sigma^2\,\mathbb{E}[\tau], \qquad \mathbb{E}[r^4] = 3\sigma^4\,\mathbb{E}[\tau^2]$$

$$\text{kurtosis} = \frac{\mathbb{E}[r^4]}{\mathbb{E}[r^2]^2} = 3\,\frac{\mathbb{E}[\tau^2]}{\mathbb{E}[\tau]^2} = 3\,\big(1 + \text{CV}_\tau^2\big), \qquad \text{CV}_\tau = \frac{\text{sd}(\tau)}{\mathbb{E}[\tau]}$$

**Read the result.** (It assumes a zero mean, and activity that is independent of the Gaussian draw.) If activity never varies, kurtosis is 3 and returns are normal. If activity varies as much as its own mean (CV = 1), kurtosis doubles to 6. *Fat tails can come from the ruler, not the market.* Activity also clusters, so the variance of time-bar returns clusters too.

This idea, that prices follow a random walk in *activity* time, goes back to Mandelbrot and Taylor (1967) and Clark (1973). It makes a testable prediction: **sample at equal activity, and returns should look closer to normal.** Result 2 tests it on real trades.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 10 of 47</div>

## Tick, volume and dollar bars

**Tick bars** close every $n$ trades. They follow activity, but a "trade" is not a stable unit. One order for 10,000 may print as one trade or as a hundred, depending on how it was split and how the exchange reports it. An auction can print a huge volume as a single tick.

**Volume bars** close every $V$ units. Order splitting no longer matters. But a unit changes in value: 1,000 DOGE at \$0.06 is \$60 of business, and at \$0.14 it is \$140. For shares, splits and buybacks change the unit itself.

**Dollar bars** close every $D$ dollars. Take $D$ = \$20 million, about our threshold for 48 bars a day on average:

| DOGE price | Units needed for one bar | Same trading value per bar? |
|---|---|---|
| \$0.06 | 333 million | yes |
| \$0.12 | 167 million | yes |

A volume bar set at 333 million units would hold \$20 million at the first price and \$40 million at the second. When price moves a lot, dollar bars keep the economic size of a row constant. That is why they are the usual default over long histories.

The argument is about *years*, in which price drifts. Over one wild month it can fail: here price and activity rose together, and dollar bars had the *least* steady daily count of the three (coefficient of variation 2.07, against 1.99 for tick and 1.74 for volume bars).

> **Choosing $D$.** Work backwards from the number of rows you want: $D = \text{total dollars} / \text{number of bars}$. In live use, take it from *past* turnover (say a 20-day average), because the total for the period is not known in advance.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 11 of 47</div>

## Building threshold bars: the detail that trips people up

Add up the dollars, and give each trade the bar number $\lfloor C_t / D \rfloor$, where $C_t$ is the running total. With $D = 1{,}000$:

| trade | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| dollars | 400 | 300 | 500 | 200 | 1,500 | 100 |
| running total $C_t$ | 400 | 700 | 1,200 | 1,400 | 2,900 | 3,000 |
| bar number | 0 | 0 | 1 | 1 | 2 | 3 |

**What to notice**

- **The crossing trade opens the next bar.** Trade 3 takes the total past 1,000, so it gets number 1. The other common convention closes the bar *with* the crossing trade and restarts the count at zero. Both are valid. They give different bars, so do not mix them.
- **One trade can be bigger than a bar.** Trade 5 is worth 1.5 bars. It still produces one bar: a trade cannot be cut in half.
- **The running total never resets**, so the leftover from one bar carries into the next, and the number of bars stays close to total ÷ $D$.
- **Trades in the same millisecond stay together**, or two bars could share a closing time.

You will write this yourself in notebook `02a_bars`, §5.2.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 12 of 47</div>

## Information-driven bars: sample when flow turns one-sided (§2.3.2)

Tick, volume and dollar bars ask *how much* traded. **Information-driven bars** ask whether the trading was more **one-sided** than expected. The reasoning: someone who knows something must trade in one direction, and cannot fully hide it.

Give each trade a signed weight $b_t w_t$, with $w_t = 1$ (tick), $v_t$ (volume) or $p_t v_t$ (dollar). The **imbalance** after $T$ trades is

$$\theta_T = \sum_{t=1}^{T} b_t w_t$$

If a bar is expected to last $\mathbb{E}_0[T]$ trades, its expected imbalance is

$$\mathbb{E}_0[\theta_T] = \mathbb{E}_0[T]\;\mathbb{E}_0[b_t w_t] = \mathbb{E}_0[T]\,\big(v^+ - v^-\big)$$

where $v^+ = \mathbb{P}[b_t{=}1]\,\mathbb{E}_0[w_t \mid b_t{=}1]$ is the average buying per trade and $v^-$ the average selling. An **imbalance bar** closes at the first $T$ where the actual imbalance reaches the expected size:

$$|\theta_T| \;\ge\; \mathbb{E}_0[T]\,\big|v^+ - v^-\big|$$

**Example, tick weights.** With 55% buys and 1,000 trades expected, the threshold is $1000 \times (0.55 - 0.45) = 100$ net buys. If buying jumps to 75%, the net grows by 0.5 per trade and the bar closes after about 200 trades: five times sooner. Surprise shortens the bar.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 13 of 47</div>

## Run bars: count each side separately

Netting hides something. If a large buyer works an order while many small sellers respond, buys and sells cancel in $\theta_T$ and an imbalance bar sees nothing. A **run bar** keeps the two totals apart and watches the larger:

$$\theta_T = \max\Big\{\sum_{b_t = 1} w_t,\; \sum_{b_t = -1} w_t\Big\} \;\ge\; \mathbb{E}_0[T]\,\max\{v^+, v^-\}$$

Despite the name, a "run" need not be unbroken: sells in between do not reset the buy total.

**Same six trades, both rules** (tick weights, sides $+,+,-,+,-,+$):

| trade | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| side | + | + | − | + | − | + |
| imbalance $\theta$ | 1 | 2 | 1 | 2 | 1 | 2 |
| run $\theta$ (larger side) | 1 | 2 | 2 | 3 | 3 | 4 |

The imbalance goes up and down and may take a very long time to reach a threshold. The run total **can only grow**, so a run bar cannot stall: with tick weights one side holds at least half the trades, so the bar closes within twice the threshold.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 14 of 47</div>

## Why imbalance bars break in practice

The expectations $\mathbb{E}_0[T]$ and $\mathbb{E}_0[b_t w_t]$ are not known. They are usually estimated with an exponentially weighted average (EWMA) of past bars. The threshold therefore depends on earlier bars, which depended on earlier thresholds: a **feedback loop** with two ways to fail.

**Failure 1: stalling.** Suppose flow becomes balanced, so $\theta$ is a random walk with steps of ±1. The expected number of steps for such a walk to first reach $\pm H$ is $H^2$. A threshold of $H = 100$, meant to take 1,000 trades, now takes about $100^2 = 10{,}000$. Then $\mathbb{E}_0[T]$ is revised up, $H$ rises, and the next bar takes longer still.

**Failure 2: collapse.** A burst of short bars drags $\mathbb{E}_0[T]$ down, which lowers $H$, which makes the next bars shorter. Near $\mathbb{E}_0[T] = 1$ there is no way back: with tick weights the average sign can never exceed 1, so $H = \mathbb{E}_0[T]\,|\mathbb{E}_0[b_t]| \le 1$ and a single trade closes the bar.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 15 of 47</div>

## Run bars collapse too

A run bar cannot stall, but it can shrink. Its threshold uses the larger of two *expected* totals, while the bar stops on the larger of two *actual* totals. By Jensen's inequality,

$$\mathbb{E}\big[\max(\text{buys}, \text{sells})\big] \;\ge\; \max\big(\mathbb{E}[\text{buys}],\, \mathbb{E}[\text{sells}]\big)$$

so on average the stop is reached a little early, even when every trade is a fair coin flip. The estimate of $\mathbb{E}_0[T]$ is revised down, the next bar closes earlier still, and the ratchet turns one way only.

**Remedies, for either kind of bar**

| Fix | Cost |
|---|---|
| Clip $\mathbb{E}_0[T]$ to a range (this repo: 0.1 to 10 times the target) | Two more parameters |
| Keep $\mathbb{E}_0[T]$ fixed and update only the imbalance | Bars no longer adapt to activity |
| Use run bars | Cures stalling only; measures gross flow, not net |

Result 4 shows each of these on real trades.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 16 of 47</div>

## What has to be estimated

Every information bar needs forecasts made when the bar opens. After each bar, update them with an EWMA:

| Bar | Update from the bar just closed |
|---|---|
| Tick imbalance | its length; its average sign $b_t$ |
| Volume or dollar imbalance | its length; its average signed size $b_t w_t$ |
| Tick run | its length; its share of buys |
| Volume or dollar run | its length; its buying per trade $v^+$; its selling per trade $v^-$ |

For the imbalance bars one number is enough, because $v^+ - v^- = \mathbb{E}_0[b_t w_t]$: the average signed size. Run bars need the two sides separately.

**Two more choices are hidden here:** the EWMA's *span* (the newest bar gets weight $2/(\text{span}+1)$), and the values used for the very first bar. Our bars use a span of 100 bars and start from the first 2,000 trades. Report both; the results depend on them.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 17 of 47</div>

## Several instruments, one series: the ETF trick (§2.4.1)

A spread such as "long A, short B" is awkward to model directly. It can go negative, so returns are undefined. Its weights change over time, so its level jumps when nothing happened. Legs may pay dividends or expire.

**The idea:** do not model the spread. Model the value $K_t$ of **\$1 invested in the strategy**, as if it were a fund. That is a single price series, positive as long as you rebalance before a short leg can wipe the fund out.

At each rebalance, turn target weights $\omega_i$ into holdings, using the *next open* $o_{i,t+1}$, the first price at which you can trade:

$$h_{i,t} = \frac{\omega_{i,t}\,K_t}{o_{i,t+1}\,\varphi_{i,t}\,\sum_j |\omega_{j,t}|}$$

Here $\varphi_{i,t}$ is the dollar value of one price point (contract size × exchange rate). Between rebalances, holdings stay fixed and the fund earns price changes plus any carry $d_{i,t}$ (dividends, coupons, or funding on a perpetual future):

$$K_t = K_{t-1} + \sum_i h_{i,t-1}\,\varphi_{i,t}\,\big(\delta_{i,t} + d_{i,t}\big), \qquad K_0 = 1$$

$\delta_{i,t}$ is the close-to-close change, except on the first day of a new holding, when it is close minus *open*. (A simplification: the old holding's move from the last close to that open is left out.)

Dividing by $\sum_j|\omega_j|$ makes gross exposure exactly 1 at every rebalance, whatever the scale of the weights. Between rebalances it drifts with prices.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 18 of 47</div>

## The ETF trick, worked through

Long A and short B in equal weight. Both contracts have $\varphi = 1$; no dividends.

```python
import numpy as np

w = np.array([0.5, -0.5])
open_next = np.array([100.0, 50.0])                 # first tradable prices
close = np.array([[102.0, 50.5], [101.0, 49.5]])    # two days of closes

K = [1.0]
h = w * K[0] / (open_next * np.abs(w).sum())        # units held per $1
assert np.allclose(h, [0.005, -0.01])

K.append(K[-1] + h @ (close[0] - open_next))        # first day: close minus open
K.append(K[-1] + h @ (close[1] - close[0]))         # then close to close
assert np.allclose(K, [1.0, 1.005, 1.010])
```

Day 1: A gains 2 on 0.005 units (+0.010), B's rise costs 0.5 on 0.01 units (−0.005). The fund is worth 1.005. Day 2: A loses 1 (−0.005), B falls 1 (+0.010), giving 1.010.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 19 of 47</div>

## The ETF trick: what stays outside the fund

**Three things to keep outside $K_t$**

- **Rebalancing cost:** $c_t = \sum_i \big(|h_{i,t-1}|\,p_{i,t} + |h_{i,t}|\,o_{i,t+1}\big)\varphi_{i,t}\,\tau_i$, for cost rate $\tau_i$. It assumes the whole basket is sold and rebought, as when contracts roll; a partial rebalance trades only the difference in holdings. Subtract it inside $K_t$, and *shorting* the fund would earn the costs as profit.
- **Bid–ask cost** of trading one unit of the fund, $\sum_i |h_{i,t-1}|\,p_{i,t}\,\varphi_{i,t}\,\tau_i$.
- **Capacity:** the fund can trade only as much as its least liquid leg allows, $\min_i\, v_{i,t} / |h_{i,t-1}|$ units.

**Can it fail?** Yes. If B more than triples, from 50 to 160, before the next rebalance, the short loses $0.01 \times 110 = 1.10$ and $K$ falls to $-0.10$.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 20 of 47</div>

## Choosing the weights: PCA (§2.4.2)

Suppose you want a portfolio whose risk comes from chosen *independent* sources. Decompose the covariance matrix: $\mathbf{V} = \mathbf{W}\mathbf{\Lambda}\mathbf{W}^\top$, where the columns of $\mathbf{W}$ are perpendicular unit vectors ($\mathbf{W}^\top\mathbf{W} = \mathbf{I}$) and $\Lambda_{nn}$ is the variance along each.

Write the weights in those directions as $\mathbf{\beta} = \mathbf{W}^\top\mathbf{\omega}$. Portfolio variance then splits into separate terms:

$$\sigma^2 = \mathbf{\omega}^\top\mathbf{V}\mathbf{\omega} = \mathbf{\beta}^\top\mathbf{\Lambda}\mathbf{\beta} = \sum_n \beta_n^2\,\Lambda_{nn}$$

So direction $n$ supplies the share $R_n = \beta_n^2\Lambda_{nn}/\sigma^2$ of the risk, and the shares add to 1. Choose the shares, then solve for the weights:

$$\beta_n = \sigma\sqrt{R_n / \Lambda_{nn}}, \qquad \mathbf{\omega} = \mathbf{W}\mathbf{\beta}$$

```python
import numpy as np

V = np.array([[0.04, 0.03], [0.03, 0.04]])     # two similar assets, correlation 0.75
lam, W = np.linalg.eigh(V)                     # eigenvalues in ascending order
assert np.allclose(lam, [0.01, 0.07])

R, sigma = np.array([1.0, 0.0]), 1.0           # all risk in the smallest-variance direction
omega = W @ (sigma * np.sqrt(R / lam))
assert np.allclose(np.abs(omega), 7.0711, atol=1e-4) and omega.sum().round(9) == 0
assert np.isclose(omega @ V @ omega, 1.0)      # hits the risk target
```

Putting all risk in the smallest component gives a long–short pair, nearly immune to the common move.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 21 of 47</div>

## PCA weights: what to watch

**The price is leverage.** The two assets have 20% volatility and the target above is 100%, which takes 14 units of gross exposure. Even to match *one asset's* volatility, the pair needs 2.8 units. Small eigenvalues are also the *worst estimated*, so these weights are fragile out of sample (Chapter 16 returns to this).

**The ETF trick undoes the risk target.** It rescales gross exposure to 1, so the *shares* of risk survive but the chosen $\sigma$ does not: here volatility becomes $1/14.1 \approx 7\%$.

**Signs are arbitrary.** If $\mathbf{w}$ is an eigenvector, so is $-\mathbf{w}$. Refit next month and the software may hand you the opposite trade. Fix a convention, such as "the first asset is always long".

**A familiar alternative is not neutral.** Weighting each asset by one over its variance gives $(0.5, 0.5)$ here. All of that portfolio's risk lies along the common direction.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 22 of 47</div>

## One future that expires: rolling (§2.4.3)

Futures expire. To hold a position you sell the old contract and buy the next, usually at a different price. Splice the two price series and that difference looks like a return.

| day | old contract | new contract | spliced series | spliced return | what a holder earned |
|---|---|---|---|---|---|
| 1 | 100.00 | | 100.00 | | |
| 2 (roll at close) | 101.00 | 104.00 | 101.00 | +1.00% | +1.00% |
| 3 | | 102.96 | 102.96 | **+1.94%** | **−1.00%** |

The splice reports a gain on a day when the holder lost money. A model will learn to "predict" this jump, because rolls happen on a known calendar.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 23 of 47</div>

## Removing the roll gap

Let $g_s$ be the new contract's price minus the old one's at roll $s$ (here $104 - 101 = 3$), and $G_t$ the sum of gaps up to $t$. There are two ways to anchor the result:

| | Adjusted price | Real prices are at | In contango ($g > 0$), flat market |
|---|---|---|---|
| **Match the start** | $\tilde p_t = p_t - G_t$ | the beginning | late prices sink, eventually below zero |
| **Match the end** | $\tilde p_t = p_t - G_t + G_T$ | the end | early prices are lifted |

The two differ by a constant, so daily changes in points are identical. Percentage changes are not.

> **Matching the end rewrites history.** Every new roll changes $G_T$, and with it every past price. The *level* then contains future information. Use differences, or the index on the next slide, as features.

**How you measure the gap matters.** We use both contracts' prices at the same moment. If you only have the new contract's open and the old one's previous close, the "gap" also contains the overnight move, and removing it deletes real profit or loss.

**Two rules that follow**

1. **Profit from rolled prices; capital from raw prices.** A return is adjusted change over *actual* price. You need the real price of a contract to know how much capital it uses.
2. **Adjusted prices can go negative.** With gaps of 3 and no trend, 40 rolls subtract 120 from a start-matched price of 100. Log returns of such a series are meaningless.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 24 of 47</div>

## A rolled series that stays positive

Divide the *rolled* price change (true profit) by the *raw* previous price (true capital). Then compound:

$$r_t = \frac{\Delta \tilde p_t}{p^{c}_{t-1}}, \qquad I_t = \prod_{s \le t}(1 + r_s)$$

```python
import numpy as np
import pandas as pd

raw = pd.Series([100.0, 101.0, 102.96])         # spliced; new contract from the third day
held_before = pd.Series([np.nan, 100.0, 104.0]) # yesterday's price of the contract held today

profit = raw - held_before                      # what a holder earned, in points
r = profit / held_before
index = (1 + r.fillna(0)).cumprod()

assert np.allclose(r[1:], [0.01, -0.01])
assert np.allclose(index, [1.0, 1.01, 0.9999])
assert np.isclose(raw[2] / raw[0] - 1, 0.0296)  # what the naive splice claims
```

A holder ends almost flat, at −0.01%. The naive splice claims +2.96%.

Here $p^c_{t-1}$ is yesterday's price of the contract held *today*: 104 just after the roll. AFML divides by the old contract's price (101) on that one day, which gives −1.03% instead of −1.00%. Either way the index stays positive as long as raw prices do. (They need not: one US crude oil contract settled below zero in April 2020.)

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 25 of 47</div>

## Perpetual futures: funding instead of rolls

**Our data avoids this problem and has another.** A *perpetual* future never expires. It is kept near the spot price by **funding payments** between longs and shorts, commonly every eight hours. They are cash flows, so they belong in $d_{i,t}$ in the ETF trick. Price data alone does not include them.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 26 of 47</div>

## Which rows deserve a prediction? (§2.5)

Bars give you a clean series. It does not follow that each bar should be a training row. Most bars contain no decision worth making, and neighbouring rows describe almost the same future (Chapter 4 measures this overlap).

**Downsampling (§2.5.1)** thins the rows to save computing:

- *Every $k$-th row* is simple, but it introduces a seasonal pattern and keeps rows by position, not relevance.
- *Random rows* avoid the pattern, but discard the important moments as readily as the dull ones.

**Event-based sampling (§2.5.2)** keeps a row only when something has happened: a large cumulative move, a structural break (Chapter 17), a jump in order-flow imbalance (Chapter 19) or in entropy (Chapter 18). The question put to the model changes from *"where does price go next?"* to ***"now that this has happened, what usually follows?"*** It is a narrower question, and closer to how a trader works.

Event sampling also changes the population the model learns from. Its accuracy is accuracy *on events*. Trade it on any other row and the backtest no longer describes what you are doing.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 27 of 47</div>

## The symmetric CUSUM filter (§2.5.2.1)

The cumulative-sum filter comes from factory quality control: raise an alarm when a measurement has *drifted* far enough from target, even if no single step was large.

It can watch **any** series $y_t$. Feed it the surprise, $e_t = y_t - \mathbb{E}_{t-1}[y_t]$. If $y$ is the log price and the best forecast is its last value, the surprise is the return $r_t$. Keep one total for rises and one for falls. Neither may cross zero:

$$S_t^+ = \max(0,\; S_{t-1}^+ + r_t), \qquad S_t^- = \min(0,\; S_{t-1}^- + r_t)$$

An event fires when $S_t^+ > h$ or $S_t^- < -h$, and the totals then return to zero.

**What do the totals mean?** For returns, $S_t^+$ is how far price has risen from its *lowest point* since the last event. $S_t^-$ is how far it has fallen from its *highest point*. The filter fires when either exceeds $h$.

**The choice of $y$ decides what an event is.** Returns detect a move in one direction. *Absolute* returns, whose total never falls, detect accumulated volatility instead: the filter becomes a clock that ticks faster in wild markets.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 28 of 47</div>

## CUSUM, worked through

Returns in %, $h = 1$:

| $t$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| $r_t$ | 0.6 | 0.5 | −0.3 | 0.4 | −0.9 | −0.7 | 0.2 |
| $S_t^+$ | 0.6 | **1.1** | 0 | 0.4 | 0 | 0 | 0.2 |
| $S_t^-$ | 0 | 0 | −0.3 | 0 | −0.9 | **−1.6** | 0 |
| event | | **up** | | | | **down** | |

![Left: the price path with its two events marked. Right: the two CUSUM totals at each step against the thresholds of plus and minus 1, restarting after each event](../html/img/ch02-cusum-steps.svg)

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 29 of 47</div>

## What the worked example shows

Neither event needed a single return above 1%. After each event the totals restart, so a price that merely stays high does not fire again. Compare a **Bollinger band** (a moving average plus and minus two standard deviations), which signals on *every* bar while price sits outside it.

*Convention:* this repo resets both totals after any event; AFML resets only the one that fired. With a constant $h$ **the events are identical**. When the up total fires, price is at its highest since the last event (otherwise a filter would have fired earlier), so the down total is already zero.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 30 of 47</div>

## How often will CUSUM fire?

You can estimate the event rate before running anything. The filter fires when price has moved $h$ from an extreme, which is when its **range** since the last event first reaches $h$. For a driftless Brownian motion with volatility $\sigma$ per bar, the expected time for the range to reach $h$ is $h^2 / 2\sigma^2$. With $h = k\sigma$, that is $k^2/2$ bars. (Half the $H^2$ of a barrier fixed at $\pm H$: the CUSUM filter measures from the most *favourable* past point, not from the start.)

Real sampling is in steps, so price overshoots. A standard correction widens each barrier by $0.583\sigma$. The range has two ends, which adds about $1.17\sigma$:

$$\text{bars per event} \;\approx\; \tfrac{1}{2}\,(k + 1.17)^2$$

| $k$ | formula: bars per event | formula: % of bars | *measured* on 6,000 dollar bars |
|---|---|---|---|
| 1 | 2.4 | 42% | 44% |
| 3 | 8.7 | 12% | 12% |
| 4 | 13.4 | 7.5% | 7.8% |
| 5 | 19.0 | 5.3% | 5.2% |

This is a random-walk approximation, and it fits closely. **That is also a warning.** An event rate that a random walk explains is not evidence of a pattern. CUSUM chooses *when to ask*. It does not provide an answer. ($k = 2$ is missing on purpose: notebook `02b` asks you to predict it.)

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 31 of 47</div>

## Pause here: predict before you look

The next slides show results. Notebooks `02a_bars` and `02b_event_sampling` ask you to commit to a number first, and that is worth more than reading the answer. **Do the notebooks' "Predict first" cells before turning the page.** Write down a guess for each:

1. Time bars and dollar bars, equal in number. Whose returns are closer to normal, and by how much: a little, ten times, a hundred times?
2. One day is missing from the file. Which bar types will notice?
3. Remove the clip from imbalance bars. What is the median bar length after a month: thousands of trades, hundreds, or one?
4. CUSUM with a threshold that follows volatility, against a fixed one. Which gives the steadier event rate *per bar*?

**Before you run anything on your own data**, check three things the next slides will need:

- Are both series built from the *same* trades, with about the *same number* of bars?
- Are there gaps in the data, and where do they fall?
- Is each threshold computed from data you would have had at the time? Ours uses the whole month's total, which is fine for describing the month but would be look-ahead in a backtest.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 32 of 47</div>

## Result 1: activity bars move the rows to where the action is

![Bars per day in October 2022. Time bars stay at 48 a day; dollar bars run from 3 on a quiet day to 392 on 30 October](../html/img/ch02-bars-per-day.svg)

The activity bars number about 1,490 over the month. *Measured:* time bars give 48 on every day that has data. Dollar bars give **3** on 16 October and **392** on 30 October, after the price took off.

A model trained on time bars gives a dull day and a wild day the same weight. On dollar bars, most rows come from the last few days of the month. Neither is neutral: **choosing a bar also chooses which regime dominates your training set.** If one burst supplies most of your rows, you have less independent evidence than the row count suggests.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 33 of 47</div>

## Result 2: returns in activity time are much closer to normal

*Measured* on 1–28 October, before the missing day, with about 1,344 bars of each type. Closer to zero is better in every column:

| Bars | Jarque–Bera (non-normality) | Variance of variance | Lag-1 autocorrelation |
|---|---|---|---|
| Time (30 min) | 12,956 | 2.70 | +0.027 |
| Tick | **9** | **0.06** | **−0.012** |
| Volume | 16 | 0.12 | −0.045 |
| Dollar | 59 | 0.23 | −0.041 |

![Distribution of standardised returns for time bars and dollar bars against the normal curve, log scale. Time bars have far heavier tails](../html/img/ch02-returns.svg)

The prediction from the activity-clock argument holds strongly: time bars lose by a factor of hundreds. Autocorrelation is negligible for all four, about ±0.05 being noise for this many bars.

"Closer to normal" is not "normal". See the next slide for the scale.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 34 of 47</div>

## How to read those two statistics

**Jarque–Bera** combines skewness $S$ and kurtosis $K$ of $n$ returns into one number:

$$\text{JB} = \frac{n}{6}\Big(S^2 + \frac{(K-3)^2}{4}\Big)$$

For truly normal returns it follows a $\chi^2$ distribution with 2 degrees of freedom: about 2 on average, and above 6 only one time in twenty. So even the tick bars, at 9, are not *normal*. They are only far closer than time bars. Because of the factor $n$, compare JB only between samples of similar size.

**Variance of variance** cuts the returns into 20 blocks, takes each block's variance as a multiple of the overall variance, and reports how much those multiples vary. Zero means the same volatility all month. Pure sampling noise gives about $2/m$ for blocks of $m$ normal returns: here $2/67 \approx 0.03$.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 35 of 47</div>

## Do not over-read a ranking

It is tempting to conclude from Result 2 that tick bars are best. Shift where the first bar starts by a fraction of a bar, on the same data:

| First bar shifted by | Tick | Volume | Dollar |
|---|---|---|---|
| 0 | **3** | 16 | 59 |
| ¼ bar | 16 | **7** | 8 |
| ½ bar | 152 | **0.4** | 31 |
| ¾ bar | 31 | 30 | **11** |

*Measured:* Jarque–Bera, 1–28 October. Each type wins somewhere, so the order among them is noise. The gap to time bars, in the thousands, is not. (The first tick value differs from the 9 on the last slide because these bars are cut at a slightly different trade.)

**Does the kurtosis formula work?** Trades per 30-minute bar have a CV of 2.0, so $3(1 + \text{CV}^2)$ predicts a kurtosis of **15.0**. The measured value is **18.1**. Uneven activity explains most of the fat tails here, not all.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 36 of 47</div>

## Result 3: one missing day can reverse the conclusion

Repeat the comparison on the *whole* month, dropping any return that spans a gap longer than an hour. There are two ways to look for the gap:

| Jarque–Bera, 1–31 October | Compare each bar's start with the last bar's end | Find the longest silence *inside* each bar |
|---|---|---|
| Time bars | 8,140 | 8,140 |
| Dollar bars | **17 million** | **5** |

With the obvious check, dollar bars look two thousand times *worse* than time bars. With the right one, they are far better.

- For **time bars**, the gap falls *between* two bars, so both checks find it.
- For **dollar bars**, the bar open at 23:50 on 28 October had not reached its threshold when the data stopped. It closed at 00:00 on 30 October. The gap is *inside the bar*, which opens at 0.084, closes at 0.121, and looks like one 44% move.

> **Lesson.** A result that contradicts the theory by a factor of thousands is more often a data fault than a discovery. `bars.spans_silence` finds these bars.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 37 of 47</div>

## Result 4: information bars on a real tape

*Measured,* target 2,000 trades per bar, tick weights, sides from the tick rule, trades per bar:

| Bar | Expected length | Bars | Median | Longest |
|---|---|---|---|---|
| Imbalance | free | 7,039,830 | **1** | 18,587 |
| Imbalance | clipped, 200 to 20,000 | 14,206 | 47 | **2,255,765** |
| Imbalance | fixed at 2,000 | 10,017 | 530 | 50,623 |
| Run | free | 2,757,378 | **3** | 2,246 |
| Run | clipped, 200 to 20,000 | 43,803 | 190 | 2,246 |
| Run | fixed at 2,000 | 4,985 | **1,953** | 2,225 |

![Trades per imbalance bar when expected length is not clipped, log scale. Lengths collapse to one trade early in the month](../html/img/ch02-imbalance-collapse.svg)

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 38 of 47</div>

## Reading Result 4

**Stalling.** One clipped imbalance bar swallowed 2.3 million trades, nearly a quarter of the month. No run bar exceeds 2,246.

**Collapse.** Left free, *both* kinds fall apart. Imbalance bars reach a median of one trade by 4 October; run bars end at three.

**The clip hides collapse; it does not cure it.** A median of 190 for clipped run bars looks like a measurement. It is simply the clip's floor of 200.

**What worked here:** run bars with the expected length held fixed. They hit the 2,000 target almost exactly, at the price of not adapting to activity.

**Always plot bar lengths before you use information bars,** and check whether they are piling up at a limit you set yourself.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 39 of 47</div>

## Result 5: CUSUM on real dollar bars

![Price over 400 dollar bars with CUSUM events marked: triangles up after rises, down after falls](../html/img/ch02-cusum.svg)

Events with $h_t = 3\hat\sigma_t$, on a stretch of 400 dollar bars. They mark moves that have *already* covered a distance $h$. They do not mark turning points, and they do not say what comes next.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 40 of 47</div>

## Should the threshold follow volatility?

The usual advice is $h_t = k\hat\sigma_t$, so that quiet periods are not starved of events. Split the bars into 20 equal blocks and compare how much the event rate varies between them (CV), with $k = 3$:

| Threshold | Dollar bars, missing day left in | Dollar bars, that return left out | 5-minute bars |
|---|---|---|---|
| Fixed, $3 \times$ median volatility | 0.180 | 0.175 | 0.98 |
| Following volatility, $3\hat\sigma_t$ | **0.191** | **0.102** | **0.11** |

![Share of bars that are events in 20 blocks of dollar bars. With the missing day left in, the volatility-following line dips sharply in one block; with it left out, it is steadier than the fixed one](../html/img/ch02-cusum-rate.svg)

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 41 of 47</div>

## One bad return, two wrong answers

The first column says scaling *hurts*. It is wrong. On these finer bars, the one spanning the missing day holds a log return of about 0.38. The volatility estimate jumps from 40 to 529 basis points (1 basis point = 0.01%), and 100 bars later it is still 203 instead of 54. The threshold becomes so wide that the filter almost stops firing.

Leave out that one return and scaling makes the rate much steadier. On 5-minute bars, where volatility varies most, the gain is ninefold.

> **Lesson.** A data fault can reach your conclusion through a *feature*, long after the bad row has passed. Removing the row from the final table is not enough: remove it from every estimate that remembers it.

An earlier version of these slides published the first column as a finding. A second reviewer caught it.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 42 of 47</div>

## Putting it together: a sampling checklist

| Step | Do | Check |
|---|---|---|
| 1. Audit | Find gaps, duplicates and tied timestamps | Does any silence exceed your bar length? |
| 2. Align | Stamp every input with when it was knowable | Would each join still work with future rows deleted? |
| 3. Choose a clock | Start with dollar bars; try tick and volume | Compare normality and variance stability on *your* data |
| 4. Set the size | From past turnover and the rows you need | Bars per day in quiet and busy regimes |
| 5. Handle gaps | Leave out any return that spans one, everywhere it is used | Longest silence *inside* each bar |
| 6. Pick events | CUSUM, $h = k\hat\sigma$ | Bars per event against $\tfrac12(k + 1.17)^2$ |
| 7. Freeze | Write down every choice *before* modelling | Each one you tune later is another trial (Chapter 11) |

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 43 of 47</div>

## Common mistakes

- Stamping a bar with its *opening* time, then using its close.
- Computing the bar size or volatility from the full sample, then calling it a backtest.
- Splicing futures without removing the roll gap.
- Reading a high event count as evidence of a signal.
- Comparing bar types with very different numbers of bars. Longer bars look more normal whatever their clock.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 44 of 47</div>

## Test yourself

1. Activity per time bar has a mean of 100 and a standard deviation of 150. If returns are normal given activity, what is the kurtosis of time-bar returns?
2. A share splits 2-for-1. What happens to the number of tick, volume and dollar bars per day, if trading is otherwise unchanged?
3. An imbalance bar expects 500 trades with 60% buys. What is its threshold? Flow then becomes perfectly balanced: roughly how long will the bar take?
4. Why does subtracting trading costs inside $K_t$ make a *short* position in the ETF-trick series look better than it is?
5. A future rolls from 80 to 78, and the next day the new contract closes at 78.78. What did a holder earn that day, and what does the naive splice show?
6. You switch from dollar bars to 30-minute bars. Would you expect a volatility-scaled CUSUM threshold to help more, or less? How would you test it?
7. You use $k = 6$. Roughly what share of bars will be events, if price is a random walk?

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 45 of 47</div>

## Answers

1. CV = 1.5, so kurtosis is $3(1 + 1.5^2) = 9.75$. No fat-tailed shocks are needed.
2. Tick and dollar bars: unchanged, if traders do not alter their order sizes in dollars. Volume bars: about **twice as many**, since twice as many shares change hands for the same value.
3. $500 \times (0.6 - 0.4) = 100$ net buys. With balanced flow it is a random walk: about $100^2 = 10{,}000$ trades, twenty times longer than planned.
4. A short position earns minus the change in $K_t$. Costs lower $K_t$, so the short *gains* from costs that it would really have to pay.
5. The holder owned the new contract from 78: $78.78/78 - 1 = +1.0\%$. The splice compares it with the old contract: $78.78/80 - 1 \approx -1.5\%$. A gain is reported as a loss.
6. More: time bars keep the volatility swings that dollar bars mostly remove. Count events in equal blocks of bars for both thresholds and compare the spread, as after Result 5. Decide on the measure before you look.
7. $\tfrac12 (7.17)^2 \approx 25.7$ bars per event, so about **3.9%**.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 46 of 47</div>

## Exercises to run

Each uses data this repo can load. Commit to a prediction first.

1. **Steady counts.** Over several months of one symbol, count tick, volume and dollar bars per *week*. Which count is steadiest? Does the answer change if you drop the wildest week?
2. **Hold the expectation still.** Build dollar-imbalance bars with $\mathbb{E}_0[T]$ fixed (`clip=(1, 1)`) and compare their return autocorrelation with dollar bars of similar number.
3. **A spread as a fund.** Take two coins, compute PCA weights on the first half of a month, and build $K_t$ on the second half. Test whether $K_t$ looks stationary (no tendency to wander off; Chapter 5 gives a test). Then fit the weights on the *same* half you test, and see how much better it looks. Why is that second result not to be trusted?
4. **Two ideas of an event.** On one bar series, compare CUSUM events with closes outside a 20-bar, 2-standard-deviation band. What share of each directly follows another event?
5. **Change what is watched.** Run CUSUM on absolute returns. Plot both sets of events under the price. What does the new filter react to?
6. **Prove the reset claim.** Show that for constant $h$, resetting one total or both gives the same events. Then find a changing $h_t$ for which it does not.

---

<!-- _class: text -->
<div class="kicker">Chapter 2 · 47 of 47</div>

## Further reading

- **Clark (1973)**, ["A subordinated stochastic process model with finite variance for speculative prices"](https://doi.org/10.2307/1913889), *Econometrica*: returns as a random walk run on a trading-activity clock.
- **Mandelbrot and Taylor (1967)**, ["On the distribution of stock price differences"](https://doi.org/10.1287/opre.15.6.1057), *Operations Research*: transactions as the clock.
- **Easley, López de Prado and O'Hara (2012)**, ["The volume clock: insights into the high-frequency paradigm"](https://doi.org/10.3905/jpm.2012.39.1.019), *Journal of Portfolio Management*: the case for volume time in modern markets.
- **Ané and Geman (2000)**, ["Order flow, transaction clock, and normality of asset returns"](https://doi.org/10.1111/0022-1082.00286), *Journal of Finance*: evidence that the number of trades is the better clock.
- **Lee and Ready (1991)**, ["Inferring trade direction from intraday data"](https://doi.org/10.1111/j.1540-6261.1991.tb02683.x), *Journal of Finance*: trade signing with quotes, a refinement of the tick rule.
- **Page (1954)**, ["Continuous inspection schemes"](https://doi.org/10.2307/2333009), *Biometrika*: the origin of CUSUM.
- **Siegmund (1979)**, ["Corrected diffusion approximations in certain random walk problems"](https://doi.org/10.2307/1426855), *Advances in Applied Probability*: the 0.583 step correction used in the event-rate formula.

**Where the ideas go next:** Chapter 3 gives each event a label. Chapter 4 weights events that overlap. Chapter 17 replaces CUSUM with formal tests for structural breaks. Chapter 19 returns to signed order flow.

---

<div class="kicker">Ch. 2 · Exercises & Primary Resources (quantresearch.org)</div>

## Exercises & primary study path (Ch. 2)

**Selected AFML Chapter 2 Exercises:**
- **Ex 2.1 & 2.2:** Compare weekly count stability, serial correlation, variance-of-variances, and Jarque–Bera normality across tick, volume, dollar, and dollar-imbalance bars (`02a_bars`).
- **Ex 2.3:** Compute §2.4.2 PCA weights on a two-asset pair (e.g. DOGE/ETH), build the ETF-trick spread, and test ADF stationarity.
- **Ex 2.4 & 2.5:** Contrast 5% Bollinger breakouts vs. signed-return CUSUM and absolute-return CUSUM on event counts and heteroskedasticity (`02b_event_sampling`).

**Action loop:** run `01_data`, `02a_bars`, `02b_event_sampling` → implement `tick_rule`, `dollar_bars`, `cusum_filter`.

- **YouTube:** [Rolling WTI Crude Oil Futures (AFML §2.4.3…](https://youtu.be/uNgQ92EEOrQ) · [Rolling Henry Hub Natural Gas Futures (AFML…](https://youtu.be/9v2mM4OSR_A) · [Trading Dynamics: WTI Crude Oil vs. RBOB…](https://youtu.be/yS_Ja1V8xFo)
- **Slides:** [ORIE 5256 Lecture 3/10: Data Analysis](https://ssrn.com/abstract=3257419)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch01-financial-ml.html">← Ch. 1</a> · <b>Chapter 2 of 22</b> · <a href="ch03-labeling.html">Ch. 3 →</a></div>
