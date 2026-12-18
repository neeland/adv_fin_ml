# Bug hunts: two real bugs from this repo

Both bugs below shipped in `src/afml` until the December 2026 audit. Every test passed and every
notebook ran, yet each one quietly changed a number a lesson relied on. That is what bugs in
financial ML usually look like: no error, just a slightly wrong answer that flatters you.

Each hunt gives you the buggy code as it was, a test that fails because of the bug, and a hint
ladder. Fix the copy here, never `src/afml`.

```bash
uv run pytest exercises/bug_hunts -q          # both fail until you fix them
uv run pytest exercises/bug_hunts -q -k pbo   # one at a time
```

Stuck? Ask Claude to `/check-my-work` on a hunt: it gives the next hint, not the answer.

| Hunt | Chapter | Symptom | Read first |
|---|---|---|---|
| [`pbo_bug.py`](pbo_bug.py) | 11 · Backtest overfitting | On pure noise, PBO should be about 0.5. With 2 strategies it says 1.0. | AFML §11.6, Bailey et al. (2017) §2 |
| [`embargo_bug.py`](embargo_bug.py) | 7 · Purged CV | With 50-bar labels, a 1% embargo removes nothing at all. | AFML §7.4.2, Snippet 7.2 and 7.3 |

## How the bugs were found

Not by reading the code. By asking each function a question whose answer is known:

- **A null test**: feed PBO noise, where every strategy is equally (un)skilled. The true answer
  is 0.5, whatever the number of strategies.
- **A geometry test**: count the bars between the end of a test fold and the next training
  label. With 20-bar labels and a 3% embargo on 1,000 bars it must be 20 + 30 = 50.

Write the test that knows the answer first; then trust the code.

## Hint ladder (read one at a time)

<details><summary>PBO, hint 1</summary>

Look at how the winner's out-of-sample *rank* is turned into a number between 0 and 1. With
N strategies, what values can it take? Is 0.5 one of them when N = 2?

</details>
<details><summary>PBO, hint 2</summary>

Bailey et al. define the relative rank as ω = rank / (N + 1), with ranks 1..N. Why N + 1 and
not N? Work out the values for N = 2.

</details>
<details><summary>Embargo, hint 1</summary>

Draw the timeline: test fold, then the labels that overlap it (purged), then the embargo.
Where does the code start counting the embargo?

</details>
<details><summary>Embargo, hint 2</summary>

The purge already removes the labels just after the fold whose start falls inside the test
span. The embargo should start where the purge ends: after the last bar the test labels touch.

</details>
