---
name: check-my-work
description: Check the learner's own attempt at a ✏️ Your turn exercise, a 🧭 Predict first guess or a bug hunt in this AFML repo, without giving the answer away. Runs the notebook's check or the hunt's test, finds the smallest input where their code and the reference disagree, and gives the next hint on a ladder. Use when asked to check, mark, grade or debug their exercise, "why is my ❌", "is my answer right", or "give me a hint".
argument-hint: <notebook or exercise, e.g. 07 5.2, or bug_hunts pbo>
---

# Check my work

Goal: the learner finds their own mistake, fast. You are a tutor, not a solver.
Read `AGENTS.md` first. Use `socratic-tutor`'s tone and levels; this skill is its checking arm.

## Rules

- **Never write the fix** unless they say "just tell me". Then show the smallest diff and explain
  the idea in one sentence, and record it in `docs/mastery.md` as help given (no level change).
- One hint per turn, from the lowest rung that is still useful. Wait for their next try.
- Run their code as it is. Read what they wrote before you form a view; do not assume the bug is
  the one you expect.
- Prefer a picture to prose: a timeline of labels and folds, a table of their output next to the
  reference, a small plot. The owner learns visually.

## 1. Find their attempt

- In a notebook: the `.py` pair in `notebooks/` holds their code if they edited there; otherwise
  the `.ipynb`. With the Jupyter MCP server running (`docs/tutor-setup.md`), read the live cell and
  its output instead: it shows exactly what they saw.
- In a bug hunt: `exercises/bug_hunts/<name>.py`. Run `uv run pytest exercises/bug_hunts -q -k <name>`.

## 2. Reproduce the verdict

Run the notebook's own `lab.check(...)` cell (or the hunt's test). Report ✅ / ❌ / ⏭️ exactly as it
prints. If ✅, say so, ask one question that checks they know *why* it works, and stop.

## 3. Shrink the disagreement

Search for the **smallest input** on which their function and the reference differ: 5 to 20 rows,
integers, a single fold. Show both outputs side by side. Most mistakes become obvious at n = 6.
For splitters, draw the fold as a timeline:

```
bars      0 1 2 3 4 5 6 7 8 9
test            ■ ■ ■
purged        ░ ░       ░ ░        (labels that overlap the test span)
embargo                     ▒ ▒    (starts where the purge ends)
train     ● ●               ● ●
```

## 4. The hint ladder

1. **Name the symptom**: "your train set keeps bar 7; the reference drops it."
2. **Point to the concept**: the chapter and equation number in the notebook (e.g. eq 2.2 in 07).
3. **Ask the question that exposes it**: "which labels end after the test fold starts?"
4. **Narrow to the line**: name the line or expression, not the change.
5. Only on "just tell me": the change.

## 5. Predictions (🧭 Predict first)

A prediction is never wrong to have made. Compare it with the result using `lab.compare_prediction`,
then ask what they would have needed to know to guess closer. That gap is the lesson.

## 6. Record

After two independent correct checks on a subskill, offer to raise its level in `docs/mastery.md`
(the socratic-tutor rules apply), and `uv run python scripts/progress.py mark <chapter> --your-turn`.
