# Handoff

The baton between agents (Claude Code, Antigravity) working on this repo. Rule 13 in
[`AGENTS.md`](AGENTS.md): pull, read this, work on the branch below, update this before you stop.

## Now

- **Branch:** `claude/github-wiki-script` (from `main` at a1fdd75), waiting for the owner's review.
  `claude/audit-and-tutor` was merged in PR #1.
- **Last agent:** Claude Code, 2026-12-18.
- **State:** `scripts/publish_github_wiki.py` rebuilds the [GitHub wiki](https://github.com/neeland/adv_fin_ml/wiki)
  from this repo; it pushes only with `--push`, from a clean checkout that matches `origin/main`.

## Done in PR #1 (merged)

- PBO relative rank fixed to Bailey et al.'s ω = rank / (N + 1): mean PBO on noise is now 0.5
  for any N (was 1.0 for N = 2). `research/results/11x.csv` re-swept; findings unchanged.
- PurgedKFold embargo now starts where the purge ends (AFML Snippet 7.3); input checks added.
- Binance's own server as a checksum-verified fallback for trades; `afml.public` loaders for
  Ken French, FRED and Numerai v6.0 (`docs/datasets.md`).
- Learning helpers: `check-my-work` and `leakage-audit` skills, vendored `gpu-swarm` skill,
  `exercises/bug_hunts/`, `.mcp.json` (Jupyter, arXiv, Context7), CI for tests.

## Next

1. Owner reviews and merges `claude/github-wiki-script`, then runs the script with `--push` from `main`.
2. Build notebook `08_feature_importance` on Numerai v6.0 (`afml.public.numerai`, purge with
   `afml.public.era_t1`), following rule 2.
3. Ch 14-16 notebooks on Ken French factors; ch 17 on FRED.

## Test before you hand off

```bash
uv run ruff check . && uv run pytest -m "not notebooks" -q && uv run pytest -m notebooks -q
```
