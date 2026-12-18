# Learning with an agent: skills and MCP servers

The repo ships what an agent needs to teach you, not just to write code for you.

```mermaid
flowchart LR
  You -->|"quiz me on ch 7"| T[socratic-tutor]
  You -->|"why is my ❌"| C[check-my-work]
  You -->|"is this leaking?"| L[leakage-audit]
  C -->|reads your live cell| J[(Jupyter MCP)]
  T --> M[docs/mastery.md]
  C --> M
  L --> E[exercises/bug_hunts]
  T -->|papers| A[(arXiv MCP)]
  C -->|pandas, sklearn docs| X[(Context7 MCP)]
```

## Skills (`.claude/skills/`)

| Ask | Skill | What it does |
|---|---|---|
| "teach me chapter 4", "quiz me on purging" | `socratic-tutor` (Jane Street) | Diagnoses your level, asks one question at a time, records levels in `docs/mastery.md` |
| "check my 07 exercise", "give me a hint" | `check-my-work` | Runs the check, shrinks the disagreement to a 6-row example, gives one hint per turn |
| "is this backtest leaking?" | `leakage-audit` | Timeline first, 10-point checklist, each finding proved by a test that changes the number |
| "test this paper's claim" | `frontier-lesson` | Claim with a quoted source and a decision rule, then an experiment swept over 31 months |
| "run the sweep on free GPUs" | `gpu-swarm` | Spreads `scripts/sweep.py` over Kaggle, Colab and local workers |

Try the bug hunts first: `uv run pytest exercises/bug_hunts -q`.

## MCP servers (`.mcp.json`)

Claude Code asks you to approve each one the first time it starts in this folder. All are optional.

| Server | Why | Needs |
|---|---|---|
| `jupyter` ([jupyter-mcp-server](https://pypi.org/project/jupyter-mcp-server/) 2.2.7) | The tutor reads the cell you are on and the output you saw, plots included, instead of guessing | JupyterLab running locally (below) |
| `arxiv` ([arxiv-mcp-server](https://pypi.org/project/arxiv-mcp-server/) 0.8.2) | Search and read papers for a chapter; downloads go to `data/cache/arxiv` | nothing |
| `context7` ([@upstash/context7-mcp](https://www.npmjs.com/package/@upstash/context7-mcp) 4.9.15) | Current pandas, scikit-learn and numpy docs, so answers match the versions in `uv.lock` | Node 18+ |

Start JupyterLab with the collaboration extension the Jupyter server needs:

```bash
uv sync --group tutor
export JUPYTER_TOKEN=afml-tutor        # any value; .mcp.json reads it (default afml-tutor)
uv run jupyter lab --port 8888 --IdentityProvider.token=$JUPYTER_TOKEN
```

Then open Claude Code in the repo and ask: "check my work on 07 section 5.2".

## Antigravity (agy)

Antigravity reads `AGENTS.md` too, and the skills are plain Markdown it can follow. To give it
the same MCP servers, add the three servers from `.mcp.json` in Antigravity's MCP settings,
with the same command, arguments and environment. Hand work over through `HANDOFF.md`
(AGENTS.md rule 13).
