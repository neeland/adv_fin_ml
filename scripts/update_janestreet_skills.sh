#!/usr/bin/env bash
# Re-vendor Jane Street's agent skills (MIT, https://github.com/janestreet/agent_skills) unmodified.
# Review the diff before committing: a skill is a set of instructions your agent will follow.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="https://github.com/janestreet/agent_skills"
SKILLS="socratic-tutor"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
git clone -q --depth 1 "$REPO" "$tmp/r"
for name in $SKILLS; do
  rm -rf ".claude/skills/$name"
  cp -R "$tmp/r/$name" ".claude/skills/$name"
  cp "$tmp/r/LICENSE.md" ".claude/skills/$name/LICENSE"
  echo "$REPO @ $(git -C "$tmp/r" rev-parse HEAD)" > ".claude/skills/$name/SOURCE"
done
git --no-pager status --short -- .claude/skills
