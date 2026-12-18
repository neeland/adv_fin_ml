#!/usr/bin/env bash
# Re-vendor the gpu-swarm skill (MIT, https://github.com/neeland/gpu-swarm) unmodified, so agents
# here know how to spread scripts/sweep.py over free GPUs. Review the diff before committing.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="https://github.com/neeland/gpu-swarm"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
git clone -q --depth 1 "$REPO" "$tmp/r"
rm -rf .claude/skills/gpu-swarm
cp -R "$tmp/r/skill/gpu-swarm" .claude/skills/gpu-swarm
cp "$tmp/r/LICENSE" .claude/skills/gpu-swarm/LICENSE
echo "$REPO @ $(git -C "$tmp/r" rev-parse HEAD)" > .claude/skills/gpu-swarm/SOURCE
git --no-pager status --short -- .claude/skills
