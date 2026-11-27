#!/usr/bin/env bash
set -euo pipefail
mkdir -p artifacts/sessions
for i in $(seq 1 60); do
  if uv run python scripts/gate.py --all-cpu-resolved; then echo "All CPU gates resolved"; break; fi
  claude -p "Follow KICKOFF.md: session start protocol, then continue the lowest unlocked phase until its gate passes or a blocker is recorded. Run /handoff before stopping." \
    --permission-mode bypassPermissions --max-turns 400 --max-budget-usd 40 --output-format json \
    > "artifacts/sessions/session_$i.json"
done
