#!/usr/bin/env bash
# Run the GPU queue on a Vast.ai instance (KICKOFF Appendix H).
# Usage: scripts/vast/run_queue.sh [queue file]   (run from the repo root on the instance)
# Writes artifacts/vast/<phase>.json as {"sha", "results": [{"id", "passed", "tail"}]} for
# `uv run python scripts/gate.py --ingest <phase> artifacts/vast/<phase>.json`.
# Each criterion runs twice with deterministic XLA flags; both runs must produce identical output.
set -euo pipefail
QUEUE=${1:-scripts/vast/queue.txt}
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export CFDLAB_DETERMINISTIC=1
uv sync --frozen
# Same uv.lock, CUDA jaxlib wheel on top (version must equal the pinned jax).
JAXV=$(uv run python -c "import jax; print(jax.__version__)")
uv pip install "jax[cuda12]==${JAXV}"
SHA=$(git rev-parse HEAD)
mkdir -p artifacts/vast
grep -v '^#' "$QUEUE" | awk 'NF' | while read -r PHASE CID ARGS; do
  out1=$(uv run pytest -q -p no:cacheprovider -m gpu $ARGS 2>&1) && rc1=0 || rc1=$?
  out2=$(uv run pytest -q -p no:cacheprovider -m gpu $ARGS 2>&1) && rc2=0 || rc2=$?
  passed=false
  if [ "$rc1" = 0 ] && [ "$rc2" = 0 ]; then passed=true; fi
  f="artifacts/vast/${PHASE}.json"
  [ -f "$f" ] || printf '{"sha": "%s", "xla_flags": "%s", "results": []}\n' "$SHA" "$XLA_FLAGS" > "$f"
  tail=$(printf '%s\n--- run 2 ---\n%s' "$(echo "$out1" | tail -n 8)" "$(echo "$out2" | tail -n 8)")
  jq --arg id "$CID" --argjson p "$passed" --arg t "$tail" '.results += [{"id": $id, "passed": $p, "tail": $t}]' \
    "$f" > "$f.tmp" && mv "$f.tmp" "$f"
  echo "$CID passed=$passed"
done
