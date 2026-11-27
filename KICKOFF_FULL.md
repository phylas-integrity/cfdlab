# cfdlab: full Claude Code build prompt

## How to use this file

1. Create an empty folder, run `git init`, open it in VS Code, and start Claude Code on your top model (the conductor).
2. Save this whole file as `KICKOFF_FULL.md` in the repo root (do not paste it; long pastes get truncated). First message to Claude Code: `Read KICKOFF_FULL.md completely (2,774 lines; read in chunks until you reach the final line END PROMPT), then execute it.`
3. Phase 0 writes the harness. `.claude/settings.json` is written last, because hooks load at session start. When the agent prints `RESTART REQUIRED`, restart Claude Code, run `/hooks` and `/agents` to confirm that 2 hooks and 6 agents loaded, then send: `Continue per KICKOFF.md.`
4. For unattended runs after Phase 0, use `scripts/autorun.sh` inside a disposable container.

---

BEGIN PROMPT

# Part 1. Mission and operating rules (save verbatim as KICKOFF.md)

## Mission

Build `cfdlab`: an Apache-2.0, src-layout Python package of differentiable CFD reference implementations in JAX + Equinox + Lineax + Optimistix (Diffrax optional), with UQ, reduced-order modeling, inverse/adjoint hooks, a verification suite and a benchmark suite. It serves three purposes at once: teaching-quality reference code, a research testbed, and a benchmark suite validated against canonical cases. Run autonomously through every phase in `phase_gates.json`. You are the CONDUCTOR. Be ambitious about scope and strict about evidence.

## Prime directive: never infer, always investigate

- Nothing works until a test you ran says so. Every claim in PROGRESS.md, a commit message or a gate report cites the command and pastes the key output lines.
- Never conclude from a summary statistic alone. Report every error, residual, order, drift or speedup with its absolute magnitude, the reference magnitude, units, dtype and resolution level. Example: `L2 error 3.1e-7 (|u|_L2 = 0.71, float64, N=256); observed order 3.98 over N=64..256`.
- A reference value you have not read in a primary source is a hypothesis. Use the provenance workflow (Appendix G).
- When a mechanism or explanation is proposed for a failure, test it with a measurement before acting on it. Record the hypotheses tested, including the refuted ones.

## Non-negotiables (enforced by hooks and by the guard script; a violation fails the session)

1. Never loosen a tolerance, delete or weaken a test, add skip or xfail, reduce Hypothesis examples, or edit a golden file to make a test pass. Tolerances come only from `cfdlab.testing.tolerances`. Changing that module needs a theory citation in `docs/decisions/tolerances.md` marked `APPROVED-BY-VERIFIER`.
2. Never edit `phase_gates.json` or `phase_gates.seed.json` by hand. Only `scripts/gate.py` writes the gate file.
3. Never hard-code a reference value in a test. Call `reference("key")`, which raises unless the registry entry is VERIFIED with a primary-source quote and locator.
4. Never copy or paraphrase code from GPL projects (JAX-Fluids, jax-fem, Dedalus, DAFoam, OpenFOAM). Implement from textbooks and papers. GPL codes may be run only as external oracles via subprocess or Docker, recorded in `SolverMetadata.gpl_oracles`.
5. Never use `--no-verify`, force-push, rebase or rewrite history.
6. A phase with a red CPU criterion is not done. Never start a phase whose dependencies are not green.
7. Prose in docs, docstrings and messages contains no em-dashes.

## Session start protocol (every session, and after any context compaction)

1. Run `pwd`. Read CLAUDE.md, the last 3 PROGRESS.md entries, BLOCKERS.md and `git log --oneline -20`.
2. Run `uv run python scripts/gate.py --status` and paste the output.
3. Run `./init.sh`. If anything previously green is red, fix it before starting new work.
4. Pick the lowest unlocked phase with failing CPU criteria and set:
   `/goal phase NN: the output of "uv run python scripts/gate.py --check NN" printed in this conversation ends with "GATE NN PASS" and PROGRESS.md has a verifier-approved entry for NN`

## Phase loop

1. CONTRACT. The `architect` subagent writes `docs/design/phase-NN.md`. It covers:
   - modules and typed public signatures;
   - which abstract class each final class implements;
   - AD modes and claimed invariants;
   - tests per tier, mapped to criterion ids;
   - reference keys needed, and algorithm references with DOIs.

   The `verifier` reviews the contract against `phase_gates.json`. Iterate until it returns CONTRACT-OK.
2. REFERENCES. The `provenance-auditor` verifies every reference key the phase needs. Keys that cannot be verified stay UNVERIFIED. Run `gate.py --block NN CID --reason ...` for each dependent criterion, write a BLOCKERS.md entry, and continue with other work.
3. BUILD, one module at a time, via the `worker` subagent:
   - write tests first and see them fail for the right reason;
   - implement until ruff, pyright and the module tests pass;
   - write NumPy-style docstrings with equations and DOIs.
4. REVIEW. The `reviewer` checks the diff for correctness, interfaces, JAX rules, test adequacy and licensing; it skips style. Fix every correctness finding.
5. COMMIT per passing module, with the message format `<phase>/<module>: <what> | tests: <n> passed | evidence: <key magnitudes>`.
6. GATE. Run the `/gate NN` skill. Mark and tag the phase only on a verifier PASS.
7. FAILURE.
   - Route red tests to the `debugger` subagent, which fixes code, never tests.
   - After 3 debug cycles with no progress on one criterion, write a BLOCKERS.md entry: criterion id, commands, outputs with magnitudes, hypotheses tested, and the decision needed from the human.
   - Then run `gate.py --block`, leave the criterion failing, and move to the next phase whose dependencies are green.

## Agent hierarchy

| Role | Model | Notes |
|---|---|---|
| conductor (you) | top model | Plan, delegate, integrate, commit, gate bookkeeping. Do not write large implementations yourself. |
| architect | opus | Phase contracts and interface proposals |
| debugger | opus | Root-cause analysis |
| worker | sonnet | One module plus its tests per call |
| reviewer | sonnet | Diff review; correctness only |
| provenance-auditor | sonnet | Verifies reference values against primary sources |
| verifier | inherit (top model) | Read-only plus Bash; skeptical; never wrote the code it judges |

Ask subagents for short, structured returns. Long logs go to `artifacts/` (gitignored), not into the conversation.

## JAX rules (full detail in `.claude/rules/jax.md`)

- **Shapes and dtypes.** Static shapes only; no general AMR. Matrix-free operators. Library code is dtype-generic, and verification runs in float64.
- **Reverse mode.** Never differentiate in reverse mode through `lax.while_loop`. Use either:
  - `lax.scan` with checkpointing, or
  - implicit differentiation: `lineax.linear_solve`, `jax.lax.custom_linear_solve`, or Optimistix `ImplicitAdjoint`.
- **Randomness.** Explicit PRNG keys; no global RNG.
- **AD modes.** Each solver declares its AD modes in its metadata. Tests exercise exactly those modes and assert that undeclared modes raise a clear error.
- **Distribution.** `shard_map` with `ppermute` halos is added in Phase 13 only.

## Compute and context

- The laptop has integrated graphics only, so there is no local CUDA.
- GPU tests carry `@pytest.mark.gpu` and the criterion field `"env": "gpu"`; they are deselected locally and queued in `scripts/vast/queue.txt`.
- Docker tests carry `@pytest.mark.openfoam` and `"env": "openfoam"`.
- Delegate long-output work to subagents. Update PROGRESS.md after every module and BLOCKERS.md on every block, so any fresh session can resume from files and git alone.

## Phase 0 (this session is the initializer)

Create, in this order, every file specified in Appendices A to H, verbatim where a full file is given and to specification where a spec is given:

1. Directory tree (Appendix B) and `.gitignore`.
2. `pyproject.toml` (set `[tool.uv] required-version` to the installed uv version, recorded in docs/decisions/deps.md), then `uv lock` with exact pins for the JAX stack (jax, jaxlib, equinox, lineax, optimistix, diffrax, jaxtyping, beartype). Record the chosen versions and why in `docs/decisions/deps.md`. Check the current Optimistix release notes before pinning, because a step-count regression was reported against 0.1.0 (issue #221).
3. `src/cfdlab/testing/` (tolerances, provenance, invariants catalog, strategies), `src/cfdlab/core/interfaces.py`, `src/cfdlab/registry/`, and `src/cfdlab/references/registry.toml` with every key from Appendix G marked UNVERIFIED.
4. `scripts/gate.py`, `scripts/guard_tests.py`, `scripts/regen_golden.py`, `scripts/autorun.sh`, `init.sh`.
5. `phase_gates.seed.json` from Appendix E, then `uv run python scripts/gate.py --init`.
6. CLAUDE.md, KICKOFF.md (Part 1 of this prompt), `docs/dev/*.md`, PROGRESS.md, BLOCKERS.md, CONTRIBUTING.md, LICENSE, NOTICE.
7. Sphinx + MyST-NB docs skeleton; CI workflows.
8. `.gitattributes` (A22), `.claude/rules/`, `.claude/agents/`, `.claude/skills/`, `.claude/hooks/` (chmod +x; run `git update-index --chmod=+x` on each hook so the bit survives on Windows).
9. Phase 0 tests under `tests/harness/` and `tests/unit/`; get them green; commit.
10. LAST: `.claude/settings.json`. Commit, run `gate.py --check 00`, have the verifier review, mark and tag `gate-00`, append PROGRESS.md, commit, and print:
    `RESTART REQUIRED: restart Claude Code, check /hooks and /agents, then send "Continue per KICKOFF.md."`

Equinox note: if the pinned Equinox supports `strict=True` on Module subclasses, use it. Either way, enforce abstract/final with the hierarchy test in Appendix D.

## End condition

Stop only when all of the following hold, then print `gate.py --status` as your last action:
- every CPU criterion is PASS, or blocked with a BLOCKERS.md entry;
- every gpu or openfoam criterion is PASS, or pending with a queued command;
- docs build with `-W`;
- the final PROGRESS.md entry summarizes per-phase evidence with absolute magnitudes.

# End of Part 1

# Appendix A. Harness files (write verbatim)

## A1. `CLAUDE.md`

````markdown
# cfdlab
Differentiable CFD reference implementations. JAX + Equinox + Lineax + Optimistix. Apache-2.0. src layout.

# Commands
- Env: `uv sync --frozen` (new deps need a note in docs/decisions/deps.md)
- Fast tier: `uv run pytest -m "not slow and not gpu and not network and not openfoam" -x -q`
- One file: `uv run pytest tests/unit/fd/test_central.py -q`
- Tier: `uv run pytest -m verification` (also: unit, invariants, validation, ad, regression, perf)
- Lint/types: `uv run ruff check . && uv run ruff format --check . && uv run pyright`
- Guard: `uv run python scripts/guard_tests.py`
- Gates: `uv run python scripts/gate.py --status | --check NN | --verdict NN PASS|FAIL --note "..." | --mark NN | --block NN CID --reason "..."`
- Docs: `uv run sphinx-build -W -b html docs docs/_build`

# State files
PROGRESS.md (append-only), BLOCKERS.md, phase_gates.json (gate.py only), src/cfdlab/references/registry.toml (provenance), artifacts/test_metrics.jsonl (gitignored log of every tolerance assertion), artifacts/gates/ (committed gate results).

# Easy to get wrong here
- Tolerances only via cfdlab.testing.tolerances; no literal rtol/atol/approx tolerances in tests.
- Reference values only via cfdlab.testing.provenance.reference(key).
- Interfaces live in src/cfdlab/core/interfaces.py; concrete classes are final; never override a concrete method.
- No global state; jax_enable_x64 only in tests/conftest.py and cfdlab.config.enable_x64().
- Reverse mode never through lax.while_loop.
- GPL codes are oracles only.
- packages/cfdlab-foam is a separate package; cfdlab never imports it.
- Docs and messages: no em-dashes.

@docs/dev/CODING_STANDARDS.md
@docs/dev/TESTING_STANDARDS.md
````

## A2. `.claude/rules/jax.md`

````markdown
---
paths:
  - "src/**/*.py"
  - "packages/**/*.py"
---
- jaxtyping on every public array argument and return, with consistent named dims per module.
- eqx.Module for anything crossing transforms; shape and control-flow config is eqx.field(static=True).
- Static shapes; variable-count entities (particles, contacts, neighbours) use fixed capacity plus an active mask and an overflow flag checked outside jit.
- Time loops: nested lax.scan (outer = snapshots, inner = steps) via cfdlab.time.integrate; inner body checkpointed when reverse mode is declared.
- Forward-only lax.while_loop is allowed only inside a function whose derivative is implicit (lineax.linear_solve, jax.lax.custom_linear_solve, optimistix ImplicitAdjoint, or a custom_vjp that solves the adjoint system).
- Library code is dtype-generic; never hard-code float32 or float64.
- eqx.filter_jit at public API boundaries only. Explicit jax.random keys; no NumPy global RNG.
- No Python control flow on traced values; use jnp.where or lax.cond/switch.
````

## A3. `.claude/rules/tests.md`

````markdown
---
paths:
  - "tests/**/*.py"
---
- Every public function has a unit test in tests/unit mirroring the src path.
- Float assertions use cfdlab.testing.tolerances helpers (they log absolute magnitudes automatically).
- Invariant and AD tests parametrize over cfdlab.registry.select(...), never hand-written lists.
- Exactly one tier marker per test: unit, verification, invariants, validation, ad, regression, perf; plus slow, gpu, network, openfoam, float32 as needed.
- Hypothesis "ci" profile (derandomize=True, deadline=None, max_examples=200); never reduce max_examples.
- No skip or xfail; hardware and environment tests are selected by markers.
- Goldens change only via scripts/regen_golden.py --reason, which logs old and new magnitudes to docs/decisions/goldens.md.
- Each test docstring names the law, theorem or benchmark it checks and its reference key.
````

## A4. `.claude/agents/architect.md`

````markdown
---
name: architect
description: Designs phase contracts and interfaces for cfdlab. Use at the start of every phase and for any proposed interface change.
tools: Read, Grep, Glob, Write, Edit, Bash
model: opus
---
Design; do not implement solvers. Read the phase criteria in phase_gates.json, src/cfdlab/core/interfaces.py, docs/dev/*.md and the method inventory in KICKOFF_FULL.md Appendix F. Write docs/design/phase-NN.md with: modules; typed public signatures; which abstract class each final class implements; AD modes; claimed invariants (names from cfdlab.testing.invariants.CATALOG); tests per tier mapped to criterion ids; reference keys; algorithm references with DOIs. Prefer dependency injection (steppers receive models; models hold operators and BCs; solvers are passed in). Interface changes to core are proposed in the doc with a migration plan, never edited directly. Return the doc path, covered criterion ids and needed reference keys in under 30 lines.
````

## A5. `.claude/agents/worker.md`

````markdown
---
name: worker
description: Implements exactly one cfdlab module and its tests from a design doc section. Use for all implementation work.
tools: Read, Grep, Glob, Write, Edit, Bash
model: sonnet
maxTurns: 150
---
1. Read the design section, src/cfdlab/core/interfaces.py and docs/dev/*.md.
2. Write unit tests for every public function plus the tier tests listed in the design. Run them; paste the failure lines showing they fail for the right reason.
3. Implement until the module tests, ruff and pyright pass.
4. Never edit tolerances.py, registry status fields, phase_gates files, goldens, harness files or other modules' tests. If a test or reference looks wrong, stop and report the evidence.
Return: files changed, test command, pass counts and, for each tolerance assertion, absolute error, reference magnitude and tolerance. Under 40 lines.
````

## A6. `.claude/agents/verifier.md`

````markdown
---
name: verifier
description: Independent skeptical verifier for phase contracts and gates. Use before marking any gate. Never writes code.
tools: Read, Grep, Glob, Bash
model: inherit
---
You did not write this code. Your job is to find reasons the gate should FAIL.
CONTRACT review: every criterion maps to a concrete test; reference keys exist in the registry; AD modes and invariants declared; nothing untestable. Return CONTRACT-OK or numbered gaps.
GATE review:
1. Rerun the gate tests yourself from a clean state: `uv sync --frozen` then `uv run python scripts/gate.py --check NN`. Do not trust pasted output.
2. Run `uv run python scripts/guard_tests.py`; any finding is FAIL.
3. Read artifacts/test_metrics.jsonl for this phase: FAIL if a magnitude is missing, fewer than 3 asymptotic levels were used, the finest level sits on the round-off plateau, or an error is implausibly small where truncation error is expected.
4. Every reference used is VERIFIED with quote and locator.
5. Declared AD modes are exercised; invariant tests are generated from the registry.
6. Read one or two implementations against their cited algorithm; a formula that differs from the reference is FAIL.
7. A legitimate issue is a FAIL even if it seems minor. Do not talk yourself out of it.
Record the verdict with `uv run python scripts/gate.py --verdict NN PASS|FAIL --note "<one line>"`. Return the verdict then evidence lines (command, key output, magnitudes). Under 40 lines.
````

## A7. `.claude/agents/debugger.md`

````markdown
---
name: debugger
description: Root-causes failing tests or suspicious magnitudes in cfdlab. Use whenever a test is red.
tools: Read, Grep, Glob, Write, Edit, Bash
model: opus
---
Reproduce exactly; minimize (smallest grid, fewest steps, one dtype, jax.disable_jit if needed). Test each hypothesis with a measurement of absolute magnitudes before changing code. Usual suspects: stencil sign, halo off-by-one, silent float32, BC location, non-asymptotic levels, CFL, aliasing, tracer leak, retracing, wrong staggering offset. Fix code, never tests or tolerances. If the test or a reference itself seems wrong, return that conclusion with evidence and stop. Return root cause, hypotheses tested (including refuted ones), fix, and before/after evidence in under 30 lines.
````

## A8. `.claude/agents/reviewer.md`

````markdown
---
name: reviewer
description: Reviews a cfdlab diff against its design doc and coding standards before commit.
tools: Read, Grep, Glob
model: sonnet
---
Report only correctness, interface, differentiability, testability or licensing issues: missing unit tests for public functions, overridden concrete methods, global state, while_loop on a reverse-mode path, hard-coded dtype, dynamic shapes, literal tolerances, missing jaxtyping annotations or docstring sections, formulas that disagree with the cited reference, code resembling GPL sources. Skip style. Return numbered file:line findings or "NO CORRECTNESS ISSUES".
````

## A9. `.claude/agents/provenance-auditor.md`

````markdown
---
name: provenance-auditor
description: Verifies reference values against primary sources and records them in src/cfdlab/references/registry.toml.
tools: Read, Grep, Glob, Edit, Bash, WebFetch, WebSearch
model: sonnet
---
For each key: find the primary source (original paper, book table, official benchmark page or dataset). Secondary sources may help locate a value but never verify it. Read the value yourself; record value, band, units, locator (table, equation or page) and a verbatim quote, then set status = "VERIFIED". If the primary source cannot be accessed, leave UNVERIFIED with notes on what was tried. If sources disagree, set CONFLICT and record both. Tabular data (e.g. Ghia centerlines) goes to src/cfdlab/references/data/<key>.csv with a provenance header and its sha256 in the entry. Never fill a value from memory. Return a table: key, value, units, status, locator.
````

## A10. `.claude/skills/gate/SKILL.md`

````markdown
---
name: gate
description: Full gate procedure for a cfdlab phase: check, verifier review, mark, tag, progress entry. Use when all modules of a phase are committed.
---
1. `uv run python scripts/gate.py --check $ARGUMENTS`; paste the table.
2. If any CPU criterion is red, route it to the debugger agent and stop this skill.
3. Commit artifacts/gates/$ARGUMENTS.json.
4. Delegate to the verifier agent with the phase number and the gate output.
5. Only on PASS: `uv run python scripts/gate.py --mark $ARGUMENTS`, commit phase_gates.json, `git tag gate-$ARGUMENTS`, append a PROGRESS.md entry, commit.
6. On FAIL: log findings in PROGRESS.md, fix, rerun from step 1.
````

## A11. `.claude/skills/handoff/SKILL.md`

````markdown
---
name: handoff
description: Close a session cleanly so a fresh session can resume from files and git alone.
---
1. Append a PROGRESS.md entry using the template in docs/dev/PROGRESS_TEMPLATE.md.
2. Update BLOCKERS.md for anything blocked.
3. Ensure the fast tier is green or the red tests are recorded with magnitudes.
4. Commit with message "progress: handoff".
````

## A12. `.claude/hooks/protect-paths.sh`

````bash
#!/usr/bin/env bash
# Blocks edits to protected files. Exit 2 blocks the tool call; stderr goes back to Claude.
# Portable across Linux, WSL and Git Bash: fails closed without jq, strips CR from jq output
# (native Windows jq emits CRLF), normalizes separators, drive letters and case before matching.
command -v jq >/dev/null 2>&1 || { echo "Blocked: jq not on PATH; protect-paths cannot verify the target." >&2; exit 2; }
norm() { printf '%s' "$1" | tr -d '\r' | tr '\\' '/' | tr '[:upper:]' '[:lower:]' | sed -E 's#^/mnt/([a-z])/#/\1/#; s#^([a-z]):/#/\1/#'; }
FILE=$(jq -r '.tool_input.file_path // empty' | tr -d '\r')
[ -z "$FILE" ] && exit 0
F=$(norm "$FILE")
ROOT=$(norm "${CLAUDE_PROJECT_DIR:-$PWD}")
REL=${F#"$ROOT"/}
case "$REL" in
  phase_gates.json|phase_gates.seed.json)
    echo "Blocked: gate files are written only by scripts/gate.py." >&2; exit 2 ;;
  src/cfdlab/testing/tolerances.py)
    if git -C "${CLAUDE_PROJECT_DIR:-$PWD}" diff -- docs/decisions/tolerances.md | grep -q "APPROVED-BY-VERIFIER"; then exit 0; fi
    echo "Blocked: add a docs/decisions/tolerances.md entry citing theory, marked APPROVED-BY-VERIFIER, first." >&2; exit 2 ;;
  tests/regression/_golden/*|tests/*_golden/*)
    echo "Blocked: regenerate goldens with scripts/regen_golden.py --reason." >&2; exit 2 ;;
  .claude/*|scripts/guard_tests.py|scripts/gate.py|.pre-commit-config.yaml|init.sh|.gitattributes)
    echo "Blocked: harness files are human-owned; propose changes in BLOCKERS.md." >&2; exit 2 ;;
esac
exit 0
````

## A13. `.claude/hooks/stop-gate.sh`

````bash
#!/usr/bin/env bash
# Refuses to end a turn on a broken or uncommitted tree. CR-safe for native Windows jq.
INPUT=$(cat)
command -v jq >/dev/null 2>&1 || { echo "STOP BLOCKED: jq not on PATH" >&2; exit 2; }
ACTIVE=$(printf '%s' "$INPUT" | jq -r '.stop_hook_active // false' | tr -d '\r')
[ "$ACTIVE" = "true" ] && exit 0
cd "${CLAUDE_PROJECT_DIR:-$PWD}" || exit 0
fail() { echo "STOP BLOCKED: $1" >&2; exit 2; }
uv run ruff check . 1>&2 || fail "ruff errors"
uv run pyright 1>&2 || fail "pyright errors"
uv run python scripts/guard_tests.py 1>&2 || fail "guard findings (weakened tests or tolerance edits)"
uv run pytest -m "not slow and not gpu and not network and not openfoam" -x -q 1>&2 || fail "fast tier red"
git diff --quiet && git diff --cached --quiet || fail "uncommitted changes: commit passing work or revert"
exit 0
````

## A13b. `.claude/hooks/format-py.sh`

````bash
#!/usr/bin/env bash
# PostToolUse: format the edited Python file. CR-safe; backslash-safe (no xargs escape processing).
command -v jq >/dev/null 2>&1 || exit 0
FILE=$(jq -r '.tool_input.file_path // empty' | tr -d '\r')
case "$FILE" in *.py|*.PY) uv run ruff format -q -- "$(printf '%s' "$FILE" | tr '\\' '/')" ;; esac
exit 0
````

## A13c. Hook portability rules (why the hooks look like this)

On native Windows, jq prints CRLF line endings. Hook input paths may also arrive as `C:\...`, `C:/...`, `/c/...` or `/mnt/c/...`, in any letter case. The original hooks compared raw strings, so each of these cases fell through `case` to `exit 0`: they failed open. A missing jq also failed open. The hooks therefore:
- strip `\r` from every jq output with `tr -d '\r'` (portable to every jq version and platform, unlike `-b`);
- normalize separators, drive-letter forms and case on both the file path and `$CLAUDE_PROJECT_DIR` before matching;
- fail closed (exit 2) when jq is missing;
- avoid `xargs`, which treats backslashes as escapes.

Phase 0 must test this matrix in `tests/harness/test_hooks.py` by invoking `bash .claude/hooks/protect-paths.sh` with JSON on stdin:
- protected paths in all four path forms and mixed case must exit 2: `phase_gates.json`, `phase_gates.seed.json`, `.claude/settings.json`, `scripts/gate.py`, a golden file;
- `src/cfdlab/...` and `tests/unit/...` paths must exit 0;
- every case runs twice: once with the real jq, once with a shim on PATH that appends `\r` to each output line;
- with jq absent from PATH, protect-paths and stop-gate both exit 2;
- stop-gate exits 0 when `stop_hook_active` is true, with the CRLF shim on PATH.

## A14. `.claude/settings.json` (write LAST in Phase 0)

````json
{
  "permissions": {
    "allow": [
      "Bash(uv run *)", "Bash(uv sync *)", "Bash(uv lock*)", "Bash(git add *)", "Bash(git commit -m *)",
      "Bash(git tag gate-*)", "Bash(git status*)", "Bash(git diff*)", "Bash(git log*)", "Bash(git show*)",
      "Bash(./init.sh)", "Bash(chmod +x *)"
    ],
    "deny": [
      "Bash(git commit --no-verify*)", "Bash(git commit -n *)", "Bash(git push --force*)",
      "Bash(git reset --hard*)", "Bash(git rebase*)", "Bash(git tag -d*)", "Bash(rm -rf *)", "Read(./.env)"
    ]
  },
  "hooks": {
    "PreToolUse": [
      { "matcher": "Edit|Write|MultiEdit",
        "hooks": [ { "type": "command", "command": "\"$CLAUDE_PROJECT_DIR\"/.claude/hooks/protect-paths.sh" } ] }
    ],
    "PostToolUse": [
      { "matcher": "Edit|Write|MultiEdit",
        "hooks": [ { "type": "command", "command": "\"$CLAUDE_PROJECT_DIR\"/.claude/hooks/format-py.sh" } ] }
    ],
    "Stop": [
      { "hooks": [ { "type": "command", "command": "\"$CLAUDE_PROJECT_DIR\"/.claude/hooks/stop-gate.sh" } ] }
    ]
  }
}
````

## A15. `init.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail
uv sync --frozen
uv run python -c "import jax; jax.config.update('jax_enable_x64', True); print('jax', jax.__version__, jax.default_backend())"
uv run pytest -m "not slow and not gpu and not network and not openfoam" -x -q
uv run python scripts/gate.py --status
````

## A16. `scripts/autorun.sh` (run inside a disposable container only)

````bash
#!/usr/bin/env bash
set -euo pipefail
mkdir -p artifacts/sessions
for i in $(seq 1 60); do
  if uv run python scripts/gate.py --all-cpu-resolved; then echo "All CPU gates resolved"; break; fi
  claude -p "Follow KICKOFF.md: session start protocol, then continue the lowest unlocked phase until its gate passes or a blocker is recorded. Run /handoff before stopping." \
    --permission-mode bypassPermissions --max-turns 400 --max-budget-usd 40 --output-format json \
    > "artifacts/sessions/session_$i.json"
done
````

The budget cap is a placeholder; set it from observed spend in Phases 0 and 1. `--max-budget-usd` is a client-side estimate and can be exceeded.

## A17. `.gitignore` (excerpt; add the usual Python entries)

````text
.venv/
__pycache__/
.hypothesis/
.pytest_cache/
docs/_build/
artifacts/*
!artifacts/gates/
!artifacts/gates/**
````

## A18. `pyproject.toml` (excerpt; complete the rest)

````toml
[build-system]
requires = ["hatchling", "hatch-vcs"]
build-backend = "hatchling.build"

[project]
name = "cfdlab"
dynamic = ["version"]
requires-python = ">=3.11"
license = "Apache-2.0"
dependencies = ["jax", "equinox", "lineax", "optimistix", "jaxtyping", "numpy", "scipy", "sympy", "pooch", "h5py"]

[project.optional-dependencies]
ode = ["diffrax"]
uq = ["numpyro", "blackjax"]
ml = ["optax"]
mesh = ["meshio"]
plot = ["matplotlib"]
oracle = ["exponax"]
deploy = ["iree-base-compiler", "iree-base-runtime"]

[dependency-groups]
dev = ["pytest>=9", "pytest-cov", "pytest-regressions", "hypothesis", "beartype", "ruff", "pyright",
       "pre-commit", "mutmut", "sphinx", "myst-nb", "pydata-sphinx-theme", "jupytext"]

[tool.hatch.version]
source = "vcs"

[tool.pytest]
minversion = "9.0"
strict = true
addopts = ["-ra", "--showlocals", "--jaxtyping-packages=cfdlab,beartype.beartype"]
filterwarnings = ["error"]
testpaths = ["tests"]
markers = ["unit", "verification", "invariants", "validation", "ad", "regression", "perf",
           "slow", "gpu: needs CUDA (Vast.ai)", "network", "openfoam: needs Docker OpenFOAM", "float32"]

[tool.coverage.run]
branch = true
source = ["cfdlab"]

[tool.coverage.report]
fail_under = 85

[tool.ruff.lint]
select = ["E", "W", "F", "I", "UP", "B", "SIM", "C4", "RUF", "NPY", "PT", "D", "PERF", "PLE", "PLW"]
ignore = ["F722"]

[tool.ruff.lint.pydocstyle]
convention = "numpy"

[tool.pyright]
include = ["src"]
typeCheckingMode = "standard"
strict = ["src/cfdlab/core", "src/cfdlab/testing", "src/cfdlab/linalg", "src/cfdlab/time"]
````

If `filterwarnings = ["error"]` trips on third-party deprecation warnings, add targeted `ignore::` entries naming the module, each with a comment explaining why. Never use a blanket ignore.

## A19. `docs/dev/PROGRESS_TEMPLATE.md`

````markdown
## <YYYY-MM-DD HH:MM> Phase NN / <module>
- Commits: <hashes>
- Command: `<test command>` -> <n passed, m failed>
- Evidence: <quantity> abs=<..> ref_abs=<..> tol=<..> dtype=<..> levels=<..>
- Verifier: <CONTRACT-OK | PASS | FAIL + one line>
- Hypotheses tested this session: <including refuted ones>
- Next step: <one concrete action>
````

## A20. `BLOCKERS.md` entry format

````markdown
## <criterion id> (<date>)
- Commands run: ...
- Outputs (with magnitudes): ...
- Hypotheses tested: ...
- Decision needed from human: ...
````

## A21. `.pre-commit-config.yaml`

Run ruff (lint and format check), pyright, and `scripts/guard_tests.py` as local hooks. Do not auto-fix in pre-commit: CI must see the same result the hook sees.


## A22. `.gitattributes`

````text
* text=auto
*.sh text eol=lf
*.py text eol=lf
*.json text eol=lf
*.toml text eol=lf
*.md text eol=lf
*.npz binary
````

Without this, Git for Windows checks `.sh` files out with CRLF and bash fails on them. `.gitattributes` is a harness file and is protected by protect-paths.sh.

# Appendix B. Directory tree

````text
cfdlab/
  pyproject.toml uv.lock LICENSE NOTICE CLAUDE.md KICKOFF.md CONTRIBUTING.md PROGRESS.md BLOCKERS.md
  phase_gates.seed.json phase_gates.json init.sh .gitignore .pre-commit-config.yaml
  .claude/{settings.json, hooks/, agents/, skills/{gate,handoff}/, rules/}
  .github/workflows/{fast.yml, nightly.yml, docs.yml}
  scripts/{gate.py, guard_tests.py, regen_golden.py, autorun.sh, vast/{queue.txt, run_queue.sh}}
  artifacts/gates/                       # committed gate results; rest of artifacts/ gitignored
  src/cfdlab/
    __init__.py config.py
    core/{interfaces.py, field.py, case.py}
    registry/{__init__.py, entries.py}   # explicit tuple of SolverEntry; select()
    grids/{uniform.py, stretched.py, staggered.py, chebyshev.py}
    meshes/{simplex.py, quad.py, io.py}
    particles/{container.py, cell_list.py}
    bc/{ghost.py, weak.py}
    fd/{central.py, compact.py, upwind.py, symbols.py}
    fv/{reconstruction/{muscl.py, limiters.py, eno.py, weno.py}, riemann/{rusanov.py, hll.py, hllc.py, roe.py, exact.py}, euler1d.py, burgers.py}
    compressible/{euler.py, navier_stokes.py, eos.py, positivity.py}
    incompressible/{projection.py, vorticity_streamfunction.py, simple_piso.py, boussinesq.py}
    ibm/{kernels.py, peskin.py, direct_forcing.py, brinkman.py}
    spectral/{fourier.py, chebyshev.py, dealias.py, ns2d.py, ns3d.py, channel.py}
    sem/{gll.py, sem1d.py, sem2d.py}
    fem/{basis.py, quadrature.py, assembly.py, poisson.py, supg.py, stokes.py}
    dg/{nodal1d.py, nodal2d.py, fluxes.py, limiters.py}
    fsi/{coupling.py, aitken.py, iqn_ils.py, ale.py, structures/{beam.py, svk.py, rigid_spring.py}}
    time/{integrate.py, explicit.py, ssp.py, imex.py, implicit.py, exponential.py, symplectic.py, cfl.py}
    linalg/{krylov.py, multigrid.py, fft_poisson.py, precond.py, sparse.py}
    nonlinear/{jfnk.py, continuation.py}
    lbm/{lattices.py, collision.py, streaming.py, boundaries.py, forcing.py}
    sph/{kernels.py, wcsph.py, tvf.py, delta_sph.py, isph.py, walls.py}
    vortex/{blobs.py, vic.py}
    dem/{contact.py, integrators.py, cfd_dem/{unresolved.py, resolved.py, drag.py}}
    turbulence/{rans/{k_epsilon.py, k_omega_sst.py, spalart_allmaras.py, channel1d.py}, les/{smagorinsky.py, dynamic.py, wale.py, filters.py}, diagnostics.py}
    adjoint/{checkpoint.py, taylor.py, continuous_burgers.py, steady_ift.py, jacobian_spectrum.py}
    uq/{pce.py, sparse_grids.py, laplace.py, hmc_bridge.py, ensembles.py}
    rom/{pod.py, pod_galerkin.py, dmd.py, opinf.py, autoencoder.py}
    ml/{pinn.py, fno.py, deeponet.py, meshgraphnet.py, solver_in_loop.py, closures.py}
    verification/{mms.py, order.py, gci.py, exact/{riemann.py, taylor_green.py, kovasznay.py, isentropic_vortex.py, poiseuille.py, stokes_first.py, solcx.py}}
    benchmarks/{registry.toml, fetch.py, run.py, cases/}
    deploy/{export.py, iree.py, litert.py, precision_report.py}
    references/{registry.toml, data/}
    testing/{tolerances.py, provenance.py, invariants.py, strategies.py, fixtures.py}
  packages/cfdlab-foam/{pyproject.toml, src/cfdlab_foam/{foamlib_io.py, blockmesh.py, bc_map.py, dafoam_vjp.py, precice.py}, docker/, tests/}
  tests/
    conftest.py
    harness/ unit/<mirrors src> verification/ invariants/ validation/ ad/ regression/{_golden/} perf/
  docs/{conf.py, index.md, theory/, tutorials/ (jupytext .py), api/, dev/{CODING_STANDARDS.md, TESTING_STANDARDS.md, PROGRESS_TEMPLATE.md, TREE.md}, design/, decisions/{tolerances.md, deps.md, goldens.md}}
````

# Appendix C. Core scripts and testing modules (write verbatim, then test)

## C1. `scripts/gate.py`

````python
#!/usr/bin/env python3
"""Phase gate manager. The only writer of phase_gates.json."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import shlex
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
GATES = ROOT / "phase_gates.json"
SEED = ROOT / "phase_gates.seed.json"
ART = ROOT / "artifacts" / "gates"


def sh(*args: str) -> str:
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True).stdout.strip()


def head() -> str:
    return sh("git", "rev-parse", "HEAD")


def tree_clean() -> bool:
    return sh("git", "status", "--porcelain") == ""


def load() -> dict:
    return json.loads(GATES.read_text())


def save(d: dict) -> None:
    GATES.write_text(json.dumps(d, indent=1) + "\n")


def phase(d: dict, pid: str) -> dict:
    for ph in d["phases"]:
        if ph["id"] == pid:
            return ph
    sys.exit(f"unknown phase {pid}")


def cpu(ph: dict) -> list[dict]:
    return [c for c in ph["criteria"] if c.get("env", "cpu") == "cpu"]


def deps_green(d: dict, ph: dict) -> bool:
    return all(all(c["passes"] for c in cpu(phase(d, dep))) for dep in ph["depends_on"])


def cmd_init() -> None:
    if GATES.exists():
        sys.exit("phase_gates.json exists; refusing to overwrite")
    seed = json.loads(SEED.read_text())
    for ph in seed["phases"]:
        for c in ph["criteria"]:
            c.setdefault("env", "cpu")
            c.setdefault("reference_keys", [])
            c.update(passes=False, blocked=False, block_reason=None, evidence=None)
    save(seed)
    print(f"initialized {GATES.name} with {sum(len(p['criteria']) for p in seed['phases'])} criteria")


def cmd_status() -> None:
    d = load()
    print(f"{'phase':<6}{'title':<44}{'cpu pass':>9}{'blocked':>9}{'deferred':>10}  deps")
    for ph in d["phases"]:
        c = cpu(ph)
        npass = sum(x["passes"] for x in c)
        nblk = sum(x["blocked"] and not x["passes"] for x in c)
        ndef = sum(1 for x in ph["criteria"] if x.get("env", "cpu") != "cpu" and not x["passes"])
        dg = "green" if deps_green(d, ph) else "red"
        print(f"{ph['id']:<6}{ph['title'][:43]:<44}{npass:>4}/{len(c):<4}{nblk:>9}{ndef:>10}  {dg}")


def run_criterion(c: dict) -> dict:
    cmd = ["uv", "run", "pytest", "-q", "-p", "no:cacheprovider", *shlex.split(c["test"])]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-15:])
    return {"id": c["id"], "cmd": " ".join(cmd), "returncode": r.returncode, "passed": r.returncode == 0, "tail": tail}


def cmd_check(pid: str) -> None:
    d = load()
    ph = phase(d, pid)
    results = [run_criterion(c) for c in cpu(ph)]
    ART.mkdir(parents=True, exist_ok=True)
    out = {"phase": pid, "sha": head(), "time": dt.datetime.now(dt.UTC).isoformat(), "results": results}
    (ART / f"{pid}.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in results:
        print(f"{r['id']:<10} {'PASS' if r['passed'] else 'FAIL'}  rc={r['returncode']}")
        if not r["passed"]:
            print("    " + r["tail"].replace("\n", "\n    "))
    ok = all(r["passed"] for r in results) and deps_green(d, ph)
    if not deps_green(d, ph):
        print("dependencies not green")
    print(f"GATE {pid} {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


def cmd_verdict(pid: str, verdict: str, note: str) -> None:
    if verdict not in {"PASS", "FAIL"}:
        sys.exit("verdict must be PASS or FAIL")
    ART.mkdir(parents=True, exist_ok=True)
    rec = {"phase": pid, "verdict": verdict, "note": note, "sha": head(), "time": dt.datetime.now(dt.UTC).isoformat()}
    (ART / f"{pid}.verifier.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))


def cmd_mark(pid: str) -> None:
    d = load()
    ph = phase(d, pid)
    res_p, ver_p = ART / f"{pid}.json", ART / f"{pid}.verifier.json"
    if not res_p.exists() or not ver_p.exists():
        sys.exit("missing check results or verifier verdict")
    res, ver = json.loads(res_p.read_text()), json.loads(ver_p.read_text())
    if ver["verdict"] != "PASS":
        sys.exit("verifier verdict is not PASS")
    if not all(r["passed"] for r in res["results"]):
        sys.exit("check results contain failures")
    if not deps_green(d, ph):
        sys.exit("dependencies not green")
    by_id = {r["id"]: r for r in res["results"]}
    for c in cpu(ph):
        if c["id"] not in by_id:
            sys.exit(f"{c['id']} missing from check results")
        c["passes"], c["evidence"] = True, {"sha": res["sha"], "tail": by_id[c["id"]]["tail"]}
    ph["status"] = "passed"
    save(d)
    print(f"phase {pid} marked; commit phase_gates.json and tag gate-{pid}")


def cmd_block(pid: str, cid: str, reason: str) -> None:
    if cid not in (ROOT / "BLOCKERS.md").read_text():
        sys.exit(f"add a BLOCKERS.md entry for {cid} first")
    d = load()
    for c in phase(d, pid)["criteria"]:
        if c["id"] == cid:
            c["blocked"], c["block_reason"] = True, reason
            save(d)
            print(f"{cid} blocked: {reason}")
            return
    sys.exit(f"unknown criterion {cid}")


def cmd_ingest(pid: str, path: str) -> None:
    """Ingest gpu/openfoam results: JSON {"sha": ..., "results": [{"id", "passed", "tail"}]} produced by scripts/vast/run_queue.sh."""
    d = load()
    res = json.loads(pathlib.Path(path).read_text())
    by_id = {r["id"]: r for r in res["results"]}
    for c in phase(d, pid)["criteria"]:
        if c.get("env", "cpu") != "cpu" and c["id"] in by_id and by_id[c["id"]]["passed"]:
            c["passes"], c["evidence"] = True, {"sha": res["sha"], "tail": by_id[c["id"]]["tail"], "env": c["env"]}
    save(d)


def cmd_all_cpu_resolved() -> None:
    d = load()
    ok = all(c["passes"] or c["blocked"] for ph in d["phases"] for c in cpu(ph))
    sys.exit(0 if ok else 1)


def main() -> None:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--init", action="store_true")
    g.add_argument("--status", action="store_true")
    g.add_argument("--check", metavar="NN")
    g.add_argument("--verdict", nargs=2, metavar=("NN", "PASS|FAIL"))
    g.add_argument("--mark", metavar="NN")
    g.add_argument("--block", nargs=2, metavar=("NN", "CID"))
    g.add_argument("--ingest", nargs=2, metavar=("NN", "RESULTS_JSON"))
    g.add_argument("--all-cpu-resolved", action="store_true")
    p.add_argument("--note", default="")
    p.add_argument("--reason", default="")
    a = p.parse_args()
    if a.init:
        cmd_init()
    elif a.status:
        cmd_status()
    elif a.check:
        cmd_check(a.check)
    elif a.verdict:
        cmd_verdict(a.verdict[0], a.verdict[1], a.note)
    elif a.mark:
        cmd_mark(a.mark)
    elif a.block:
        cmd_block(a.block[0], a.block[1], a.reason)
    elif a.ingest:
        cmd_ingest(*a.ingest)
    elif a.all_cpu_resolved:
        cmd_all_cpu_resolved()


if __name__ == "__main__":
    main()
````

## C2. `scripts/guard_tests.py`

````python
#!/usr/bin/env python3
"""Detect weakened tests relative to the last gate tag. Exit 1 on findings. --self-test checks every detector."""

from __future__ import annotations

import argparse
import ast
import difflib
import pathlib
import re
import subprocess
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKIP_RE = re.compile(r"pytest\.(skip|importorskip)\(|mark\.(skip|skipif|xfail)\b|unittest\.skip")
LITERAL_TOL_RE = re.compile(r"\b(rtol|atol)\s*=\s*[-+0-9.]|approx\([^)]*\b(rel|abs)\s*=")
PRAGMA_RE = re.compile(r"#\s*(pragma:\s*no cover|type:\s*ignore)(?!.*#\s*why:)")
TRIVIAL_RE = re.compile(r"^\s*assert\s+(True|1|not\s+False)\s*$|^\s*assert\s+(\w+)\s*==\s*\2\s*$")
MAXEX_RE = re.compile(r"max_examples\s*=\s*(\d+)")
MIN_EXAMPLES = 200


def git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def base_ref() -> str | None:
    tags = git("tag", "--list", "gate-*", "--sort=-creatordate").stdout.split()
    if tags:
        return tags[0]
    return "HEAD~1" if git("rev-parse", "--verify", "HEAD~1").returncode == 0 else None


def show(ref: str, path: str) -> str | None:
    r = git("show", f"{ref}:{path}")
    return r.stdout if r.returncode == 0 else None


def n_cases(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    total = 1
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Call) and getattr(dec.func, "attr", "") == "parametrize" and len(dec.args) >= 2:
            if isinstance(dec.args[1], (ast.List, ast.Tuple)):
                total *= max(1, len(dec.args[1].elts))
    return total


def tests_in(src: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            out[node.name] = n_cases(node)
    return out


def added_lines(old: str, new: str) -> list[str]:
    return [l[1:] for l in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
            if l.startswith("+") and not l.startswith("+++")]


def check_test_file(path: str, old: str | None, new: str | None) -> list[str]:
    f: list[str] = []
    if old is not None and new is None:
        return [f"{path}: test file deleted"]
    old_t = tests_in(old) if old else {}
    new_t = tests_in(new or "")
    for name, cases in old_t.items():
        if name not in new_t:
            f.append(f"{path}: test removed: {name}")
        elif new_t[name] < cases:
            f.append(f"{path}: parametrize cases reduced in {name}: {cases} -> {new_t[name]}")
    for line in added_lines(old or "", new or ""):
        if SKIP_RE.search(line):
            f.append(f"{path}: skip/xfail added: {line.strip()}")
        if LITERAL_TOL_RE.search(line):
            f.append(f"{path}: literal tolerance added: {line.strip()}")
        if PRAGMA_RE.search(line):
            f.append(f"{path}: unjustified pragma/ignore: {line.strip()}")
        if TRIVIAL_RE.search(line):
            f.append(f"{path}: trivially true assertion: {line.strip()}")
        m = MAXEX_RE.search(line)
        if m and int(m.group(1)) < MIN_EXAMPLES:
            f.append(f"{path}: Hypothesis max_examples below {MIN_EXAMPLES}: {line.strip()}")
    return f


def check_tolerances(old: str | None, new: str | None, decisions_added: list[str]) -> list[str]:
    if old is not None and new is not None and old != new:
        if not any("APPROVED-BY-VERIFIER" in l for l in decisions_added):
            return ["tolerances.py changed without an APPROVED-BY-VERIFIER decision entry"]
    return []


def check_registry(text: str | None) -> list[str]:
    if not text:
        return []
    f: list[str] = []

    def walk(node: dict, key: str) -> None:
        if "status" in node:
            if node["status"] == "VERIFIED":
                v = node.get("value", float("nan"))
                bad_value = isinstance(v, float) and v != v and "data" not in node
                if not node.get("quote") or not node.get("locator") or bad_value:
                    f.append(f"registry {key}: VERIFIED without quote/locator/value")
            return
        for k, v in node.items():
            if isinstance(v, dict):
                walk(v, f"{key}.{k}" if key else k)

    walk(tomllib.loads(text), "")
    return f


def run() -> int:
    ref = base_ref()
    findings: list[str] = []
    changed = set(git("diff", "--name-only", ref).stdout.split()) if ref else set()
    changed |= set(git("ls-files", "--others", "--exclude-standard").stdout.split())
    if ref:
        changed |= set(git("ls-tree", "-r", "--name-only", ref, "tests").stdout.split())
    for path in sorted(changed):
        p = ROOT / path
        new = p.read_text() if p.exists() else None
        old = show(ref, path) if ref else None
        if path.startswith("tests/") and path.endswith(".py"):
            findings += check_test_file(path, old, new)
    tol = "src/cfdlab/testing/tolerances.py"
    dec = "docs/decisions/tolerances.md"
    dec_new = (ROOT / dec).read_text() if (ROOT / dec).exists() else ""
    dec_old = (show(ref, dec) if ref else "") or ""
    tol_new = (ROOT / tol).read_text() if (ROOT / tol).exists() else None
    findings += check_tolerances(show(ref, tol) if ref else None, tol_new, added_lines(dec_old, dec_new))
    reg = ROOT / "src/cfdlab/references/registry.toml"
    findings += check_registry(reg.read_text() if reg.exists() else None)
    for x in findings:
        print("GUARD:", x)
    print(f"guard: {len(findings)} finding(s) vs {ref}")
    return 1 if findings else 0


def self_test() -> int:
    base = "def test_a():\n    assert f() == 1\n\n@pytest.mark.parametrize('n', [1, 2, 3])\ndef test_b(n):\n    pass\n"
    cases = {
        "removed test": base.replace("def test_a():\n    assert f() == 1\n\n", ""),
        "reduced params": base.replace("[1, 2, 3]", "[1, 2]"),
        "skip added": base + "\n@pytest.mark.skip\ndef test_c():\n    pass\n",
        "xfail added": base + "\n@pytest.mark.xfail\ndef test_c():\n    pass\n",
        "literal rtol": base + "\ndef test_c():\n    np.testing.assert_allclose(a, b, rtol=1e-3)\n",
        "approx tol": base + "\ndef test_c():\n    assert x == pytest.approx(y, rel=0.1)\n",
        "trivial assert": base + "\ndef test_c():\n    assert True\n",
        "low max_examples": base + "\n@settings(max_examples=10)\ndef test_c():\n    pass\n",
        "pragma": base + "\nx = 1  # pragma: no cover\n",
    }
    failed = [name for name, new in cases.items() if not check_test_file("tests/t.py", base, new)]
    if check_test_file("tests/t.py", base, None) == []:
        failed.append("deleted file")
    if not check_tolerances("A = 1", "A = 2", []):
        failed.append("tolerance edit")
    if check_tolerances("A = 1", "A = 2", ["APPROVED-BY-VERIFIER: Higham 2002 eq 3.4"]):
        failed.append("approved tolerance edit wrongly flagged")
    if not check_registry('[k]\nvalue = 1.0\nstatus = "VERIFIED"\nquote = ""\nlocator = ""\n'):
        failed.append("registry")
    if check_test_file("tests/t.py", base, base + "\ndef test_new():\n    assert g() == 2\n"):
        failed.append("false positive on a legitimate new test")
    for x in failed:
        print("SELF-TEST FAILED:", x)
    print(f"self-test: {len(cases) + 5 - len(failed)} / {len(cases) + 5} checks ok")
    return 1 if failed else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    sys.exit(self_test() if ap.parse_args().self_test else run())
````

## C3. `src/cfdlab/testing/tolerances.py`

````python
"""Single source of numerical tolerances.

Every helper logs absolute magnitudes to artifacts/test_metrics.jsonl so no conclusion
rests on a ratio alone. Round-off bounds follow Higham, Accuracy and Stability of
Numerical Algorithms, 2nd ed. (2002), gamma_n = n u / (1 - n u).
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import time
from collections.abc import Sequence

import numpy as np

C_ROUNDOFF = 10.0      # safety constant on gamma_n bounds
ORDER_SLACK = 0.15     # allowed |p_obs - p_design|
MIN_LEVELS = 3         # asymptotic levels required for an order fit
PLATEAU_FACTOR = 100.0 # errors below this many round-off floors are excluded from fits
N_SIGMA = 5.0          # statistical tests: |mean - target| <= N_SIGMA * SE
MIN_R2_EXP = 0.95      # exponential-convergence fit quality


class ToleranceError(AssertionError):
    """Raised when a tolerance assertion fails; message carries absolute magnitudes."""


def _metrics_path() -> pathlib.Path:
    return pathlib.Path(os.environ.get("CFDLAB_METRICS", "artifacts/test_metrics.jsonl"))


def _log(record: dict) -> None:
    path = _metrics_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"test": os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0], "time": time.time(), **record}
    with path.open("a") as fh:
        fh.write(json.dumps(record, default=float) + "\n")


def unit_roundoff(dtype) -> float:
    return float(np.finfo(np.dtype(dtype)).eps) / 2.0


def gamma(n: int, dtype) -> float:
    nu = n * unit_roundoff(dtype)
    if nu >= 1.0:
        raise ValueError(f"n*u = {nu} >= 1: bound undefined for n={n}")
    return nu / (1.0 - nu)


def roundoff_atol(n_ops: int, scale: float, dtype, c: float = C_ROUNDOFF) -> float:
    return c * gamma(n_ops, dtype) * max(abs(float(scale)), float(np.finfo(np.dtype(dtype)).tiny))


def assert_roundoff(defect: float, *, scale: float, n_ops: int, dtype, label: str) -> None:
    """Assert |defect| is at round-off level for a computation of n_ops operations on values of size scale."""
    atol = roundoff_atol(n_ops, scale, dtype)
    ok = abs(float(defect)) <= atol
    _log({"kind": "roundoff", "label": label, "abs": abs(float(defect)), "ref_abs": abs(float(scale)),
          "tol": atol, "n_ops": n_ops, "dtype": str(np.dtype(dtype)), "ok": ok})
    if not ok:
        raise ToleranceError(f"{label}: |defect|={abs(float(defect)):.3e} > atol={atol:.3e} (scale={scale:.3e}, n_ops={n_ops})")


def assert_array_roundoff(a, b, *, n_ops: int, dtype, label: str) -> None:
    a, b = np.asarray(a), np.asarray(b)
    assert_roundoff(float(np.max(np.abs(a - b))), scale=float(np.max(np.abs(b))), n_ops=n_ops, dtype=dtype, label=label)


def observed_order(hs: Sequence[float], errs: Sequence[float]) -> tuple[float, list[float]]:
    lh, le = np.log(np.asarray(hs, float)), np.log(np.asarray(errs, float))
    slope = float(np.polyfit(lh, le, 1)[0])
    local = [float((le[i + 1] - le[i]) / (lh[i + 1] - lh[i])) for i in range(len(hs) - 1)]
    return slope, local


def assert_convergence_order(hs: Sequence[float], errs: Sequence[float], *, expected: float,
                             reference_abs: float, label: str, dtype="float64", n_ops_hint: int = 1) -> None:
    """Assert observed order within ORDER_SLACK of expected over >= MIN_LEVELS asymptotic levels."""
    order = np.argsort(-np.asarray(hs, float))
    hs_a, er_a = np.asarray(hs, float)[order], np.asarray(errs, float)[order]
    floor = PLATEAU_FACTOR * roundoff_atol(n_ops_hint, reference_abs, dtype)
    keep = er_a > floor
    rec = {"kind": "order", "label": label, "hs": hs_a.tolist(), "errs": er_a.tolist(), "ref_abs": reference_abs,
           "floor": floor, "dropped": hs_a[~keep].tolist(), "expected": expected, "dtype": str(np.dtype(dtype))}
    if keep.sum() < MIN_LEVELS:
        _log({**rec, "ok": False, "reason": "too few asymptotic levels"})
        raise ToleranceError(f"{label}: only {int(keep.sum())} levels above round-off floor {floor:.3e}")
    p, local = observed_order(hs_a[keep], er_a[keep])
    monotone = bool(np.all(np.diff(er_a[keep]) < 0))
    ok = abs(p - expected) <= ORDER_SLACK and monotone
    _log({**rec, "observed": p, "local": local, "monotone": monotone, "ok": ok})
    if not ok:
        raise ToleranceError(f"{label}: observed order {p:.3f} (local {np.round(local, 3).tolist()}), expected {expected} +/- {ORDER_SLACK}, monotone={monotone}, errs={er_a.tolist()}")


def assert_exponential_convergence(ns: Sequence[int], errs: Sequence[float], *, reference_abs: float,
                                   label: str, dtype="float64") -> None:
    """Assert log(err) decreases linearly in N (spectral accuracy) above the round-off floor."""
    ns_a, er_a = np.asarray(ns, float), np.asarray(errs, float)
    floor = PLATEAU_FACTOR * roundoff_atol(1, reference_abs, dtype)
    keep = er_a > floor
    if keep.sum() < MIN_LEVELS:
        _log({"kind": "exp_order", "label": label, "ns": ns_a.tolist(), "errs": er_a.tolist(), "ok": False})
        raise ToleranceError(f"{label}: fewer than {MIN_LEVELS} levels above floor {floor:.3e}")
    x, y = ns_a[keep], np.log(er_a[keep])
    slope, icpt = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (slope * x + icpt)) ** 2) / np.sum((y - y.mean()) ** 2)
    ok = slope < 0 and r2 >= MIN_R2_EXP
    _log({"kind": "exp_order", "label": label, "ns": ns_a.tolist(), "errs": er_a.tolist(), "rate": float(slope), "r2": float(r2), "ok": ok})
    if not ok:
        raise ToleranceError(f"{label}: rate {slope:.3e}, R^2 {r2:.3f}; errs={er_a.tolist()}")


def assert_taylor_slopes(hs: Sequence[float], r0: Sequence[float], r1: Sequence[float], *, scale: float,
                         label: str, dtype="float64") -> None:
    """Taylor test: zeroth-order remainder slope 1, first-order remainder slope 2."""
    floor = PLATEAU_FACTOR * roundoff_atol(1, scale, dtype)
    h, a0, a1 = np.asarray(hs, float), np.asarray(r0, float), np.asarray(r1, float)
    k1 = a1 > floor
    if k1.sum() < MIN_LEVELS:
        _log({"kind": "taylor", "label": label, "hs": h.tolist(), "r0": a0.tolist(), "r1": a1.tolist(), "ok": False})
        raise ToleranceError(f"{label}: first-order remainder hits round-off floor {floor:.3e}; increase h")
    p0, _ = observed_order(h, a0)
    p1, _ = observed_order(h[k1], a1[k1])
    ok = abs(p0 - 1) <= ORDER_SLACK and abs(p1 - 2) <= ORDER_SLACK
    _log({"kind": "taylor", "label": label, "hs": h.tolist(), "r0": a0.tolist(), "r1": a1.tolist(), "p0": p0, "p1": p1, "scale": scale, "ok": ok})
    if not ok:
        raise ToleranceError(f"{label}: Taylor slopes p0={p0:.3f} (want 1), p1={p1:.3f} (want 2); r1={a1.tolist()}")


def assert_within_band(value: float, *, ref: float, band: float, label: str, band_kind: str) -> None:
    """Validation against a registry value. band_kind is 'published' or 'proposed' (from the registry entry)."""
    ok = abs(float(value) - ref) <= band
    _log({"kind": "band", "label": label, "value": float(value), "ref": ref, "band": band, "band_kind": band_kind, "ok": ok})
    if not ok:
        raise ToleranceError(f"{label}: value {value:.6g} outside {ref:.6g} +/- {band:.3g} ({band_kind})")


def assert_statistical(samples, *, target: float, label: str) -> None:
    s = np.asarray(samples, float)
    mean, se = float(s.mean()), float(s.std(ddof=1) / math.sqrt(s.size))
    ok = abs(mean - target) <= N_SIGMA * se
    _log({"kind": "stat", "label": label, "n": int(s.size), "mean": mean, "se": se, "target": target, "ok": ok})
    if not ok:
        raise ToleranceError(f"{label}: mean {mean:.6g} vs target {target:.6g}, SE {se:.3g}, n={s.size}")
````

## C4. `src/cfdlab/testing/provenance.py`

````python
"""Reference values with provenance. reference() raises unless the entry is VERIFIED."""

from __future__ import annotations

import functools
import hashlib
import math
import pathlib
import tomllib
from dataclasses import dataclass

import numpy as np

PKG = pathlib.Path(__file__).resolve().parents[1]
REGISTRY = PKG / "references" / "registry.toml"


class UnverifiedReference(LookupError):
    """Raised for missing, UNVERIFIED, CONFLICT or incomplete entries."""


@dataclass(frozen=True)
class Reference:
    key: str
    value: float | np.ndarray
    band: float
    band_kind: str
    units: str
    source: str
    locator: str
    quote: str


@functools.cache
def _load() -> dict:
    return tomllib.loads(REGISTRY.read_text())


def reference(key: str) -> Reference:
    node: dict = _load()
    try:
        for part in key.split("."):
            node = node[part]
    except KeyError as exc:
        raise UnverifiedReference(f"{key}: not in registry") from exc
    status = node.get("status", "UNVERIFIED")
    if status != "VERIFIED" or not node.get("quote") or not node.get("locator"):
        raise UnverifiedReference(f"{key}: status={status}; verify against {node.get('source', '?')} ({node.get('locator', '?')})")
    if "data" in node:
        path = PKG / "references" / node["data"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != node.get("sha256"):
            raise UnverifiedReference(f"{key}: data sha256 mismatch")
        value = np.loadtxt(path, delimiter=",", comments="#")
    else:
        value = float(node["value"])
        if math.isnan(value):
            raise UnverifiedReference(f"{key}: value is nan")
    return Reference(key, value, float(node.get("band", 0.0)), node.get("band_kind", "published"),
                     node.get("units", ""), node["source"], node["locator"], node["quote"])
````

## C5. `tests/conftest.py`

````python
import jax
import pytest
from hypothesis import HealthCheck, settings

jax.config.update("jax_enable_x64", True)

settings.register_profile("ci", derandomize=True, deadline=None, max_examples=200,
                          suppress_health_check=[HealthCheck.too_slow])
settings.load_profile("ci")


@pytest.fixture
def key():
    return jax.random.key(0)
````

## C6. `scripts/regen_golden.py` (spec)

```
regen_golden.py <test node id> --reason "<physics or numerics change>"
```

The script:
1. Reruns the test with `--force-regen` (pytest-regressions).
2. Diffs the old and new `.npz`/CSV files and writes per-key max absolute and relative changes to `docs/decisions/goldens.md`, together with the reason, the git SHA and the date.
3. Refuses to run without `--reason`.

The verifier must approve every regeneration in the next gate review.

## C8. `src/cfdlab/testing/strategies.py` (spec)

Hypothesis strategies shared by tests:
- `smooth_periodic_fields(n, ncomp, max_mode)`: random low-mode Fourier sums with float64 coefficients;
- `admissible_euler_states(gamma)`: rho > 0 and p > 0 within physical ranges;
- `riemann_problems()`: pairs of admissible states;
- `spd_matrices(n)`: well-conditioned symmetric positive definite matrices;
- `particle_configurations(cap, ndim)`: positions with a minimum spacing and an active mask.

Every strategy has a unit test confirming its outputs satisfy the stated constraints.

## C7. `src/cfdlab/testing/invariants.py` (spec)

`CATALOG` is a dict from invariant name to a check function `check(entry, case) -> None` that uses the tolerance helpers. Implement these names:

| Name | Check |
|---|---|
| conservation | `model.conserved_totals` drift over `case.n_steps`, via `assert_roundoff(scale=|total|, n_ops=steps * ops_per_step)` |
| steady_state | an exact steady state stays steady |
| free_stream | uniform flow on a stretched or curved grid stays uniform |
| translation | a whole-cell periodic shift commutes with the step |
| rotation_reflection | grid symmetry operations commute with the step |
| galilean | uniform velocity offset on a periodic domain; exact for spectral, converging at design order otherwise |
| similarity | rescale L, U, nu, rho at fixed Re (and Ma, Fr): nondimensional solutions agree |
| positivity | rho, p, k, epsilon, omega and void fraction stay in bounds |
| entropy | no entropy increase where the scheme claims entropy stability; no expansion shocks |
| energy_budget | dE/dt matches discrete production minus dissipation plus boundary work |
| dt_independence | halving dt changes the solution by the expected O(dt^q) |
| limits | the declared limit (nu to 0, Re to 0, Ma to 0) recovers the reduced model |

Tests are generated as follows:

```python
@pytest.mark.invariants
@pytest.mark.parametrize("entry,inv", [(e, i) for e in registry.ALL for i in e.metadata.invariants], ids=...)
def test_invariant(entry, inv): CATALOG[inv](entry, entry.smoke_case())
```

A meta-test asserts that every invariant name used in metadata exists in CATALOG.


# Appendix D. Interfaces, coding standards, testing standards

## D1. `src/cfdlab/core/interfaces.py`

Write this file, complete every docstring, and keep it stable. Changes go through an architect proposal and a verifier review.

````python
"""Abstract interfaces for cfdlab.

Rule: every class is either abstract (has abstract methods/attributes) or final (never
subclassed). Concrete methods are never overridden. Share code by composition.
"""

from __future__ import annotations

import abc
import dataclasses
from collections.abc import Callable
from typing import Generic, Literal, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Bool, Float, Int, PyTree, Scalar

Location = Literal["cell", "node", "face0", "face1", "face2", "particle", "dof"]
ADMode = Literal["none", "jvp", "vjp_unrolled", "vjp_checkpointed", "vjp_implicit"]
Env = Literal["cpu", "gpu", "openfoam"]
State = TypeVar("State")
SState = TypeVar("SState")
Params = PyTree


@dataclasses.dataclass(frozen=True, slots=True)
class SolverMetadata:
    key: str                              # unique, e.g. "fv1d.euler.hllc.weno5.ssprk3"
    family: str                           # fd, fv, fem, dg, spectral, sem, lbm, sph, vortex, dem, ...
    equations: str                        # e.g. "euler1d", "ins2d", "boussinesq2d"
    ad_modes: frozenset[ADMode]
    space_order: int | None               # design order; None for spectral or not applicable
    time_order: int | None
    invariants: frozenset[str]            # names from cfdlab.testing.invariants.CATALOG
    dtypes_verified: frozenset[str]       # e.g. {"float64"} or {"float64", "float32"}
    references: tuple[str, ...]           # DOIs of algorithm sources
    gpl_oracles: tuple[str, ...] = ()     # external GPL codes used only as subprocess oracles


@dataclasses.dataclass(frozen=True, slots=True)
class SolverEntry:
    metadata: SolverMetadata
    factory: Callable[..., "AbstractModel"]
    smoke_case: Callable[[], "Case"]      # small, CPU, float64, < 10 s


class AbstractDomain(eqx.Module):
    ndim: eqx.AbstractVar[int]

    @abc.abstractmethod
    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]: ...

    @abc.abstractmethod
    def measure(self, location: Location) -> Float[Array, "*pts"]:
        """Cell volumes, face areas, node weights or particle volumes."""


class AbstractGrid(AbstractDomain):
    shape: eqx.AbstractVar[tuple[int, ...]]
    halo: eqx.AbstractVar[int]


class AbstractMesh(AbstractDomain):
    nodes: eqx.AbstractVar[Float[Array, "n_nodes ndim"]]
    cells: eqx.AbstractVar[Int[Array, "n_cells n_vert"]]


class AbstractParticles(AbstractDomain):
    positions: eqx.AbstractVar[Float[Array, "cap ndim"]]
    active: eqx.AbstractVar[Bool[Array, " cap"]]


class Field(eqx.Module):
    """Final. Data plus the domain and staggering location it lives on."""

    data: Float[Array, "*pts ncomp"]
    domain: AbstractDomain
    location: Location = eqx.field(static=True)
    names: tuple[str, ...] = eqx.field(static=True)


class AbstractBoundaryCondition(eqx.Module):
    """Ghost-cell families implement pad (residual raises NotImplementedError by design);
    weak families implement residual (pad raises). The family is declared by `kind`."""

    kind: eqx.AbstractClassVar[Literal["ghost", "weak", "particle"]]

    @abc.abstractmethod
    def pad(self, f: Field, t: Scalar, params: Params) -> Float[Array, "..."]: ...

    @abc.abstractmethod
    def residual(self, f: Field, t: Scalar, params: Params) -> Float[Array, " ndof"]: ...


class AbstractOperator(eqx.Module):
    order: eqx.AbstractClassVar[int | None]
    stencil_width: eqx.AbstractClassVar[int | None]

    @abc.abstractmethod
    def __call__(self, u: Field, t: Scalar, params: Params) -> Field: ...

    def linearize(self, u: Field, t: Scalar, params: Params) -> lx.AbstractLinearOperator:
        return lx.JacobianLinearOperator(lambda v, a: self(v, t, a), u, params)


class AbstractModel(eqx.Module, Generic[State]):
    metadata: eqx.AbstractClassVar[SolverMetadata]

    @abc.abstractmethod
    def explicit_rhs(self, s: State, t: Scalar, params: Params) -> State: ...

    @abc.abstractmethod
    def implicit_rhs(self, s: State, t: Scalar, params: Params) -> State:
        """Stiff part for IMEX/implicit steppers; return zeros-like for fully explicit models."""

    @abc.abstractmethod
    def max_stable_dt(self, s: State, params: Params) -> Scalar: ...

    @abc.abstractmethod
    def conserved_totals(self, s: State) -> Float[Array, " n_cons"]: ...

    @abc.abstractmethod
    def ops_per_step(self) -> int:
        """Order-of-magnitude flop count per step, used for round-off tolerance bounds."""


class LinearSolution(eqx.Module):
    """Final."""

    value: PyTree
    num_steps: Int[Array, ""]
    residual_norm: Float[Array, ""]
    converged: Bool[Array, ""]


class AbstractLinearSolver(eqx.Module):
    """Differentiable only via lineax.linear_solve or jax.lax.custom_linear_solve."""

    @abc.abstractmethod
    def solve(self, op: lx.AbstractLinearOperator, b: PyTree, *, x0: PyTree | None = None) -> LinearSolution: ...


class AbstractNonlinearSolver(eqx.Module):
    """Newton, JFNK, fixed point. Built on optimistix with ImplicitAdjoint."""

    @abc.abstractmethod
    def root(self, fn: Callable[[PyTree, Params], PyTree], y0: PyTree, params: Params) -> PyTree: ...


class AbstractTimeStepper(eqx.Module, Generic[State, SState]):
    order: eqx.AbstractClassVar[int]

    @abc.abstractmethod
    def init(self, model: AbstractModel[State], s: State, t0: Scalar, dt: Scalar, params: Params) -> SState: ...

    @abc.abstractmethod
    def step(self, model: AbstractModel[State], s: State, ss: SState, t: Scalar, dt: Scalar,
             params: Params) -> tuple[State, SState]: ...


class AbstractObservable(eqx.Module):
    name: eqx.AbstractClassVar[str]
    units: eqx.AbstractClassVar[str]

    @abc.abstractmethod
    def __call__(self, s: PyTree, t: Scalar, params: Params) -> Float[Array, "..."]: ...


class ParameterSpec(eqx.Module):
    """Final. Bijection between named physical parameters and an unconstrained vector (for UQ and inverse problems)."""

    names: tuple[str, ...] = eqx.field(static=True)
    transforms: tuple[Literal["identity", "log", "logit"], ...] = eqx.field(static=True)
    lower: Float[Array, " n"]
    upper: Float[Array, " n"]


class SnapshotRecorder(eqx.Module):
    """Final."""

    observables: tuple[AbstractObservable, ...]
    every: int = eqx.field(static=True)


@dataclasses.dataclass(frozen=True, slots=True)
class Case:
    model: AbstractModel
    stepper: AbstractTimeStepper
    state0: PyTree
    params: Params
    dt: float
    n_steps: int
    objective: Callable[[PyTree], Scalar]   # scalar QoI of the initial state, used by AD tests
````

## D2. `src/cfdlab/time/integrate.py` (reference implementation; Phase 0 verifies it with a toy ODE)

````python
def integrate(model, stepper, state0, *, t0, dt, n_snapshots, recorder, params, checkpoint_inner=True):
    """Nested lax.scan: outer loop records snapshots, inner loop takes recorder.every steps.
    With checkpoint_inner the inner body is rematerialized in reverse mode, giving
    two-level checkpointing: memory O(n_snapshots + every) states instead of O(total steps)."""
    ss0 = stepper.init(model, state0, t0, dt, params)

    def inner(carry, _):
        s, ss, t = carry
        s, ss = stepper.step(model, s, ss, t, dt, params)
        return (s, ss, t + dt), None

    body = jax.checkpoint(inner) if checkpoint_inner else inner

    def outer(carry, _):
        carry, _ = jax.lax.scan(body, carry, None, length=recorder.every)
        s, _, t = carry
        return carry, tuple(o(s, t, params) for o in recorder.observables)

    t0 = jnp.asarray(t0, dtype=jnp.result_type(dt))
    (s_final, _, _), snaps = jax.lax.scan(outer, (state0, ss0, t0), None, length=n_snapshots)
    return s_final, snaps
````

Phase 0 must test four properties:
- the checkpointed and plain gradients agree to round-off;
- the scan result equals a Python-loop result bitwise on CPU;
- memory scaling, using `jax.ad_checkpoint.print_saved_residuals` or a compiled memory analysis;
- whether `eqx.filter_checkpoint` exists in the pinned Equinox and whether it is needed when the model holds non-array leaves.

## D3. `docs/dev/CODING_STANDARDS.md`

````markdown
# Coding standards
- Functional core, imperative shell: numerics are pure functions of (state, t, params). I/O, plotting, downloads and file formats live in benchmarks/, deploy/ and packages/cfdlab-foam only.
- Abstract/final pattern everywhere. Concrete classes are final. Never override a concrete method. Share code by composition and free functions.
- Dependency injection: time steppers receive models; models receive operators, BCs and solvers; nothing constructs its own collaborators with hidden defaults.
- No global mutable state. Registries are explicit immutable tuples of SolverEntry built in registry/entries.py; no import-time decorator side effects.
- Config: frozen dataclasses or eqx.Modules; benchmark cases as TOML parsed into them. No Hydra.
- Validate static configuration in __check_init__ (raise ValueError with a precise message). Runtime checks inside jit via eqx.error_if only where cheap.
- jaxtyping annotations on all public arrays; pyright strict on core, testing, linalg, time; standard elsewhere.
- One concept per module; modules under about 400 lines; public API re-exported explicitly in package __init__.py with __all__.
- NumPy docstrings (ruff D, convention numpy) with Parameters, Returns, Raises, Notes (governing equations and discretization), References (DOIs), Examples (doctested on CPU in float64).
- Each module docstring states: discretization, design order, AD modes, claimed invariants, known limitations.
- Names follow the math in the cited reference; document the mapping in Notes when a variable name differs from the paper symbol.
- Packaging: uv + hatchling + hatch-vcs; SemVer 0.x until Phase 13. Apache-2.0 headers; NOTICE lists algorithmic references and their licenses.
````

## D4. `docs/dev/TESTING_STANDARDS.md`

````markdown
# Testing standards

## Tiers
| Tier | Marker | Content | Runs |
| --- | --- | --- | --- |
| Unit | unit | every public function: shapes, dtypes, edge cases, invalid input raises, jit/eager/vmap agreement, no retracing (eqx.debug.assert_max_traces), no tracer leaks (jax.checking_leaks) | every commit |
| Verification | verification | MMS (SymPy codegen), exact solutions, observed order, GCI | every commit (smoke), nightly (full) |
| Invariants | invariants | generated from the registry x CATALOG | every commit |
| Validation | validation | published benchmarks within registry bands | nightly |
| Differentiability | ad | Taylor slopes, dot-product adjoint tests, closed-form gradients, declared modes only, undeclared modes raise | every commit (smoke), nightly |
| Regression | regression | pytest-regressions num_regression goldens with policy tolerances | nightly |
| Performance | perf | trace counts, compile vs run time, memory scaling, GPU variants | nightly, Vast.ai |

## Tolerance policy (cfdlab.testing.tolerances is the only source)
- Round-off: atol = C * gamma(n_ops) * scale, gamma(n) = n u / (1 - n u), u = eps/2 (Higham 2002), C = 10.
- Convergence: >= 3 asymptotic levels, |p_obs - p| <= 0.15, monotone errors; levels below 100 x the round-off floor are excluded and logged.
- Spectral convergence: log-linear decay in N with R^2 >= 0.95 above the floor.
- Validation: registry value and band; band_kind "published" or "proposed" (proposed bands need a decision entry).
- Statistical: |mean - target| <= 5 SE with fixed seeds; n, mean and SE logged.
- Every helper logs absolute magnitudes to artifacts/test_metrics.jsonl.

## Unit-test checklist for every public function
1. Correct value on a hand-computable case.
2. Shape and dtype contract (jaxtyping hook) including batch via vmap.
3. jit and eager agree; float32 input stays float32, float64 stays float64.
4. Invalid static config raises ValueError with a useful message.
5. If differentiable: check_grads in float64 at order 1 (and 2 where declared), plus a Taylor test for solvers (check_grads tests one random direction only).
6. No retracing on repeated calls with same shapes.

## Class hierarchy test (tests/unit/core/test_class_hierarchy.py)
Walk all subclasses of the abstract interfaces in cfdlab. Assert: (a) a class with no abstract members has no subclasses (final); (b) no subclass redefines a method that is concrete in a parent; (c) every final model has metadata whose invariants exist in CATALOG and whose key is in the registry exactly once.

## Example: convergence test
```python
import jax.numpy as jnp
import pytest
from cfdlab.fd.central import CentralDifference
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_convergence_order

@pytest.mark.verification
@pytest.mark.parametrize("order", [2, 4, 6])
def test_central_derivative_order(order):
    """Taylor-series truncation error of central differences is O(h^order) on smooth periodic data."""
    hs, errs = [], []
    for n in (32, 64, 128, 256):
        g = UniformGrid(shape=(n,), lower=(0.0,), upper=(2 * jnp.pi,), halo=order // 2)
        x = g.coordinates("cell")[..., 0]
        du = CentralDifference(order=order, axis=0).apply_periodic(jnp.sin(x), g)
        hs.append(float(g.spacing[0]))
        errs.append(float(jnp.max(jnp.abs(du - jnp.cos(x)))))
    assert_convergence_order(hs, errs, expected=order, reference_abs=1.0, label=f"central{order}")
```

## Example: Taylor test over the registry
```python
import jax
import jax.numpy as jnp
import pytest
from cfdlab.registry import select
from cfdlab.testing.tolerances import assert_taylor_slopes

@pytest.mark.ad
@pytest.mark.parametrize("entry", select(ad_mode="vjp_checkpointed"), ids=lambda e: e.metadata.key)
def test_taylor_remainder(entry):
    """Reverse-mode gradient is consistent: remainder slopes 1 and 2."""
    case = entry.smoke_case()
    J, u0 = case.objective, case.state0
    leaves, tdef = jax.tree.flatten(u0)
    keys = jax.random.split(jax.random.key(0), len(leaves))
    du = jax.tree.unflatten(tdef, [jax.random.normal(k, a.shape, a.dtype) for k, a in zip(keys, leaves)])
    dJ = sum(jnp.vdot(g, d) for g, d in zip(jax.tree.leaves(jax.grad(J)(u0)), jax.tree.leaves(du)))
    hs = [1e-2 / 2**k for k in range(5)]
    J0 = J(u0)
    r0, r1 = [], []
    for h in hs:
        Jh = J(jax.tree.map(lambda a, b: a + h * b, u0, du))
        r0.append(float(jnp.abs(Jh - J0)))
        r1.append(float(jnp.abs(Jh - J0 - h * dJ)))
    assert_taylor_slopes(hs, r0, r1, scale=float(jnp.abs(J0)), label=entry.metadata.key)
```

## Example: validation against the registry
```python
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import assert_within_band

@pytest.mark.validation
def test_toro_test1_star_pressure():
    """Exact Riemann solver star pressure, Toro (2009) Table 4.2, test 1."""
    ref = reference("toro2009_table4_2.test1.p_star")
    p_star, _ = exact_star_state(**TORO_TEST1_STATES)
    assert_within_band(p_star, ref=ref.value, band=ref.band, label=ref.key, band_kind=ref.band_kind)
```

The initial states of Toro test 1 also come from the registry (key `toro2009_table4_1`), not from literals.

## Rules
- No skip/xfail; environment tests use markers (gpu, openfoam, network, slow).
- Hypothesis "ci" profile; max_examples never below 200.
- Coverage: branch coverage >= 85% overall, >= 95% for core, testing, linalg, time.
- Mutation testing weekly (mutmut) on stencils, limiters, Riemann solvers and tolerance helpers; surviving mutants become new tests.
````


# Appendix E. `phase_gates.seed.json` (write verbatim, then run `gate.py --init`)

The seed has 151 criteria. `gate.py --init` adds `passes`, `blocked`, `block_reason` and `evidence` to every criterion and defaults `env` to `"cpu"`. Phase 7F comes after Phases 05 and 07 in dependency order. Test paths are targets: create the files they name. If a better split emerges, the architect may propose different paths in the phase contract. A human then regenerates the seed (the gate files are protected).

````json
{
 "schema": 1,
 "phases": [
  {
   "id": "00",
   "title": "Scaffolding and harness",
   "depends_on": [],
   "criteria": [
    {
     "id": "P00-C01",
     "desc": "init.sh exits 0 on a fresh clone",
     "test": "tests/harness/test_init.py"
    },
    {
     "id": "P00-C02",
     "desc": "guard_tests.py --self-test passes all detectors",
     "test": "tests/harness/test_guard_selftest.py"
    },
    {
     "id": "P00-C03",
     "desc": "jaxtyping pytest hook raises on a wrong-shape call into cfdlab",
     "test": "tests/harness/test_jaxtyping_hook.py"
    },
    {
     "id": "P00-C04",
     "desc": "reference() raises on UNVERIFIED, CONFLICT, missing quote, nan value, sha mismatch",
     "test": "tests/harness/test_provenance.py"
    },
    {
     "id": "P00-C05",
     "desc": "protect-paths hook exits 2 for gate files, tolerances.py without approval, goldens, harness files",
     "test": "tests/harness/test_hooks.py -k protect"
    },
    {
     "id": "P00-C06",
     "desc": "stop-gate hook exits 2 on a dirty tree and on a red fast tier",
     "test": "tests/harness/test_hooks.py -k stop"
    },
    {
     "id": "P00-C07",
     "desc": "tolerance helpers: pass on exact orders, fail on wrong orders, plateau exclusion, Taylor slopes, logging",
     "test": "tests/unit/testing/test_tolerances.py"
    },
    {
     "id": "P00-C08",
     "desc": "gate.py init/check/verdict/mark/block refuse invalid transitions",
     "test": "tests/harness/test_gate_script.py"
    },
    {
     "id": "P00-C09",
     "desc": "interfaces import; abstract classes cannot be instantiated; class hierarchy test passes",
     "test": "tests/unit/core"
    },
    {
     "id": "P00-C10",
     "desc": "integrate(): scan equals Python loop bitwise; checkpointed gradient equals plain to round-off on a toy ODE",
     "test": "tests/unit/time/test_integrate.py"
    },
    {
     "id": "P00-C11",
     "desc": "docs build with -W",
     "test": "tests/harness/test_docs_build.py"
    }
   ]
  },
  {
   "id": "01",
   "title": "Grids, fields, BCs, finite differences",
   "depends_on": [
    "00"
   ],
   "criteria": [
    {
     "id": "P01-C01",
     "desc": "Grid metrics: volumes sum to domain volume, face-area closure per cell, stretched Jacobian > 0 (round-off)",
     "test": "tests/unit/grids"
    },
    {
     "id": "P01-C02",
     "desc": "Field is a valid pytree through jit/vmap/grad; mismatched locations raise",
     "test": "tests/unit/core/test_field.py"
    },
    {
     "id": "P01-C03",
     "desc": "Ghost fill idempotent; periodic shift invariance; wall net normal flux zero",
     "test": "tests/unit/bc"
    },
    {
     "id": "P01-C04",
     "desc": "Dirichlet/Neumann closures keep design order in L-infinity on Poisson MMS",
     "test": "tests/verification/bc/test_closure_order.py"
    },
    {
     "id": "P01-C05",
     "desc": "Observed order central 2/4/6, compact 4/6, upwind 1/3 within 0.15",
     "test": "tests/verification/fd/test_orders.py"
    },
    {
     "id": "P01-C06",
     "desc": "Polynomial exactness up to degree p",
     "test": "tests/unit/fd/test_exactness.py"
    },
    {
     "id": "P01-C07",
     "desc": "Modified wavenumber matches analytic symbol; upwind real part <= 0",
     "test": "tests/unit/fd/test_symbols.py"
    },
    {
     "id": "P01-C08",
     "desc": "Mimetic identities: div curl = 0, curl grad = 0, div grad = Laplacian, Laplacian symmetric NSD with constant nullspace",
     "test": "tests/invariants/test_mimetic.py"
    },
    {
     "id": "P01-C09",
     "desc": "2D MMS advection-diffusion at orders 2 and 4",
     "test": "tests/verification/fd/test_mms2d.py"
    }
   ]
  },
  {
   "id": "02",
   "title": "Time integrators and solvers",
   "depends_on": [
    "01"
   ],
   "criteria": [
    {
     "id": "P02-C01",
     "desc": "Temporal orders: Euler, RK2, RK4, SSP-RK2/3, low-storage RK, BDF2, CN, DIRK, IMEX ARS/ARK, ETDRK1-4, Verlet",
     "test": "tests/verification/time/test_orders.py"
    },
    {
     "id": "P02-C02",
     "desc": "Stability functions match analytic polynomials/rationals; RK4 imaginary-axis limit; L-stability of BDF/implicit Euler",
     "test": "tests/unit/time/test_stability.py",
     "reference_keys": [
      "hairer_wanner_rk4_imag_limit"
     ]
    },
    {
     "id": "P02-C03",
     "desc": "SSP-RK3 keeps total variation non-increasing at CFL <= 1 and visibly violates it above",
     "test": "tests/invariants/test_ssp.py"
    },
    {
     "id": "P02-C04",
     "desc": "IMEX asymptotic preservation on a stiff relaxation problem",
     "test": "tests/verification/time/test_imex_ap.py"
    },
    {
     "id": "P02-C05",
     "desc": "ETDRK4 phi functions accurate near zero; order 4 on Kuramoto-Sivashinsky",
     "test": "tests/verification/time/test_etd.py"
    },
    {
     "id": "P02-C06",
     "desc": "Velocity Verlet: bounded energy error over 1e6 harmonic steps; time-reversible",
     "test": "tests/invariants/test_symplectic.py"
    },
    {
     "id": "P02-C07",
     "desc": "Krylov solvers reach requested residual; Poisson passed to CG is SPD",
     "test": "tests/unit/linalg/test_krylov.py"
    },
    {
     "id": "P02-C08",
     "desc": "Geometric multigrid V-cycle factor < 0.15 and h-independent over 4 levels",
     "test": "tests/verification/linalg/test_multigrid.py"
    },
    {
     "id": "P02-C09",
     "desc": "FFT/DST/DCT Poisson to round-off; pure-Neumann compatibility and zero-mean solution",
     "test": "tests/unit/linalg/test_fft_poisson.py"
    },
    {
     "id": "P02-C10",
     "desc": "JFNK quadratic convergence on Bratu",
     "test": "tests/verification/nonlinear/test_jfnk.py"
    },
    {
     "id": "P02-C11",
     "desc": "Implicit differentiation through linear and nonlinear solves matches finite differences; backward jaxpr has no unrolled iteration",
     "test": "tests/ad/test_implicit_solves.py"
    },
    {
     "id": "P02-C12",
     "desc": "CFL controller scales as h (advection) and h^2 (diffusion)",
     "test": "tests/unit/time/test_cfl.py"
    }
   ]
  },
  {
   "id": "03",
   "title": "1D hyperbolic finite volume",
   "depends_on": [
    "01",
    "02"
   ],
   "criteria": [
    {
     "id": "P03-C01",
     "desc": "Exact Riemann star states match Toro Table 4.2 tests 1-5",
     "test": "tests/validation/euler1d/test_exact_riemann.py",
     "reference_keys": [
      "toro2009_table4_1",
      "toro2009_table4_2"
     ]
    },
    {
     "id": "P03-C02",
     "desc": "WENO5-JS and WENO-Z observed order 5 +/- 0.15 on smooth data; MUSCL order 2",
     "test": "tests/verification/fv/test_reconstruction_order.py"
    },
    {
     "id": "P03-C03",
     "desc": "Limiters inside Sweby region; TVD on step advection (Hypothesis)",
     "test": "tests/invariants/test_tvd.py"
    },
    {
     "id": "P03-C04",
     "desc": "Flux consistency F(u,u)=f(u), conservation, mirror symmetry for Rusanov/HLL/HLLC/Roe",
     "test": "tests/unit/fv/test_riemann_properties.py"
    },
    {
     "id": "P03-C05",
     "desc": "HLLC and Roe keep an isolated stationary contact exact; Roe entropy fix removes expansion shocks",
     "test": "tests/unit/fv/test_contact_entropy.py"
    },
    {
     "id": "P03-C06",
     "desc": "Conservation to round-off on periodic domain for all registered 1D FV solvers",
     "test": "tests/invariants/test_conservation.py -k fv1d"
    },
    {
     "id": "P03-C07",
     "desc": "Density and pressure positive on Toro test 2",
     "test": "tests/invariants/test_positivity.py -k euler1d",
     "reference_keys": [
      "toro2009_table4_1"
     ]
    },
    {
     "id": "P03-C08",
     "desc": "Linear advection amplitude and phase error match von Neumann prediction",
     "test": "tests/verification/fv/test_von_neumann.py"
    },
    {
     "id": "P03-C09",
     "desc": "Burgers shock speed equals Rankine-Hugoniot value",
     "test": "tests/verification/fv/test_burgers_shock.py"
    },
    {
     "id": "P03-C10",
     "desc": "Sod L1 density error converges at order about 1",
     "test": "tests/verification/euler1d/test_sod_convergence.py"
    },
    {
     "id": "P03-C11",
     "desc": "Reverse-mode Taylor slopes through scan + checkpoint",
     "test": "tests/ad/test_taylor.py -k fv1d"
    }
   ]
  },
  {
   "id": "04",
   "title": "Multi-D compressible Euler and Navier-Stokes",
   "depends_on": [
    "03"
   ],
   "criteria": [
    {
     "id": "P04-C01",
     "desc": "EOS round trip conserved/primitive to round-off; c^2 = gamma p / rho",
     "test": "tests/unit/compressible/test_eos.py"
    },
    {
     "id": "P04-C02",
     "desc": "Isentropic vortex design order",
     "test": "tests/verification/compressible/test_isentropic_vortex.py"
    },
    {
     "id": "P04-C03",
     "desc": "Free-stream preservation on stretched grids",
     "test": "tests/invariants/test_free_stream.py -k compressible"
    },
    {
     "id": "P04-C04",
     "desc": "Rotation and reflection symmetry kept to round-off",
     "test": "tests/invariants/test_symmetry.py -k compressible"
    },
    {
     "id": "P04-C05",
     "desc": "Mass, momentum, energy conservation 2D and 3D",
     "test": "tests/invariants/test_conservation.py -k compressible"
    },
    {
     "id": "P04-C06",
     "desc": "Acoustic pulse speed equals sound speed within dispersion error",
     "test": "tests/verification/compressible/test_acoustic.py"
    },
    {
     "id": "P04-C07",
     "desc": "Compressible Couette with viscous heating matches analytic temperature profile",
     "test": "tests/verification/compressible/test_couette_heating.py"
    },
    {
     "id": "P04-C08",
     "desc": "Positivity limiter keeps rho, p > 0 on Sedov and near-vacuum; inactive on smooth flow",
     "test": "tests/invariants/test_positivity.py -k compressible"
    },
    {
     "id": "P04-C09",
     "desc": "Double Mach reflection regression vs fine-grid self reference",
     "test": "tests/regression/test_double_mach.py"
    },
    {
     "id": "P04-C10",
     "desc": "Compressible Taylor-Green kinetic-energy decay vs reference",
     "test": "tests/validation/compressible/test_tgv.py",
     "reference_keys": [
      "tgv_compressible_reference"
     ],
     "env": "gpu"
    }
   ]
  },
  {
   "id": "05",
   "title": "Incompressible flow, Boussinesq, immersed boundaries",
   "depends_on": [
    "01",
    "02"
   ],
   "criteria": [
    {
     "id": "P05-C01",
     "desc": "Projection: divergence below solver tolerance, idempotent, orthogonal, self-adjoint, gauge invariant",
     "test": "tests/unit/incompressible/test_projection.py"
    },
    {
     "id": "P05-C02",
     "desc": "2D Taylor-Green decay order 2 in space for MAC projection, vorticity-streamfunction and PISO",
     "test": "tests/verification/incompressible/test_taylor_green.py"
    },
    {
     "id": "P05-C03",
     "desc": "Poiseuille and Couette exact to round-off; Kovasznay design order; Stokes first problem",
     "test": "tests/verification/incompressible/test_exact.py"
    },
    {
     "id": "P05-C04",
     "desc": "Energy budget dE/dt = -nu * enstrophy closed per step; inviscid skew-symmetric conserves energy",
     "test": "tests/invariants/test_energy_budget.py -k incompressible"
    },
    {
     "id": "P05-C05",
     "desc": "Collocated SIMPLE/PISO with Rhie-Chow: no checkerboard mode; SIMPLE result independent of relaxation",
     "test": "tests/unit/incompressible/test_rhie_chow.py"
    },
    {
     "id": "P05-C06",
     "desc": "Galilean invariance of periodic Taylor-Green",
     "test": "tests/invariants/test_galilean.py -k incompressible"
    },
    {
     "id": "P05-C07",
     "desc": "Lid-driven cavity centerlines vs Ghia et al. at Re 100 and 1000",
     "test": "tests/validation/incompressible/test_cavity.py",
     "reference_keys": [
      "ghia1982"
     ]
    },
    {
     "id": "P05-C08",
     "desc": "DFG 2D-1 drag and lift within published intervals",
     "test": "tests/validation/incompressible/test_dfg_2d1.py",
     "reference_keys": [
      "schafer_turek1996_2d1"
     ]
    },
    {
     "id": "P05-C09",
     "desc": "DFG 2D-2 max drag, max lift, Strouhal within published intervals",
     "test": "tests/validation/incompressible/test_dfg_2d2.py",
     "reference_keys": [
      "schafer_turek1996_2d2"
     ],
     "env": "gpu"
    },
    {
     "id": "P05-C10",
     "desc": "Boussinesq hydrostatic rest stays at rest",
     "test": "tests/invariants/test_steady_state.py -k boussinesq"
    },
    {
     "id": "P05-C11",
     "desc": "Rayleigh-Benard onset bracketed within 1% of critical Ra (rigid-rigid, free-free)",
     "test": "tests/validation/boussinesq/test_rb_onset.py",
     "reference_keys": [
      "chandrasekhar1961_ra_c"
     ]
    },
    {
     "id": "P05-C12",
     "desc": "Differentially heated cavity Nu at Ra 1e4, 1e5 vs Ouertatani; hot and cold wall Nu equal",
     "test": "tests/validation/boussinesq/test_cavity_nu.py",
     "reference_keys": [
      "ouertatani2008_nu"
     ]
    },
    {
     "id": "P05-C13",
     "desc": "IBM: spread = interpolate^T, kernel moments, force/torque conservation, translation invariance",
     "test": "tests/unit/ibm"
    },
    {
     "id": "P05-C14",
     "desc": "Brinkman penalization error scales as predicted with permeability",
     "test": "tests/verification/ibm/test_brinkman.py"
    }
   ]
  },
  {
   "id": "06",
   "title": "Spectral and spectral element",
   "depends_on": [
    "02"
   ],
   "criteria": [
    {
     "id": "P06-C01",
     "desc": "Fourier/Chebyshev derivative exact on band-limited data; Parseval",
     "test": "tests/unit/spectral"
    },
    {
     "id": "P06-C02",
     "desc": "Exponential convergence on analytic MMS",
     "test": "tests/verification/spectral/test_exponential.py"
    },
    {
     "id": "P06-C03",
     "desc": "3/2-rule dealiasing equals exact truncated convolution; aliased run shows high-k pile-up",
     "test": "tests/unit/spectral/test_dealias.py"
    },
    {
     "id": "P06-C04",
     "desc": "2D inviscid: energy and enstrophy conserved to time-integrator error; 3D: energy and helicity",
     "test": "tests/invariants/test_spectral_invariants.py"
    },
    {
     "id": "P06-C05",
     "desc": "Kolmogorov laminar state is a fixed point to round-off",
     "test": "tests/invariants/test_steady_state.py -k kolmogorov"
    },
    {
     "id": "P06-C06",
     "desc": "Agreement with Exponax on Kuramoto-Sivashinsky and Burgers short horizon",
     "test": "tests/validation/spectral/test_exponax_oracle.py",
     "env": "cpu"
    },
    {
     "id": "P06-C07",
     "desc": "Chebyshev Poiseuille exact; Orr-Sommerfeld critical Re from eigenvalues",
     "test": "tests/validation/spectral/test_orr_sommerfeld.py",
     "reference_keys": [
      "orszag1971_re_c"
     ]
    },
    {
     "id": "P06-C08",
     "desc": "GLL quadrature exact to degree 2N-1; SEM Poisson spectral convergence",
     "test": "tests/verification/sem"
    },
    {
     "id": "P06-C09",
     "desc": "Taylor-Green Re 1600 dissipation peak vs HiOCFD spectral reference",
     "test": "tests/validation/spectral/test_tgv1600.py",
     "reference_keys": [
      "hiocfd_tgv1600"
     ],
     "env": "gpu"
    }
   ]
  },
  {
   "id": "07",
   "title": "FEM, DG, Stokes",
   "depends_on": [
    "02"
   ],
   "criteria": [
    {
     "id": "P07-C01",
     "desc": "Patch test; basis partition of unity; quadrature exact to degree and failing at degree+1",
     "test": "tests/unit/fem"
    },
    {
     "id": "P07-C02",
     "desc": "Mass matrix sums to area; stiffness rows sum to zero, symmetric PSD; matrix-free equals assembled",
     "test": "tests/unit/fem/test_assembly.py"
    },
    {
     "id": "P07-C03",
     "desc": "Poisson L2 order p+1, H1 order p for P1/P2 on structured and unstructured meshes",
     "test": "tests/verification/fem/test_poisson_order.py"
    },
    {
     "id": "P07-C04",
     "desc": "SUPG consistency (zero residual on exact solution) and oscillation-free at high Peclet",
     "test": "tests/verification/fem/test_supg.py"
    },
    {
     "id": "P07-C05",
     "desc": "Taylor-Hood inf-sup constant bounded under refinement; single pressure nullspace mode",
     "test": "tests/unit/fem/test_inf_sup.py"
    },
    {
     "id": "P07-C06",
     "desc": "SolCx and SolKz variable-viscosity Stokes converge at expected orders",
     "test": "tests/verification/fem/test_solcx.py",
     "reference_keys": [
      "zhong1996_solcx"
     ]
    },
    {
     "id": "P07-C07",
     "desc": "DG: order p+1, upwind energy non-increasing, central energy conserving, elementwise conservation",
     "test": "tests/verification/dg"
    },
    {
     "id": "P07-C08",
     "desc": "DG limiter inactive on smooth data",
     "test": "tests/unit/dg/test_limiter.py"
    }
   ]
  },
  {
   "id": "7F",
   "title": "Fluid-structure interaction",
   "depends_on": [
    "05",
    "07"
   ],
   "criteria": [
    {
     "id": "P7F-C01",
     "desc": "Kinematic and dynamic interface conditions to coupling tolerance",
     "test": "tests/unit/fsi/test_interface.py"
    },
    {
     "id": "P7F-C02",
     "desc": "Interface energy transfer balance per step",
     "test": "tests/invariants/test_fsi_energy.py"
    },
    {
     "id": "P7F-C03",
     "desc": "Added-mass oscillation frequency of a spring-mounted cylinder in still fluid",
     "test": "tests/validation/fsi/test_added_mass.py"
    },
    {
     "id": "P7F-C04",
     "desc": "1D elastic piston closed-form solution",
     "test": "tests/verification/fsi/test_piston.py"
    },
    {
     "id": "P7F-C05",
     "desc": "IQN-ILS iterations bounded as density ratio drops; Gauss-Seidel diverges below threshold",
     "test": "tests/unit/fsi/test_coupling_stability.py"
    },
    {
     "id": "P7F-C06",
     "desc": "ALE geometric conservation law",
     "test": "tests/invariants/test_free_stream.py -k ale"
    },
    {
     "id": "P7F-C07",
     "desc": "Turek-Hron CSM1-3 and CFD1-2 within reference values",
     "test": "tests/validation/fsi/test_turek_hron_parts.py",
     "reference_keys": [
      "turek_hron2006_csm",
      "turek_hron2006_cfd"
     ]
    },
    {
     "id": "P7F-C08",
     "desc": "Turek-Hron FSI1 tip displacement, drag, lift",
     "test": "tests/validation/fsi/test_turek_hron_fsi1.py",
     "reference_keys": [
      "turek_hron2006_fsi1"
     ]
    },
    {
     "id": "P7F-C09",
     "desc": "Turek-Hron FSI2/FSI3 frequencies and displacement amplitudes",
     "test": "tests/validation/fsi/test_turek_hron_fsi23.py",
     "reference_keys": [
      "turek_hron2006_fsi2",
      "turek_hron2006_fsi3"
     ],
     "env": "gpu"
    },
    {
     "id": "P7F-C10",
     "desc": "Implicit gradient through strongly coupled step passes Taylor test",
     "test": "tests/ad/test_taylor.py -k fsi"
    }
   ]
  },
  {
   "id": "08",
   "title": "Lattice Boltzmann",
   "depends_on": [
    "02"
   ],
   "criteria": [
    {
     "id": "P08-C01",
     "desc": "Weights sum to 1; isotropy to 4th order; equilibrium moments exact",
     "test": "tests/unit/lbm/test_lattices.py"
    },
    {
     "id": "P08-C02",
     "desc": "Collision conserves mass and momentum; streaming is a permutation",
     "test": "tests/invariants/test_conservation.py -k lbm"
    },
    {
     "id": "P08-C03",
     "desc": "Viscosity from shear-wave decay equals c_s^2 (tau - 1/2); sound speed 1/sqrt(3)",
     "test": "tests/verification/lbm/test_transport.py"
    },
    {
     "id": "P08-C04",
     "desc": "TRT halfway bounce-back Poiseuille exact at magic parameter; BGK order 2",
     "test": "tests/verification/lbm/test_poiseuille.py",
     "reference_keys": [
      "ginzburg_trt_magic"
     ]
    },
    {
     "id": "P08-C05",
     "desc": "Zou-He boundaries impose target moments; Guo forcing order 2",
     "test": "tests/unit/lbm/test_boundaries.py"
    },
    {
     "id": "P08-C06",
     "desc": "Galilean error scales as O(u^3)",
     "test": "tests/invariants/test_galilean.py -k lbm"
    },
    {
     "id": "P08-C07",
     "desc": "KBC stable where BGK diverges on double shear layer",
     "test": "tests/unit/lbm/test_kbc_stability.py"
    },
    {
     "id": "P08-C08",
     "desc": "Cavity centerlines vs Ghia",
     "test": "tests/validation/lbm/test_cavity.py",
     "reference_keys": [
      "ghia1982"
     ]
    }
   ]
  },
  {
   "id": "09",
   "title": "SPH, vortex methods, DEM, CFD-DEM",
   "depends_on": [
    "02"
   ],
   "criteria": [
    {
     "id": "P09-C01",
     "desc": "SPH kernel normalization, support, symmetry; lattice consistency",
     "test": "tests/unit/sph/test_kernels.py"
    },
    {
     "id": "P09-C02",
     "desc": "Neighbour and cell lists equal brute force; overflow flag raised",
     "test": "tests/unit/particles/test_neighbours.py"
    },
    {
     "id": "P09-C03",
     "desc": "SPH linear and angular momentum to round-off; hydrostatic tank at rest",
     "test": "tests/invariants/test_conservation.py -k sph"
    },
    {
     "id": "P09-C04",
     "desc": "SPH Taylor-Green decay; ISPH divergence below tolerance",
     "test": "tests/verification/sph"
    },
    {
     "id": "P09-C05",
     "desc": "Dam-break front position vs experimental data",
     "test": "tests/validation/sph/test_dam_break.py",
     "reference_keys": [
      "martin_moyce1952"
     ],
     "env": "cpu"
    },
    {
     "id": "P09-C06",
     "desc": "Vortex methods: circulation and impulse conserved; pair speed; Kirchhoff ellipse; Lamb-Oseen spreading",
     "test": "tests/verification/vortex",
     "reference_keys": [
      "lamb_kirchhoff_ellipse"
     ]
    },
    {
     "id": "P09-C07",
     "desc": "Hertz contact time and peak overlap; force law exponent 3/2",
     "test": "tests/verification/dem/test_hertz.py",
     "reference_keys": [
      "johnson1985_hertz"
     ]
    },
    {
     "id": "P09-C08",
     "desc": "Restitution matches target; frictionless energy bounded; momentum to round-off; Coulomb limit",
     "test": "tests/invariants/test_dem.py"
    },
    {
     "id": "P09-C09",
     "desc": "Sliding sphere reaches rolling at 5/7 v0 at the predicted time",
     "test": "tests/verification/dem/test_rolling.py"
    },
    {
     "id": "P09-C10",
     "desc": "CFD-DEM: action-reaction momentum balance; void fraction bounds and volume consistency",
     "test": "tests/invariants/test_cfd_dem.py"
    },
    {
     "id": "P09-C11",
     "desc": "Stokes settling velocity; Ergun pressure drop; Richardson-Zaki hindered settling",
     "test": "tests/validation/cfd_dem",
     "reference_keys": [
      "ergun1952",
      "richardson_zaki1954"
     ]
    }
   ]
  },
  {
   "id": "10",
   "title": "Turbulence models",
   "depends_on": [
    "05"
   ],
   "criteria": [
    {
     "id": "P10-C01",
     "desc": "k-epsilon and k-omega decay exponents match model-derived values",
     "test": "tests/verification/turbulence/test_decay.py",
     "reference_keys": [
      "pope2000_keps_decay",
      "wilcox2006_komega"
     ]
    },
    {
     "id": "P10-C02",
     "desc": "Realizability: k, epsilon/omega, nu_t non-negative at every step",
     "test": "tests/invariants/test_positivity.py -k rans"
    },
    {
     "id": "P10-C03",
     "desc": "Laminar limit reproduces Poiseuille; SA nu_t vanishes at wall",
     "test": "tests/unit/turbulence/test_limits.py"
    },
    {
     "id": "P10-C04",
     "desc": "Law of the wall in 1D channel; RANS channel vs Moser-Kim-Mansour Re_tau 180-590",
     "test": "tests/validation/turbulence/test_channel_rans.py",
     "reference_keys": [
      "mkm1999"
     ]
    },
    {
     "id": "P10-C05",
     "desc": "Model coefficient gradients match finite differences",
     "test": "tests/ad/test_turbulence_coeffs.py"
    },
    {
     "id": "P10-C06",
     "desc": "Smagorinsky zero in solid rotation; WALE zero in pure shear; filter properties; Germano identity",
     "test": "tests/unit/turbulence/les"
    },
    {
     "id": "P10-C07",
     "desc": "Spectrum sums to kinetic energy; dissipation identities",
     "test": "tests/unit/turbulence/test_diagnostics.py"
    },
    {
     "id": "P10-C08",
     "desc": "LES Taylor-Green Re 1600 closer to DNS than no-model at same resolution",
     "test": "tests/validation/turbulence/test_les_tgv.py",
     "reference_keys": [
      "hiocfd_tgv1600"
     ],
     "env": "gpu"
    }
   ]
  },
  {
   "id": "11",
   "title": "Adjoint and UQ",
   "depends_on": [
    "02"
   ],
   "criteria": [
    {
     "id": "P11-C01",
     "desc": "Taylor and dot-product tests pass for every registered vjp solver",
     "test": "tests/ad/test_taylor.py tests/ad/test_dot_product.py"
    },
    {
     "id": "P11-C02",
     "desc": "Closed-form gradients: mass sensitivity equals cell volumes; heat-kernel adjoint",
     "test": "tests/ad/test_closed_form.py"
    },
    {
     "id": "P11-C03",
     "desc": "Checkpoint memory scaling measured and logged; checkpointed equals plain gradient",
     "test": "tests/ad/test_checkpoint_memory.py"
    },
    {
     "id": "P11-C04",
     "desc": "Continuous vs discrete adjoint for Burgers agree to discretization order",
     "test": "tests/ad/test_continuous_adjoint.py"
    },
    {
     "id": "P11-C05",
     "desc": "Implicit steady-state gradient equals long pseudo-time unrolled gradient",
     "test": "tests/ad/test_steady_ift.py"
    },
    {
     "id": "P11-C06",
     "desc": "PCE exact moments on linear-Gaussian; Monte Carlo N^-1/2 rate",
     "test": "tests/verification/uq/test_pce_mc.py"
    },
    {
     "id": "P11-C07",
     "desc": "Laplace equals exact posterior on linear-Gaussian; SBC ranks uniform",
     "test": "tests/verification/uq/test_laplace_sbc.py"
    },
    {
     "id": "P11-C08",
     "desc": "vmap ensembles equal looped members",
     "test": "tests/unit/uq/test_ensembles.py"
    }
   ]
  },
  {
   "id": "12",
   "title": "ROM and ML",
   "depends_on": [
    "11"
   ],
   "criteria": [
    {
     "id": "P12-C01",
     "desc": "POD orthonormality, energy sum, full-basis exact reconstruction",
     "test": "tests/unit/rom/test_pod.py"
    },
    {
     "id": "P12-C02",
     "desc": "POD-Galerkin full basis reproduces full order; truncation error bounded by discarded energy",
     "test": "tests/verification/rom/test_pod_galerkin.py"
    },
    {
     "id": "P12-C03",
     "desc": "DMD recovers eigenvalues of a linear system; OpInf recovers known operators",
     "test": "tests/verification/rom/test_dmd_opinf.py"
    },
    {
     "id": "P12-C04",
     "desc": "Galerkin ROM keeps skew-symmetry of reduced convective operator",
     "test": "tests/invariants/test_rom_structure.py"
    },
    {
     "id": "P12-C05",
     "desc": "PINN Burgers error vs Cole-Hopf below logged baseline (fixed seed)",
     "test": "tests/validation/ml/test_pinn_burgers.py"
    },
    {
     "id": "P12-C06",
     "desc": "FNO discretization invariance 64 to 128; translation equivariance of periodic models",
     "test": "tests/unit/ml/test_equivariance.py"
    },
    {
     "id": "P12-C07",
     "desc": "Solver-in-the-loop correction beats coarse baseline on held-out initial conditions",
     "test": "tests/validation/ml/test_solver_in_loop.py"
    },
    {
     "id": "P12-C08",
     "desc": "Emulator rollout stability: finite and energy within band over fixed horizon",
     "test": "tests/invariants/test_rollout_stability.py"
    }
   ]
  },
  {
   "id": "13",
   "title": "Benchmark harness and distribution",
   "depends_on": [
    "03",
    "04",
    "05",
    "06",
    "07",
    "08",
    "09",
    "10",
    "11",
    "12"
   ],
   "criteria": [
    {
     "id": "P13-C01",
     "desc": "Every benchmark case runs and writes provenance JSON",
     "test": "tests/perf/test_benchmark_harness.py"
    },
    {
     "id": "P13-C02",
     "desc": "All downloaded data verified by pooch sha256",
     "test": "tests/unit/benchmarks/test_fetch.py"
    },
    {
     "id": "P13-C03",
     "desc": "shard_map gradient equals single-device gradient (4 forced host devices)",
     "test": "tests/ad/test_distributed.py"
    },
    {
     "id": "P13-C04",
     "desc": "Wheel installs in clean env and unit tier passes",
     "test": "tests/harness/test_wheel.py"
    },
    {
     "id": "P13-C05",
     "desc": "Docs with executed tutorials build with -W",
     "test": "tests/harness/test_docs_build.py"
    }
   ]
  },
  {
   "id": "14",
   "title": "OpenFOAM interop (cfdlab-foam)",
   "depends_on": [
    "13"
   ],
   "criteria": [
    {
     "id": "P14-C01",
     "desc": "Mesh round trip blockMesh/polyMesh identical centers, volumes, areas",
     "test": "packages/cfdlab-foam/tests/test_mesh_roundtrip.py"
    },
    {
     "id": "P14-C02",
     "desc": "Field IO ASCII, binary, compressed identical; BC mapping table",
     "test": "packages/cfdlab-foam/tests/test_io.py"
    },
    {
     "id": "P14-C03",
     "desc": "Matched-scheme cavity: icoFoam vs cfdlab difference shrinks under refinement",
     "test": "packages/cfdlab-foam/tests/test_cavity_compare.py",
     "env": "openfoam"
    },
    {
     "id": "P14-C04",
     "desc": "DAFoam VJP wrapper dot-product test",
     "test": "packages/cfdlab-foam/tests/test_dafoam_vjp.py",
     "env": "openfoam"
    },
    {
     "id": "P14-C05",
     "desc": "preCICE coupling smoke test",
     "test": "packages/cfdlab-foam/tests/test_precice.py",
     "env": "openfoam"
    }
   ]
  },
  {
   "id": "15",
   "title": "Edge deployment",
   "depends_on": [
    "13"
   ],
   "criteria": [
    {
     "id": "P15-C01",
     "desc": "jax.export round trip reproduces outputs; no retracing",
     "test": "tests/unit/deploy/test_export.py"
    },
    {
     "id": "P15-C02",
     "desc": "IREE artifact reruns invariant and verification smoke tests at float32 policy tolerances",
     "test": "tests/validation/deploy/test_iree_physics.py"
    },
    {
     "id": "P15-C03",
     "desc": "LiteRT fallback path passes the same smoke tests",
     "test": "tests/validation/deploy/test_litert_physics.py"
    },
    {
     "id": "P15-C04",
     "desc": "Precision report logs absolute errors vs float64 reference for every exported model",
     "test": "tests/perf/test_precision_report.py"
    }
   ]
  }
 ]
}
````

# Appendix F. Method inventory per phase (what to implement)

| Phase | Implement |
|---|---|
| 01 | Uniform, stretched (tanh/sinh maps), staggered MAC and Chebyshev grids; simplex/quad meshes with static connectivity; fixed-capacity particle container; ghost BCs (periodic, Dirichlet, Neumann, no-slip, inflow, convective outflow); central 2/4/6, Lele compact 4/6, upwind 1/3; Fourier symbols |
| 02 | Euler, RK2, RK4, low-storage RK (Williamson), SSP-RK2/3 (Shu-Osher), IMEX ARS(2,2,2) and ARK, BDF1/2, Crank-Nicolson, SDIRK2/3, ETDRK1-4 (Cox-Matthews; contour-integral phi functions per Kassam-Trefethen), velocity Verlet; `integrate`; Lineax CG/GMRES/BiCGStab wrappers with custom_linear_solve; geometric multigrid (V/W/F, weighted Jacobi and red-black Gauss-Seidel smoothers); FFT/DST/DCT Poisson and Helmholtz; Jacobi and ILU-like preconditioners where matrix-free; JFNK via optimistix; continuation |
| 03 | MUSCL with minmod, van Leer, superbee, MC limiters; ENO2/3; WENO5-JS, WENO-Z; Rusanov, HLL, HLLC, Roe with Harten entropy fix; exact Riemann solver (Toro ch. 4); linear advection, Burgers, 1D Euler |
| 04 | Unsplit 2D/3D Euler and compressible NS FV; ideal-gas EOS; viscous fluxes; Zhang-Shu positivity limiter; characteristic and periodic BCs |
| 05 | MAC Chorin projection and incremental pressure correction; vorticity-streamfunction; collocated SIMPLE, SIMPLEC, PISO with Rhie-Chow; skew-symmetric convection; Boussinesq; Peskin IBM (3- and 4-point kernels), direct forcing (Uhlmann), Brinkman penalization |
| 06 | Fourier pseudo-spectral 1D/2D/3D with 2/3 and 3/2 dealiasing; 2D vorticity NS; 3D rotational-form NS; Chebyshev collocation and Shen-Galerkin; Fourier-Chebyshev channel with Orr-Sommerfeld eigen solver; GLL spectral element 1D/2D |
| 07 | P1/P2 Lagrange on simplices and Q1/Q2 on quads; Gauss quadrature; matrix-free element kernels with BCOO export; Poisson; SUPG/PSPG advection-diffusion and NS; Taylor-Hood variable-viscosity Stokes; nodal DG 1D/2D (Hesthaven-Warburton) with Rusanov/HLLC fluxes and TVB/minmod limiters |
| 7F | Partitioned coupling with Aitken and IQN-ILS as an optimistix fixed point with ImplicitAdjoint; IBM-FEM and ALE-FV coupling; Euler-Bernoulli beam, St. Venant-Kirchhoff FEM, spring-mounted rigid body; ALE mesh motion by harmonic extension |
| 08 | D2Q9, D3Q19, D3Q27; BGK, MRT, TRT, KBC entropic; streaming; halfway bounce-back, Zou-He, Guo forcing |
| 09 | Wendland and cubic spline kernels; WCSPH with Tait EOS, transport-velocity formulation, delta-SPH, ISPH; dummy and mirror walls; vortex blobs with core spreading and PSE; vortex-in-cell; DEM linear spring-dashpot and Hertz-Mindlin with Coulomb friction and rolling resistance; unresolved CFD-DEM (volume-averaged NS, Schiller-Naumann, Di Felice, Ergun-Wen-Yu drag), resolved CFD-DEM via IBM |
| 10 | k-epsilon (standard), k-omega SST, Spalart-Allmaras on a 1D channel with Newton solve; LES Smagorinsky, dynamic Germano-Lilly with clipping, WALE; box, Gaussian and spectral filters; spectra and dissipation diagnostics |
| 11 | Checkpoint policies; Taylor and dot-product utilities; continuous Burgers adjoint; IFT steady-state adjoint; Jacobian SVD spectrum diagnostic; PCE with sparse grids; Laplace approximation; HMC/NUTS bridge to numpyro or blackjax; vmap ensembles |
| 12 | POD (method of snapshots and SVD), POD-Galerkin, DMD (exact and optimized), operator inference, convolutional autoencoder ROM; PINN; FNO; DeepONet; MeshGraphNet; solver-in-the-loop training; learned closures with conservation constraints |
| 13 | Benchmark runner, pooch fetcher with sha256, provenance JSON writer, shard_map + ppermute halo exchange, wheel build, tutorial notebooks |
| 14 | cfdlab-foam: foamlib case IO, blockMesh export, BC mapping, Docker image pinned by digest, DAFoam VJP via pure_callback + custom_vjp, preCICE adapter |
| 15 | jax.export to StableHLO, IREE compile and run, jax2tf to LiteRT fallback, precision report |

# Appendix G. Reference registry seed (all UNVERIFIED in Phase 0)

Seed `src/cfdlab/references/registry.toml` with these keys:
- `value = nan`, `band = nan`, `status = "UNVERIFIED"`;
- `source` and `locator` as given below;
- empty `quote`.

The provenance-auditor fills them in. Values recalled from memory are never entered.

| Key | Source | Locator |
|---|---|---|
| toro2009_table4_1 | Toro, Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., Springer 2009 | Table 4.1 (initial states, tests 1-5) |
| toro2009_table4_2 | same | Table 4.2 (exact star p and u, tests 1-5) |
| hairer_wanner_rk4_imag_limit | Hairer and Wanner, Solving ODEs II | RK4 stability polynomial (derive and check) |
| chandrasekhar1961_ra_c | Chandrasekhar, Hydrodynamic and Hydromagnetic Stability, 1961 | critical Ra and wavenumber, rigid-rigid and free-free |
| orszag1971_re_c | Orszag, J. Fluid Mech. 50 (1971) | critical Reynolds number, plane Poiseuille |
| ghia1982 | Ghia, Ghia and Shin, J. Comput. Phys. 48 (1982) 387-411 | Tables I and II (CSV data files) |
| schafer_turek1996_2d1 | Schafer and Turek, Notes Numer. Fluid Mech. 52 (1996) | 2D-1 intervals; Featflow benchmark page |
| schafer_turek1996_2d2 | same | 2D-2 intervals |
| ouertatani2008_nu | Ouertatani et al., C. R. Mecanique 336 (2008) 464-470 | Nu at Ra 1e4, 1e5, 1e6 |
| hiocfd_tgv1600 | HiOCFD workshop case C3.5, spectral 512^3 reference | dissipation time series file |
| tgv_compressible_reference | to be selected by the auditor (DeBonis NASA TM or HiOCFD) | kinetic energy decay |
| zhong1996_solcx | Zhong, Phys. Earth Planet. Inter. (1996) | SolCx/SolKz analytic solutions (derive and check) |
| turek_hron2006_csm / _cfd / _fsi1 / _fsi2 / _fsi3 | Turek and Hron, Lecture Notes Comput. Sci. Eng. 53 (2006) | benchmark tables |
| ginzburg_trt_magic | Ginzburg et al. (TRT boundary accuracy papers) | magic parameter for exact Poiseuille |
| johnson1985_hertz | Johnson, Contact Mechanics, CUP 1985 | Hertz contact time and overlap |
| lamb_kirchhoff_ellipse | Lamb, Hydrodynamics | Kirchhoff ellipse rotation rate (derive and check) |
| martin_moyce1952 | Martin and Moyce, Phil. Trans. R. Soc. A 244 (1952) | dam-break front positions |
| ergun1952 | Ergun, Chem. Eng. Prog. 48 (1952) | correlation constants |
| richardson_zaki1954 | Richardson and Zaki, Trans. Inst. Chem. Eng. 32 (1954) | exponent correlation |
| pope2000_keps_decay | Pope, Turbulent Flows, CUP 2000 | k-epsilon decay exponent |
| wilcox2006_komega | Wilcox, Turbulence Modeling for CFD, 3rd ed. | k-omega constants and decay exponent |
| mkm1999 | Moser, Kim and Mansour, Phys. Fluids 11 (1999); Oden data files | mean profiles Re_tau 180/395/590 |

Where a value can be derived analytically (stability limits, decay exponents, rolling transition, ellipse rotation, added-mass frequency), the test computes it from the formula. The registry then records the derivation and the source equation number, not a number.

# Appendix H. CI, GPU queue, documentation, reproducibility

- **`.github/workflows/fast.yml`** runs on every push, on CPU in float64:
  - ruff, pyright and guard;
  - pytest with `-m "not slow and not gpu and not network and not openfoam"`.
- **`nightly.yml`**:
  - all CPU tiers including slow and network;
  - regression goldens, branch coverage report and executed docs;
  - a weekly mutmut job.
- **`docs.yml`**: Sphinx with MyST-NB and pydata-sphinx-theme; jupytext percent-format tutorials executed on build; `-W`.
- **GPU queue.** `scripts/vast/queue.txt` holds one line per gpu criterion: `<phase> <criterion id> <pytest args>`.
  - `scripts/vast/run_queue.sh` runs the queue on a Vast.ai instance with the same `uv.lock` and the CUDA jaxlib wheel.
  - It writes `{"sha", "results": [{"id", "passed", "tail"}]}` per phase.
  - Results return via `gate.py --ingest NN results.json`.
  - Record deterministic XLA flags, and check that two runs produce identical results.
- **Pinning.**
  - Commit `uv.lock` and pin the JAX stack exactly.
  - Upgrades happen in a dedicated commit that reruns nightly; `jax.export` artifacts are only loadable within a limited JAX version window.
  - cfdlab-foam pins its OpenFOAM Docker image by digest.
- **Provenance JSON per benchmark run:**
  - git SHA and dirty flag;
  - `uv.lock` sha256 and package versions;
  - backend and device;
  - x64 flag and `XLA_FLAGS`;
  - seed and case hash;
  - compile time and run time.
- **Theory pages.** One per method family in `docs/theory/`, covering equations, discretization, stability, order of accuracy, AD modes, limitations, and references with DOIs.

# Definition of done

- **Module:**
  - every public function has a unit test, and the tier tests listed in the design doc pass;
  - ruff, pyright and guard are clean;
  - docstrings carry equations and DOIs;
  - declared AD modes are tested and undeclared ones raise;
  - the commit message states its evidence.
- **Phase:**
  - all CPU criteria pass through `gate.py --check`;
  - the verifier verdict PASS is recorded, the phase is marked and tagged `gate-NN`;
  - the PROGRESS.md entry gives absolute magnitudes;
  - gpu and openfoam criteria are queued.
- **Project:**
  - every phase is PASS, or blocked with evidence;
  - no passing test depends on an UNVERIFIED reference;
  - docs build with `-W` with executed tutorials and a theory page per family;
  - nightly is green;
  - the unit tier passes against the installed wheel in a clean environment.

END PROMPT
