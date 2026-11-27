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
