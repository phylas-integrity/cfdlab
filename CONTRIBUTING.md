# Contributing to cfdlab

cfdlab is developed phase by phase under the rules in KICKOFF.md. In short:

1. Set up: `uv sync --frozen` (uv 0.13.8, Python 3.13). New dependencies need a note in
   docs/decisions/deps.md.
2. Every phase starts from a contract in docs/design/phase-NN.md that the verifier has approved.
3. Write tests first, then the implementation. Every public function has a unit test in
   tests/unit mirroring the src path; each test docstring names the law, theorem or benchmark it
   checks and its reference key.
4. Float assertions use cfdlab.testing.tolerances only. Reference values come only from
   cfdlab.testing.provenance.reference(key), which refuses entries that are not VERIFIED against
   a primary source.
5. Never loosen a tolerance, delete or weaken a test, add skip or xfail, reduce Hypothesis
   examples or hand-edit goldens, phase_gates.json or harness files. scripts/guard_tests.py and
   the Claude Code hooks enforce this.
6. Before committing: `uv run ruff check . && uv run ruff format --check . && uv run pyright`,
   `uv run python scripts/guard_tests.py`, and the fast tier
   `uv run pytest -m "not slow and not gpu and not network and not openfoam" -x -q`.
7. Commit messages: `<phase>/<module>: <what> | tests: <n> passed | evidence: <key magnitudes>`.
   No `--no-verify`, force-push, rebase or history rewriting.
8. Never copy or paraphrase GPL code. Implement from papers and textbooks, and cite DOIs.
9. Prose in docs, docstrings and messages contains no em-dashes.

Licensed under Apache-2.0; by contributing you agree your contribution is licensed the same way.
