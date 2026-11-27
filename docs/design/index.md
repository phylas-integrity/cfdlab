# Phase contracts

The architect writes one contract per phase, `docs/design/phase-NN.md`, before any code for that
phase. Each contract lists modules and typed public signatures, the abstract class each final
class implements, AD modes, claimed invariants, tests per tier mapped to criterion ids,
reference keys, and algorithm references with DOIs. The verifier reviews it against
`phase_gates.json` and returns CONTRACT-OK before building starts.

Phase 0 (scaffolding and harness) is specified directly by KICKOFF_FULL.md and has no separate
contract.

```{toctree}
:glob:
:maxdepth: 1

phase-*
```
