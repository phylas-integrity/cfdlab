# Phase 00: scaffolding and harness

Phase 0 is specified directly by KICKOFF_FULL.md (Appendices A to H) rather than by an architect
contract. Criteria and their tests:

| Criterion | Test |
| --- | --- |
| P00-C01 init.sh exits 0 on a fresh clone | tests/harness/test_init.py |
| P00-C02 guard self-test | tests/harness/test_guard_selftest.py |
| P00-C03 jaxtyping hook | tests/harness/test_jaxtyping_hook.py |
| P00-C04 reference() refusals | tests/harness/test_provenance.py |
| P00-C05 protect-paths hook | tests/harness/test_hooks.py -k protect |
| P00-C06 stop-gate hook | tests/harness/test_hooks.py -k stop |
| P00-C07 tolerance helpers | tests/unit/testing/test_tolerances.py |
| P00-C08 gate.py transitions | tests/harness/test_gate_script.py |
| P00-C09 interfaces and class hierarchy | tests/unit/core |
| P00-C10 integrate() | tests/unit/time/test_integrate.py |
| P00-C11 docs build with -W | tests/harness/test_docs_build.py |

Measured findings that changed the reference code (integrate memory, postponed annotations in
interfaces) are in docs/decisions/integrate.md and docs/decisions/interfaces.md.
