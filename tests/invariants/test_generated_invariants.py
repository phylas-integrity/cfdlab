"""Invariant tests generated from the registry and the invariants CATALOG (KICKOFF Appendix C7).

One test per (registered solver, claimed invariant). HARNESS_ENTRIES (the Identity fixture)
are appended so the generator is never empty in early phases; an empty parametrize is a
collection error (empty_parameter_set_mark = "fail_at_collect"), never a skip.
"""

import pytest

from cfdlab import registry
from cfdlab.testing.fixtures import HARNESS_ENTRIES
from cfdlab.testing.invariants import CATALOG, case_id, invariant_cases

CASES = invariant_cases((*registry.ALL, *HARNESS_ENTRIES))


@pytest.mark.invariants
@pytest.mark.parametrize(("entry", "inv"), CASES, ids=case_id)
def test_invariant(entry, inv):
    """Run CATALOG[inv] on the entry's smoke case; each check names its law in its docstring."""
    CATALOG[inv](entry, entry.smoke_case())


@pytest.mark.invariants
def test_every_claimed_invariant_is_generated():
    """Meta-test: the generated cases cover every invariant claimed in registry metadata."""
    claimed = {(e.metadata.key, i) for e in (*registry.ALL, *HARNESS_ENTRIES) for i in e.metadata.invariants}
    generated = {(e.metadata.key, i) for e, i in CASES}
    assert claimed == generated
    assert all(i in CATALOG for _, i in generated)
