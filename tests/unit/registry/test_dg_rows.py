"""Registry rows of the Phase 07 DG models (contract docs/design/phase-07.md sections 4 and 14).

Identity rule: each row's metadata is the model class's own ``metadata`` ClassVar and the row's factory builds
that class. Counts are taken over ``family="dg"`` rows only, never ``len(ALL)`` (docs/decisions/interfaces.md,
shape of ``ALL``). Single writer: Phase 07 build step 25.
"""

import pytest

from cfdlab import registry
from cfdlab.dg.models import (
    DGAdvectionCentral1D,
    DGAdvectionUpwind1D,
    DGAdvectionUpwind2D,
    DGBurgersRusanovTVB1D,
    DGEulerHLLCTVB1D,
)
from cfdlab.testing.invariants import CATALOG

pytestmark = pytest.mark.unit

ROWS = [
    ("dg1d.advection.upwind.p3.ssprk3", DGAdvectionUpwind1D, "advection1d", {"conservation", "entropy"}),
    ("dg1d.advection.central.p3.ssprk3", DGAdvectionCentral1D, "advection1d", {"conservation"}),
    ("dg1d.burgers.rusanov.tvb.p2.ssprk3", DGBurgersRusanovTVB1D, "burgers1d", {"conservation"}),
    ("dg1d.euler.hllc.tvb.p2.ssprk3", DGEulerHLLCTVB1D, "euler1d", {"conservation"}),
    ("dg2d.advection.upwind.p2.ssprk3", DGAdvectionUpwind2D, "advection2d", {"conservation", "entropy"}),
]
CLAIMED = {"conservation", "entropy"}


@pytest.mark.parametrize(("key", "cls", "equations", "invariants"), ROWS, ids=[r[0] for r in ROWS])
def test_row_metadata_is_class_metadata(key, cls, equations, invariants):
    """Hierarchy rule (c) and the identity rule: one dg row per key, metadata is cls.metadata, factory builds cls."""
    entry = registry.get(key)
    assert entry.metadata is cls.metadata
    m = cls.metadata
    assert (m.key, m.family, m.equations) == (key, "dg", equations)
    assert m.invariants == invariants
    assert m.invariants <= CLAIMED <= set(CATALOG)
    assert registry.keys(registry.select(family="dg")).count(key) == 1
    assert type(entry.factory()) is cls
    assert type(entry.smoke_case().model) is cls


@pytest.mark.parametrize("entry", registry.select(family="dg"), ids=lambda e: e.metadata.key)
def test_row_common_fields(entry):
    """Section 4: time_order 3, float64, no GPL oracle, DOI references, no refinement family."""
    m = entry.metadata
    assert m.time_order == 3
    assert m.space_order in (3, 4)
    assert m.ad_modes in (
        frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
        frozenset({"jvp"}),
    )
    assert m.dtypes_verified == frozenset({"float64"})
    assert m.gpl_oracles == ()
    assert m.references
    assert all(r.startswith("10.") for r in m.references)
    assert entry.refine is None


def test_dg_row_count():
    """Exactly the five Phase 07 rows have family 'dg' (per-family count, never len(ALL))."""
    keys = registry.keys(registry.select(family="dg"))
    assert sorted(keys) == sorted(r[0] for r in ROWS)


def test_dg_claims_generate_seven_cases():
    """Section 7: the minimal claim set gives 7 generated invariant cases (conservation x 5, entropy x 2)."""
    claims = [(e.metadata.key, i) for e in registry.select(family="dg") for i in e.metadata.invariants]
    assert len(claims) == 7
    assert sum(i == "entropy" for _, i in claims) == 2
