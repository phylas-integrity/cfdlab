"""Registry rows of the Phase 04 compressible models (contract docs/design/phase-04.md sections 9.2 and 14).

Identity rule: each row's metadata is the model class's own ``metadata`` ClassVar and the row's factory builds
that class. Counts are taken over keys containing ``.compressible.`` only, never ``len(ALL)``
(docs/decisions/interfaces.md, shape of ``ALL``). Runtime rule: every smoke case (build, one SSPRK3 step,
objective) runs in at most 10 s including compile (the 2026-11-23 runtime ruling, section 14).
"""

import time

import jax.numpy as jnp
import pytest

from cfdlab import registry
from cfdlab.bc.ghost import Periodic
from cfdlab.compressible import models as M
from cfdlab.testing.invariants import CATALOG, invariant_cases
from cfdlab.testing.tolerances import assert_positive

pytestmark = pytest.mark.unit

SMOKE_BUDGET_S = 10.0
BASE = {"conservation", "translation", "free_stream", "rotation_reflection"}
# Contract section 14.4 remedy (amendment 19): row 1 keeps BASE, row 2 positivity only, rows 3 to 5 none.
ROWS = [
    ("fv2d.compressible.euler.hllc.muscl_vanleer.ssprk3", M.Euler2DHLLCMUSCLVanLeer, BASE),
    ("fv2d.compressible.euler.hllc.muscl_vanleer_zs.ssprk3", M.Euler2DHLLCMUSCLVanLeerZS, {"positivity"}),
    ("fv3d.compressible.euler.hllc.muscl_vanleer.ssprk3", M.Euler3DHLLCMUSCLVanLeer, set()),
    ("fv2d.compressible.ns.hllc.muscl_vanleer.ssprk3", M.NS2DHLLCMUSCLVanLeer, set()),
    ("fv3d.compressible.ns.hllc.muscl_vanleer.ssprk3", M.NS3DHLLCMUSCLVanLeer, set()),
]
COMPRESSIBLE = tuple(e for e in registry.select() if ".compressible." in e.metadata.key)


def test_five_unique_keys():
    """Section 9.2: exactly the five keys contain '.compressible.', each registered once."""
    keys = registry.keys(COMPRESSIBLE)
    assert sorted(keys) == sorted(r[0] for r in ROWS)
    assert len(set(keys)) == len(keys) == 5


@pytest.mark.parametrize(("key", "cls", "invariants"), ROWS, ids=[r[0] for r in ROWS])
def test_row_metadata_is_class_metadata(key, cls, invariants):
    """Hierarchy rule (c) and the identity rule: metadata is cls.metadata; the factory builds cls."""
    entry = registry.get(key)
    assert entry.metadata is cls.metadata
    assert entry.metadata.invariants == invariants
    assert entry.metadata.invariants <= set(CATALOG)
    d = cls.components.ndim
    model = entry.factory(
        shape=(4,) * d,
        lower=(0.0,) * d,
        upper=(1.0,) * d,
        rules=tuple((Periodic(), Periodic()) for _ in range(d)),
        gamma=1.4,
        gas_constant=1.0,
        mu=0.01 if cls.components.viscous else 0.0,
    )
    assert type(model) is cls
    assert entry.refine is None


def test_generated_case_count():
    """Sections 9.2 and 14.4 (amendment 19): the kept claims generate 5 CATALOG cases (4 on row 1 + 1 positivity)."""
    cases = invariant_cases(COMPRESSIBLE)
    assert len(cases) == 5
    assert sum(inv == "positivity" for _, inv in cases) == 1


@pytest.mark.parametrize("entry", COMPRESSIBLE, ids=lambda e: e.metadata.key)
def test_smoke_case_fast_and_finite(entry):
    """Section 14: smoke case build, one SSPRK3 step and objective in at most 10 s including compile; finite."""
    t0 = time.perf_counter()
    case = entry.smoke_case()
    value = case.objective(case.state0)
    value.block_until_ready()
    elapsed = time.perf_counter() - t0
    assert_positive([SMOKE_BUDGET_S - elapsed], scale=SMOKE_BUDGET_S, label=f"{entry.metadata.key}:runtime")
    assert value.shape == ()
    assert bool(jnp.isfinite(value))
    assert bool(jnp.all(jnp.isfinite(case.state0)))
