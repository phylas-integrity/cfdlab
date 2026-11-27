"""Registry rows of the Phase 06 spectral models (contract docs/design/phase-06.md sections 4 and 14).

Identity rule: each row's metadata is the model class's own ``metadata`` ClassVar and the row's factory
builds that class. Counts are taken over ``family="spectral"`` rows only, never ``len(ALL)``
(docs/decisions/interfaces.md, shape of ``ALL``). Single writer: Phase 06 build step 10.
"""

import pytest

from cfdlab import registry
from cfdlab.spectral.models1d import Burgers1D, KuramotoSivashinsky1D
from cfdlab.spectral.ns2d import KolmogorovFlow2D, VorticityNS2D
from cfdlab.spectral.ns3d import RotationalNS3D
from cfdlab.testing.invariants import CATALOG

pytestmark = pytest.mark.unit

ROWS = [
    ("spectral.burgers1d", Burgers1D, "burgers1d", {"conservation"}),
    ("spectral.ks1d", KuramotoSivashinsky1D, "ks1d", {"conservation"}),
    ("spectral.ins2d.vorticity", VorticityNS2D, "ins2d", {"dt_independence"}),
    ("spectral.ins2d.kolmogorov", KolmogorovFlow2D, "ins2d.kolmogorov", {"steady_state"}),
    ("spectral.ins3d.rotational", RotationalNS3D, "ins3d", {"conservation"}),
]


@pytest.mark.parametrize(("key", "cls", "equations", "invariants"), ROWS, ids=[r[0] for r in ROWS])
def test_row_metadata_is_class_metadata(key, cls, equations, invariants):
    """Hierarchy rule (c) and the identity rule: one spectral row per key, metadata is cls.metadata."""
    entry = registry.get(key)
    assert entry.metadata is cls.metadata
    m = cls.metadata
    assert (m.key, m.family, m.equations) == (key, "spectral", equations)
    assert m.invariants == invariants
    assert m.invariants <= set(CATALOG)
    assert registry.keys(registry.select(family="spectral")).count(key) == 1
    assert isinstance(entry.factory(), cls)


@pytest.mark.parametrize("entry", registry.select(family="spectral"), ids=lambda e: e.metadata.key)
def test_row_common_fields(entry):
    """Section 4: ad_modes {jvp, vjp_unrolled, vjp_checkpointed}, no design orders, float64, no GPL oracle."""
    m = entry.metadata
    assert m.ad_modes == frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
    assert (m.space_order, m.time_order) == (None, None)
    assert m.dtypes_verified == frozenset({"float64"})
    assert m.gpl_oracles == ()
    assert all(r.startswith("10.") for r in m.references)
    assert entry.refine is None


def test_spectral_row_count():
    """Exactly the five Phase 06 rows have family 'spectral' (per-family count, never len(ALL))."""
    keys = registry.keys(registry.select(family="spectral"))
    assert sorted(keys) == sorted(r[0] for r in ROWS)
