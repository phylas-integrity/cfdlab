"""Registry rows of the Phase 05 incompressible models (contract docs/design/phase-05.md sections 9 and 14).

Identity rule (contract review 6): each row's metadata is the model class's own ``metadata`` ClassVar, so claims
change only through the class and the row cannot diverge from it; the row's factory builds that class. Counts
are taken within each row's family and equations (docs/decisions/interfaces.md, shape of ``ALL``), never over
``len(ALL)``. Multi-writer, append-only file: steps 7, 9 and 13 each append exactly one case to ``ROWS``.
"""

import pytest

from cfdlab import registry
from cfdlab.incompressible.boussinesq import BoussinesqMAC
from cfdlab.incompressible.collocated import CollocatedNavierStokes
from cfdlab.incompressible.mac_model import MACNavierStokes
from cfdlab.incompressible.vorticity import VorticityStreamfunction

pytestmark = pytest.mark.unit

ROWS = [
    ("fv2d.ins.collocated.rhiechow", CollocatedNavierStokes, "fv", "ins2d"),
    ("fd2d.ins.mac.projection", MACNavierStokes, "fd", "ins2d"),
    ("fd2d.ins.vorticity.arakawa", VorticityStreamfunction, "fd", "ins2d"),
    ("fd2d.boussinesq.mac.projection", BoussinesqMAC, "fd", "boussinesq2d"),
]


@pytest.mark.parametrize(("key", "cls", "family", "equations"), ROWS, ids=[r[0] for r in ROWS])
def test_row_metadata_is_class_metadata(key, cls, family, equations):
    """Hierarchy rule (c) and the identity rule: one row per key in its family, metadata is cls.metadata."""
    entry = registry.get(key)
    assert entry.metadata is cls.metadata
    assert cls.metadata.key == key
    assert (entry.metadata.family, entry.metadata.equations) == (family, equations)
    family_keys = registry.keys(registry.select(family=family, equations=equations))
    assert family_keys.count(key) == 1
    assert isinstance(entry.factory(), cls)
