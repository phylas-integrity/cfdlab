"""Registry rows of the Phase 08 lattice Boltzmann models (contract docs/design/phase-08.md sections 4 and 9).

Identity rule: each row's metadata is the model class's own ``metadata`` ClassVar and the row's factory builds
that class. Counts are taken over ``family = "lbm"`` rows only, never ``len(ALL)`` (docs/decisions/interfaces.md,
shape of ``ALL``).
"""

import pytest

from cfdlab import registry
from cfdlab.lbm import models as M
from cfdlab.lbm.cases import LBM_ROWS, ROW_CLASSES
from cfdlab.lbm.models import AbstractLatticeBoltzmannModel
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.testing.invariants import CATALOG, invariant_cases

pytestmark = pytest.mark.unit

ROWS = [
    ("lbm.d2q9.bgk", M.LBMD2Q9BGK, "10.1103/PhysRev.94.511"),
    ("lbm.d2q9.trt", M.LBMD2Q9TRT, "10.4208/cicp.2008.v3.p427"),
    ("lbm.d2q9.mrt", M.LBMD2Q9MRT, "10.1103/PhysRevE.61.6546"),
    ("lbm.d2q9.kbc", M.LBMD2Q9KBC, "10.1103/PhysRevE.90.031302"),
    ("lbm.d3q19.bgk", M.LBMD3Q19BGK, "10.1103/PhysRev.94.511"),
    ("lbm.d3q19.trt", M.LBMD3Q19TRT, "10.4208/cicp.2008.v3.p427"),
    ("lbm.d3q27.bgk", M.LBMD3Q27BGK, "10.1103/PhysRev.94.511"),
    ("lbm.d3q27.trt", M.LBMD3Q27TRT, "10.4208/cicp.2008.v3.p427"),
    ("lbm.d3q27.kbc", M.LBMD3Q27KBC, "10.1103/PhysRevE.90.031302"),
]
CLAIMS = frozenset({"conservation", "translation", "rotation_reflection"})
AD_MODES = frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
# Phase 08 contract open question Q6 pre-registered fallback (Phase 11 P11-C01 floor failure): KBC declares no AD mode
KBC_KEYS = frozenset({"lbm.d2q9.kbc", "lbm.d3q27.kbc"})
COMMON_REFS = ("10.1209/0295-5075/17/6/001", "10.1007/978-3-319-44649-3")  # Qian et al. 1992; Kruger et al. 2017
LBM = tuple(registry.select(family="lbm"))


def test_nine_lbm_rows_in_order():
    """Section 4: exactly nine family = 'lbm' rows, unique keys, in registry order; LBM_ROWS are those entries."""
    keys = registry.keys(LBM)
    assert keys == tuple(r[0] for r in ROWS)
    assert len(set(keys)) == len(keys) == 9
    assert tuple(LBM) == LBM_ROWS
    assert tuple(r[1] for r in ROWS) == ROW_CLASSES


@pytest.mark.parametrize(("key", "cls", "collision_doi"), ROWS, ids=[r[0] for r in ROWS])
def test_row_metadata(key, cls, collision_doi):
    """Identity rule and section 4 metadata: lbm_ns, orders 2 and 2, claims, AD modes, float64, refs, no oracle."""
    entry = registry.get(key)
    meta = entry.metadata
    assert meta is cls.metadata
    assert meta.key == key
    assert (meta.family, meta.equations, meta.space_order, meta.time_order) == ("lbm", "lbm_ns", 2, 2)
    assert meta.invariants == CLAIMS
    assert meta.invariants <= set(CATALOG)
    assert meta.ad_modes == (frozenset() if key in KBC_KEYS else AD_MODES)
    assert meta.dtypes_verified == frozenset({"float64"})
    assert meta.references == (*COMMON_REFS, collision_doi)
    assert meta.gpl_oracles == ()
    assert entry.refine is None


@pytest.mark.parametrize("mode", sorted(AD_MODES))
@pytest.mark.parametrize("key", sorted(KBC_KEYS))
def test_kbc_rows_refuse_ad_modes(key, mode):
    """Phase 08 Q6 fallback (KICKOFF rule "undeclared modes raise a clear error"): require_ad_mode refuses KBC."""
    with pytest.raises(ValueError, match="not declared"):
        require_ad_mode(registry.get(key), mode)


@pytest.mark.parametrize(("key", "cls", "collision_doi"), ROWS, ids=[r[0] for r in ROWS])
def test_factory_builds_row_class(key, cls, collision_doi):
    """The factory is make_model of the row class: it builds cls on a periodic box with the given tau."""
    d = 2 if ".d2q9." in key else 3
    model = registry.get(key).factory(shape=(4,) * d, tau=0.7)
    assert type(model) is cls
    assert isinstance(model, AbstractLatticeBoltzmannModel)
    assert model.collision.tau == 0.7
    assert model.lattice.name == cls.row_lattice


def test_generated_case_count():
    """Section 4: the LBM claims generate 27 CATALOG cases (9 rows x 3 invariants)."""
    cases = invariant_cases(LBM)
    assert len(cases) == 27
    assert {inv for _, inv in cases} == CLAIMS
