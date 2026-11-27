"""Unit tests of `cfdlab.compressible.models`, contract docs/design/phase-04.md sections 2.3, 9.1 and 9.2.

Laws checked: each row delegates to its ``FiniteVolumeND`` (conservative update ``du/dt = -sum_d (G^d_{k+1} -
G^d_k)/dx_d``, LeVeque 2002 doi:10.1017/CBO9780511791253); ``max_stable_dt`` is the ``cfl = 1`` step ``1 /
max(sum_d (|v_d| + c)/dx_d)`` of section 2.2 (hand value on a uniform state, ``c = sqrt(gamma p / rho)``); the
operation counts of section 2.2; and the symmetry actions are exactly the elements of the grid symmetry group under
which the boundary data are invariant (amendment 12 rule (a)), each an exact index permutation with sign flips.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab import registry
from cfdlab.bc.ghost import Extrapolate, Periodic
from cfdlab.compressible import models as M
from cfdlab.compressible.bc import FarField, NoSlipWall, SlipWall
from cfdlab.compressible.cases import make_model
from cfdlab.compressible.eos import IdealGas, conserved_to_primitive, primitive_to_conserved
from cfdlab.compressible.laws import EulerSweep3D
from cfdlab.compressible.positivity import ZhangShuLimiter
from cfdlab.compressible.semidiscrete import FiniteVolumeND
from cfdlab.compressible.viscous import ViscousFlux
from cfdlab.fv.reconstruction.constant import PiecewiseConstant
from cfdlab.fv.reconstruction.limiters import Minmod, VanLeer
from cfdlab.fv.reconstruction.muscl import MUSCL
from cfdlab.fv.riemann.fluxes import HLLC, Rusanov
from cfdlab.fv.semidiscrete import OPS_PER_FACE
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.invariants import CATALOG
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit
SLOW = pytest.mark.slow  # kept on cases whose idle cost would push the fast part past 60 s with the translation test

GAMMA = 1.4
EOS = IdealGas(GAMMA, 1.0)
P = Periodic()
NAMES = [
    "Euler2DHLLCMUSCLVanLeer",
    "Euler2DHLLCMUSCLVanLeerZS",
    "Euler3DHLLCMUSCLVanLeer",
    "NS2DHLLCMUSCLVanLeer",
    "NS3DHLLCMUSCLVanLeer",
]
# Section 9.2 table: class -> (key, equations, ndim, variables, viscous, positivity).
TABLE = {
    "Euler2DHLLCMUSCLVanLeer": ("fv2d.compressible.euler.hllc.muscl_vanleer.ssprk3", "euler2d", 2, "primitive", 0, 0),
    "Euler2DHLLCMUSCLVanLeerZS": (
        "fv2d.compressible.euler.hllc.muscl_vanleer_zs.ssprk3",
        "euler2d",
        2,
        "conservative",
        0,
        1,
    ),
    "Euler3DHLLCMUSCLVanLeer": ("fv3d.compressible.euler.hllc.muscl_vanleer.ssprk3", "euler3d", 3, "primitive", 0, 0),
    "NS2DHLLCMUSCLVanLeer": ("fv2d.compressible.ns.hllc.muscl_vanleer.ssprk3", "cns2d", 2, "primitive", 1, 0),
    "NS3DHLLCMUSCLVanLeer": ("fv3d.compressible.ns.hllc.muscl_vanleer.ssprk3", "cns3d", 3, "primitive", 1, 0),
}
COMMON_DOIS = {
    "10.1007/b79761",
    "10.1016/0021-9991(79)90145-1",
    "10.1007/BF01414629",
    "10.1137/S1064827593260140",
    "10.1016/0021-9991(88)90177-5",
}
ZS_DOI = "10.1016/j.jcp.2010.08.016"
SG_DOI = "10.1007/978-3-662-52919-5"
CLASSES = [getattr(M, n) for n in NAMES]
COMPRESSIBLE_ROWS = tuple(e for e in registry.select() if ".compressible." in e.metadata.key)
# Contract section 14.4 remedy (amendment 19): generated claims kept per row.
CLAIMS = {
    "Euler2DHLLCMUSCLVanLeer": frozenset({"conservation", "translation", "free_stream", "rotation_reflection"}),
    "Euler2DHLLCMUSCLVanLeerZS": frozenset({"positivity"}),
    "Euler3DHLLCMUSCLVanLeer": frozenset(),
    "NS2DHLLCMUSCLVanLeer": frozenset(),
    "NS3DHLLCMUSCLVanLeer": frozenset(),
}


def _model(cls, shape=None, rules=None, lower=None, upper=None, maps=None):
    d = cls.components.ndim
    shape = shape or ((6, 5) if d == 2 else (4, 4, 4))
    return make_model(
        cls,
        shape=shape,
        lower=lower or (0.0,) * d,
        upper=upper or (1.0,) * d,
        rules=rules or tuple((P, P) for _ in range(d)),
        maps=maps,
        betas=None if maps is None else (1.2,) * d,
        gamma=GAMMA,
        gas_constant=1.0,
        mu=0.01 if cls.components.viscous else 0.0,
    )


def _state(shape, seed=0, dtype=jnp.float64):
    """Return generic admissible conserved data: rho, p in [0.8, 1.2], |v_d| <= 0.5, no symmetry."""
    rng = np.random.default_rng(seed)
    d = len(shape)
    w = np.concatenate(
        [
            1.0 + 0.2 * rng.uniform(-1, 1, (*shape, 1)),
            0.5 * rng.uniform(-1, 1, (*shape, d)),
            1.0 + 0.2 * rng.uniform(-1, 1, (*shape, 1)),
        ],
        axis=-1,
    )
    return primitive_to_conserved(EOS, jnp.asarray(w, dtype=dtype))


def test_registry_order_and_components():
    """Section 9.1/9.2: COMPRESSIBLE_MODELS lists the five finals in registry order with the table's components."""
    assert [c.__name__ for c in M.COMPRESSIBLE_MODELS] == NAMES
    for cls in CLASSES:
        _, _, ndim, variables, viscous, positivity = TABLE[cls.__name__]
        assert cls.components == M.CompressibleComponents(
            ndim, MUSCL, VanLeer, HLLC, variables, bool(viscous), bool(positivity)
        )


@pytest.mark.parametrize("cls", CLASSES, ids=NAMES)
def test_metadata_table(cls):
    """Section 9.2 common metadata: fv family, orders (3, 2), float64, jvp only, claims and DOI references."""
    key, equations, _, _, viscous, positivity = TABLE[cls.__name__]
    m = cls.metadata
    assert (m.key, m.family, m.equations) == (key, "fv", equations)
    assert (m.time_order, m.space_order) == (3, 2)
    assert m.dtypes_verified == frozenset({"float64"})
    assert m.ad_modes == frozenset({"jvp"})
    assert m.invariants == CLAIMS[cls.__name__]
    refs = set(m.references)
    assert len(refs) == len(m.references)
    assert refs == COMMON_DOIS | ({ZS_DOI} if positivity else set()) | ({SG_DOI} if viscous else set())


def _rebuild(s, **kw):
    f = {
        k: getattr(s, k) for k in ("law", "reconstruction", "flux", "grid", "bc", "variables", "viscous", "positivity")
    }
    return FiniteVolumeND(**{**f, **kw})


def _mismatch(rule):
    """Return (class, scheme) whose scheme differs from the row components in exactly the named component."""
    e2, zs, e3 = M.Euler2DHLLCMUSCLVanLeer, M.Euler2DHLLCMUSCLVanLeerZS, M.Euler3DHLLCMUSCLVanLeer
    s2 = _model(e2).scheme
    if rule == "dimension":
        return e2, _model(e3).scheme
    if rule == "law":
        return e2, eqx.tree_at(lambda s: s.law, s2, EulerSweep3D(eos=EOS))
    if rule == "reconstruction":
        return e2, eqx.tree_at(lambda s: s.reconstruction, s2, PiecewiseConstant())
    if rule == "limiter":
        return e2, eqx.tree_at(lambda s: s.reconstruction, s2, MUSCL(Minmod()))
    if rule == "flux":
        return e2, eqx.tree_at(lambda s: s.flux, s2, Rusanov())
    if rule == "variables":
        return e2, _rebuild(s2, variables="conservative")
    if rule == "viscous":
        return e2, _rebuild(s2, viscous=ViscousFlux(EOS, 0.01, 0.72))
    assert rule == "positivity"
    return zs, _rebuild(_model(zs).scheme, positivity=None)


RULES = ["dimension", "law", "reconstruction", "limiter", "flux", "variables", "viscous", "positivity"]


@pytest.mark.parametrize("entry", COMPRESSIBLE_ROWS, ids=lambda e: e.metadata.key)
def test_translation_compressible(entry):
    """Contract section 14.4: a periodic grid shift commutes with one step (translation invariance) on every row.

    Selected by key over the five ``.compressible.`` rows, with no invariant filter, so it gates the dropped
    ``translation`` claims of amendment 19.
    """
    CATALOG["translation"](entry, entry.smoke_case())


@pytest.mark.parametrize("rule", RULES)
def test_invalid_config_raises(rule):
    """Section 2.3: AbstractCompressibleModel.__check_init__ rejects a scheme that differs in one component."""
    cls, scheme = _mismatch(rule)
    with pytest.raises(ValueError, match=rule):
        cls(scheme=scheme)


def test_positivity_row_accepts_its_scheme():
    """Section 2.3 positive case: the ZS row accepts conservative variables with a ZhangShuLimiter(1e-13)."""
    m = _model(M.Euler2DHLLCMUSCLVanLeerZS)
    assert isinstance(m.scheme.positivity, ZhangShuLimiter)
    assert m.scheme.variables == "conservative"


@pytest.mark.parametrize(
    "cls", [pytest.param(c, marks=SLOW) if c is M.Euler3DHLLCMUSCLVanLeer else c for c in CLASSES], ids=NAMES
)
def test_methods_delegate_to_scheme(cls):
    """Section 9.1: every AbstractModel method is the scheme's (rhs, rate, totals, ops, law parts, primitives)."""
    m = _model(cls)
    s = m.scheme
    u = _state(s.grid.shape, seed=3)
    assert bool(jnp.array_equal(m.explicit_rhs(u, 0.0, {}), s.rhs(u, 0.0, {})))
    zero = m.implicit_rhs(u, 0.0, {})
    assert zero.shape == u.shape
    assert not bool(jnp.any(zero))
    ref = 1.0 / float(s.rate(u))
    assert_roundoff(float(m.max_stable_dt(u, {})) - ref, scale=ref, n_ops=1, dtype="float64", label="1/rate")
    assert bool(jnp.array_equal(m.conserved_totals(u), s.totals(u)))
    assert m.ops_per_step() == s.ops_per_step()
    pp = m.positive_parts(u)
    assert pp.shape == (*u.shape[:-1], 2)
    assert bool(jnp.array_equal(pp, s.law.positive_parts(u)))
    assert bool(jnp.array_equal(m.primitive(u), conserved_to_primitive(EOS, u)))


@pytest.mark.parametrize(
    ("cls", "n_ops"),
    [(CLASSES[0], 652800), (CLASSES[1], None), (CLASSES[2], 360000), (CLASSES[3], 1305600), (CLASSES[4], 720000)],
    ids=NAMES,
)
def test_ops_per_step_hand_values(cls, n_ops):
    """Section 2.2: 3 x n_faces x (D + 2) x (100 [+ 100 viscous]) on the smoke grids (16, 16) and (4, 4, 4)."""
    m = _model(cls, shape=(16, 16) if cls.components.ndim == 2 else (4, 4, 4))
    if n_ops is None:
        assert m.ops_per_step() == m.scheme.ops_per_step()
        assert m.ops_per_step() >= 652800
    else:
        assert m.ops_per_step() == n_ops


@pytest.mark.parametrize("cls", [CLASSES[0], CLASSES[2]], ids=[NAMES[0], NAMES[2]])
def test_uniform_state_hand_values(cls):
    """Uniform state: rhs = 0 (free stream), primitive = (rho, v, p), dt_1 = 1/sum_d((|v_d| + c) n_d) (section 2.2)."""
    m = _model(cls)
    shape, d = m.scheme.grid.shape, cls.components.ndim
    w = (*(1.2, 0.3, -0.2, 0.1, 0.9)[: d + 1], 0.9)
    u = primitive_to_conserved(EOS, jnp.broadcast_to(jnp.asarray(w), (*shape, d + 2)))
    c = math.sqrt(GAMMA * 0.9 / 1.2)
    rate = sum((abs(w[1 + k]) + c) * shape[k] for k in range(d))
    dt1 = float(m.max_stable_dt(u, {}))
    assert_roundoff(dt1 - 1.0 / rate, scale=1.0 / rate, n_ops=4 * d, dtype="float64", label="dt_1")
    assert_array_roundoff(
        m.primitive(u), jnp.broadcast_to(jnp.asarray(w), u.shape), n_ops=8, dtype="float64", label="primitive"
    )
    rhs = m.explicit_rhs(u, 0.0, {})
    scale = float(jnp.max(jnp.abs(u))) * max(shape)
    assert_roundoff(float(jnp.max(jnp.abs(rhs))), scale=scale, n_ops=OPS_PER_FACE, dtype="float64", label="free stream")


NS0 = NoSlipWall((0.0, 0.0), 1.0)
LID = NoSlipWall((1.0, 0.0), 1.0)
FF0 = FarField((1.0, 0.0, 0.0, 1.0))
FFV0 = FarField((1.0, 0.3, 0.0, 1.0))
FF3 = FarField((1.0, 0.3, 0.0, 0.0, 1.0))
SW, EX = SlipWall(), Extrapolate()
ALL2 = ("reflect0", "reflect1", "rotate01", "swap01")
ALL3 = ("reflect0", "reflect1", "reflect2", "rotate01", "rotate12", "swap02")
# (id, ndim, shape, upper, rules, expected names); amendment 12 rule (a).
SYMMETRY_CASES = [
    ("periodic_square", 2, (6, 6), None, ((P, P), (P, P)), ALL2),
    ("periodic_rect_cells", 2, (6, 5), None, ((P, P), (P, P)), ("reflect0", "reflect1")),
    ("periodic_rect_extent", 2, (6, 6), (1.0, 2.0), ((P, P), (P, P)), ("reflect0", "reflect1")),
    ("slip_square", 2, (6, 6), None, ((SW, SW), (SW, SW)), ALL2),
    ("periodic_slip", 2, (6, 6), None, ((P, P), (SW, SW)), ("reflect0", "reflect1")),
    ("slip_extrapolate", 2, (6, 6), None, ((P, P), (SW, EX)), ("reflect0",)),
    ("resting_walls", 2, (6, 6), None, ((NS0, NS0), (NS0, NS0)), ALL2),
    ("unequal_temperature", 2, (6, 6), None, ((P, P), (NS0, NoSlipWall((0.0, 0.0), 2.0))), ("reflect0",)),
    ("moving_lid", 2, (6, 6), None, ((NS0, NS0), (NS0, LID)), ()),
    ("farfield_rest", 2, (6, 6), None, ((FF0, FF0), (FF0, FF0)), ALL2),
    ("farfield_v0_axis1", 2, (6, 6), None, ((P, P), (FFV0, FFV0)), ("reflect1",)),
    ("periodic_cube", 3, (4, 4, 4), None, ((P, P),) * 3, ALL3),
    ("farfield_v0_axis2", 3, (4, 4, 4), None, ((P, P), (P, P), (FF3, FF3)), ("reflect1", "reflect2")),
]


@pytest.mark.parametrize(
    ("ndim", "shape", "upper", "rules", "names"), [c[1:] for c in SYMMETRY_CASES], ids=[c[0] for c in SYMMETRY_CASES]
)
def test_symmetry_actions_compressible(ndim, shape, upper, rules, names):
    """Section 9.1 with amendment 12 (a): an action is offered iff the boundary data are invariant under it."""
    cls = M.Euler2DHLLCMUSCLVanLeer if ndim == 2 else M.Euler3DHLLCMUSCLVanLeer
    m = _model(cls, shape=shape, rules=rules, upper=upper)
    assert isinstance(m.scheme.grid, UniformGrid)
    assert tuple(n for n, _ in m.symmetry_actions()) == names


def test_symmetry_actions_amendment12_negatives():
    """Amendment 12: a moving lid and v_0 != 0 far fields remove reflect0; an axis-2 v_0 far field removes rotate01."""
    lid = _model(M.Euler2DHLLCMUSCLVanLeer, shape=(6, 6), rules=((NS0, NS0), (NS0, LID)))
    ff2 = _model(M.Euler2DHLLCMUSCLVanLeer, shape=(6, 6), rules=((P, P), (FFV0, FFV0)))
    ff3 = _model(M.Euler3DHLLCMUSCLVanLeer, rules=((P, P), (P, P), (FF3, FF3)))
    assert "reflect0" not in dict(lid.symmetry_actions())
    assert "reflect0" not in dict(ff2.symmetry_actions())
    assert "rotate01" not in dict(ff3.symmetry_actions())


@pytest.mark.parametrize("cls", [CLASSES[0], CLASSES[2]], ids=[NAMES[0], NAMES[2]])
def test_symmetry_actions_stretched_grid_empty(cls):
    """Section 9.1: StretchedGrid models offer no action."""
    d = cls.components.ndim
    m = _model(cls, maps=("tanh",) * d)
    assert isinstance(m.scheme.grid, StretchedGrid)
    assert m.symmetry_actions() == ()


def test_symmetry_actions_exact_group_relations():
    """Actions are exact: reflect0 by hand; g^2 = id (reflect, swap), rot^4 = id, rot = swap o reflect1 (2D)."""
    m2 = _model(M.Euler2DHLLCMUSCLVanLeer, shape=(6, 6))
    u = _state((6, 6), seed=5)
    g = dict(m2.symmetry_actions())
    un = np.asarray(u)
    hand = un[::-1].copy()
    hand[..., 1] = -hand[..., 1]
    assert np.array_equal(np.asarray(g["reflect0"](u)), hand)
    for name in ("reflect0", "reflect1", "swap01"):
        assert bool(jnp.array_equal(g[name](g[name](u)), u)), name
    r = g["rotate01"]
    assert bool(jnp.array_equal(r(r(r(r(u)))), u))
    assert bool(jnp.array_equal(r(u), g["swap01"](g["reflect1"](u))))
    assert bool(jnp.array_equal(r(r(u)), g["reflect0"](g["reflect1"](u))))
    assert not bool(jnp.array_equal(r(u), u))
    m3 = _model(M.Euler3DHLLCMUSCLVanLeer)
    v = _state((4, 4, 4), seed=6)
    g3 = dict(m3.symmetry_actions())
    for name in ("rotate01", "rotate12"):
        q = g3[name]
        assert bool(jnp.array_equal(q(q(q(q(v)))), v)), name
    assert bool(jnp.array_equal(g3["swap02"](g3["swap02"](v)), v))
    assert all(f(v).shape == v.shape and f(v).dtype == v.dtype for f in g3.values())


def test_symmetry_actions_commute_with_rhs():
    """Equivariance of the semi-discrete operator on the periodic square: rhs(g u) = g rhs(u) (n_ops OPS_PER_FACE)."""
    m = _model(M.Euler2DHLLCMUSCLVanLeer, shape=(6, 6))
    u = _state((6, 6), seed=7)
    rhs = m.explicit_rhs(u, 0.0, {})
    for name, g in m.symmetry_actions():
        assert_array_roundoff(m.explicit_rhs(g(u), 0.0, {}), g(rhs), n_ops=OPS_PER_FACE, dtype="float64", label=name)


RHS = eqx.filter_jit(lambda m, u: m.explicit_rhs(u, 0.0, {}))


@pytest.mark.parametrize("dtype", [jnp.float64, pytest.param(jnp.float32, marks=SLOW)])
def test_jit_eager_and_dtype(dtype):
    """Jit equals eager (n_ops OPS_PER_FACE); float32 stays float32 in rhs, dt, totals, parts and primitives."""
    m = _model(M.NS2DHLLCMUSCLVanLeer)
    u = _state(m.scheme.grid.shape, seed=1, dtype=dtype)
    name = jnp.dtype(dtype).name
    eager = m.explicit_rhs(u, 0.0, {})
    assert_array_roundoff(RHS(m, u), eager, n_ops=2 * OPS_PER_FACE, dtype=name, label="jit vs eager")
    outs = (
        eager,
        m.max_stable_dt(u, {}),
        m.conserved_totals(u),
        m.positive_parts(u),
        m.primitive(u),
        m.implicit_rhs(u, 0.0, {}),
    )
    assert all(o.dtype == dtype for o in outs)


def test_vmap_over_batch():
    """Batch contract: vmap of explicit_rhs over two states equals the per-state rhs (n_ops OPS_PER_FACE)."""
    m = _model(M.Euler3DHLLCMUSCLVanLeer)
    batch = jnp.stack([_state((4, 4, 4), seed=2), _state((4, 4, 4), seed=4)])
    out = jax.vmap(lambda q: m.explicit_rhs(q, 0.0, {}))(batch)
    assert out.shape == batch.shape
    for b in range(2):
        ref = m.explicit_rhs(batch[b], 0.0, {})
        assert_array_roundoff(out[b], ref, n_ops=OPS_PER_FACE, dtype="float64", label=f"vmap {b}")


@pytest.mark.parametrize("cls", [CLASSES[0], CLASSES[3]], ids=[NAMES[0], NAMES[3]])
def test_check_grads_explicit_rhs(cls):
    """Forward mode (the declared jvp) of the piecewise smooth rhs on generic data: check_grads order 1."""
    m = _model(cls)
    u = _state(m.scheme.grid.shape, seed=8)
    check_grads(lambda q: m.explicit_rhs(jnp.asarray(q), 0.0, {}), (u,), order=1, modes=["fwd"])


def test_no_retrace():
    """Repeated jitted calls with the same shapes and a new state trace once (eqx.debug.assert_max_traces)."""
    m = _model(M.Euler2DHLLCMUSCLVanLeer)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(model, u):
        return model.explicit_rhs(u, 0.0, {}), model.max_stable_dt(u, {})

    for seed in range(3):
        rhs, dt = f(m, _state(m.scheme.grid.shape, seed=seed))
        assert bool(jnp.all(jnp.isfinite(rhs)))
        assert float(dt) > 0.0
