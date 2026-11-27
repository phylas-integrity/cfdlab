"""Unit tests of cfdlab.fd.derivative (contract section 6.6, criterion-free unit tier, step 11).

Sections: helpers, hand values and metadata, path equality with the stencil entry points, polynomial
exactness through the boundary closure, shift invariance, corner ghosts, domain allowlist and static
validation, jit/vmap/dtype, AD (jvp, vjp via linearize, check_grads), retracing.
"""

import dataclasses
from typing import ClassVar, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from jaxtyping import Array, Float, Int

from cfdlab.bc.ghost import Dirichlet, GhostBC, Neumann, Periodic
from cfdlab.core.field import make_field, point_shape
from cfdlab.core.interfaces import AbstractBoundaryCondition, AbstractMesh, AbstractOperator, Field, Location
from cfdlab.fd.central import CentralDifference
from cfdlab.fd.compact import CompactDifference
from cfdlab.fd.derivative import Derivative, Stencil
from cfdlab.fd.upwind import UpwindDifference
from cfdlab.grids.chebyshev import ChebyshevGrid
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

RNG = np.random.default_rng(20260111)
ORDERS = [2, 4, 6]
# every stencil family: (id, factory(axis) -> stencil)
FAMILIES = {
    "central2": lambda ax: CentralDifference(order=2, axis=ax),
    "central4": lambda ax: CentralDifference(order=4, axis=ax),
    "central6": lambda ax: CentralDifference(order=6, axis=ax),
    "central2_d2": lambda ax: CentralDifference(order=2, axis=ax, derivative=2),
    "central4_d2": lambda ax: CentralDifference(order=4, axis=ax, derivative=2),
    "upwind1": lambda ax: UpwindDifference(order=1, axis=ax, direction=1),
    "upwind3_neg": lambda ax: UpwindDifference(order=3, axis=ax, direction=-1),
    "compact4": lambda ax: CompactDifference(order=4, axis=ax),
    "compact6": lambda ax: CompactDifference(order=6, axis=ax),
}
FAMILY_IDS = list(FAMILIES)


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


def _uniform(shape, halo, upper=None):
    upper = tuple(1.0 for _ in shape) if upper is None else upper
    return UniformGrid(shape=shape, lower=tuple(0.0 for _ in shape), upper=upper, halo=halo)


def _field(data, grid, location="cell"):
    data = jnp.asarray(data)
    return make_field(data, grid, location, tuple(f"c{i}" for i in range(data.shape[-1])))


def _periodic_bc(ndim, order):
    return GhostBC(rules=tuple((Periodic(), Periodic()) for _ in range(ndim)), order=order)


def _bc_order(s):
    """Closure order matched to the stencil (2 for upwind order 1, 4 otherwise at least)."""
    return {1: 2, 3: 4}.get(s.order, s.order) if isinstance(s, UpwindDifference) else s.order


def _zero(x, t, params):
    return jnp.zeros((*x.shape[:-1], 1), dtype=x.dtype)


class _ToyMesh(AbstractMesh):
    """Synthetic mesh used only to check the domain allowlist."""

    nodes: Float[Array, "n_nodes ndim"]
    cells: Int[Array, "n_cells n_vert"]
    ndim: int = eqx.field(static=True)

    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]:
        return self.nodes

    def measure(self, location: Location) -> Float[Array, "*pts"]:
        return jnp.ones(self.nodes.shape[0], dtype=self.nodes.dtype)


class _WeakBC(AbstractBoundaryCondition):
    """A weak-family condition: Derivative must reject it."""

    kind: ClassVar[Literal["ghost", "weak", "particle"]] = "weak"

    def pad(self, f, t, params):
        raise NotImplementedError

    def residual(self, f, t, params):
        return jnp.zeros(1)


class _CornerNaNBC(AbstractBoundaryCondition):
    """Ghost-kind wrapper: delegates pad to an inner GhostBC, then overwrites every corner ghost block by NaN.

    Any stencil that reads a corner returns NaN. It exposes the inner ``rules`` so Derivative can validate it.
    """

    kind: ClassVar[Literal["ghost", "weak", "particle"]] = "ghost"
    inner: GhostBC

    @property
    def rules(self):
        return self.inner.rules

    def pad(self, f, t, params):
        padded = self.inner.pad(f, t, params)
        halo = f.domain.halo
        nd = f.domain.ndim
        for corner in range(2**nd):
            idx = tuple(slice(0, halo) if (corner >> d) & 1 else slice(-halo, None) for d in range(nd))
            padded = padded.at[idx].set(jnp.nan)
        return padded

    def residual(self, f, t, params):
        raise NotImplementedError


class _RulelessGhostBC(AbstractBoundaryCondition):
    """Ghost-kind condition that exposes no per-axis rules."""

    kind: ClassVar[Literal["ghost", "weak", "particle"]] = "ghost"

    def pad(self, f, t, params):
        raise NotImplementedError

    def residual(self, f, t, params):
        raise NotImplementedError


# --------------------------------------------------------------------------------------------
# hand values and metadata
# --------------------------------------------------------------------------------------------


def test_hand_values_periodic_first_and_second_derivative():
    """Central order 2 on u = [0, 1, 0, -1], h = 1: u' = [1, 0, -1, 0] and u'' = [0, -2, 0, 2] (Taylor series)."""
    g = _uniform((4,), 1, upper=(4.0,))
    f = _field([[0.0], [1.0], [0.0], [-1.0]], g)
    d1 = Derivative(CentralDifference(order=2, axis=0), _periodic_bc(1, 2))(f, 0.0, None)
    d2 = Derivative(CentralDifference(order=2, axis=0, derivative=2), _periodic_bc(1, 2))(f, 0.0, None)
    assert_array_roundoff(d1.data[:, 0], [1.0, 0.0, -1.0, 0.0], n_ops=3, dtype="float64", label="hand_d1")
    assert_array_roundoff(d2.data[:, 0], [0.0, -2.0, 0.0, 2.0], n_ops=4, dtype="float64", label="hand_d2")
    assert d1.names == ("dc0/dx0",)
    assert d2.names == ("d2c0/dx02",)


def test_hand_values_dirichlet_wall_row():
    """Dirichlet g=0 closure p=2 on u = [1, 2, 3] with h = 1: ghost = 2g - u_0 = -1, so u'_0 = (2 - (-1))/2 = 1.5."""
    g = _uniform((3,), 1, upper=(3.0,))
    bc = GhostBC(rules=((Dirichlet(value=_zero), Dirichlet(value=_zero)),), order=2)
    d = Derivative(CentralDifference(order=2, axis=0), bc)(_field([[1.0], [2.0], [3.0]], g), 0.0, None)
    # high wall ghost = -3, so u'_2 = (-3 - 2)/2 = -2.5
    assert_array_roundoff(d.data[:, 0], [1.5, 1.0, -2.5], n_ops=4, dtype="float64", label="hand_wall_rows")


def test_names_order_width_and_domain():
    """Output Field keeps domain and location, names are d{name}/dx{axis}, order and width come from the stencil."""
    g = _uniform((6, 5), 3)
    f = make_field(jnp.asarray(RNG.standard_normal((6, 5, 2))), g, "cell", ("u", "v"))
    bc = _periodic_bc(2, 6)
    out = Derivative(CentralDifference(order=6, axis=1), bc)(f, 0.0, None)
    assert out.names == ("du/dx1", "dv/dx1")
    assert out.domain is g
    assert out.location == "cell"
    assert out.data.shape == (6, 5, 2)
    out2 = Derivative(CentralDifference(order=4, axis=0, derivative=2), _periodic_bc(2, 4))(f, 0.0, None)
    assert out2.names == ("d2u/dx02", "d2v/dx02")
    expected = {
        "central2": (2, 3),
        "central4": (4, 5),
        "central6": (6, 7),
        "central4_d2": (4, 5),
        "upwind1": (1, 2),
        "upwind3_neg": (3, 4),
        "compact4": (4, 2),
        "compact6": (6, 4),
    }
    for key, (order, width) in expected.items():
        d = Derivative(FAMILIES[key](0), _periodic_bc(2, 2))
        assert (d.order, d.stencil_width) == (order, width), key
    assert isinstance(d, AbstractOperator)


def test_stencil_alias_covers_the_three_families():
    """Stencil is the union of the three stencil classes (contract 6.6)."""
    assert set(Stencil.__args__) == {CentralDifference, CompactDifference, UpwindDifference}


def test_order_and_width_are_static_fields():
    """IC-1: order and stencil_width are static dataclass fields of type int | None, never array leaves."""
    d = Derivative(CentralDifference(order=4, axis=0), _periodic_bc(1, 4))
    fields = {fl.name: fl for fl in dataclasses.fields(d)}
    assert fields["order"].metadata["static"] is True
    assert fields["stencil_width"].metadata["static"] is True
    assert jax.tree_util.tree_leaves(d) == []


# --------------------------------------------------------------------------------------------
# path equality with the stencil entry points
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", FAMILY_IDS)
@pytest.mark.parametrize("halo", [None, 3])
def test_derivative_equals_apply_periodic(key, halo):
    """Periodic Derivative equals the stencil's apply_periodic bitwise (pad then slice reads the same values).

    Also with a grid halo larger than the stencil needs (padding by grid.halo, upwind trims, central uses grid.halo).
    """
    s = FAMILIES[key](1)
    h = s.halo if halo is None else max(halo, s.halo)
    g = _uniform((7, 11), h)
    u = jnp.asarray(RNG.standard_normal((7, 11, 2)))
    f = _field(u, g)
    d = Derivative(s, _periodic_bc(2, 2))(f, 0.0, None)
    np.testing.assert_array_equal(np.asarray(d.data), np.asarray(s.apply_periodic(u, g)))


def test_staggered_periodic_cell_and_face_locations():
    """A fully periodic StaggeredGrid works at cell and face locations and matches apply_periodic bitwise."""
    g = StaggeredGrid(shape=(8, 6), lower=(0.0, 0.0), upper=(2.0, 1.0), periodic=(True, True), halo=2)
    s = CentralDifference(order=4, axis=0)
    for loc in ("cell", "face0", "face1"):
        u = jnp.asarray(RNG.standard_normal((*point_shape(g, loc), 1)))
        d = Derivative(s, _periodic_bc(2, 4))(_field(u, g, loc), 0.0, None)
        assert d.location == loc
        np.testing.assert_array_equal(np.asarray(d.data), np.asarray(s.apply_periodic(u, g)))


def test_compact_with_mixed_rules_only_needs_periodic_stencil_axis():
    """Compact along a periodic axis is allowed beside a wall axis; the wall axis is untouched (stencil axis only)."""
    g = _uniform((8, 6), 2)
    bc = GhostBC(rules=((Periodic(), Periodic()), (Dirichlet(value=_zero), Dirichlet(value=_zero))), order=4)
    s = CompactDifference(order=6, axis=0)
    u = jnp.asarray(RNG.standard_normal((8, 6, 1)))
    d = Derivative(s, bc)(_field(u, g), 0.0, None)
    np.testing.assert_array_equal(np.asarray(d.data), np.asarray(s.apply_periodic(u, g)))


# --------------------------------------------------------------------------------------------
# polynomial exactness through the closure
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("p", ORDERS)
def test_dirichlet_closure_polynomial_exact_central(p):
    """Dirichlet ghosts reproduce degree p-1 polynomials and the central first derivative is exact to degree p.

    So the wall rows are exact for a degree p-1 polynomial whose wall values are the datum (Fornberg 1988).
    """
    n = 16
    g = _uniform((n,), p // 2)
    coeffs = RNG.uniform(-1.0, 1.0, p)  # degree p - 1

    def poly(x):
        return sum(c * x**k for k, c in enumerate(coeffs))

    def dpoly(x):
        return sum(k * c * x ** (k - 1) for k, c in enumerate(coeffs) if k > 0)

    def datum(x, t, params):
        return poly(x)

    bc = GhostBC(rules=((Dirichlet(value=datum), Dirichlet(value=datum)),), order=p)
    xc = g.coordinates("cell")[..., 0]
    s = CentralDifference(order=p, axis=0)
    d = Derivative(s, bc)(_field(poly(xc)[:, None], g), 0.0, None)
    scale = sum(abs(float(w)) for w in s.weights) * float(jnp.max(jnp.abs(poly(xc)))) * n
    err = float(jnp.max(jnp.abs(d.data[:, 0] - dpoly(xc))))
    assert_roundoff(err, scale=scale, n_ops=60, dtype="float64", label=f"dirichlet_exact_p{p}")


@pytest.mark.parametrize("key", ["central2", "central4", "upwind1", "upwind3"])
def test_stretched_linear_exact_with_dirichlet_wall(key):
    """On a StretchedGrid d(xi)/dx = 1 / J with J = dx/dxi (chain rule), in all rows."""
    stencils = {
        "central2": CentralDifference(order=2, axis=0),
        "central4": CentralDifference(order=4, axis=0),
        "upwind1": UpwindDifference(order=1, axis=0, direction=1),
        "upwind3": UpwindDifference(order=3, axis=0, direction=-1),
    }
    s = stencils[key]
    p = 4 if s.order in (3, 4) else 2
    n = 24
    g = StretchedGrid(shape=(n,), lower=(0.0,), upper=(1.0,), maps=("tanh",), betas=(1.5,), halo=2)

    def datum(x, t, params):  # wall values of xi: 0 on the low wall, 1 on the high wall
        return jnp.where(x < 0.5, 0.0, 1.0)

    bc = GhostBC(rules=((Dirichlet(value=datum), Dirichlet(value=datum)),), order=p)
    xi = ((jnp.arange(n) + 0.5) / n)[:, None]
    d = Derivative(s, bc)(_field(xi, g), 0.0, None)
    expected = 1.0 / g.jacobian("cell")[..., 0]
    assert_array_roundoff(d.data[:, 0], expected, n_ops=80, dtype="float64", label=f"stretched_linear_{key}")


def test_neumann_closure_quadratic_second_derivative():
    """Neumann closure p=2 with flux u_x = 2x: the second derivative of x^2 is exactly 2."""
    g = _uniform((12,), 1)

    def flux(x, t, params):  # outward normal derivative: +u_x at the high wall, -u_x at the low wall
        return jnp.where(x < 0.5, -2.0 * x, 2.0 * x)

    bc = GhostBC(rules=((Neumann(flux=flux), Neumann(flux=flux)),), order=2)
    x = g.coordinates("cell")
    d = Derivative(CentralDifference(order=2, axis=0, derivative=2), bc)(_field(x**2, g), 0.0, None)
    assert_array_roundoff(d.data[:, 0], jnp.full(12, 2.0), n_ops=30, dtype="float64", label="neumann_second_derivative")


# --------------------------------------------------------------------------------------------
# shift invariance and corner ghosts
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", FAMILY_IDS)
def test_derivative_shift_invariance(key):
    """Derivative(roll u) = roll(Derivative u), periodic rules, shifts 1, 3, n-1 per axis (translation invariance)."""
    shape = (9, 10)
    g = _uniform(shape, 3)
    u = jnp.asarray(RNG.standard_normal((*shape, 1)))
    for axis in (0, 1):
        d = Derivative(FAMILIES[key](axis), _periodic_bc(2, 2))
        base = d(_field(u, g), 0.0, None).data
        for s in (1, 3, shape[axis] - 1):
            shifted = d(_field(jnp.roll(u, s, axis=axis), g), 0.0, None).data
            assert_array_roundoff(
                shifted, jnp.roll(base, s, axis=axis), n_ops=30, dtype="float64", label=f"shift_{key}_ax{axis}_s{s}"
            )


@pytest.mark.parametrize("key", [k for k in FAMILY_IDS if not k.startswith("compact")])
def test_corner_ghosts_unused(key):
    """NaN in every corner ghost block leaves Derivative outputs unchanged bitwise (axis-aligned stencils).

    Compact schemes never pad (periodic roll), so for them the NaN pad would be unreachable; see the next test.
    """
    s = FAMILIES[key](0)
    halo = max(s.halo, 2)
    g = _uniform((9, 8), halo)
    rules = ((Dirichlet(value=_zero), Neumann(flux=_zero)), (Periodic(), Periodic()))
    ref_bc = GhostBC(rules=rules, order=_bc_order(s))
    bad_bc = _CornerNaNBC(GhostBC(rules=rules, order=_bc_order(s)))
    f = _field(RNG.standard_normal((9, 8, 1)), g)
    ref = Derivative(s, ref_bc)(f, 0.0, None).data
    bad = Derivative(s, bad_bc)(f, 0.0, None).data
    assert not bool(jnp.any(jnp.isnan(bad)))
    np.testing.assert_array_equal(np.asarray(bad), np.asarray(ref))
    padded = bad_bc.pad(f, 0.0, None)
    assert bool(jnp.isnan(padded[0, 0, 0]))  # the corner really is poisoned, so the equality above is not vacuous


def test_corner_ghosts_unused_compact_never_pads():
    """Compact Derivative never calls pad (a pad with NaN corners would otherwise poison the output)."""
    g = _uniform((9, 8), 2)
    rules = ((Periodic(), Periodic()), (Dirichlet(value=_zero), Dirichlet(value=_zero)))
    bad_bc = _CornerNaNBC(GhostBC(rules=rules, order=4))
    assert bool(jnp.isnan(bad_bc.pad(_field(jnp.ones((9, 8, 1)), g), 0.0, None)[0, 0, 0]))
    f = _field(RNG.standard_normal((9, 8, 1)), g)
    s = CompactDifference(order=4, axis=0)
    out = Derivative(s, bad_bc)(f, 0.0, None).data
    np.testing.assert_array_equal(np.asarray(out), np.asarray(s.apply_periodic(f.data, g)))


# --------------------------------------------------------------------------------------------
# domain allowlist and static validation
# --------------------------------------------------------------------------------------------


def test_unsupported_domain_raises():
    """ChebyshevGrid and meshes are outside the allowlist shared with GhostBC.pad: ValueError naming the domain type."""
    bc = _periodic_bc(1, 2)
    d = Derivative(CentralDifference(order=2, axis=0), bc)
    cg = ChebyshevGrid(shape=(8,), lower=(0.0,), upper=(1.0,))
    with pytest.raises(ValueError, match="ChebyshevGrid"):
        d(Field(jnp.zeros((9, 1)), cg, "node", ("u",)), 0.0, None)
    mesh = _ToyMesh(nodes=jnp.zeros((4, 1)), cells=jnp.zeros((2, 2), dtype=jnp.int32), ndim=1)
    with pytest.raises(ValueError, match="_ToyMesh"):
        d(Field(jnp.zeros((4, 1)), mesh, "node", ("u",)), 0.0, None)
    dc = Derivative(CompactDifference(order=4, axis=0), bc)
    with pytest.raises(ValueError, match="ChebyshevGrid"):
        dc(Field(jnp.zeros((9, 1)), cg, "node", ("u",)), 0.0, None)


def test_non_ghost_bc_raises():
    """A weak-family boundary condition is rejected (kind must be 'ghost')."""
    g = _uniform((6,), 1)
    with pytest.raises(ValueError, match="weak"):
        Derivative(CentralDifference(order=2, axis=0), _WeakBC())(_field(jnp.ones((6, 1)), g), 0.0, None)


def test_halo_too_small_raises():
    """grid.halo below the stencil halo raises ValueError naming both numbers."""
    g = _uniform((8,), 1)
    f = _field(jnp.ones((8, 1)), g)
    for s in (
        CentralDifference(order=4, axis=0),
        UpwindDifference(order=3, axis=0, direction=1),
        CompactDifference(order=6, axis=0),
    ):
        with pytest.raises(ValueError, match="halo"):
            Derivative(s, _periodic_bc(1, 2))(f, 0.0, None)


def test_compact_requires_periodic_rules_on_its_axis():
    """Compact needs Periodic rules on the stencil axis (Lele non-periodic closures are out of Phase 01 scope)."""
    g = _uniform((8,), 2)
    bc = GhostBC(rules=((Dirichlet(value=_zero), Dirichlet(value=_zero)),), order=4)
    with pytest.raises(ValueError, match="Periodic"):
        Derivative(CompactDifference(order=4, axis=0), bc)(_field(jnp.ones((8, 1)), g), 0.0, None)


def test_compact_rejects_missing_or_miscounted_rules():
    """Compact needs per-axis rules: a ghost bc without ``rules`` or with the wrong number of axes raises ValueError."""
    g = _uniform((8,), 2)
    f = _field(jnp.ones((8, 1)), g)
    s = CompactDifference(order=4, axis=0)
    with pytest.raises(ValueError, match="Periodic rules on axis 0"):
        Derivative(s, _RulelessGhostBC())(f, 0.0, None)
    with pytest.raises(ValueError, match="Periodic rules on axis 0"):
        Derivative(s, _periodic_bc(2, 4))(f, 0.0, None)  # two rule pairs on a 1D grid


def test_unsupported_stencil_grid_combinations_raise():
    """Compact on stretched, upwind on staggered, second derivative on stretched, bad axis or location: ValueError."""
    sg = StretchedGrid(shape=(10,), lower=(0.0,), upper=(1.0,), maps=("tanh",), betas=(1.5,), halo=2)
    fs = _field(jnp.ones((10, 1)), sg)
    with pytest.raises(ValueError, match="StretchedGrid"):
        Derivative(CompactDifference(order=4, axis=0), _periodic_bc(1, 2))(fs, 0.0, None)
    with pytest.raises(ValueError, match="StretchedGrid"):
        Derivative(CentralDifference(order=2, axis=0, derivative=2), _periodic_bc(1, 2))(fs, 0.0, None)
    st_grid = StaggeredGrid(shape=(6,), lower=(0.0,), upper=(1.0,), periodic=(True,), halo=2)
    with pytest.raises(ValueError, match="StaggeredGrid"):
        Derivative(UpwindDifference(order=1, axis=0, direction=1), _periodic_bc(1, 2))(
            _field(jnp.ones((6, 1)), st_grid), 0.0, None
        )
    g = _uniform((6,), 2)
    with pytest.raises(ValueError, match="axis"):
        Derivative(CentralDifference(order=2, axis=1), _periodic_bc(1, 2))(_field(jnp.ones((6, 1)), g), 0.0, None)
    with pytest.raises(ValueError, match="cell"):
        Derivative(CompactDifference(order=4, axis=0), _periodic_bc(1, 2))(
            _field(jnp.ones((7, 1)), g, "node"), 0.0, None
        )


# --------------------------------------------------------------------------------------------
# jit, vmap, dtype
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", FAMILY_IDS)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_jit_vmap_eager_agree_and_dtype(key, dtype):
    """jit, vmap and eager agree; float32 data stays float32 (stencil weights are applied as Python floats)."""
    s = FAMILIES[key](0)
    g = _uniform((12, 5), s.halo)
    d = Derivative(s, _periodic_bc(2, 2))
    names = ("a",)
    batch = jnp.asarray(RNG.standard_normal((3, 12, 5, 1)), dtype=dtype)
    eager = d(Field(batch[1], g, "cell", names), 0.0, None).data
    jitted = jax.jit(lambda a: d(Field(a, g, "cell", names), 0.0, None).data)(batch[1])
    vm = jax.vmap(lambda a: d(Field(a, g, "cell", names), 0.0, None).data)(batch)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert vm.dtype == dtype
    assert vm.shape == (3, 12, 5, 1)
    tag = str(np.dtype(dtype))
    assert_array_roundoff(jitted, eager, n_ops=40, dtype=tag, label=f"jit_eager_{key}_{tag}")
    assert_array_roundoff(vm[1], eager, n_ops=40, dtype=tag, label=f"vmap_eager_{key}_{tag}")


# --------------------------------------------------------------------------------------------
# AD
# --------------------------------------------------------------------------------------------


def _inflow_like(x, t, params):
    return jnp.full((*x.shape[:-1], 1), params["a"], dtype=x.dtype) * (1.0 + x[..., :1])


def _wall_derivative():
    g = _uniform((9,), 2)
    bc = GhostBC(rules=((Dirichlet(value=_inflow_like), Neumann(flux=_inflow_like)),), order=4)
    return g, Derivative(CentralDifference(order=4, axis=0), bc)


@pytest.mark.parametrize("key", FAMILY_IDS)
def test_check_grads_wrt_data(key):
    """The map is linear in the data: forward and reverse derivatives pass check_grads to order 2 (all stencils)."""
    s = FAMILIES[key](0)
    g = _uniform((10,), s.halo)
    d = Derivative(s, _periodic_bc(1, 2))
    u = jnp.asarray(RNG.standard_normal((10, 1)))
    check_grads(jax.jit(lambda a: d(Field(a, g, "cell", ("u",)), 0.0, None).data), (u,), order=2, modes=("fwd", "rev"))


def test_check_grads_wrt_boundary_parameters_and_data():
    """Gradients flow into data-dependent boundary parameters (Dirichlet and Neumann data) and the field."""
    g, d = _wall_derivative()
    u = jnp.asarray(RNG.standard_normal((9, 1)))
    check_grads(
        jax.jit(lambda a, w: d(Field(w, g, "cell", ("u",)), 0.2, {"a": a}).data),
        (jnp.asarray(0.7), u),
        order=2,
        modes=("fwd", "rev"),
    )


def test_linearize_matches_difference_and_vjp_is_transpose():
    """linearize(u).mv(v) = D(v) - D(0) (affine map); its transpose is exact: <Dv,w> = <v,D^T w>."""
    g, d = _wall_derivative()
    params = {"a": jnp.asarray(0.7)}
    u = _field(RNG.standard_normal((9, 1)), g)
    v = _field(RNG.standard_normal((9, 1)), g)
    w = RNG.standard_normal((9, 1))
    op = d.linearize(u, 0.2, params)
    lin = op.mv(v).data
    ref = d(v, 0.2, params).data - d(_field(np.zeros((9, 1)), g), 0.2, params).data
    scale = float(jnp.max(jnp.abs(ref)))
    # n_ops counts rounding steps: Neumann closure ghost (p + 1 = 5 terms: 5 mult + 4 add = 9) + central p = 4 stencil
    # (w = 5 points: 5 mult + 4 add + 1 divide by h = 10) + datum a * (1 + x) (2) + the final difference (1) = 22,
    # (tighter than the former 60).
    n_lin = 9 + 10 + 2 + 1
    assert_array_roundoff(lin, ref, n_ops=n_lin, dtype="float64", label="linearize_mv_affine_difference")
    wf = make_field(jnp.asarray(w), g, "cell", ("dc0/dx0",))  # cotangents live in the output structure
    vjp = op.transpose().mv(wf).data
    lhs = float(jnp.sum(lin * w))
    rhs = float(jnp.sum(v.data * vjp))
    # n_ops: operator chain n_lin plus both length-n = 9 dot products (2n - 1 = 17 steps each) = 22 + 34 = 56
    assert_roundoff(
        lhs - rhs, scale=scale * float(np.sum(np.abs(w))), n_ops=n_lin + 2 * 17, dtype="float64", label="dot_product"
    )


def test_vjp_matches_jax_vjp_of_periodic_central_is_skew():
    """Periodic central first derivative is skew-adjoint: the VJP is -D (D^T = -D)."""
    g = _uniform((10,), 2)
    d = Derivative(CentralDifference(order=4, axis=0), _periodic_bc(1, 4))
    u = jnp.asarray(RNG.standard_normal((10, 1)))
    w = jnp.asarray(RNG.standard_normal((10, 1)))

    def fn(a):
        return d(Field(a, g, "cell", ("u",)), 0.0, None).data

    _, pullback = jax.vjp(fn, u)
    (vjp,) = pullback(w)
    # n_ops: two independent evaluations (transposed stencil and -D(w)), each w = 5 points: 5 mult + 4 add + 1 divide
    # by h = 10 rounding steps, so 2 * 10 = 20; no closure points (periodic). The derived bound equals the former 20.
    assert_array_roundoff(vjp, -fn(w), n_ops=20, dtype="float64", label="periodic_transpose_is_minus_D")


# --------------------------------------------------------------------------------------------
# retracing
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["central4", "upwind3_neg", "compact6"])
def test_no_retrace(key):
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    s = FAMILIES[key](0)
    g = _uniform((10,), s.halo)
    d = Derivative(s, _periodic_bc(1, 2))

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(a, t):
        return d(Field(a, g, "cell", ("u",)), t, None).data

    jr = jax.jit(run)
    jr(jnp.zeros((10, 1)), 0.0)
    jr(jnp.ones((10, 1)), 1.0)
