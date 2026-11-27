"""cfdlab.core.field: Field operations (criterion P01-C02, pytree through jit/vmap/grad)."""

import inspect

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from jaxtyping import Array, Bool, Float, Int, TypeCheckError

from cfdlab.core import field as F
from cfdlab.core.interfaces import AbstractMesh, AbstractParticles, Field, Location
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit


class _ToyMesh(AbstractMesh):
    """Synthetic mesh: two triangles on the unit square (float nodes, integer cells)."""

    nodes: Float[Array, "n_nodes ndim"]
    cells: Int[Array, "n_cells n_vert"]
    ndim: int = eqx.field(static=True)

    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]:
        if location == "node":
            return self.nodes
        if location == "cell":
            return jnp.mean(self.nodes[self.cells], axis=1)
        raise ValueError(location)

    def measure(self, location: Location) -> Float[Array, "*pts"]:
        if location == "node":
            return jnp.full((self.nodes.shape[0],), 0.25, dtype=self.nodes.dtype)
        if location == "cell":
            return jnp.full((self.cells.shape[0],), 0.5, dtype=self.nodes.dtype)
        raise ValueError(location)


class _ToyParticles(AbstractParticles):
    """Synthetic particle set with a validity mask."""

    positions: Float[Array, "cap ndim"]
    active: Bool[Array, " cap"]
    ndim: int = eqx.field(static=True)

    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]:
        if location == "particle":
            return self.positions
        raise ValueError(location)

    def measure(self, location: Location) -> Float[Array, "*pts"]:
        if location == "particle":
            return jnp.where(self.active, 0.5, 0.0).astype(self.positions.dtype)
        raise ValueError(location)


def _mesh(dtype=jnp.float64):
    nodes = jnp.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=dtype)
    cells = jnp.asarray([[0, 1, 2], [0, 2, 3]], dtype=jnp.int32)
    return _ToyMesh(nodes=nodes, cells=cells, ndim=2)


def _particles(dtype=jnp.float64):
    pos = jnp.asarray([[0.1, 0.2], [0.5, 0.5], [0.9, 0.3], [0.0, 0.0]], dtype=dtype)
    return _ToyParticles(positions=pos, active=jnp.asarray([True, True, True, False]), ndim=2)


def _grid(upper=(1.0, 3.0)):
    return UniformGrid(shape=(2, 3), lower=(0.0, 0.0), upper=upper, halo=1)


def _cell_field(dtype=jnp.float64, ncomp=1, upper=(1.0, 3.0)):
    base = jnp.arange(1, 7, dtype=dtype).reshape(2, 3, 1)
    data = jnp.concatenate([(c + 1) * base for c in range(ncomp)], axis=-1)
    names = tuple(f"q{c}" for c in range(ncomp))
    return F.make_field(data, _grid(upper), "cell", names)


def _mesh_field(dtype=jnp.float64):
    return F.from_function(_mesh(dtype), "node", lambda x: x[..., :1] + 1.0, ("q",))


def test_point_shape_hand_values():
    """Point-count rule: cell (2,3); wall-grid node (3,4) and face0 (3,3); periodic MAC axis drops the duplicate."""
    g = _grid()
    assert F.point_shape(g, "cell") == (2, 3)
    assert F.point_shape(g, "node") == (3, 4)
    assert F.point_shape(g, "face0") == (3, 3)
    sg = StaggeredGrid(shape=(4, 3), lower=(0.0, 0.0), upper=(2.0, 1.0), periodic=(True, False), halo=1)
    assert F.point_shape(sg, "face0") == (4, 3)
    assert F.point_shape(sg, "face1") == (4, 4)
    assert F.point_shape(_mesh(), "node") == (4,)
    assert F.point_shape(_mesh(), "cell") == (2,)
    assert F.point_shape(_particles(), "particle") == (4,)


def test_point_shape_unsupported_location_raises():
    """A location the domain does not support raises ValueError (propagated from coordinates)."""
    with pytest.raises(ValueError, match="face2"):
        F.point_shape(_grid(), "face2")


def test_make_field_shape_validation():
    """Contract of make_field: data.shape[:-1] == point_shape, ncomp == len(names), names unique and non-empty."""
    g = _grid()
    f = F.make_field(jnp.zeros((2, 3, 2)), g, "cell", ("a", "b"))
    assert isinstance(f, Field)
    assert f.names == ("a", "b")
    assert f.location == "cell"
    with pytest.raises(ValueError, match="point shape"):
        F.make_field(jnp.zeros((3, 3, 1)), g, "cell", ("a",))
    with pytest.raises(ValueError, match="component"):
        F.make_field(jnp.zeros((2, 3, 2)), g, "cell", ("a",))
    with pytest.raises(ValueError, match="unique"):
        F.make_field(jnp.zeros((2, 3, 2)), g, "cell", ("a", "a"))
    with pytest.raises(ValueError, match="non-empty"):
        F.make_field(jnp.zeros((2, 3, 0)), g, "cell", ())
    with pytest.raises(ValueError, match="non-empty"):
        F.make_field(jnp.zeros((2, 3, 1)), g, "cell", ("",))


def test_from_function_hand_values():
    """from_function samples fn at the coordinates: u = x + 10 y on cell centers of a 2x3 grid, h = (0.5, 1)."""
    g = _grid()
    f = F.from_function(g, "cell", lambda x: (x[..., 0] + 10.0 * x[..., 1])[..., None], ("u",))
    xs = np.array([0.25, 0.75])[:, None]
    ys = np.array([0.5, 1.5, 2.5])[None, :]
    assert_array_roundoff(f.data[..., 0], xs + 10.0 * ys, n_ops=2, dtype="float64", label="from_function_cell")
    m = F.from_function(_mesh(), "node", lambda x: x, ("x", "y"))
    assert_array_roundoff(m.data, _mesh().nodes, n_ops=1, dtype="float64", label="from_function_mesh")
    with pytest.raises(ValueError, match="point shape"):
        F.from_function(g, "cell", lambda x: x[..., :1][:1], ("u",))


def test_check_location():
    """check_location passes on equal locations and raises ValueError naming both otherwise."""
    f = _cell_field()
    F.check_location(f, "cell")
    with pytest.raises(ValueError, match="face0"):
        F.check_location(f, "face0")


def test_mismatched_location_raises():
    """Operations on fields at different staggering locations raise, eagerly and at trace time inside jit."""
    g = _grid()
    fc = F.make_field(jnp.ones((2, 3, 1)), g, "cell", ("q",))
    ff = F.make_field(jnp.ones((3, 3, 1)), g, "face0", ("q",))
    with pytest.raises(ValueError, match="location"):
        F.add(fc, ff)
    with pytest.raises(ValueError, match="location"):
        jax.jit(F.add)(fc, ff)
    with pytest.raises(ValueError, match="location"):
        F.check_compatible(fc, ff)


def test_mismatched_domain_raises():
    """Domains differing in bounds, periodicity, class, leaf dtype or leaf shape never mix."""
    a, b = _cell_field(), _cell_field(upper=(1.0, 4.0))
    with pytest.raises(ValueError, match="domain"):
        F.add(a, b)
    with pytest.raises(ValueError, match="domain"):
        jax.jit(F.sub)(a, b)
    kw = {"shape": (4, 3), "lower": (0.0, 0.0), "upper": (2.0, 1.0), "halo": 1}
    sp = StaggeredGrid(periodic=(True, False), **kw)
    sq = StaggeredGrid(periodic=(False, False), **kw)
    fp = F.make_field(jnp.ones((4, 3, 1)), sp, "cell", ("q",))
    fq = F.make_field(jnp.ones((4, 3, 1)), sq, "cell", ("q",))
    with pytest.raises(ValueError, match="domain"):
        F.check_compatible(fp, fq)
    fu = F.make_field(jnp.ones((4, 3, 1)), UniformGrid(**kw), "cell", ("q",))
    with pytest.raises(ValueError, match="domain"):
        F.check_compatible(fp, fu)
    m64, m32 = _mesh_field(), _mesh_field(jnp.float32)
    with pytest.raises(ValueError, match="domain"):
        F.check_compatible(m64, m32)
    bigger = _ToyMesh(nodes=jnp.zeros((5, 2)), cells=_mesh().cells, ndim=2)
    mb = F.make_field(jnp.zeros((5, 1)), bigger, "node", ("q",))
    with pytest.raises(ValueError, match="domain"):
        F.check_compatible(m64, mb)


def test_mismatched_names_raises():
    """Fields with different component names (or order) never mix."""
    g = _grid()
    a = F.make_field(jnp.ones((2, 3, 2)), g, "cell", ("u", "v"))
    b = F.make_field(jnp.ones((2, 3, 2)), g, "cell", ("v", "u"))
    with pytest.raises(ValueError, match="names"):
        F.axpy(2.0, a, b)
    F.check_compatible(a, a)


def test_mesh_coordinate_values_not_compared():
    """Mesh domains compare by structure, shapes and dtypes only: shifted node values stay compatible."""
    m = _mesh()
    shifted = eqx.tree_at(lambda d: d.nodes, m, m.nodes + 1.0)
    a = _mesh_field()
    b = F.make_field(a.data, shifted, "node", ("q",))
    F.check_compatible(a, b)


def test_with_data_add_sub_scale_axpy_hand_values():
    """Vector-space laws on a 2x3 grid: a + 2a = 3a, a - 2a = -a, 2a, 2a + 2a = 4a."""
    a = _cell_field()
    b = F.with_data(a, 2.0 * a.data)
    assert b.names == a.names
    assert b.location == a.location
    for label, got, want in [
        ("add", F.add(a, b).data, 3.0 * a.data),
        ("sub", F.sub(a, b).data, -1.0 * a.data),
        ("scale", F.scale(2.0, a).data, 2.0 * a.data),
        ("axpy", F.axpy(2.0, a, b).data, 4.0 * a.data),
    ]:
        assert_array_roundoff(got, want, n_ops=2, dtype="float64", label=f"field_{label}")
    with pytest.raises(ValueError, match="point shape"):
        F.with_data(a, jnp.zeros((3, 3, 1)))
    with pytest.raises(ValueError, match="component"):
        F.with_data(a, jnp.zeros((2, 3, 2)))


def test_inner_and_norm():
    """Measure-weighted inner product on a 2 x 3 grid (cell measure 1/2): <a,a> = 91/2, linf = 6; two components 5x."""
    a = _cell_field()
    assert_roundoff(float(F.inner(a, a)) - 45.5, scale=45.5, n_ops=12, dtype="float64", label="inner_1c")
    assert_roundoff(float(F.norm(a, "l2")) - np.sqrt(45.5), scale=7.0, n_ops=14, dtype="float64", label="norm_l2")
    assert_roundoff(float(F.norm(a, "linf")) - 6.0, scale=6.0, n_ops=1, dtype="float64", label="norm_linf")
    a2 = _cell_field(ncomp=2)  # components v and 2 v: sum_c v_c^2 = 5 v^2
    assert_roundoff(float(F.inner(a2, a2)) - 227.5, scale=227.5, n_ops=24, dtype="float64", label="inner_2c")
    assert_roundoff(float(F.norm(a2, "linf")) - 12.0, scale=12.0, n_ops=1, dtype="float64", label="norm_linf_2c")
    with pytest.raises((ValueError, TypeCheckError)):  # the typecheck hook rejects the Literal first
        F.norm(a, "l1")  # pyright: ignore[reportArgumentType]  # why: deliberately invalid kind
    b = F.with_data(a, -a.data)
    assert_roundoff(float(F.inner(a, b)) + 45.5, scale=45.5, n_ops=12, dtype="float64", label="inner_sign")


def test_inner_particles_mask():
    """Particle measure zeroes inactive slots, so the inactive slot never enters inner: 0.5 (1 + 4 + 9) = 7."""
    f = F.make_field(jnp.asarray([[1.0], [2.0], [3.0], [100.0]]), _particles(), "particle", ("q",))
    assert_roundoff(float(F.inner(f, f)) - 7.0, scale=7.0, n_ops=8, dtype="float64", label="inner_particles")


def test_component():
    """Component returns the named column; unknown names raise."""
    a2 = _cell_field(ncomp=2)
    assert_array_roundoff(F.component(a2, "q1"), a2.data[..., 1], n_ops=1, dtype="float64", label="component")
    assert F.component(a2, "q0").shape == (2, 3)
    with pytest.raises(ValueError, match="nope"):
        F.component(a2, "nope")


def test_uniform_like():
    """uniform_like: per-component mean over points, broadcast; component v mean 3.5, 2 v mean 7."""
    a2 = _cell_field(ncomp=2)
    u = F.uniform_like(a2)
    assert u.data.shape == a2.data.shape
    assert u.names == a2.names
    assert_array_roundoff(u.data[1, 2], jnp.asarray([3.5, 7.0]), n_ops=6, dtype="float64", label="uniform_like")
    assert_array_roundoff(u.data[0, 0], u.data[1, 2], n_ops=1, dtype="float64", label="uniform_like_const")
    m = F.from_function(_mesh(), "node", lambda x: x[..., :1], ("x",))
    assert_array_roundoff(F.uniform_like(m).data, jnp.full((4, 1), 0.5), n_ops=4, dtype="float64", label="uniform_mesh")


def test_flatten_unflatten_roundtrip():
    """Pytree law unflatten(flatten(f)) == f: a grid field has one leaf; mesh and particle fields keep domain leaves."""
    fg = _cell_field()
    leaves, treedef = jax.tree_util.tree_flatten(fg)
    assert len(leaves) == 1
    back = jax.tree_util.tree_unflatten(treedef, leaves)
    assert back.location == fg.location
    assert back.names == fg.names
    assert back.domain == fg.domain
    assert jnp.array_equal(back.data, fg.data)
    fm = _mesh_field()
    lm, tm = jax.tree_util.tree_flatten(fm)
    assert len(lm) == 3  # data, nodes, cells
    bm = jax.tree_util.tree_unflatten(tm, lm)
    assert jnp.array_equal(bm.domain.nodes, fm.domain.nodes)
    assert jnp.array_equal(bm.domain.cells, fm.domain.cells)
    fp = F.make_field(jnp.ones((4, 1)), _particles(), "particle", ("q",))
    lp, tp = jax.tree_util.tree_flatten(fp)
    assert len(lp) == 3  # data, positions, active
    bp = jax.tree_util.tree_unflatten(tp, lp)
    assert jnp.array_equal(bp.domain.active, fp.domain.active)
    assert jnp.array_equal(bp.domain.positions, fp.domain.positions)


def test_jit_identity():
    """jit(identity) returns the same Field; jit == eager for add/inner on a grid and a mesh field."""
    a = _cell_field()
    out = jax.jit(lambda f: f)(a)
    assert jnp.array_equal(out.data, a.data)
    assert out.names == a.names
    assert out.domain == a.domain
    b = F.scale(0.5, a)
    assert_roundoff(
        float(jax.jit(F.inner)(a, b)) - float(F.inner(a, b)), scale=22.75, n_ops=12, dtype="float64", label="jit_inner"
    )
    assert_array_roundoff(jax.jit(F.add)(a, b).data, F.add(a, b).data, n_ops=1, dtype="float64", label="jit_add")
    m = _mesh_field()
    mo = eqx.filter_jit(lambda f: F.add(f, f))(m)
    assert_array_roundoff(mo.data, 2.0 * m.data, n_ops=1, dtype="float64", label="jit_mesh_add")
    assert jnp.array_equal(mo.domain.cells, m.domain.cells)


def test_vmap_over_data():
    """Vmap over a data batch: grid field with jax.vmap, _ToyMesh field with eqx.filter_vmap and tree_at in_axes."""
    a = _cell_field()
    batch = jnp.stack([a.data, 2.0 * a.data, -a.data])
    fb = eqx.tree_at(lambda f: f.data, a, batch)
    got = jax.vmap(lambda f: F.norm(f, "l2"))(fb)
    want = np.array([1.0, 2.0, 1.0]) * np.sqrt(45.5)
    assert got.shape == (3,)
    assert_array_roundoff(got, want, n_ops=14, dtype="float64", label="vmap_grid_norm")
    m = _mesh_field()
    mb = eqx.tree_at(lambda f: f.data, m, jnp.stack([m.data, 3.0 * m.data]))
    axes = eqx.tree_at(lambda f: f.data, jax.tree_util.tree_map(lambda _: None, m), 0, is_leaf=lambda x: x is None)
    gm = eqx.filter_vmap(lambda f: F.inner(f, f), in_axes=(axes,))(mb)
    base = float(F.inner(m, m))
    assert_array_roundoff(gm, np.array([base, 9.0 * base]), n_ops=8, dtype="float64", label="vmap_mesh_inner")
    out = jax.vmap(lambda f: F.scale(2.0, f))(fb)
    assert isinstance(out, Field)
    assert out.data.shape == (3, 2, 3, 1)


def test_grad_through_field():
    """d/du sum(u^2) = 2u: jax.grad on a grid field returns a Field; eqx.filter_grad on a _ToyMesh field."""
    a = _cell_field()
    g = jax.grad(lambda f: jnp.sum(f.data**2))(a)
    assert isinstance(g, Field)
    assert g.names == a.names
    assert_array_roundoff(g.data, 2.0 * a.data, n_ops=1, dtype="float64", label="grad_grid")
    m = _mesh_field()
    gm = eqx.filter_grad(lambda f: jnp.sum(f.data**2))(m)
    assert_array_roundoff(gm.data, 2.0 * m.data, n_ops=1, dtype="float64", label="grad_mesh")
    assert gm.domain.cells is None  # integer leaf is non-differentiable


def test_norm_invalid_kind_value_error_without_hook():
    """Norm raises ValueError for an unknown kind when called undecorated (hook-bypassed, ValueError only)."""
    with pytest.raises(ValueError, match="kind must be 'l2' or 'linf'"):
        inspect.unwrap(F.norm)(_cell_field(), "l1")


def test_l2_norm_safe_at_zero_field():
    """Safe l2 norm: value 0 and finite zero subgradient at the zero field; unchanged sqrt(inner) elsewhere."""
    a = _cell_field()
    z = F.with_data(a, jnp.zeros_like(a.data))
    assert float(F.norm(z, "l2")) == 0.0
    g = jax.grad(lambda x: F.norm(F.with_data(a, x), "l2"))(z.data)
    assert bool(jnp.all(jnp.isfinite(g)))
    assert_array_roundoff(g, jnp.zeros_like(g), n_ops=1, dtype="float64", label="norm_grad_zero")
    gj = jax.jacfwd(lambda x: F.norm(F.with_data(a, x), "l2"))(z.data)
    assert bool(jnp.all(jnp.isfinite(gj)))
    assert_roundoff(
        float(F.norm(a, "l2")) - float(jnp.sqrt(F.inner(a, a))),
        scale=7.0,
        n_ops=1,
        dtype="float64",
        label="norm_value_unchanged",
    )
    assert F.norm(F.with_data(a, jnp.zeros_like(a.data, dtype=jnp.float32)), "l2").dtype == jnp.float32


def test_ops_check_grads():
    """check_grads (order 2, fwd and rev) of inner, l2 norm and axpy through Field wrappers (float64)."""
    a = _cell_field()
    b = F.scale(0.3, _cell_field())

    def inner_fn(x, y):
        return F.inner(F.with_data(a, jnp.asarray(x)), F.with_data(b, jnp.asarray(y)))

    def norm_fn(x):
        return F.norm(F.with_data(a, jnp.asarray(x)), "l2")

    def axpy_fn(x, y):
        return F.axpy(1.5, F.with_data(a, jnp.asarray(x)), F.with_data(b, jnp.asarray(y))).data

    check_grads(inner_fn, (a.data, b.data), order=2, modes=["fwd", "rev"])
    check_grads(norm_fn, (a.data,), order=2, modes=["fwd", "rev"])
    check_grads(axpy_fn, (a.data, b.data), order=2, modes=["fwd", "rev"])


def test_float32_preserved():
    """Dtype-generic code: float32 data stays float32 through every operation, including Python-float scalars."""
    a = _cell_field(jnp.float32)
    b = F.scale(2.0, a)
    assert b.data.dtype == jnp.float32
    for out in (F.add(a, b), F.sub(a, b), F.axpy(0.5, a, b), F.uniform_like(a)):
        assert out.data.dtype == jnp.float32
    assert F.inner(a, b).dtype == jnp.float32
    assert F.norm(a, "l2").dtype == jnp.float32
    assert F.norm(a, "linf").dtype == jnp.float32
    assert F.component(a, "q0").dtype == jnp.float32


def test_no_retracing():
    """Repeated jitted calls with the same Field structure trace once (eqx.debug.assert_max_traces)."""

    @eqx.debug.assert_max_traces(max_traces=1)
    def body(x, y):
        return F.axpy(2.0, x, y)

    step = jax.jit(body)

    a = _cell_field()
    b = _cell_field()
    for _ in range(3):
        out = step(a, b)
    assert_array_roundoff(out.data, 3.0 * a.data, n_ops=2, dtype="float64", label="retrace_axpy")
