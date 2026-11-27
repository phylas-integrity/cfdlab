"""Unit tests for cfdlab.fem.space: FunctionSpace and ElementGeometry (P07-C01 directory, contract section 3.4)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.fem.space import ElementGeometry, FunctionSpace
from cfdlab.meshes.quad import QuadMesh, structured_quad_mesh
from cfdlab.meshes.refine import delaunay_box_mesh, red_refine
from cfdlab.meshes.simplex import SimplexMesh, structured_simplex_mesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

ELEMENTS = [
    pytest.param("triangle", 1, id="P1"),
    pytest.param("triangle", 2, id="P2"),
    pytest.param("quadrilateral", 1, id="Q1"),
    pytest.param("quadrilateral", 2, id="Q2"),
]
# Patch-test distortion of P07-C01: interior vertices 5, 6, 9, 10 of the 3 x 3 unit-square lattice.
_MOVES = {5: (0.08, -0.05), 6: (-0.06, 0.07), 9: (0.05, 0.09), 10: (-0.07, -0.04)}


_MEASURE = eqx.filter_jit(lambda s: s.measure("dof"))
_EVALUATE = eqx.filter_jit(lambda s, u: s.evaluate(u))
_GEOMETRY = eqx.filter_jit(lambda s: s.geometry())


def _structured(cell, shape, dtype=jnp.float64):
    make = structured_simplex_mesh if cell == "triangle" else structured_quad_mesh
    m = make(shape, (0.0, 0.0), (1.0, 1.0))
    return eqx.tree_at(lambda t: t.nodes, m, m.nodes.astype(dtype))


def _patch(cell):
    """Return the distorted 3 x 3 patch of the P07-C01 patch test (non-affine bilinear maps for quadrilaterals)."""
    m = _structured(cell, (3, 3))
    nodes = np.asarray(m.nodes).copy()
    for k, d in _MOVES.items():
        nodes[k] += d
    cls = SimplexMesh if cell == "triangle" else QuadMesh
    return cls(jnp.asarray(nodes), m.cells)


def _area_meshes(cell):
    """Return the three meshes of section 9: 6 x 5, the 200-cell unstructured family member, 32 x 32 (unit square)."""
    if cell == "triangle":
        return [_structured(cell, (6, 5)), red_refine(delaunay_box_mesh(6, 14, 3)), _structured(cell, (32, 32))]
    return [_structured(cell, (6, 5)), _patch(cell), _structured(cell, (32, 32))]


def _single(cell):
    if cell == "triangle":
        return SimplexMesh(jnp.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), jnp.asarray([[0, 1, 2]]))
    return structured_quad_mesh((1, 1), (0.0, 0.0), (1.0, 1.0))


def _poly(p):
    """Return a total-degree-p polynomial (value, gradient), reproduced by P_p and, on parallelograms, by Q_p."""
    if p == 1:
        return (lambda x: 0.3 + 1.7 * x[..., 0] - 0.9 * x[..., 1]), (
            lambda x: jnp.stack([jnp.full(x.shape[:-1], 1.7), jnp.full(x.shape[:-1], -0.9)], axis=-1)
        )

    def f(x):
        a, b = x[..., 0], x[..., 1]
        return 0.3 + 1.7 * a - 0.9 * b + 0.8 * a * a - 1.1 * a * b + 0.6 * b * b

    def g(x):
        a, b = x[..., 0], x[..., 1]
        return jnp.stack([1.7 + 1.6 * a - 1.1 * b, -0.9 - 1.1 * a + 1.2 * b], axis=-1)

    return f, g


def _hand_measure(cell, p):
    """Return int phi_a on the single reference cell: P1 area/3, P2 vertices 0 and edges area/3, Q_p tensor Simpson."""
    if cell == "triangle":
        return [1 / 6] * 3 if p == 1 else [0.0] * 3 + [1 / 6] * 3
    return [0.25] * 4 if p == 1 else [1 / 36] * 4 + [1 / 9] * 4 + [4 / 9]


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_hand_values_single_cell(cell, p):
    """Hand values of int phi_a, cell area and dof coordinates on one reference-sized cell.

    By hand: int_T 4 lambda_i lambda_j = 4 |T| 2 / 4! = |T| / 3 for P2 edges,
    the vertex integral int lambda_i (2 lambda_i - 1) = 0; Q2 the tensor Simpson weights 1/6, 4/6, 1/6 per axis);
    the geometry weights sum to the cell area; coordinates("dof") are the DofMap coordinates (Ciarlet nodes).
    """
    space = FunctionSpace(_single(cell), p)
    m = space.measure("dof")
    assert m.shape == (space.dofmap.n_dofs,)
    assert_array_roundoff(
        m,
        np.asarray(_hand_measure(cell, p)),
        n_ops=space.rule.weights.size,
        dtype="float64",
        label=f"space.hand.{cell}{p}",
    )
    geo = space.geometry()
    area = 0.5 if cell == "triangle" else 1.0
    assert_roundoff(
        float(jnp.sum(geo.weights)) - area,
        scale=area,
        n_ops=geo.weights.size,
        dtype="float64",
        label=f"space.hand_area.{cell}{p}",
    )
    assert bool(jnp.array_equal(space.coordinates("dof"), space.dofmap.dof_coordinates))
    assert bool(jnp.array_equal(space.coordinates("node"), space.dofmap.dof_coordinates))
    assert bool(jnp.array_equal(space.nodes, space.dofmap.dof_coordinates))
    assert bool(jnp.array_equal(space.cells, space.dofmap.cell_dofs))


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_measure_sums_to_area(cell, p):
    """sum_a int phi_a = |Omega| (partition of unity); P2 triangle vertex entries are exactly 0, all entries >= 0."""
    for i, mesh in enumerate(_area_meshes(cell)):
        space = FunctionSpace(mesh, p)
        m = np.asarray(
            _MEASURE(space)
        )  # jitted: the eager path is compared with jit in test_dtype_and_jit_equals_eager
        area = float(np.sum(np.asarray(mesh.measure("cell"))))
        assert_roundoff(
            abs(float(m.sum()) - area),
            scale=area,
            n_ops=space.dofmap.n_dofs,
            dtype="float64",
            label=f"space.measure_area.{cell}{p}.{i}",
        )
        assert bool(np.all(m >= 0.0))
        if cell == "triangle" and p == 2:
            assert bool(np.all(m[: mesh.nodes.shape[0]] == 0.0))
            assert bool(np.all(m[mesh.nodes.shape[0] :] > 0.0))


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_coordinates_match_dofmap_on_all_meshes(cell, p):
    """coordinates("dof"), recomputed from mesh.nodes, equal the setup-time DofMap coordinates exactly."""
    for mesh in _area_meshes(cell):
        space = FunctionSpace(mesh, p)
        assert bool(jnp.array_equal(space.coordinates("dof"), space.dofmap.dof_coordinates))


def _repro_meshes(cell, p):
    """Return meshes on which the space reproduces _poly(p).

    Any triangle mesh; quadrilaterals: the distorted patch for linear fields (Q_p contains the bilinear map),
    rectangles for the quadratic one (subparametric Q2).
    """
    if cell == "triangle":
        return [_patch(cell), red_refine(delaunay_box_mesh(6, 14, 3))]
    return [_patch(cell), _structured(cell, (6, 5))] if p == 1 else [_structured(cell, (6, 5))]


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_interpolation_reproduces_polynomials(cell, p):
    """Lagrange interpolation is exact on the element's polynomial space (Brenner and Scott 2008, Thm 4.4.4).

    Hence evaluate(interpolate(f)) equals f and grad f at every quadrature point, and both error norms are round-off.
    """
    f, g = _poly(p)
    for i, mesh in enumerate(_repro_meshes(cell, p)):
        space = FunctionSpace(mesh, p)
        u = space.interpolate(f)
        assert u.shape == (space.dofmap.n_dofs,)
        vals, grads = _EVALUATE(space, u)
        geo = _GEOMETRY(space)
        n_cells, q = geo.weights.shape
        assert vals.shape == (n_cells, q)
        assert grads.shape == (n_cells, q, 2)
        ua = jnp.abs(u[space.cells])
        s_val = jnp.einsum("ca,qa->cq", ua, jnp.abs(geo.values)) + jnp.abs(f(geo.x))
        s_grad = jnp.einsum("ca,cqad->cqd", ua, jnp.abs(geo.grads)) + jnp.abs(g(geo.x))
        n_loc = space.element.n_local()
        assert_roundoff(
            float(jnp.max(jnp.abs(vals - f(geo.x)))),
            scale=float(jnp.max(s_val)),
            n_ops=n_loc + 8,
            dtype="float64",
            label=f"space.interp_val.{cell}{p}.{i}",
        )
        assert_roundoff(
            float(jnp.max(jnp.abs(grads - g(geo.x)))),
            scale=float(jnp.max(s_grad)),
            n_ops=2 * n_loc + 16,
            dtype="float64",
            label=f"space.interp_grad.{cell}{p}.{i}",
        )
        l2, h1 = eqx.filter_jit(lambda s, a: s.error_norms(a, f, g))(space, u)
        area = float(jnp.sum(geo.weights))
        assert_roundoff(
            float(l2),
            scale=float(jnp.max(s_val)) * area**0.5,
            n_ops=n_loc + 8,
            dtype="float64",
            label=f"space.interp_l2.{cell}{p}.{i}",
        )
        assert_roundoff(
            float(h1),
            scale=float(jnp.max(s_grad)) * (2 * area) ** 0.5,
            n_ops=2 * n_loc + 16,
            dtype="float64",
            label=f"space.interp_h1.{cell}{p}.{i}",
        )


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_error_norms_hand_value(cell, p):
    """u_h = 0 against x^(p+2) on the unit square: ||e||_L2^2 = 1/(2p+5), |e|_H1^2 = (p+2)^2/(2p+3).

    The integrand x^(2p+4) needs degree 2p + 4, which the error rule n = p + 3 (exact to 2p + 5) integrates
    exactly and the default form rule n = p + 2 (exact to 2p + 3) does not: the hand value pins n = p + 3.
    """
    k = p + 2
    space = FunctionSpace(_structured(cell, (6, 5)), p)
    u = jnp.zeros(space.dofmap.n_dofs)
    l2, h1 = space.error_norms(
        u,
        lambda x: x[..., 0] ** k,
        lambda x: jnp.stack([k * x[..., 0] ** (k - 1), jnp.zeros(x.shape[:-1])], axis=-1),
    )
    n_q = 30 * (2 if cell == "triangle" else 1) * (p + 3) ** 2
    want_l2, want_h1 = (1.0 / (2 * k + 1)) ** 0.5, (k * k / (2 * k - 1)) ** 0.5
    assert_roundoff(float(l2) - want_l2, scale=want_l2, n_ops=n_q, dtype="float64", label=f"space.l2_hand.{cell}{p}")
    assert_roundoff(float(h1) - want_h1, scale=want_h1, n_ops=n_q, dtype="float64", label=f"space.h1_hand.{cell}{p}")


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_geometry(cell, p):
    """ElementGeometry is consistent with the reference element and the cell map.

    Values are the reference basis at the rule points, per-cell weights sum to the cell area (affine / bilinear
    map), physical gradients sum to zero (partition of unity), shapes and default rule n = p + 2.
    """
    mesh = _patch(cell)
    space = FunctionSpace(mesh, p)
    geo = space.geometry()
    assert isinstance(geo, ElementGeometry)
    n_cells, n_loc, q = mesh.cells.shape[0], space.element.n_local(), (p + 2) ** 2
    assert space.rule.points.shape == (q, 2)
    assert space.rule.degree == 2 * p + 3
    assert geo.x.shape == (n_cells, q, 2)
    assert geo.weights.shape == (n_cells, q)
    assert geo.grads.shape == (n_cells, q, n_loc, 2)
    assert geo.values.shape == (q, n_loc)
    assert bool(jnp.array_equal(geo.values, space.element.basis(space.rule.points)))
    assert bool(jnp.all(geo.weights > 0.0))
    cell_area = mesh.measure("cell")
    assert_array_roundoff(
        jnp.sum(geo.weights, axis=1), cell_area, n_ops=q + 8, dtype="float64", label=f"space.cell_area.{cell}{p}"
    )
    assert_roundoff(
        float(jnp.max(jnp.abs(jnp.sum(geo.grads, axis=2)))),
        scale=float(jnp.max(jnp.sum(jnp.abs(geo.grads), axis=2))),
        n_ops=n_loc + 16,
        dtype="float64",
        label=f"space.grad_pou.{cell}{p}",
    )


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_vector_space_interleaves_components(cell, p):
    """Vector spaces interleave components and sum them in the error norms.

    components = 2: flat index 2 a + i (section 2.2); evaluate gives (n_cells, q, 2) and (n_cells, q, 2, 2);
    u_h = 0 against (x, 2 y): ||e||_L2^2 = 1/3 + 4/3, |e|_H1^2 = 1 + 4 (hand values on the unit square).
    """
    space = FunctionSpace(_structured(cell, (3, 2)), p, components=2)
    n = space.dofmap.n_dofs
    u = space.interpolate(lambda x: jnp.stack([x[..., 0], 2.0 * x[..., 1]], axis=-1))
    assert u.shape == (2 * n,)
    x = space.coordinates("dof")
    assert bool(jnp.array_equal(u[0::2], x[:, 0]))
    assert bool(jnp.array_equal(u[1::2], 2.0 * x[:, 1]))
    vals, grads = space.evaluate(u)
    q = space.rule.weights.size
    assert vals.shape == (space.cells.shape[0], q, 2)
    assert grads.shape == (space.cells.shape[0], q, 2, 2)
    eye = jnp.broadcast_to(jnp.asarray([[1.0, 0.0], [0.0, 2.0]]), grads.shape)
    assert_roundoff(
        float(jnp.max(jnp.abs(grads - eye))),
        scale=float(4 * p * 2 * 3),
        n_ops=4 * space.element.n_local(),
        dtype="float64",
        label=f"space.vector_grad.{cell}{p}",
    )
    l2, h1 = space.error_norms(
        jnp.zeros(2 * n),
        lambda x: jnp.stack([x[..., 0], 2.0 * x[..., 1]], axis=-1),
        lambda x: jnp.broadcast_to(jnp.asarray([[1.0, 0.0], [0.0, 2.0]]), (*x.shape[:-1], 2, 2)),
    )
    n_q = 6 * 2 * (p + 3) ** 2
    assert_roundoff(
        float(l2) - (5.0 / 3.0) ** 0.5,
        scale=(5.0 / 3.0) ** 0.5,
        n_ops=n_q,
        dtype="float64",
        label=f"space.vector_l2.{cell}{p}",
    )
    assert_roundoff(
        float(h1) - 5.0**0.5, scale=5.0**0.5, n_ops=n_q, dtype="float64", label=f"space.vector_h1.{cell}{p}"
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_dtype_and_jit_equals_eager(cell, p, dtype):
    """float32 meshes give float32 geometry, measures and evaluations (float64 stays float64); jit equals eager."""
    space = FunctionSpace(_structured(cell, (3, 2), dtype), p)
    f, _ = _poly(p)
    u = space.interpolate(f)
    assert u.dtype == dtype
    geo = space.geometry()
    assert all(a.dtype == dtype for a in (geo.x, geo.weights, geo.grads, geo.values))
    assert space.measure("dof").dtype == dtype
    assert space.coordinates("dof").dtype == dtype
    vals, grads = space.evaluate(u)
    assert vals.dtype == dtype
    assert grads.dtype == dtype
    l2, h1 = space.error_norms(u, f, _poly(p)[1])
    assert l2.dtype == dtype
    assert h1.dtype == dtype
    jv, jg = eqx.filter_jit(lambda s, a: s.evaluate(a))(space, u)
    jm = eqx.filter_jit(lambda s: s.measure("dof"))(space)
    tag = str(np.dtype(dtype))
    n_loc = space.element.n_local()
    assert_array_roundoff(jv, vals, n_ops=2 * n_loc + 16, dtype=tag, label=f"space.jit_val.{cell}{p}.{tag}")
    assert_array_roundoff(jg, grads, n_ops=4 * n_loc + 32, dtype=tag, label=f"space.jit_grad.{cell}{p}.{tag}")
    assert_array_roundoff(
        jm,
        space.measure("dof"),
        n_ops=space.rule.weights.size * 8,
        dtype=tag,
        label=f"space.jit_measure.{cell}{p}.{tag}",
    )


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_vmap_evaluate(cell, p):
    """Evaluate is batchable over coefficient vectors: vmap equals the per-vector loop at round-off."""
    space = FunctionSpace(_structured(cell, (3, 2)), p)
    batch = jnp.asarray(np.random.default_rng(0).standard_normal((3, space.dofmap.n_dofs)))
    vv, vg = jax.vmap(space.evaluate)(batch)
    assert vv.shape == (3, space.cells.shape[0], space.rule.weights.size)
    for b in range(3):
        ev, eg = space.evaluate(batch[b])
        assert_array_roundoff(
            vv[b], ev, n_ops=2 * space.element.n_local(), dtype="float64", label=f"space.vmap.{cell}{p}"
        )
        assert_array_roundoff(
            vg[b], eg, n_ops=4 * space.element.n_local(), dtype="float64", label=f"space.vmapg.{cell}{p}"
        )


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_check_grads(cell, p):
    """Error norms, measures and geometry are differentiable (check_grads, order 1, fwd and rev, float64).

    error_norms is smooth in u (away from e = 0) and measure / geometry are smooth in mesh.nodes (the shape
    derivative leaf of section 2.2): forward and reverse derivatives pass check_grads at order 1 in float64.
    """
    space = FunctionSpace(_patch(cell), p)
    f, g = _poly(p)
    u0 = space.interpolate(lambda x: jnp.sin(x[..., 0]) + x[..., 1] ** 3)
    check_grads(jax.jit(lambda u: jnp.stack(space.error_norms(u, f, g))), (u0,), order=1, modes=("fwd", "rev"))

    def shape_fn(nodes):
        s = eqx.tree_at(lambda t: t.mesh.nodes, space, nodes)
        geo = s.geometry()
        return jnp.concatenate([s.measure("dof"), jnp.sum(geo.grads**2, axis=(1, 2, 3)), s.coordinates("dof").ravel()])

    check_grads(jax.jit(shape_fn), (space.mesh.nodes,), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted evaluate calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    space = FunctionSpace(_structured("triangle", (3, 2)), 2)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(s, u):
        return s.evaluate(u)[0]

    u = jnp.arange(space.dofmap.n_dofs, dtype=jnp.float64)
    first = run(space, u)
    second = run(space, 2.0 * u)
    assert_array_roundoff(second, 2.0 * first, n_ops=12, dtype="float64", label="space.retrace")


def test_int_config_accepted():
    """Integer configuration is accepted.

    Int degree, components and quadrature_n on a mesh built from int bounds (the bounds are stored as float node
    coordinates); quadrature_n = 4 gives the 16-point degree-7 rule.
    """
    mesh = structured_simplex_mesh((2, 2), (0, 0), (1, 1))
    space = FunctionSpace(mesh, 1, components=1, quadrature_n=4)
    assert space.rule.points.shape == (16, 2)
    assert space.rule.degree == 7
    assert jnp.issubdtype(space.nodes.dtype, jnp.floating)
    assert isinstance(space.components, int)
    assert space.ndim == 2


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"components": 0}, "components"), ({"quadrature_n": 0}, "quadrature_n")],
)
def test_invalid_config_raises(kwargs, match):
    """Values components < 1 and quadrature_n < 1 raise ValueError naming the field (contract section 2.2 table)."""
    with pytest.raises(ValueError, match=match):
        FunctionSpace(_structured("triangle", (2, 2)), 1, **kwargs)


def test_invalid_location_and_shape_raise():
    """Unsupported locations and coefficient vectors of the wrong length raise ValueError."""
    space = FunctionSpace(_structured("triangle", (2, 2)), 1)
    with pytest.raises(ValueError, match="location"):
        space.coordinates("face0")
    with pytest.raises(ValueError, match="location"):
        space.measure("particle")
    with pytest.raises(ValueError, match="length"):
        space.evaluate(jnp.zeros(space.dofmap.n_dofs + 1))
