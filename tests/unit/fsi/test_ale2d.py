"""Unit tests of cfdlab.fsi.ale2d (contract docs/design/phase-7F.md revision 2, section 3.5).

``ALETransport2D`` is the cell-centred ALE finite-volume transport operator with midpoint geometry and implicit
midpoint time stepping; ``quad_areas`` is the shoelace area. Checked: hand values of the areas and swept volumes,
the discrete geometric conservation law ``A^{n+1} - A^n = sum_f dV_f`` (Thomas and Lombard 1979,
doi:10.2514/3.61273; Farhat, Geuzaine and Grandmont 2001, doi:10.1006/jcph.2001.6932), its failure for the
old-time geometry of the negative control, hand values of the step, free-stream preservation and conservation of
``sum A phi``, and the D4 checklist (shape and dtype incl. vmap, jit equals eager, ValueError rules, int config,
check_grads, no retracing).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.fsi.ale2d import ALETransport2D, quad_areas
from cfdlab.meshes.quad import QuadMesh, structured_quad_mesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

DELTA = 0.5


def _unit_cell(dtype=jnp.float64):
    nodes = jnp.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=dtype)
    return QuadMesh(nodes, jnp.asarray([[0, 1, 2, 3]]))


def _moved_unit_cell(dtype=jnp.float64):
    """Node 1 moves by (delta, 0) and node 2 by (0, delta): the area is quadratic in the motion."""
    mesh = _unit_cell(dtype)
    return mesh, mesh.nodes.at[1, 0].add(DELTA).at[2, 1].add(DELTA)


def _moving_mesh(n=6, seed=0, amp=0.15, dtype=jnp.float64):
    """Structured n x n unit-square mesh; interior nodes moved randomly, boundary nodes slide along the walls."""
    mesh = structured_quad_mesh((n, n), (0.0, 0.0), (1.0, 1.0))
    if dtype != mesh.nodes.dtype:
        mesh = QuadMesh(mesh.nodes.astype(dtype), mesh.cells)
    x = mesh.nodes
    k0, k1 = jax.random.split(jax.random.key(seed))
    h = 1.0 / n
    d0 = amp * h * jax.random.uniform(k0, x.shape, dtype, -1.0, 1.0)
    d1 = amp * h * jax.random.uniform(k1, x.shape, dtype, -1.0, 1.0)
    on_x = (x[:, 0] == 0.0) | (x[:, 0] == 1.0)
    on_y = (x[:, 1] == 0.0) | (x[:, 1] == 1.0)
    mask = jnp.stack([~on_x, ~on_y], axis=1).astype(dtype)  # tangential sliding only, corners fixed
    return mesh, x + d0 * mask, x + d1 * mask


@pytest.mark.slow  # measured 11.05 s on the loaded laptop (2026-11-28)
def test_quad_areas_hand_value():
    """Shoelace: the unit square has area 1; the moved cell ``(0,0),(1+d,0),(1,1+d),(0,1)`` has ``1 + d + d^2/2``."""
    mesh, moved = _moved_unit_cell()
    assert float(quad_areas(mesh.nodes, mesh.cells)[0]) == 1.0
    assert float(quad_areas(moved, mesh.cells)[0]) == 1.0 + DELTA + 0.5 * DELTA**2


@pytest.mark.slow  # measured 24.41 s on the loaded laptop (2026-11-28)
def test_quad_areas_sum_to_domain():
    """Additivity: the cell areas of a sliding-boundary mesh of the unit square sum to 1 (round-off)."""
    mesh, x0, _ = _moving_mesh()
    a = quad_areas(x0, mesh.cells)
    assert bool(jnp.all(a > 0))
    assert_roundoff(float(jnp.sum(a) - 1.0), scale=1.0, n_ops=8 * 36, dtype="float64", label="ale2d.area_sum")


def test_swept_volumes_hand_value():
    """Midpoint geometry by hand (section 3.5): faces (0,1), (1,2), (2,3), (3,0) sweep ``0, d/2 + d^2/2, d/2, 0``.

    Their sum ``d + d^2/2`` is the exact area change; the old-time geometry (negative control) gives ``0, d/2,
    d/2, 0``, missing ``d^2/2``.
    """
    mesh, moved = _moved_unit_cell()
    sv = ALETransport2D(mesh, (0.0, 0.0)).swept_volumes(mesh.nodes, moved)
    assert sv.shape == (1, 4)
    assert np.array_equal(np.asarray(sv[0]), [0.0, 0.5 * DELTA + 0.5 * DELTA**2, 0.5 * DELTA, 0.0])
    nc = ALETransport2D(mesh, (0.0, 0.0), negative_control=True).swept_volumes(mesh.nodes, moved)
    assert np.array_equal(np.asarray(nc[0]), [0.0, 0.5 * DELTA, 0.5 * DELTA, 0.0])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dgcl_identity(seed):
    """DGCL: per cell ``A^{n+1} - A^n = sum_f dV_f`` to round-off (scale ``max A``, 16 operations per cell)."""
    mesh, x0, x1 = _moving_mesh(seed=seed)
    op = ALETransport2D(mesh, (0.0, 0.0))
    a0, a1 = quad_areas(x0, mesh.cells), quad_areas(x1, mesh.cells)
    defect = a1 - a0 - jnp.sum(op.swept_volumes(x0, x1), axis=1)
    assert_roundoff(
        float(jnp.max(jnp.abs(defect))),
        scale=float(jnp.max(a1)),
        n_ops=16,
        dtype="float64",
        label=f"ale2d.dgcl[{seed}]",
    )


def test_swept_volumes_antisymmetric():
    """Conservation of the geometry: a shared face sweeps opposite volumes seen from its two cells (exact sum 0)."""
    mesh, x0, x1 = _moving_mesh(seed=3)
    sv = np.asarray(ALETransport2D(mesh, (0.0, 0.0)).swept_volumes(x0, x1))
    total = np.zeros(int(mesh.facets.shape[0]))
    np.add.at(total, np.asarray(mesh.cell_facets).reshape(-1), sv.reshape(-1))
    assert_roundoff(
        float(np.max(np.abs(total))), scale=float(np.max(np.abs(sv))), n_ops=16, dtype="float64", label="ale2d.antisym"
    )


@pytest.mark.slow  # measured 10.96 s on the loaded laptop (2026-11-28)
def test_step_hand_value_fixed_mesh():
    """Implicit midpoint by hand on two unit cells, ``a = (1, 0)``, ``dt = 1/2``, ``phi = (1, 3)``.

    The shared face has ``a . N = 1``; ``p' = p - dt (p + q) / 2`` and ``q' = q + dt (p + q) / 2`` (the sum is
    conserved, so the midpoint face value is ``(p + q) / 2``): ``phi' = (0, 4)``.
    """
    mesh = structured_quad_mesh((2, 1), (0.0, 0.0), (2.0, 1.0))
    out = ALETransport2D(mesh, (1.0, 0.0)).step(jnp.asarray([1.0, 3.0]), mesh.nodes, mesh.nodes, 0.5)
    assert_array_roundoff(out, np.asarray([0.0, 4.0]), n_ops=64, dtype="float64", label="ale2d.step_fixed")


def test_step_hand_value_moving_cell():
    """A single cell has no interior face: ``A^{n+1} phi^{n+1} = A^n phi^n``, so ``1.625 -> 1`` as the area grows."""
    mesh, moved = _moved_unit_cell()
    out = ALETransport2D(mesh, (0.0, 0.0)).step(jnp.asarray([1.625]), mesh.nodes, moved, 0.1)
    assert_array_roundoff(out, np.asarray([1.0]), n_ops=64, dtype="float64", label="ale2d.step_cell")


@pytest.mark.slow  # measured 10.66 s for seed 0 on the loaded laptop (2026-11-28)
@pytest.mark.parametrize("seed", [0, 1])
def test_step_free_stream(seed):
    """Free-stream preservation (consequence of the DGCL, ``a = 0``): uniform ``phi = 1.7`` stays uniform."""
    mesh, x0, x1 = _moving_mesh(seed=seed)
    phi = jnp.full((36,), 1.7)
    out = ALETransport2D(mesh, (0.0, 0.0)).step(phi, x0, x1, 0.05)
    assert_array_roundoff(out, phi, n_ops=16 * 36, dtype="float64", label=f"ale2d.free_stream[{seed}]")


@pytest.mark.slow  # measured 14.17 s on the loaded laptop (2026-11-28)
def test_step_conserves_total():
    """Conservation: interior fluxes cancel pairwise, so ``sum A^{n+1} phi^{n+1} = sum A^n phi^n`` (round-off).

    Scale: ``sum |A^n phi^n|``; the GMRES residual is below the round-off bound of the summed update.
    """
    mesh, x0, x1 = _moving_mesh(seed=4)
    phi = 1.0 + 0.5 * jax.random.normal(jax.random.key(9), (36,))
    out = ALETransport2D(mesh, (0.3, -0.2)).step(phi, x0, x1, 0.05)
    m0 = quad_areas(x0, mesh.cells) * phi
    m1 = quad_areas(x1, mesh.cells) * out
    assert_roundoff(
        float(jnp.sum(m1) - jnp.sum(m0)),
        scale=float(jnp.sum(jnp.abs(m0))),
        n_ops=16 * 36,
        dtype="float64",
        label="ale2d.conservation",
    )


@pytest.mark.slow  # measured 43.40 s float32, 23.26 s float64 on the loaded laptop (2026-11-28)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_step_dtype_and_jit(dtype):
    """D4: ``filter_jit`` equals eager and the dtype of ``phi`` and the nodes is kept."""
    mesh, x0, x1 = _moving_mesh(seed=5, dtype=dtype)
    op = ALETransport2D(mesh, (0.3, 0.0))
    phi = (1.0 + 0.5 * jax.random.normal(jax.random.key(1), (36,))).astype(dtype)
    eager = op.step(phi, x0, x1, 0.05)
    jitted = eqx.filter_jit(lambda o, p: o.step(p, x0, x1, 0.05))(op, phi)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert quad_areas(x0, mesh.cells).dtype == dtype
    assert op.swept_volumes(x0, x1).dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=16 * 36, dtype=np.dtype(dtype).name, label="ale2d.jit")


@pytest.mark.slow  # measured 26.83 s on the loaded laptop (2026-11-28)
def test_vmap_step_and_areas():
    """D4: ``vmap`` over ``phi`` and over node sets equals the per-sample calls."""
    mesh, x0, x1 = _moving_mesh(seed=6)
    op = ALETransport2D(mesh, (0.3, 0.0))
    phis = 1.0 + jax.random.normal(jax.random.key(2), (2, 36))
    out = jax.vmap(lambda p: op.step(p, x0, x1, 0.05))(phis)
    assert out.shape == (2, 36)
    for s in range(2):
        ref = op.step(phis[s], x0, x1, 0.05)
        assert_array_roundoff(out[s], ref, n_ops=16 * 36, dtype="float64", label=f"ale2d.vmap[{s}]")
    xs = jnp.stack([x0, x1])
    areas = jax.vmap(lambda x: quad_areas(x, mesh.cells))(xs)
    assert np.array_equal(np.asarray(areas[1]), np.asarray(quad_areas(x1, mesh.cells)))


@pytest.mark.slow  # measured 76.96 s on the loaded laptop (2026-11-28)
def test_check_grads_geometry():
    """D4: areas and swept volumes are polynomials of the node coordinates; fwd and rev derivatives agree."""
    mesh, x0, x1 = _moving_mesh(n=3, seed=7)
    op = ALETransport2D(mesh, (0.0, 0.0))
    check_grads(lambda x: quad_areas(jnp.asarray(x), mesh.cells), (x0,), order=2, modes=("fwd", "rev"))
    check_grads(lambda a, b: op.swept_volumes(jnp.asarray(a), jnp.asarray(b)), (x0, x1), order=1, modes=("fwd", "rev"))


def test_no_retracing():
    """D4: repeated steps with the same shapes compile once."""
    mesh, x0, x1 = _moving_mesh(seed=8)
    op = ALETransport2D(mesh, (0.3, 0.0))

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(o, p):
        return o.step(p, x0, x1, 0.05)

    phi = jnp.ones((36,))
    for _ in range(3):
        phi = run(op, phi)


def test_int_config_accepted():
    """Section 2.1: an integer transport velocity is coerced to float and gives the same step."""
    mesh = structured_quad_mesh((2, 1), (0.0, 0.0), (2.0, 1.0))
    phi = jnp.asarray([1.0, 3.0])
    a_int = ALETransport2D(mesh, (1, 0))
    assert a_int.velocity == (1.0, 0.0)
    assert all(isinstance(v, float) for v in a_int.velocity)
    out_int = a_int.step(phi, mesh.nodes, mesh.nodes, 0.5)
    out_float = ALETransport2D(mesh, (1.0, 0.0)).step(phi, mesh.nodes, mesh.nodes, 0.5)
    assert np.array_equal(np.asarray(out_int), np.asarray(out_float))


def _bad(rule):
    mesh = structured_quad_mesh((2, 1), (0.0, 0.0), (2.0, 1.0))
    if rule == "ndim":
        ALETransport2D(structured_quad_mesh((1, 1, 1), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), (0.0, 0.0))
    elif rule == "velocity_length":
        ALETransport2D(mesh, (0.0, 0.0, 0.0))
    elif rule == "velocity_finite":
        ALETransport2D(mesh, (float("nan"), 0.0))
    elif rule == "phi_shape":
        ALETransport2D(mesh, (0.0, 0.0)).step(jnp.ones((3,)), mesh.nodes, mesh.nodes, 0.1)
    else:
        ALETransport2D(mesh, (0.0, 0.0)).swept_volumes(mesh.nodes[:-1], mesh.nodes[:-1])


_MATCH = {
    "ndim": "2D QuadMesh",
    "velocity_length": "2 components",
    "velocity_finite": "finite",
    "phi_shape": "phi shape",
    "nodes_shape": "nodes0 shape",
}


@pytest.mark.parametrize("rule", list(_MATCH))
def test_invalid_config_raises(rule):
    """Section 2.1 ValueError policy: one case per value-range rule."""
    with pytest.raises(ValueError, match=_MATCH[rule]):
        _bad(rule)
