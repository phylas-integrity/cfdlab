"""Unit tests for cfdlab.dg.mesh2d.DGTriangleMesh (periodic Freudenthal box; Hesthaven and Warburton 2008, ch. 6)."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.dg.mesh2d import DGTriangleMesh
from cfdlab.dg.reference2d import ReferenceTriangle
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

CASES = [((1, 1), 1), ((3, 2), 2), ((4, 4), 3), ((6, 6), 1)]
LOWER, UPPER = (-0.5, 0.25), (1.5, 1.25)


def _wrap(d, length):
    """Return the periodic difference of coordinates, mapped to [-L/2, L/2)."""
    return d - length * np.round(d / length)


def test_hand_values():
    """Hand values on one box (1 x 1, p = 1) of the unit square.

    Two Freudenthal triangles of area 1/2, J = area / 2 = 1/4, nodes at the vertices, the dof measure J M row sums
    = 1/6 per node (the P1 lumped weights area / 3).
    """
    mesh = DGTriangleMesh((1, 1), 1, (0.0, 0.0), (1.0, 1.0))
    assert mesh.nodes.shape == (6, 2)
    assert mesh.cells.shape == (2, 3)
    base = structured_simplex_mesh((1, 1), (0.0, 0.0), (1.0, 1.0))
    assert bool(jnp.array_equal(mesh.coordinates("dof"), base.nodes[base.cells]))
    assert_array_roundoff(mesh.geometric["J"], [0.25, 0.25], n_ops=4, dtype="float64", label="mesh2d.hand.J")
    assert_array_roundoff(mesh.measure("cell"), [0.5, 0.5], n_ops=4, dtype="float64", label="mesh2d.hand.cell")
    assert_array_roundoff(
        mesh.measure("dof"), np.full((2, 3), 1 / 6), n_ops=16, dtype="float64", label="mesh2d.hand.dof"
    )


@pytest.mark.parametrize(("shape", "p"), CASES)
def test_nodes_metrics_and_measures(shape, p):
    """Affine map x = -(r+s)/2 x0 + (1+r)/2 x1 + (1+s)/2 x2 (Hesthaven and Warburton 2008, section 6.1).

    The metric terms differentiate linear fields exactly ((rx Dr + sx Ds) x = 1, ... ), J > 0 equals the cell
    area / 2, the dof measures sum to the box area, coordinates("cell") are the centroids.
    """
    mesh = DGTriangleMesh(shape, p, LOWER, UPPER)
    ref = mesh.reference
    assert isinstance(ref, ReferenceTriangle)
    n_p = (p + 1) * (p + 2) // 2
    base = structured_simplex_mesh(shape, LOWER, UPPER)
    k = base.cells.shape[0]
    assert mesh.ndim == 2
    assert mesh.nodes.shape == (k * n_p, 2)
    assert mesh.cells.shape == (k, n_p)
    x = np.asarray(mesh.coordinates("dof"))
    assert x.shape == (k, n_p, 2)
    assert bool(jnp.array_equal(mesh.coordinates("node"), mesh.coordinates("dof")))
    v = np.asarray(base.nodes)[np.asarray(base.cells)]
    r, s = np.asarray(ref.r), np.asarray(ref.s)
    want = (-(r + s) / 2)[None, :, None] * v[:, None, 0] + ((1 + r) / 2)[None, :, None] * v[:, None, 1]
    want = want + ((1 + s) / 2)[None, :, None] * v[:, None, 2]
    assert_array_roundoff(x, want, n_ops=8, dtype="float64", label=f"mesh2d.x.{shape}.p{p}")
    g = mesh.geometric
    jac = np.asarray(g["J"])
    assert jac.shape == (k,)
    assert bool(np.all(jac > 0.0))
    assert_array_roundoff(
        jac, np.asarray(base.measure("cell")) / 2, n_ops=8, dtype="float64", label=f"mesh2d.J.{shape}"
    )
    dr, ds = np.asarray(ref.Dr), np.asarray(ref.Ds)
    for comp in range(2):
        u = x[..., comp]
        ur, us = u @ dr.T, u @ ds.T
        for name, (a, b), target in (("x", ("rx", "sx"), 1.0 * (comp == 0)), ("y", ("ry", "sy"), 1.0 * (comp == 1))):
            got = np.asarray(g[a])[:, None] * ur + np.asarray(g[b])[:, None] * us
            ga, gb = np.abs(np.asarray(g[a]))[:, None], np.abs(np.asarray(g[b]))[:, None]
            scale = float(np.max(ga * (np.abs(u) @ np.abs(dr.T)) + gb * (np.abs(u) @ np.abs(ds.T))))
            assert_roundoff(
                float(np.max(np.abs(got - target))),
                scale=20.0 * scale,
                n_ops=4 * n_p,
                dtype="float64",
                label=f"mesh2d.metric.d{name}.c{comp}.{shape}.p{p}",
            )
    m = np.asarray(mesh.measure("dof"))
    assert m.shape == (k, n_p)
    area = (UPPER[0] - LOWER[0]) * (UPPER[1] - LOWER[1])
    assert_roundoff(
        float(m.sum()) - area, scale=area, n_ops=k * n_p + 4 * n_p, dtype="float64", label=f"mesh2d.area.{shape}.p{p}"
    )
    assert_roundoff(
        float(np.sum(np.asarray(mesh.measure("cell")))) - area,
        scale=area,
        n_ops=k + 4,
        dtype="float64",
        label=f"mesh2d.cell_area.{shape}.p{p}",
    )
    assert_array_roundoff(
        mesh.coordinates("cell"), np.mean(v, axis=1), n_ops=4, dtype="float64", label=f"mesh2d.centroid.{shape}.p{p}"
    )


@pytest.mark.parametrize(("shape", "p"), CASES)
def test_faces_normals_and_scales(shape, p):
    """Face geometry: unit outward normals, sJ, Fscale and the closure sum_f sJ_f n_f = 0 (divergence theorem).

    2 sJ is the face length (face parameter t in [-1, 1]), Fscale = sJ / J, and sum_f 2 sJ_f n_f = 0 per cell.
    """
    mesh = DGTriangleMesh(shape, p, LOWER, UPPER)
    g = {k: np.asarray(v) for k, v in mesh.geometric.items()}
    k = mesh.cells.shape[0]
    for name in ("nx", "ny", "sJ", "Fscale"):
        assert g[name].shape == (k, 3)
    x = np.asarray(mesh.coordinates("dof"))
    fn = np.asarray(mesh.reference.face_nodes)
    start, end = x[:, fn[:, 0]], x[:, fn[:, -1]]  # (K, 3, 2): counterclockwise face end points
    length = np.linalg.norm(end - start, axis=-1)
    assert_array_roundoff(2.0 * g["sJ"], length, n_ops=8, dtype="float64", label=f"mesh2d.sJ.{shape}.p{p}")
    assert_array_roundoff(
        g["nx"] ** 2 + g["ny"] ** 2, np.ones((k, 3)), n_ops=8, dtype="float64", label=f"mesh2d.unit.{shape}.p{p}"
    )
    centroid = np.mean(x, axis=1)
    mid = 0.5 * (start + end) - centroid[:, None, :]
    assert bool(np.all(g["nx"] * mid[..., 0] + g["ny"] * mid[..., 1] > 0.0))
    tangent = (end - start) / length[..., None]
    assert_roundoff(
        float(np.max(np.abs(g["nx"] * tangent[..., 0] + g["ny"] * tangent[..., 1]))),
        scale=1.0,
        n_ops=8,
        dtype="float64",
        label=f"mesh2d.ortho.{shape}.p{p}",
    )
    assert_array_roundoff(
        g["Fscale"], g["sJ"] / g["J"][:, None], n_ops=2, dtype="float64", label=f"mesh2d.Fscale.{shape}.p{p}"
    )
    closure = np.stack([np.sum(g["sJ"] * g["nx"], axis=1), np.sum(g["sJ"] * g["ny"], axis=1)], axis=1)
    assert_roundoff(
        float(np.max(np.abs(closure))),
        scale=float(np.max(np.sum(g["sJ"], axis=1))),
        n_ops=8,
        dtype="float64",
        label=f"mesh2d.closure.{shape}.p{p}",
    )


@pytest.mark.parametrize(("shape", "p"), CASES)
def test_neighbor_nodes_periodic(shape, p):
    """Periodic exterior partners: every face node has one, at the same position modulo the period.

    The partner (matched with tolerance 1e-9 of the box size in the construction) lies in another cell, on the
    opposite-running face of that cell, and the face map is an involution.
    """
    mesh = DGTriangleMesh(shape, p, LOWER, UPPER)
    k, n_p = mesh.cells.shape
    nb = np.asarray(mesh.neighbor_nodes)
    fn = np.asarray(mesh.reference.face_nodes)
    assert nb.shape == (k, 3, p + 1)
    interior = np.arange(k)[:, None, None] * n_p + fn[None, :, :]
    nodes = np.asarray(mesh.nodes)
    period = np.asarray(UPPER) - np.asarray(LOWER)
    d = _wrap(nodes[nb] - nodes[interior], period)
    assert_roundoff(
        float(np.max(np.abs(d))),
        scale=float(np.max(period)),
        n_ops=8,
        dtype="float64",
        label=f"mesh2d.neighbor.{shape}.p{p}",
    )
    assert bool(np.all(nb // n_p != np.arange(k)[:, None, None]))
    assert set(nb.ravel().tolist()) == set(interior.ravel().tolist())
    for c in range(k):
        for f in range(3):
            c2 = int(nb[c, f, 0]) // n_p
            # the partner face of c2 runs the opposite way (both faces counterclockwise in their own cell)
            partners = [f2 for f2 in range(3) if np.array_equal(nb[c, f], c2 * n_p + fn[f2][::-1])]
            assert len(partners) == 1
            assert np.array_equal(nb[c2, partners[0]], interior[c, f][::-1])


def test_jit_equals_eager_and_no_retrace():
    """Measures and coordinates under filter_jit equal the eager values; repeated calls trace once."""
    mesh = DGTriangleMesh((3, 2), 2, (0.0, 0.0), (1.0, 1.0))

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(m):
        return m.measure("dof"), m.coordinates("dof")

    a, b = run(mesh)
    a2, b2 = run(mesh)
    assert_array_roundoff(a, mesh.measure("dof"), n_ops=8, dtype="float64", label="mesh2d.jit.m")
    assert_array_roundoff(b, mesh.coordinates("dof"), n_ops=1, dtype="float64", label="mesh2d.jit.x")
    assert bool(jnp.array_equal(a2, a))
    assert bool(jnp.array_equal(b2, b))


def test_int_config_accepted():
    """Integer bounds are stored as float tuples (converter=_floats)."""
    mesh = DGTriangleMesh((2, 2), 1, (0, 0), (1, 2))
    assert mesh.lower == (0.0, 0.0)
    assert mesh.upper == (1.0, 2.0)
    assert all(isinstance(v, float) for v in (*mesh.lower, *mesh.upper))
    assert mesh.shape == (2, 2)


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (((0, 2), 1, (0.0, 0.0), (1.0, 1.0)), "shape"),
        (((2, 2), 1, (0.0, 0.0), (1.0, 0.0)), "upper"),
        (((2, 2), 0, (0.0, 0.0), (1.0, 1.0)), "order"),
    ],
)
def test_invalid_config_raises(args, match):
    """Values shape entries < 1, upper <= lower and order < 1 raise ValueError naming the field."""
    with pytest.raises(ValueError, match=match):
        DGTriangleMesh(*args)


def test_invalid_location_raises():
    """Locations other than dof, node and cell raise ValueError."""
    mesh = DGTriangleMesh((1, 1), 1, (0.0, 0.0), (1.0, 1.0))
    with pytest.raises(ValueError, match="location"):
        mesh.coordinates("face1")
    with pytest.raises(ValueError, match="location"):
        mesh.measure("particle")
