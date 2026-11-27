"""Unit tests for cfdlab.dg.mesh1d.DGMesh1D (K uniform periodic elements, Hesthaven and Warburton 2008, ch. 3)."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.dg.mesh1d import DGMesh1D
from cfdlab.dg.reference1d import ReferenceInterval
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

ORDERS = [1, 2, 3, 4]


def test_hand_values():
    """K = 2, p = 1 on [0, 1): nodes 0, 1/2 | 1/2, 1; dof measure (h/2) M row sums = 1/4 each; cell measure h = 1/2."""
    mesh = DGMesh1D(2, 1, 0.0, 1.0)
    assert mesh.h() == 0.5
    assert bool(jnp.array_equal(mesh.nodes[:, 0], jnp.asarray([0.0, 0.5, 0.5, 1.0])))
    assert bool(jnp.array_equal(mesh.cells, jnp.asarray([[0, 1], [2, 3]])))
    assert_array_roundoff(mesh.measure("dof"), np.full((2, 2), 0.25), n_ops=8, dtype="float64", label="mesh1d.hand")
    assert bool(jnp.array_equal(mesh.measure("cell"), jnp.asarray([0.5, 0.5])))


@pytest.mark.parametrize("p", ORDERS)
@pytest.mark.parametrize("k", [2, 5, 16])
def test_geometry_and_measures(p, k):
    """Affine element map and nodal measures of the periodic mesh.

    Nodes are x_K + (h/2)(r + 1), element-major; cells gather them; dof measures sum to the length (int of the
    nodal partition of unity), cell measures are h; coordinates("cell") are the element centres.
    """
    lower, upper = -0.5, 1.5
    mesh = DGMesh1D(k, p, lower, upper)
    h = (upper - lower) / k
    assert mesh.h() == h
    assert mesh.ndim == 1
    assert mesh.nodes.shape == (k * (p + 1), 1)
    assert mesh.cells.shape == (k, p + 1)
    assert isinstance(mesh.reference, ReferenceInterval)
    r = np.asarray(mesh.reference.r)
    want = lower + h * np.arange(k)[:, None] + 0.5 * h * (r[None, :] + 1.0)
    x = mesh.coordinates("dof")
    assert x.shape == (k, p + 1, 1)
    assert_array_roundoff(x[..., 0], want, n_ops=4, dtype="float64", label=f"mesh1d.x.p{p}.k{k}")
    assert bool(jnp.array_equal(mesh.coordinates("node"), x))
    assert bool(jnp.array_equal(mesh.nodes[mesh.cells], x))
    m = mesh.measure("dof")
    assert m.shape == (k, p + 1)
    assert bool(jnp.all(m > 0.0))
    length = upper - lower
    assert_roundoff(
        float(jnp.sum(m)) - length,
        scale=length,
        n_ops=k * (p + 1) + 4 * (p + 1),
        dtype="float64",
        label=f"mesh1d.sum.p{p}.k{k}",
    )
    assert_array_roundoff(mesh.measure("cell"), np.full(k, h), n_ops=2, dtype="float64", label=f"mesh1d.cell.p{p}.k{k}")
    centres = mesh.coordinates("cell")
    assert centres.shape == (k, 1)
    assert_array_roundoff(
        centres[:, 0], lower + h * (np.arange(k) + 0.5), n_ops=4, dtype="float64", label=f"mesh1d.centre.p{p}.k{k}"
    )


def test_jit_equals_eager_and_no_retrace():
    """Measures and coordinates under filter_jit equal eager values; repeated calls trace once."""
    mesh = DGMesh1D(8, 3, 0.0, 1.0)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(m):
        return m.measure("dof"), m.coordinates("dof")

    a, b = run(mesh)
    a2, b2 = run(mesh)
    assert_array_roundoff(a, mesh.measure("dof"), n_ops=8, dtype="float64", label="mesh1d.jit.m")
    assert_array_roundoff(b, mesh.coordinates("dof"), n_ops=1, dtype="float64", label="mesh1d.jit.x")
    assert bool(jnp.array_equal(a2, a))
    assert bool(jnp.array_equal(b2, b))


def test_int_config_accepted():
    """Integer bounds are stored as float (converter=float)."""
    mesh = DGMesh1D(4, 2, 0, 2)
    assert isinstance(mesh.lower, float)
    assert isinstance(mesh.upper, float)
    assert mesh.h() == 0.5


@pytest.mark.parametrize(
    ("args", "match"),
    [((1, 2, 0.0, 1.0), "elements"), ((4, 2, 1.0, 1.0), "upper"), ((4, 0, 0.0, 1.0), "order")],
)
def test_invalid_config_raises(args, match):
    """Values elements < 2, upper <= lower and order < 1 raise ValueError naming the field."""
    with pytest.raises(ValueError, match=match):
        DGMesh1D(*args)


def test_invalid_location_raises():
    """Locations other than dof, node and cell raise ValueError."""
    mesh = DGMesh1D(4, 1, 0.0, 1.0)
    with pytest.raises(ValueError, match="location"):
        mesh.coordinates("face0")
    with pytest.raises(ValueError, match="location"):
        mesh.measure("particle")
