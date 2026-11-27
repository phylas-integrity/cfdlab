"""cfdlab.sem.mesh: SEMMesh box of GLL spectral elements (unit tier, section 9)."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractMesh
from cfdlab.sem.gll import gll_nodes_weights
from cfdlab.sem.mesh import SEMMesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit


def test_hand_values_1d():
    """E = 2, p = 2 on [0, 2]: nodes 0, 0.5, ..., 2; shared dof 2; mass (h/2) w = (1/6, 2/3, 1/6) assembled."""
    mesh = SEMMesh(elements=(2,), order=2, lower=(0,), upper=(2,))
    assert isinstance(mesh, AbstractMesh)
    assert mesh.ndim == 1
    assert mesh.lower == (0.0,)
    assert mesh.nodes.shape == (5, 1)
    assert_array_roundoff(mesh.nodes[:, 0], [0.0, 0.5, 1.0, 1.5, 2.0], n_ops=4, dtype="float64", label="sem1d_nodes")
    assert mesh.cells.tolist() == [[0, 1, 2], [2, 3, 4]]
    assert jnp.issubdtype(mesh.cells.dtype, jnp.integer)
    expected = [1 / 6, 2 / 3, 1 / 3, 2 / 3, 1 / 6]
    assert_array_roundoff(mesh.measure("dof"), expected, n_ops=8, dtype="float64", label="sem1d_mass")
    assert mesh.boundary_mask().tolist() == [True, False, False, False, True]
    assert jnp.array_equal(mesh.coordinates("dof"), mesh.nodes)


def test_hand_values_2d():
    """E = (2, 1), p = 1, [0, 2] x [0, 1]: 3 x 2 dofs in C order, gather [[0, 1, 2, 3], [2, 3, 4, 5]], mass 1/4 each."""
    mesh = SEMMesh(elements=(2, 1), order=1, lower=(0.0, 0.0), upper=(2.0, 1.0))
    assert mesh.nodes.shape == (6, 2)
    expected_nodes = [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]]
    assert_array_roundoff(mesh.nodes, expected_nodes, n_ops=4, dtype="float64", label="sem2d_nodes")
    assert mesh.cells.tolist() == [[0, 1, 2, 3], [2, 3, 4, 5]]
    mass = [0.25, 0.25, 0.5, 0.5, 0.25, 0.25]
    assert_array_roundoff(mesh.measure("dof"), mass, n_ops=8, dtype="float64", label="sem2d_mass")
    assert bool(jnp.all(mesh.boundary_mask()))


@pytest.mark.parametrize(("elements", "order"), [((3,), 4), ((4,), 7), ((2, 3), 3), ((3, 2), 5)])
def test_gather_maps_local_gll_points(elements, order):
    """cells[e] gathers the affine images lower + h (e + (xi + 1)/2) of the GLL points, tensor C order."""
    lower = (-1.0, 0.5)[: len(elements)]
    upper = (2.0, 1.75)[: len(elements)]
    mesh = SEMMesh(elements=elements, order=order, lower=lower, upper=upper)
    xi = np.asarray(gll_nodes_weights(order)[0])
    h = [(u - lo) / e for lo, u, e in zip(lower, upper, elements, strict=True)]
    got = np.asarray(mesh.nodes)[np.asarray(mesh.cells)]
    assert got.shape == (math.prod(elements), (order + 1) ** len(elements), len(elements))
    idx = np.indices(elements).reshape(len(elements), -1).T
    for c, eidx in enumerate(idx):
        axes = [lower[d] + h[d] * (eidx[d] + 0.5 * (xi + 1.0)) for d in range(len(elements))]
        local = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(elements))
        assert_array_roundoff(got[c], local, n_ops=6, dtype="float64", label=f"sem_gather_{elements}_{order}_{c}")
    counts = np.bincount(np.asarray(mesh.cells).ravel(), minlength=mesh.nodes.shape[0])
    assert counts.min() >= 1
    assert mesh.nodes.shape[0] == math.prod(e * order + 1 for e in elements)


@pytest.mark.parametrize(("elements", "order"), [((1,), 1), ((3,), 4), ((2,), 8), ((2, 2), 2), ((3, 2), 4)])
def test_measure_integrates_degree_2p_minus_1(elements, order):
    """Assembled GLL mass integrates x^a (and x^a y^b) exactly for a, b <= 2p - 1 (Canuto et al. 2006, 2.2.3)."""
    d = len(elements)
    lower = (-0.5, 1.0)[:d]
    upper = (1.5, 2.0)[:d]
    mesh = SEMMesh(elements=elements, order=order, lower=lower, upper=upper)
    x = np.asarray(mesh.nodes)
    m = np.asarray(mesh.measure("dof"))
    assert m.shape == (x.shape[0],)
    assert m.min() > 0
    volume = math.prod(u - lo for lo, u in zip(lower, upper, strict=True))
    n_ops = 2 * d * (order + 1) + x.shape[0]
    assert_roundoff(float(m.sum()) - volume, scale=volume, n_ops=n_ops, dtype="float64", label=f"sem_vol_{elements}")
    top = 2 * order - 1
    for powers in np.ndindex(*([top + 1] * d)):
        f = np.prod([x[:, k] ** powers[k] for k in range(d)], axis=0)
        exact = math.prod(
            (upper[k] ** (powers[k] + 1) - lower[k] ** (powers[k] + 1)) / (powers[k] + 1) for k in range(d)
        )
        assert_roundoff(
            float(m @ f) - exact,
            scale=float(m @ np.abs(f)),
            n_ops=n_ops + 2 * top,
            dtype="float64",
            label=f"sem_quad_{elements}_{order}_{powers}",
        )


def test_boundary_mask_counts():
    """Boundary dofs have tensor index 0 or E_d p: 2 in 1D, 2 (n0 + n1) - 4 in 2D, all on the box faces."""
    mesh = SEMMesh(elements=(3, 2), order=3, lower=(0.0, -1.0), upper=(1.0, 1.0))
    mask = np.asarray(mesh.boundary_mask())
    assert mask.shape == (mesh.nodes.shape[0],)
    assert mask.sum() == 2 * (10 + 7) - 4
    x = np.asarray(mesh.nodes)
    on_face = (x[:, 0] == 0.0) | (x[:, 0] == 1.0) | (x[:, 1] == -1.0) | (x[:, 1] == 1.0)
    assert np.array_equal(mask, on_face)
    assert int(np.asarray(SEMMesh(elements=(4,), order=5, lower=(0.0,), upper=(1.0,)).boundary_mask()).sum()) == 2


def test_filter_jit_matches_eager_and_no_retrace():
    """eqx.filter_jit of a mass-weighted functional equals eager; equal configurations trace once."""
    mesh = SEMMesh(elements=(2, 2), order=3, lower=(0.0, 0.0), upper=(1.0, 1.0))
    f = jnp.asarray(np.random.default_rng(1).standard_normal(mesh.nodes.shape[0]))

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def integral(msh: SEMMesh, v: jax.Array) -> jax.Array:
        return jnp.sum(msh.measure("dof") * v * msh.nodes[:, 0])

    eager = jnp.sum(mesh.measure("dof") * f * mesh.nodes[:, 0])
    assert_roundoff(
        float(integral(mesh, f) - eager),
        scale=float(jnp.sum(jnp.abs(mesh.measure("dof") * f))),
        n_ops=mesh.nodes.shape[0],
        dtype="float64",
        label="sem_jit",
    )
    for seed in range(2, 4):
        other = SEMMesh(elements=(2, 2), order=3, lower=(0.0, 0.0), upper=(1.0, 1.0))
        integral(other, jnp.asarray(np.random.default_rng(seed).standard_normal(mesh.nodes.shape[0])))


def test_vmap_and_check_grads_of_mass_functional():
    """Batching law and linearity: vmap of f -> sum(M f) equals M @ F; check_grads at order 1 (fwd and rev)."""
    mesh = SEMMesh(elements=(3,), order=4, lower=(0.0,), upper=(1.0,))
    fs = jnp.asarray(np.random.default_rng(2).standard_normal((4, mesh.nodes.shape[0])))

    def integral(v: jax.Array) -> jax.Array:
        return jnp.sum(mesh.measure("dof") * v)

    vm = jax.vmap(integral)(fs)
    assert vm.shape == (4,)
    assert_array_roundoff(vm, fs @ mesh.measure("dof"), n_ops=13, dtype="float64", label="sem_vmap")
    check_grads(jax.jit(integral), (fs[0],), order=1, modes=["fwd", "rev"])


def test_float_dtype_follows_default():
    """Nodes and measure use the default JAX float (float64 under x64); cells are integers."""
    mesh = SEMMesh(elements=(2,), order=3, lower=(0.0,), upper=(1.0,))
    assert mesh.nodes.dtype == jnp.float64
    assert mesh.measure("dof").dtype == jnp.float64
    assert jnp.issubdtype(mesh.cells.dtype, jnp.integer)


@pytest.mark.parametrize("location", ["cell", "node", "face0", "particle"])
def test_invalid_location_raises(location):
    """SEMMesh holds only "dof" points; other locations raise ValueError naming the location."""
    mesh = SEMMesh(elements=(2,), order=2, lower=(0.0,), upper=(1.0,))
    with pytest.raises(ValueError, match=location):
        mesh.coordinates(location)
    with pytest.raises(ValueError, match=location):
        mesh.measure(location)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"elements": (), "order": 2, "lower": (), "upper": ()}, "ndim"),
        ({"elements": (1, 1, 1), "order": 2, "lower": (0.0,) * 3, "upper": (1.0,) * 3}, "ndim"),
        ({"elements": (0,), "order": 2, "lower": (0.0,), "upper": (1.0,)}, "element"),
        ({"elements": (2,), "order": 0, "lower": (0.0,), "upper": (1.0,)}, "order"),
        ({"elements": (2,), "order": 2, "lower": (1.0,), "upper": (1.0,)}, "upper"),
        ({"elements": (2, 2), "order": 2, "lower": (0.0,), "upper": (1.0, 1.0)}, "lower"),
    ],
    ids=["ndim0", "ndim3", "elements_lt_1", "order_lt_1", "upper_le_lower", "bound_length"],
)
def test_invalid_config_raises(kwargs, match):
    """SEMMesh ValueError rules of section 2.2: ndim 1..2, E_d >= 1, order >= 1, upper_d > lower_d."""
    with pytest.raises(ValueError, match=match):
        SEMMesh(**kwargs)
