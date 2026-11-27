"""cfdlab.lbm.streaming: periodic streaming ``f_i(x + c_i, t + 1) = f*_i(x, t)`` and its index permutation.

Sections: ``stream`` against an explicit NumPy loop on a ``(5, 4)`` grid (and a ``(5, 4, 3)`` grid for the 3D
lattices), hand values of single displaced populations, ``stream_index_map`` as the image of ``stream`` on the flat
label array and a permutation, then the unit checklist (invalid config, int config, shape/dtype/jit/vmap,
check_grads, retracing). Streaming moves values without arithmetic, so every comparison is bitwise.
"""

import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.lbm.lattices import d2q9, d3q19, lattice
from cfdlab.lbm.streaming import stream, stream_index_map

pytestmark = pytest.mark.unit

NAMES = ["d2q9", "d3q19", "d3q27"]


def _shape(d):
    return (5, 4) if d == 2 else (5, 4, 3)


def _loop_stream(lat, f):
    """Explicit NumPy loop: g[(x + c_i) mod n, i] = f[x, i] for every node x and population i."""
    f = np.asarray(f)
    shape = f.shape[:-1]
    g = np.empty_like(f)
    for x in itertools.product(*(range(n) for n in shape)):
        for i, c in enumerate(lat.velocities):
            y = tuple((x[a] + c[a]) % shape[a] for a in range(lat.d))
            g[(*y, i)] = f[(*x, i)]
    return g


def _random_pop(lat, dtype, seed=0):
    rng = np.random.default_rng(seed)
    return jnp.asarray(rng.standard_normal((*_shape(lat.d), lat.q)), dtype=dtype)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", NAMES)
def test_stream_matches_numpy_loop(name, dtype):
    """Streaming step of the lattice Boltzmann equation, f_i(x + c_i) = f*_i(x), periodic: bitwise equal to a loop."""
    lat = lattice(name)
    f = _random_pop(lat, dtype)
    g = stream(lat, f)
    assert g.shape == f.shape
    assert g.dtype == dtype
    expected = _loop_stream(lat, f)
    assert np.array_equal(np.asarray(g), expected), f"{name}: stream differs from the NumPy loop"


def test_stream_hand_values():
    """Hand case on D2Q9 (5, 4): a unit population at node (0, 0) moves to (0, 0) + c_i mod (5, 4)."""
    lat = d2q9()
    cases = {(1, 0): (1, 0), (-1, -1): (4, 3), (0, 1): (0, 1), (1, -1): (1, 3), (0, 0): (0, 0)}
    for c, target in cases.items():
        i = lat.index(c)
        f = jnp.zeros((5, 4, lat.q)).at[0, 0, i].set(1.0)
        g = np.asarray(stream(lat, f))
        assert g[(*target, i)] == 1.0, f"c = {c}: value not at {target}"
        assert float(np.sum(np.abs(g))) == 1.0, f"c = {c}: value duplicated or lost"


@pytest.mark.parametrize("name", NAMES)
def test_stream_index_map_is_image_of_stream(name):
    """Permutation property of streaming: stream(arange(prod(shape) q)) equals stream_index_map, a permutation."""
    lat = lattice(name)
    shape = _shape(lat.d)
    m = stream_index_map(lat, shape)
    assert isinstance(m, np.ndarray)
    assert m.dtype == np.int64
    assert m.shape == (*shape, lat.q)
    labels = jnp.asarray(np.arange(m.size, dtype=np.int64).reshape(m.shape))
    assert np.array_equal(np.asarray(stream(lat, labels)), m)
    assert np.array_equal(np.sort(m.ravel()), np.arange(m.size))


def test_stream_index_map_hand_value():
    """Hand case: D2Q9 (5, 4), population c = (1, 0) at node (1, 0) came from node (0, 0), flat index 0 q + i."""
    lat = d2q9()
    m = stream_index_map(lat, (5, 4))
    i = lat.index((1, 0))
    assert m[1, 0, i] == i
    j = lat.index((-1, -1))
    assert m[4, 3, j] == j
    assert m[0, 0, lat.index((0, 0))] == lat.index((0, 0))


INVALID = {
    "stream_ndim": lambda: stream(d2q9(), jnp.ones((5, 9))),
    "stream_q": lambda: stream(d2q9(), jnp.ones((5, 4, 19))),
    "map_shape_length": lambda: stream_index_map(d3q19(), (5, 4)),
    "map_shape_entry": lambda: stream_index_map(d2q9(), (5, 0)),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Invalid static arguments raise ValueError: population array not (*grid, q) with d grid axes, bad grid shape."""
    match = "f" if rule.startswith("stream") else "shape"
    with pytest.raises(ValueError, match=match):
        INVALID[rule]()


def test_int_config_accepted():
    """Integer data and integer shapes are accepted: int32 labels stream to int32, map with a size-1 axis."""
    lat = d2q9()
    labels = jnp.arange(5 * 4 * lat.q, dtype=jnp.int32).reshape(5, 4, lat.q)
    g = stream(lat, labels)
    assert g.dtype == jnp.int32
    assert np.array_equal(np.asarray(g), _loop_stream(lat, labels))
    m = stream_index_map(lat, (3, 1))
    assert m.shape == (3, 1, lat.q)
    assert np.array_equal(np.sort(m.ravel()), np.arange(m.size))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", NAMES)
def test_shape_dtype_jit_vmap(name, dtype):
    """Shape and dtype contract: float32 stays float32; jit, vmap over a leading batch axis and eager agree bitwise."""
    lat = lattice(name)
    f = _random_pop(lat, dtype)
    g = stream(lat, f)
    gj = jax.jit(stream, static_argnums=0)(lat, f)
    assert gj.dtype == dtype
    assert np.array_equal(np.asarray(gj), np.asarray(g))
    batch = jnp.stack([f, 2 * f, -f])
    gv = jax.vmap(lambda h: stream(lat, h))(batch)
    assert gv.shape == batch.shape
    assert gv.dtype == dtype
    for b in range(3):
        assert np.array_equal(np.asarray(gv[b]), np.asarray(stream(lat, batch[b])))


@pytest.mark.parametrize("name", NAMES)
def test_check_grads(name):
    """Streaming is linear (a permutation): forward and reverse check_grads at order 1 in float64."""
    lat = lattice(name)
    f = _random_pop(lat, jnp.float64, seed=1)
    check_grads(lambda h: stream(lat, jnp.asarray(h)), (f,), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    lat = d2q9()

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(f):
        return stream(lat, f)

    jr = jax.jit(run)
    jr(jnp.ones((5, 4, 9)))
    jr(2.0 * jnp.ones((5, 4, 9)))
