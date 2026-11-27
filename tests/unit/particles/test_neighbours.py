"""cfdlab.particles.cell_list: cell lists, neighbour lists and minimum-image pair vectors (P09-C02).

No tolerance is involved anywhere in this file: every check compares integer index sets or exactly
representable (dyadic) floating-point values.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jax.test_util import check_grads

from cfdlab.particles.cell_list import (
    CellList,
    CellListSpec,
    NeighbourList,
    brute_force_neighbours,
    build_cell_list,
    check_overflow,
    neighbour_list,
    pair_vectors,
    wrap_positions,
)
from cfdlab.particles.container import ParticleContainer
from cfdlab.testing import strategies

pytestmark = pytest.mark.unit

CUTOFFS = (0.1, 0.17, 0.25, 0.33)
CAP = 64


def _container(x, active=None, dtype=jnp.float64):
    """Container with the given positions (zero velocities, unit volumes); all active by default."""
    x = jnp.asarray(x, dtype)
    if x.ndim == 1:
        x = x[:, None]
    cap, ndim = x.shape
    act = jnp.ones((cap,), bool) if active is None else jnp.asarray(active, bool)
    return ParticleContainer(
        positions=x,
        velocities=jnp.zeros_like(x),
        volumes=jnp.ones((cap,), dtype),
        active=act,
        overflow=jnp.zeros((), bool),
        ndim=ndim,
    )


def _spec(ndim, periodic, cutoff, max_per_cell=64, max_neighbours=64, lower=0.0, upper=1.0):
    return CellListSpec(
        lower=(lower,) * ndim,
        upper=(upper,) * ndim,
        periodic=(periodic,) * ndim,
        cutoff=cutoff,
        max_per_cell=max_per_cell,
        max_neighbours=max_neighbours,
        ndim=ndim,
    )


def _pairs(nl):
    """Return the set ``{(i, j): mask[i, k], idx[i, k] = j}`` of a neighbour list."""
    idx, mask = np.asarray(nl.idx), np.asarray(nl.mask)
    return {(int(i), int(idx[i, k])) for i, k in zip(*np.nonzero(mask), strict=True)}


# 1D bounded configuration with dyadic positions (cutoff 0.25, cells of width 0.25):
# particle 0 at 0.5 has 4 neighbours (the densest), cell 2 = [0.5, 0.75) holds 3 particles,
# particle 1 at 0.375 and particle 2 at 0.625 are exactly one cutoff apart (excluded).
X1 = (0.5, 0.375, 0.625, 0.4375, 0.5625, 0.0625)
CELL_OF_1 = (2, 1, 2, 1, 2, 0)
PAIRS_1 = {(0, 1), (0, 2), (0, 3), (0, 4), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)}
PAIRS_1 = PAIRS_1 | {(j, i) for i, j in PAIRS_1}

JIT_NL = eqx.filter_jit(neighbour_list)
JIT_BF = eqx.filter_jit(brute_force_neighbours)
JIT_CL = eqx.filter_jit(build_cell_list)


@pytest.mark.slow
@pytest.mark.parametrize("periodic", [False, True], ids=["bounded", "periodic"])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_equals_brute_force(ndim, periodic):
    """Cell-list neighbour search is exact: same pair set as the O(cap^2) search (Verlet 1967 criterion r < rc)."""

    @given(strategies.particle_configurations(CAP, ndim), st.sampled_from(CUTOFFS))
    def check(config, cutoff):
        x, active = config
        spec = _spec(ndim, periodic, cutoff)
        c = _container(x, active)
        nl, bf = JIT_NL(c, spec), JIT_BF(c, spec)
        assert _pairs(nl) == _pairs(bf)
        idx = np.asarray(nl.idx)
        mask = np.asarray(nl.mask)
        for i in range(CAP):
            row = idx[i][mask[i]]
            assert np.all(np.diff(row) > 0)
            assert np.all(idx[i][~mask[i]] == CAP)
        inactive = np.nonzero(~np.asarray(active))[0]
        assert not mask[inactive].any()
        assert not np.isin(idx[mask], inactive).any()
        assert not bool(nl.overflow)
        assert not bool(bf.overflow)

    check()


@pytest.mark.parametrize("ndim", [pytest.param(1, marks=pytest.mark.slow), 2, 3])
def test_symmetric(ndim):
    """The neighbour relation r_ij < rc is symmetric: j lists i iff i lists j (min-image |x_ij| = |x_ji|)."""
    rng = np.random.default_rng(0)
    for periodic in (False, True):
        c = _container(rng.uniform(0.0, 1.0, (CAP, ndim)), rng.uniform(size=CAP) < 0.8)
        pairs = _pairs(JIT_NL(c, _spec(ndim, periodic, 0.25)))
        assert len(pairs) > 0
        assert pairs == {(j, i) for i, j in pairs}


def test_hand_computed_neighbours():
    """Hand-counted 1D neighbour set (dyadic positions, cutoff 0.25) and ascending row order."""
    nl = JIT_NL(_container(X1), _spec(1, False, 0.25, max_per_cell=8, max_neighbours=8))
    assert _pairs(nl) == PAIRS_1
    assert np.asarray(nl.idx)[0, :4].tolist() == [1, 2, 3, 4]
    assert not np.asarray(nl.mask)[5].any()
    assert nl.idx.shape == (6, 8)
    assert nl.mask.dtype == jnp.bool_


def test_build_cell_list_hand_computed():
    """Cell index floor((x - lower) / w), positions on a cell boundary in the upper cell, slots ascending."""
    c = _container(X1, active=[True] * 5 + [False])
    cl = JIT_CL(c, _spec(1, False, 0.25, max_per_cell=4))
    assert np.asarray(cl.cell_of).tolist() == [2, 1, 2, 1, 2, -1]
    assert np.asarray(cl.counts).tolist() == [0, 2, 3, 0]
    assert np.asarray(cl.slots).tolist() == [[6] * 4, [1, 3, 6, 6], [0, 2, 4, 6], [6] * 4]
    assert not bool(cl.overflow)
    full = JIT_CL(_container(X1), _spec(1, False, 0.25, max_per_cell=4))
    assert np.asarray(full.cell_of).tolist() == list(CELL_OF_1)


def test_cell_index_row_major_2d():
    """Flat cell index is row-major: (i0, i1) -> i0 * n1 + i1 on a 4 x 3 grid of cells."""
    spec = CellListSpec((0.0, 0.0), (1.0, 0.75), (False, True), 0.25, 4, 4, 2)
    assert spec.n_cells() == (4, 3)
    c = _container([[0.0, 0.0], [0.75, 0.5], [0.3, 0.74], [0.6, 0.8]])
    assert np.asarray(JIT_CL(c, spec).cell_of).tolist() == [0, 11, 5, 6]


def test_neighbour_overflow():
    """Capacity contract: max_neighbours = n (densest count) is exact, n - 1 sets the sticky overflow flag."""
    c = _container(X1)
    ok = JIT_NL(c, _spec(1, False, 0.25, max_per_cell=8, max_neighbours=4))
    assert not bool(ok.overflow)
    assert _pairs(ok) == PAIRS_1
    check_overflow(ok)
    bad = JIT_NL(c, _spec(1, False, 0.25, max_per_cell=8, max_neighbours=3))
    assert bool(bad.overflow)
    assert bool(JIT_BF(c, _spec(1, False, 0.25, max_per_cell=8, max_neighbours=3)).overflow)
    with pytest.raises(RuntimeError, match="max_neighbours"):
        check_overflow(bad)


@pytest.mark.slow
def test_cell_overflow():
    """Capacity contract: max_per_cell = c - 1 for a cell holding c = 3 particles flags overflow; c does not."""
    c = _container(X1)
    for m, flag in ((2, True), (3, False)):
        spec = _spec(1, False, 0.25, max_per_cell=m, max_neighbours=8)
        cl = JIT_CL(c, spec)
        assert bool(cl.overflow) is flag
        assert bool(JIT_NL(c, spec).overflow) is flag
    with pytest.raises(RuntimeError, match="max_per_cell"):
        check_overflow(JIT_CL(c, _spec(1, False, 0.25, max_per_cell=2)))
    check_overflow(JIT_CL(c, _spec(1, False, 0.25, max_per_cell=3)))


@pytest.mark.parametrize("periodic", [False, True], ids=["bounded", "periodic"])
def test_cutoff_tie(periodic):
    """A pair at distance exactly rc (dyadic values, along one axis) is excluded by both lists (strict r^2 < rc^2)."""
    spec = _spec(2, periodic, 0.25)
    tie = _container([[0.25, 0.5], [0.5, 0.5], [0.0625, 0.25], [0.8125, 0.25]])
    for nl in (JIT_NL(tie, spec), JIT_BF(tie, spec)):
        assert _pairs(nl) == set()
    # Just inside the cutoff the pairs appear (the second pair only through the periodic minimum image).
    near = _container([[0.25, 0.5], [0.49609375, 0.5], [0.0625, 0.25], [0.81640625, 0.25]])
    want = {(0, 1), (1, 0)} | ({(2, 3), (3, 2)} if periodic else set())
    for nl in (JIT_NL(near, spec), JIT_BF(near, spec)):
        assert _pairs(nl) == want


@pytest.mark.slow
def test_jit_eager_agree():
    """Eager and jit evaluation give identical integer lists (deterministic ascending packing)."""
    rng = np.random.default_rng(1)
    c = _container(rng.uniform(0.0, 1.0, (CAP, 2)), rng.uniform(size=CAP) < 0.7)
    spec = _spec(2, True, 0.17)
    for f in (neighbour_list, brute_force_neighbours):
        a, b = f(c, spec), eqx.filter_jit(f)(c, spec)
        assert np.array_equal(np.asarray(a.idx), np.asarray(b.idx))
        assert np.array_equal(np.asarray(a.mask), np.asarray(b.mask))
        assert bool(a.overflow) == bool(b.overflow)
    a, b = build_cell_list(c, spec), eqx.filter_jit(build_cell_list)(c, spec)
    for u, v in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        assert np.array_equal(np.asarray(u), np.asarray(v))


def test_no_retrace():
    """Static shapes and a static spec: three calls with new positions compile once (assert_max_traces)."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(c, spec):
        return neighbour_list(c, spec)

    rng = np.random.default_rng(2)
    spec = _spec(3, True, 0.25)
    for _ in range(3):
        f(_container(rng.uniform(0.0, 1.0, (CAP, 3))), spec)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_unwrapped_positions(ndim):
    """Periodic lists are invariant under shifts by whole periods (dyadic positions, so the shift is exact)."""
    rng = np.random.default_rng(3)
    x = rng.integers(0, 64, (CAP, ndim)) / 64.0
    shift = rng.integers(-3, 4, (CAP, ndim)).astype(np.float64)
    spec = _spec(ndim, True, 0.25)
    for f in (JIT_NL, JIT_BF):
        a, b = f(_container(x), spec), f(_container(x + shift), spec)
        assert np.array_equal(np.asarray(a.idx), np.asarray(b.idx))
        assert np.array_equal(np.asarray(a.mask), np.asarray(b.mask))
    assert np.array_equal(np.asarray(wrap_positions(jnp.asarray(x + shift), spec)), x)


@pytest.mark.slow
def test_bounded_outside_raises():
    """A bounded box does not wrap: an active particle outside [lower, upper] is an eqx.error_if runtime error."""
    spec = _spec(2, False, 0.25)
    with pytest.raises(eqx.EquinoxRuntimeError, match="outside"):
        JIT_NL(_container([[0.5, 0.5], [1.5, 0.5]]), spec)
    with pytest.raises(eqx.EquinoxRuntimeError, match="outside"):
        eqx.filter_jit(build_cell_list)(_container([[0.5, 0.5], [0.5, -0.25]]), spec)
    nl = JIT_NL(_container([[0.5, 0.5], [1.5, 0.5]], active=[True, False]), spec)
    assert not np.asarray(nl.mask).any()
    nl = JIT_NL(_container([[0.0, 0.0], [1.0, 1.0], [1.0, 0.875]]), spec)
    assert _pairs(nl) == {(1, 2), (2, 1)}


def test_wrap_positions_values():
    """wrap_positions maps periodic axes by x - L floor((x - lower) / L); bounded axes are untouched."""
    spec = CellListSpec((0.0, -1.0), (1.0, 1.0), (True, False), 0.25, 4, 4, 2)
    x = jnp.asarray([[1.25, 1.5], [-0.25, -2.0], [3.0, 0.5]])
    want = np.asarray([[0.25, 1.5], [0.75, -2.0], [0.0, 0.5]])
    assert np.array_equal(np.asarray(wrap_positions(x, spec)), want)
    assert np.array_equal(np.asarray(eqx.filter_jit(wrap_positions)(x, spec)), want)
    assert wrap_positions(x.astype(jnp.float32), spec).dtype == jnp.float32


def test_pair_vectors_values():
    """Minimum image x_ij = d - L round(d / L) on periodic axes, plain difference on bounded axes."""
    spec = CellListSpec((0.0, 0.0), (1.0, 1.0), (True, False), 0.25, 4, 4, 2)
    xi = jnp.asarray([[0.875, 0.875], [0.125, 0.5]])
    xj = jnp.asarray([[0.125, 0.125], [0.5, 0.25]])
    want = np.asarray([[-0.25, 0.75], [-0.375, 0.25]])
    assert np.array_equal(np.asarray(pair_vectors(xi, xj, spec)), want)
    got32 = pair_vectors(xi.astype(jnp.float32), xj.astype(jnp.float32), spec)
    assert got32.dtype == jnp.float32
    assert np.array_equal(np.asarray(got32), want.astype(np.float32))
    assert np.array_equal(np.asarray(eqx.filter_jit(pair_vectors)(xi, xj, spec)), want)
    vm = jax.vmap(lambda a, b: pair_vectors(a, b, spec))(xi, xj)
    assert np.array_equal(np.asarray(vm), want)
    assert pair_vectors(xi[:, None, :], xj[None, :, :], spec).shape == (2, 2, 2)


def test_pair_vectors_grads():
    """pair_vectors is differentiable (identity Jacobian blocks away from the image switch); check_grads order 1."""
    spec = CellListSpec((0.0, 0.0), (1.0, 1.0), (True, False), 0.25, 4, 4, 2)
    xi = jnp.asarray([[0.875, 0.8], [0.1, 0.5]])
    xj = jnp.asarray([[0.15, 0.1], [0.45, 0.3]])
    check_grads(
        lambda a, b: pair_vectors(jnp.asarray(a), jnp.asarray(b), spec), (xi, xj), order=1, modes=("fwd", "rev")
    )


@pytest.mark.slow
def test_vmap_neighbour_list():
    """Batching: filter_vmap over a batch of containers equals per-configuration calls."""
    rng = np.random.default_rng(4)
    spec = _spec(2, True, 0.25)
    cs = [_container(rng.uniform(0.0, 1.0, (16, 2))) for _ in range(2)]
    batched = jax.tree.map(lambda *a: jnp.stack(a), *cs)
    out = eqx.filter_jit(eqx.filter_vmap(lambda c: neighbour_list(c, spec)))(batched)
    assert out.idx.shape == (2, 16, 64)
    for b, c in enumerate(cs):
        assert np.array_equal(np.asarray(out.idx[b]), np.asarray(JIT_NL(c, spec).idx))


def test_float32_positions():
    """float32 containers give the same dyadic-position lists as float64 (dtype-generic library code)."""
    spec = _spec(1, False, 0.25, max_per_cell=8, max_neighbours=8)
    nl = JIT_NL(_container(X1, dtype=jnp.float32), spec)
    assert _pairs(nl) == PAIRS_1
    assert np.asarray(nl.idx).dtype.kind == "i"


def test_n_cells():
    """n_cells = floor((upper - lower) / cutoff) per axis (hand-computed)."""
    spec = CellListSpec((0.0, 0.0, -1.0), (1.0, 0.5, 1.0), (True, False, False), 0.3, 4, 4, 3)
    assert spec.n_cells() == (3, 1, 6)
    assert _spec(2, False, 0.1).n_cells() == (10, 10)


_BASE = {
    "lower": (0.0, 0.0),
    "upper": (1.0, 1.0),
    "periodic": (True, False),
    "cutoff": 0.25,
    "max_per_cell": 4,
    "max_neighbours": 4,
    "ndim": 2,
}
_INVALID = {
    "cutoff": ({"cutoff": 0.0}, "cutoff"),
    "max_per_cell": ({"max_per_cell": 0}, "max_per_cell"),
    "max_neighbours": ({"max_neighbours": 0}, "max_neighbours"),
    "upper_le_lower": ({"upper": (1.0, 0.0)}, "upper"),
    "periodic_too_short": ({"upper": (0.7, 1.0)}, "periodic"),
    "lengths": ({"periodic": (True,)}, "ndim"),
    "ndim_range": ({"lower": (0.0,) * 4, "upper": (1.0,) * 4, "periodic": (False,) * 4, "ndim": 4}, "ndim"),
}


@pytest.mark.parametrize("rule", list(_INVALID))
def test_invalid_config_raises(rule):
    """Invalid static configuration raises ValueError naming the field (section 2.2 rules)."""
    change, field = _INVALID[rule]
    with pytest.raises(ValueError, match=field):
        CellListSpec(**{**_BASE, **change})


def test_int_config_accepted():
    """Integer lower, upper and cutoff are coerced to float (beartype rejects int for float otherwise)."""
    spec = CellListSpec((0, 0), (3, 3), (True, False), 1, 4, 4, 2)
    assert spec.lower == (0.0, 0.0)
    assert spec.upper == (3.0, 3.0)
    assert isinstance(spec.cutoff, float)
    assert spec.n_cells() == (3, 3)


def test_check_overflow_silent_on_clean_lists():
    """check_overflow returns None (no raise) for a neighbour list and a cell list without overflow."""
    c = _container(X1)
    spec = _spec(1, False, 0.25, max_per_cell=8, max_neighbours=8)
    nl, cl = JIT_NL(c, spec), JIT_CL(c, spec)
    assert isinstance(nl, NeighbourList)
    assert isinstance(cl, CellList)
    assert check_overflow(nl) is None
    assert check_overflow(cl) is None
