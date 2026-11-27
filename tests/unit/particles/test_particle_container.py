"""cfdlab.particles.container: ParticleContainer, add/remove/compact, overflow, particle Field transforms."""

import dataclasses
import inspect

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from jax.test_util import check_grads

from cfdlab.core import field as F
from cfdlab.core.interfaces import AbstractParticles, Field
from cfdlab.particles.container import (
    ParticleContainer,
    add_particles,
    check_overflow,
    compact,
    empty_container,
    n_active,
    remove_particles,
)
from cfdlab.testing import strategies
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

CAP, NDIM = 6, 2


def _cands(m, ndim=NDIM, dtype=jnp.float64, start=1.0):
    """Candidate particle ``i`` has position start+i in every coordinate, velocity -(start+i), volume 0.5(start+i)."""
    v = start + jnp.arange(m, dtype=dtype)
    pos = jnp.tile(v[:, None], (1, ndim))
    return pos, -pos, 0.5 * v


def _filled(cap=4, dtype=jnp.float64):
    """Slots 0 and 2 active (positions 10 and 20, volumes 5 and 10); the other slots are free."""
    c = empty_container(cap, NDIM, dtype)
    pos = jnp.zeros((cap, NDIM), dtype).at[0].set(10.0).at[2].set(20.0)
    vol = jnp.zeros((cap,), dtype).at[0].set(5.0).at[2].set(10.0)
    act = jnp.zeros((cap,), bool).at[0].set(True).at[2].set(True)
    return ParticleContainer(pos, -pos, vol, act, c.overflow, NDIM)


def test_empty_container_shapes_dtypes():
    """Zero-state invariant: empty container has cap slots, none active, no overflow, requested dtype."""
    c = empty_container(CAP, NDIM, jnp.float32)
    assert isinstance(c, AbstractParticles)
    assert c.positions.shape == (CAP, NDIM)
    assert c.velocities.shape == (CAP, NDIM)
    assert c.volumes.shape == (CAP,)
    assert c.positions.dtype == jnp.float32
    assert int(n_active(c)) == 0
    assert not bool(c.overflow)
    assert c.ndim == NDIM


@pytest.mark.parametrize(
    ("cap", "ndim", "dtype"),
    [(0, 2, jnp.float64), (3, 0, jnp.float64), (3, 4, jnp.float64), (3, 2, jnp.int32)],
)
def test_invalid_static_config_raises(cap, ndim, dtype):
    """Invalid static configuration (cap < 1, ndim outside 1..3, integer dtype) raises ValueError."""
    with pytest.raises(ValueError, match="must be"):
        empty_container(cap, ndim, dtype)


def test_check_init_rejects_inconsistent_leaves():
    """Constructor invariant: leaf shapes agree with cap and ndim (ValueError, or TypeError from the jaxtyping hook)."""
    bad = (ValueError, TypeError)
    c = empty_container(4, 2, jnp.float64)
    with pytest.raises(bad):
        ParticleContainer(c.positions, jnp.zeros((3, 2)), c.volumes, c.active, c.overflow, 2)
    with pytest.raises(bad):
        ParticleContainer(c.positions, c.velocities, c.volumes, c.active, c.overflow, 3)
    with pytest.raises(bad):
        ParticleContainer(c.positions, c.velocities, jnp.zeros(5), c.active, c.overflow, 2)
    with pytest.raises(bad):
        ParticleContainer(c.positions, c.velocities, c.volumes, jnp.zeros(4), c.overflow, 2)
    with pytest.raises(bad):
        ParticleContainer(c.positions, c.velocities, c.volumes, c.active, jnp.zeros(2, bool), 2)
    with pytest.raises(bad):
        ParticleContainer(jnp.zeros((4, 4)), jnp.zeros((4, 4)), c.volumes, c.active, c.overflow, 4)


def _unvalidated(c, **override):
    """Copy of ``c`` with leaves replaced and no validation (object.__new__ + object.__setattr__)."""
    bad = object.__new__(ParticleContainer)
    for f in dataclasses.fields(ParticleContainer):
        object.__setattr__(bad, f.name, override.get(f.name, getattr(c, f.name)))
    return bad


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"ndim": 4}, "ndim must be 1, 2 or 3"),
        ({"positions": jnp.zeros((4, 3))}, "positions must have shape"),
        ({"velocities": jnp.zeros((3, 2))}, "velocities must have shape"),
        ({"volumes": jnp.zeros(5)}, "volumes must have shape"),
        ({"active": jnp.zeros(4)}, "active must be bool"),
        ({"active": jnp.zeros(3, bool)}, "active must be bool"),
        ({"overflow": jnp.zeros(2, bool)}, "overflow must be a bool scalar"),
        ({"overflow": jnp.zeros(())}, "overflow must be a bool scalar"),
    ],
)
def test_check_init_value_errors_without_hook(override, match):
    """Every ParticleContainer.__check_init__ ValueError branch fires (hook-bypassed instance, ValueError only)."""
    c = empty_container(4, 2, jnp.float64)
    with pytest.raises(ValueError, match=match):
        inspect.unwrap(ParticleContainer.__check_init__)(_unvalidated(c, **override))


def test_add_particles_value_errors_without_hook():
    """add_particles shape checks raise ValueError when called undecorated (hook-bypassed, ValueError only)."""
    c = empty_container(4, NDIM, jnp.float64)
    pos, vel, vol = _cands(3)
    raw = inspect.unwrap(add_particles)
    with pytest.raises(ValueError, match="candidates need shapes"):
        raw(c, pos[:, :1], vel, vol, jnp.ones(3, bool))
    with pytest.raises(ValueError, match="candidates need shapes"):
        raw(c, pos, vel, vol[:2], jnp.ones(3, bool))
    with pytest.raises(ValueError, match="mask must have shape"):
        raw(c, pos, vel, vol, jnp.ones(2, bool))


def test_coordinates_and_measure_hand_values():
    """AbstractDomain contract: coordinates are positions; measure = volumes * active (hand values)."""
    c = _filled()
    assert jnp.array_equal(c.coordinates("particle"), c.positions)
    assert jnp.array_equal(c.measure("particle"), jnp.asarray([5.0, 0.0, 10.0, 0.0]))
    with pytest.raises(ValueError, match="particle"):
        c.coordinates("cell")
    with pytest.raises(ValueError, match="particle"):
        c.measure("node")


def test_add_particles_fills_free_slots_in_order_and_flags_overflow():
    """Contract 4.4: k-th selected candidate goes to the k-th free slot; extra candidates dropped, overflow set."""
    c = _filled()
    pos, vel, vol = _cands(4)
    out = add_particles(c, pos, vel, vol, jnp.asarray([True, True, True, False]))
    assert jnp.array_equal(out.active, jnp.asarray([True, True, True, True]))
    assert jnp.array_equal(out.positions[:, 0], jnp.asarray([10.0, 1.0, 20.0, 2.0]))
    assert jnp.array_equal(out.velocities[:, 0], jnp.asarray([-10.0, -1.0, -20.0, -2.0]))
    assert jnp.array_equal(out.volumes, jnp.asarray([5.0, 0.5, 10.0, 1.0]))
    assert bool(out.overflow)
    assert not bool(c.overflow)


def test_add_particles_no_overflow_and_masked_entries_ignored():
    """Masked-out candidates are skipped without consuming slots; fitting inserts leave overflow clear."""
    c = _filled()
    pos, vel, vol = _cands(3)
    out = add_particles(c, pos, vel, vol, jnp.asarray([False, True, False]))
    assert jnp.array_equal(out.active, jnp.asarray([True, True, True, False]))
    assert jnp.array_equal(out.positions[1], jnp.asarray([2.0, 2.0]))
    assert not bool(out.overflow)
    assert int(n_active(out)) == 3


def test_add_particles_overflow_is_sticky_and_full_container_drops_all():
    """Overflow is only set, never cleared; adding to a full container changes nothing but the flag."""
    c = _filled()
    pos, vel, vol = _cands(2)
    full = add_particles(c, pos, vel, vol, jnp.asarray([True, True]))
    assert not bool(full.overflow)
    assert int(n_active(full)) == 4
    over = add_particles(full, pos, vel, vol, jnp.asarray([True, False]))
    assert bool(over.overflow)
    assert jnp.array_equal(over.positions, full.positions)
    again = add_particles(over, pos, vel, vol, jnp.asarray([False, False]))
    assert bool(again.overflow)


def test_add_more_candidates_than_capacity():
    """Candidate count m > cap: the first cap selected fit, the rest drop (static shapes, no index error)."""
    c = empty_container(2, NDIM, jnp.float64)
    pos, vel, vol = _cands(5)
    out = add_particles(c, pos, vel, vol, jnp.ones(5, bool))
    assert jnp.array_equal(out.positions[:, 0], jnp.asarray([1.0, 2.0]))
    assert bool(out.overflow)


def test_add_particles_shape_validation():
    """Invalid candidate shapes raise ValueError."""
    c = empty_container(4, NDIM, jnp.float64)
    pos, vel, vol = _cands(3)
    with pytest.raises((ValueError, TypeError)):
        add_particles(c, pos[:, :1], vel, vol, jnp.ones(3, bool))
    with pytest.raises((ValueError, TypeError)):
        add_particles(c, pos, vel, vol, jnp.ones(2, bool))


def test_remove_particles_hand_values():
    """remove_particles: active becomes active & ~mask; removed slots are reusable by add_particles."""
    c = _filled()
    out = remove_particles(c, jnp.asarray([True, True, False, False]))
    assert jnp.array_equal(out.active, jnp.asarray([False, False, True, False]))
    assert jnp.array_equal(out.positions, c.positions)
    pos, vel, vol = _cands(1)
    reuse = add_particles(out, pos, vel, vol, jnp.ones(1, bool))
    assert jnp.array_equal(reuse.active, jnp.asarray([True, False, True, False]))
    assert jnp.array_equal(reuse.positions[0], jnp.asarray([1.0, 1.0]))
    with pytest.raises((ValueError, TypeError)):
        remove_particles(c, jnp.ones(3, bool))


def test_compact_is_stable_and_n_active_counts():
    """compact: active slots first, relative order kept (stable permutation); overflow preserved."""
    c = _filled()
    c = eqx.tree_at(lambda t: t.overflow, c, jnp.asarray(True))
    out = compact(c)
    assert jnp.array_equal(out.active, jnp.asarray([True, True, False, False]))
    assert jnp.array_equal(out.positions[:2, 0], jnp.asarray([10.0, 20.0]))
    assert jnp.array_equal(out.volumes[:2], jnp.asarray([5.0, 10.0]))
    assert bool(out.overflow)
    assert int(n_active(out)) == 2
    assert n_active(c).dtype == jnp.result_type(int)


def test_check_overflow_raises_outside_jit():
    """check_overflow raises RuntimeError only when the flag is set (checked outside jit per jax.md)."""
    c = _filled()
    check_overflow(c)
    pos, vel, vol = _cands(4)
    over = add_particles(c, pos, vel, vol, jnp.ones(4, bool))
    with pytest.raises(RuntimeError, match="overflow"):
        check_overflow(over)
    out = jax.jit(add_particles)(c, pos, vel, vol, jnp.ones(4, bool))
    with pytest.raises(RuntimeError, match="overflow"):
        check_overflow(out)


def test_jit_equals_eager():
    """Law: jit == eager for add, remove and compact (pure data movement, bitwise equal)."""
    c = _filled()
    pos, vel, vol = _cands(3)
    mask = jnp.asarray([True, False, True])
    e = add_particles(c, pos, vel, vol, mask)
    j = jax.jit(add_particles)(c, pos, vel, vol, mask)
    for a, b in zip(jax.tree.leaves(e), jax.tree.leaves(j), strict=True):
        assert jnp.array_equal(a, b)
    rm = jnp.asarray([True, False, False, True])
    for fn, args in ((remove_particles, (e, rm)), (compact, (e,))):
        for a, b in zip(jax.tree.leaves(fn(*args)), jax.tree.leaves(jax.jit(fn)(*args)), strict=True):
            assert jnp.array_equal(a, b)


def test_float32_preserved():
    """Dtype-generic code: float32 containers stay float32 even with float64 candidates."""
    c = _filled(dtype=jnp.float32)
    pos, vel, vol = _cands(2, dtype=jnp.float64)
    out = add_particles(c, pos, vel, vol, jnp.ones(2, bool))
    for leaf in (out.positions, out.velocities, out.volumes, c.measure("particle")):
        assert leaf.dtype == jnp.float32
    assert compact(out).positions.dtype == jnp.float32
    assert remove_particles(out, jnp.zeros(4, bool)).volumes.dtype == jnp.float32


def test_vmap_over_batched_containers():
    """Law: vmap over a batch of containers (eqx.filter_vmap): per-member add equals the unbatched add."""
    batch = 3
    base = _filled()
    cs = jax.tree.map(lambda x: jnp.stack([x] * batch), base)
    cs = eqx.tree_at(lambda t: t.positions, cs, cs.positions + jnp.arange(batch)[:, None, None])
    pos, vel, vol = _cands(2)
    mask = jnp.ones(2, bool)
    out = eqx.filter_vmap(lambda c: add_particles(c, pos, vel, vol, mask))(cs)
    assert out.positions.shape == (batch, 4, NDIM)
    for b in range(batch):
        single = add_particles(jax.tree.map(lambda x, i=b: x[i], cs), pos, vel, vol, mask)
        assert jnp.array_equal(out.positions[b], single.positions)
        assert jnp.array_equal(out.active[b], single.active)
    assert jnp.array_equal(eqx.filter_vmap(compact)(cs).active[0], compact(base).active)


def test_gradients_through_add_and_compact():
    """Gradient check (fwd and rev, order 2) of a scalar through add_particles and compact (linear scatter, gather)."""
    c = _filled()
    pos, vel, vol = _cands(3)
    mask = jnp.asarray([True, True, False])

    def loss(p, v, w):
        out = compact(add_particles(c, jnp.asarray(p), jnp.asarray(v), jnp.asarray(w), mask))
        return jnp.sum(out.measure("particle") * jnp.sum(out.positions * out.velocities, axis=-1))

    check_grads(loss, (pos, vel, vol), order=2, modes=["fwd", "rev"])


def test_no_retracing():
    """Repeated jitted add/remove/compact with equal shapes trace once (eqx.debug.assert_max_traces)."""

    @eqx.debug.assert_max_traces(max_traces=1)
    def step(c, p, v, w, m):
        return compact(remove_particles(add_particles(c, p, v, w, m), jnp.zeros_like(c.active)))

    j = jax.jit(step)
    c = _filled()
    pos, vel, vol = _cands(2)
    for k in range(3):
        c = j(c, pos + k, vel, vol, jnp.asarray([True, k % 2 == 0]))


# --- Hypothesis properties on merged particle_configurations -----------------------------------

_CFG = strategies.particle_configurations(8, 2)


def _container(pos, act):
    n = pos.shape[0]
    return ParticleContainer(
        positions=jnp.asarray(pos),
        velocities=-jnp.asarray(pos),
        volumes=jnp.arange(1.0, n + 1.0),
        active=jnp.asarray(act),
        overflow=jnp.zeros((), bool),
        ndim=pos.shape[1],
    )


@given(_CFG)
def test_compact_preserves_active_particles_in_order(cfg):
    """Stable compaction: active rows keep their order and values; count and active-first layout hold."""
    pos, act = cfg
    c = _container(pos, act)
    out = compact(c)
    k = int(act.sum())
    assert int(n_active(out)) == k
    assert np.array_equal(np.asarray(out.active), np.arange(len(act)) < k)
    if k:
        assert_array_roundoff(out.positions[:k], pos[act], n_ops=1, dtype="float64", label="compact_positions")
    assert np.array_equal(np.asarray(out.volumes)[:k], (np.arange(1.0, len(act) + 1.0))[act])


@given(_CFG, strategies.particle_configurations(5, 2))
def test_add_matches_numpy_reference(cfg, cand):
    """add_particles against a NumPy loop: free slots in index order, count, overflow flag, active slots untouched."""
    pos, act = cfg
    cpos, cmask = cand
    c = _container(pos, act)
    out = add_particles(c, jnp.asarray(cpos), -jnp.asarray(cpos), jnp.ones(5), jnp.asarray(cmask))
    free = np.flatnonzero(~act)
    sel = np.flatnonzero(cmask)
    ref_pos, ref_act = pos.copy(), act.copy()
    for k, i in enumerate(sel[: len(free)]):
        ref_pos[free[k]] = cpos[i]
        ref_act[free[k]] = True
    assert np.array_equal(np.asarray(out.active), ref_act)
    assert_array_roundoff(out.positions, ref_pos, n_ops=1, dtype="float64", label="add_positions")
    assert bool(out.overflow) == (len(sel) > len(free))
    assert int(n_active(out)) == min(len(act), int(act.sum()) + len(sel))


@given(_CFG)
def test_measure_excludes_inactive(cfg):
    """Law: measure = volumes * active, so its sum equals the sum of active volumes and remove drops it to zero."""
    pos, act = cfg
    c = _container(pos, act)
    vols = np.arange(1.0, len(act) + 1.0)
    total = float(jnp.sum(c.measure("particle")))
    assert_roundoff(
        total - float(vols[act].sum()), scale=float(vols.sum()), n_ops=len(act), dtype="float64", label="measure_sum"
    )
    assert float(jnp.sum(remove_particles(c, jnp.ones(len(act), bool)).measure("particle"))) == 0.0


# --- Particle Field round trips (moved from step 6, contract section 10) -----------------------


def _particle_field(dtype=jnp.float64):
    c = _filled(dtype=dtype)
    return F.from_function(c, "particle", lambda x: x[..., :1] + 1.0, ("q",))


def test_particle_field_transforms():
    """Field on a ParticleContainer: flatten/unflatten, jit identity, vmap over data, masked inner, filter_grad."""
    f = _particle_field()
    leaves, treedef = jax.tree.flatten(f)
    back = jax.tree.unflatten(treedef, leaves)
    assert isinstance(back, Field)
    assert len(leaves) > 1  # domain leaves are kept
    assert jnp.array_equal(back.data, f.data)
    assert jnp.array_equal(back.domain.active, f.domain.active)
    assert jnp.array_equal(jax.jit(lambda x: x)(f).data, f.data)

    # inner product weights by volume * active: active volumes 5 and 10, values 11 and 21
    expected = 5.0 * 11.0**2 + 10.0 * 21.0**2
    assert_roundoff(float(F.inner(f, f)) - expected, scale=expected, n_ops=8, dtype="float64", label="particle_inner")

    stacked = eqx.tree_at(lambda t: t.data, f, jnp.stack([f.data, 2.0 * f.data]))
    in_axes = eqx.tree_at(lambda t: t.data, jax.tree.map(lambda _: None, f), 0, is_leaf=lambda x: x is None)
    out = eqx.filter_vmap(lambda g: F.scale(3.0, g), in_axes=(in_axes,))(stacked)
    assert_array_roundoff(out.data[1], 6.0 * f.data, n_ops=1, dtype="float64", label="particle_vmap")

    g = eqx.filter_grad(lambda g: jnp.sum(g.data**2))(f)
    assert_array_roundoff(g.data, 2.0 * f.data, n_ops=1, dtype="float64", label="particle_grad")


def test_particle_field_float32_and_compat():
    """Float32 particle fields keep their dtype; fields on containers of different capacity are incompatible."""
    f = _particle_field(jnp.float32)
    assert F.scale(2.0, f).data.dtype == jnp.float32
    assert F.inner(f, f).dtype == jnp.float32
    other = F.from_function(_filled(cap=5), "particle", lambda x: x[..., :1], ("q",))
    with pytest.raises(ValueError, match=r"domain|shape|compat"):
        F.add(_particle_field(), other)
