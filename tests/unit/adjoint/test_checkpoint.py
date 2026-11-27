"""Unit tests for cfdlab.adjoint.checkpoint (Phase 11 contract section 3.3, build step 2).

Griewank and Walther 2000 (doi:10.1145/347837.347846): checkpointing changes the memory of reverse mode, not its
values. Checked here: the memory models ``stored_states``, the ValueError rules, forward equality of the three
policies on the Phase 00 probe (CubicDecay, RK4, 2000 unknowns, 64 steps), ``TwoLevel`` equal to ``integrate``
bitwise, ``balanced_two_level`` and ``reverse_temp_bytes``.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.adjoint.checkpoint import (
    AbstractCheckpointPolicy,
    Recursive,
    TwoLevel,
    Unrolled,
    balanced_two_level,
    reverse_temp_bytes,
)
from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.testing.fixtures import RK4, CubicDecay
from cfdlab.testing.tolerances import assert_array_roundoff
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.unit

PARAMS = {"k": jnp.asarray(1.0)}
DT = 1e-3
OPS = CubicDecay().ops_per_step()  # 32
POLICIES_64 = {
    "unrolled": Unrolled(),
    "twolevel8": TwoLevel(8),
    "recursive444": Recursive((4, 4, 4)),
    "recursive88": Recursive((8, 8)),
}
POLICIES_16 = {
    "unrolled": Unrolled(),
    "twolevel4": TwoLevel(4),
    "recursive44": Recursive((4, 4)),
    "recursive242": Recursive((2, 4, 2)),
}


def _u0(n=2000, dtype=jnp.float64):
    """Phase 00 probe initial state ``1 + 0.5 sin(linspace(0, 6, n))``."""
    return (1.0 + 0.5 * jnp.sin(jnp.linspace(0.0, 6.0, n))).astype(dtype)


def _roll(policy, u0, n_steps, t0=0.0):
    return policy.rollout(CubicDecay(), RK4(), u0, t0=t0, dt=DT, n_steps=n_steps, params=PARAMS)


def _J(policy, n_steps):
    return lambda u: jnp.sum(_roll(policy, u, n_steps) ** 2)


def test_stored_states_formulas():
    """Memory models of section 3.3: n (Unrolled), n / every + every + 2 (TwoLevel), sum(b) + 2 (Recursive)."""
    assert Unrolled().stored_states(64) == 64
    assert Unrolled().stored_states(1) == 1
    assert TwoLevel(8).stored_states(64) == 18
    assert TwoLevel(4).stored_states(64) == 22
    assert TwoLevel(64).stored_states(4096) == 130
    assert Recursive((4, 4, 4)).stored_states(64) == 14
    assert Recursive((2,) * 6).stored_states(64) == 14
    assert Recursive((16, 16, 16)).stored_states(4096) == 50
    assert Recursive((8, 8)).stored_states(64) == TwoLevel(8).stored_states(64)


INVALID = {
    "every_below_one": (lambda: TwoLevel(0), "every"),
    "every_not_divisor": (lambda: TwoLevel(5).stored_states(64), "every"),
    "every_not_divisor_rollout": (lambda: _roll(TwoLevel(5), _u0(8), 64), "every"),
    "branching_too_short": (lambda: Recursive((64,)), "branching"),
    "branching_entry_below_one": (lambda: Recursive((0, 4)), "branching"),
    "branching_product": (lambda: Recursive((4, 4)).stored_states(64), "branching"),
    "branching_product_rollout": (lambda: _roll(Recursive((4, 4)), _u0(8), 64), "branching"),
    "unrolled_n_steps": (lambda: Unrolled().stored_states(0), "n_steps"),
    "unrolled_n_steps_rollout": (lambda: _roll(Unrolled(), _u0(8), 0), "n_steps"),
    "balanced_n_steps": (lambda: balanced_two_level(0), "n_steps"),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Value-range rules of section 3.3 raise ValueError naming the offending field."""
    fn, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        fn()


def test_int_config_accepted():
    """An int ``t0`` (ScalarLike) is accepted and gives the float result bitwise; ``every`` is an int field."""
    u0 = _u0(16)
    for policy in POLICIES_16.values():
        assert bool(jnp.array_equal(_roll(policy, u0, 16, t0=0), _roll(policy, u0, 16, t0=0.0)))
    assert TwoLevel(4).every == 4


def test_abstract_policy_not_instantiable():
    """AbstractCheckpointPolicy declares abstract ``rollout`` and ``stored_states``: it cannot be instantiated."""
    with pytest.raises(TypeError):
        AbstractCheckpointPolicy()  # pyright: ignore[reportAbstractUsage]  # why: the test checks that abstraction


@pytest.mark.parametrize(
    ("n", "every"), [(64, 8), (72, 8), (1, 1), (13, 1), (4096, 64), (256, 16), (1024, 32), (12, 3)]
)
def test_balanced_two_level(n, every):
    """``every`` is the largest divisor of n not above sqrt(n) (64 -> 8, 72 -> 8, prime -> 1)."""
    policy = balanced_two_level(n)
    assert policy == TwoLevel(every)
    assert isinstance(policy, TwoLevel)
    assert policy.every == every


def test_twolevel_equals_integrate_bitwise():
    """TwoLevel.rollout is integrate with n_snapshots = n / every and checkpoint_inner = True (same program)."""
    u0 = _u0()
    got = jax.jit(lambda u: _roll(TwoLevel(8), u, 64))(u0)
    rec = SnapshotRecorder((), 8)
    want = jax.jit(
        lambda u: integrate(
            CubicDecay(), RK4(), u, t0=0.0, dt=DT, n_snapshots=8, recorder=rec, params=PARAMS, checkpoint_inner=True
        )[0]
    )(u0)
    assert bool(jnp.array_equal(got, want))


def test_unrolled_equals_integrate_bitwise():
    """Unrolled.rollout is integrate with one snapshot of n steps and checkpoint_inner = False (same program)."""
    u0 = _u0()
    got = jax.jit(lambda u: _roll(Unrolled(), u, 64))(u0)
    rec = SnapshotRecorder((), 64)
    want = jax.jit(
        lambda u: integrate(
            CubicDecay(), RK4(), u, t0=0.0, dt=DT, n_snapshots=1, recorder=rec, params=PARAMS, checkpoint_inner=False
        )[0]
    )(u0)
    assert bool(jnp.array_equal(got, want))


@pytest.mark.parametrize("name", sorted(POLICIES_64))
def test_forward_equal_across_policies(name):
    """Rematerialization does not change values: every policy's final state equals Unrolled's (64 RK4 steps).

    Round-off bound n_ops = 64 * 32; bitwise equality is recorded, not asserted (separately compiled programs).
    """
    u0 = _u0()
    ref = jax.jit(lambda u: _roll(Unrolled(), u, 64))(u0)
    got = jax.jit(lambda u: _roll(POLICIES_64[name], u, 64))(u0)
    print(f"{name}: bitwise={bool(jnp.array_equal(got, ref))} max_abs_diff={float(jnp.max(jnp.abs(got - ref)))}")
    assert got.shape == ref.shape
    assert_array_roundoff(got, ref, n_ops=64 * OPS, dtype="float64", label=f"checkpoint.forward.{name}")


@pytest.mark.parametrize("name", sorted(POLICIES_16))
def test_policies_equal_gradient(name):
    """Griewank and Walther (2000): gradients of sum(u_T^2) agree with Unrolled's (n_ops = 16 * 32 * 2)."""
    u0 = _u0(64)
    g_ref = jax.jit(jax.grad(_J(Unrolled(), 16)))(u0)
    g = jax.jit(jax.grad(_J(POLICIES_16[name], 16)))(u0)
    print(f"{name}: max|g - g_unrolled| = {float(jnp.max(jnp.abs(g - g_ref)))}, max|g| = {float(jnp.max(jnp.abs(g)))}")
    assert_array_roundoff(g, g_ref, n_ops=16 * OPS * 2, dtype="float64", label=f"checkpoint.grad.{name}")


@pytest.mark.parametrize("name", sorted(POLICIES_16))
def test_check_grads(name):
    """Declared modes jvp and vjp: derivatives of the rollout match finite differences (order 1, fwd and rev)."""
    u0 = _u0(8)
    # check_grads feeds NumPy arrays to the function; the beartype hook needs jax arrays (contract section 2.1).
    check_grads(lambda u: _roll(POLICIES_16[name], jnp.asarray(u), 16), (u0,), order=1, modes=("fwd", "rev"))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", sorted(POLICIES_16))
def test_dtype_and_jit_equals_eager(name, dtype):
    """Dtype contract: float32 stays float32 (float64 too); the jitted rollout equals the eager one."""
    policy = POLICIES_16[name]
    u0 = _u0(32, dtype)
    eager = _roll(policy, u0, 16)
    jitted = eqx.filter_jit(lambda p, u: _roll(p, u, 16))(policy, u0)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert eager.shape == u0.shape
    tag = np.dtype(dtype).name
    assert_array_roundoff(jitted, eager, n_ops=16 * OPS, dtype=tag, label=f"checkpoint.jit.{name}.{tag}")


@pytest.mark.parametrize("name", sorted(POLICIES_16))
def test_vmap_over_states(name):
    """The rollout batches over initial states: vmap equals the per-state loop."""
    policy = POLICIES_16[name]
    batch = jnp.stack([_u0(32), 0.5 * _u0(32), _u0(32) ** 2])
    out = jax.vmap(lambda u: _roll(policy, u, 16))(batch)
    assert out.shape == batch.shape
    for b in range(3):
        assert_array_roundoff(out[b], _roll(policy, batch[b], 16), n_ops=16 * OPS, dtype="float64", label="ckpt.vmap")


@pytest.mark.parametrize("name", sorted(POLICIES_16))
def test_no_retracing(name):
    """Repeated calls with the same shapes and policy reuse one trace (eqx.debug.assert_max_traces)."""
    policy = POLICIES_16[name]

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(p, u):
        return _roll(p, u, 16)

    a = run(policy, _u0(32))
    b = run(policy, 2.0 * _u0(32))
    assert a.shape == b.shape == (32,)
    assert not bool(jnp.array_equal(a, b))


STATE_BYTES = 2000 * 8  # one float64 probe state


def test_reverse_temp_bytes_memory_band():
    """Griewank and Walther (2000) memory models on the Phase 00 probe (docs/decisions/integrate.md).

    TwoLevel(8) and Recursive((4, 4, 4)) at n = 64 use stored_states to stored_states + 1 states; Unrolled stores
    at least one carry per step.
    """
    u0 = _u0()
    for policy in (TwoLevel(8), Recursive((4, 4, 4))):
        nbytes = reverse_temp_bytes(_J(policy, 64), u0)
        assert isinstance(nbytes, int)
        print(f"{policy}: {nbytes / STATE_BYTES:.2f} states, model {policy.stored_states(64)}")
        assert policy.stored_states(64) * STATE_BYTES <= nbytes <= (policy.stored_states(64) + 1) * STATE_BYTES
    unrolled = reverse_temp_bytes(_J(Unrolled(), 64), u0)
    print(f"Unrolled: {unrolled / STATE_BYTES:.2f} states")
    assert unrolled >= Unrolled().stored_states(64) * STATE_BYTES


def test_reverse_temp_bytes_matches_probe():
    """reverse_temp_bytes is the Phase 00 probe jit(grad(fn)).lower(x).compile().memory_analysis().temp_size."""
    u0 = _u0(256)
    fn = _J(TwoLevel(4), 16)
    analysis = jax.jit(jax.grad(fn)).lower(u0).compile().memory_analysis()
    assert analysis is not None
    assert reverse_temp_bytes(fn, u0) == int(analysis.temp_size_in_bytes)


def test_reverse_temp_bytes_no_analysis_raises(monkeypatch):
    """A backend without memory analysis (memory_analysis() is None) raises RuntimeError naming the backend."""
    monkeypatch.setattr(jax.stages.Compiled, "memory_analysis", lambda self: None)
    with pytest.raises(RuntimeError, match=jax.default_backend()):
        reverse_temp_bytes(_J(TwoLevel(4), 16), _u0(8))
