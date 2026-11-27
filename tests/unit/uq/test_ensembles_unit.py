"""Unit tests for cfdlab.uq.ensembles (Phase 11 contract section 3.13, build step 13).

Law: ``vmap`` is a program transformation that does not change the mathematical result, so an ensemble rollout
equals a loop of single-member rollouts up to round-off and its members are independent (Leutbecher and Palmer
2008, doi:10.1016/j.jcp.2007.02.014, ensemble forecasting). Checked here on the Phase 00 fixtures (``CubicDecay``,
``LinearDecay``, ``RK4``): ``perturbed_states`` values, shapes and dtypes; the RK4 stability-polynomial closed form
of a linear-decay parameter ensemble; ``vmap`` against the loop for every checkpoint policy; ``M = 1``; ValueError
rules; jit against eager; float32; ``check_grads``; and no retracing. The registry-row gate (P11-C08) is step 22's
tests/unit/uq/test_ensembles.py.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.adjoint.checkpoint import Recursive, TwoLevel, Unrolled
from cfdlab.testing.fixtures import RK4, CubicDecay, LinearDecay
from cfdlab.testing.tolerances import assert_array_roundoff
from cfdlab.uq.ensembles import ensemble_rollout, perturbed_states

pytestmark = pytest.mark.unit

DT = 1e-2
N_STEPS = 16
CUBIC_OPS = CubicDecay().ops_per_step()  # 32
LINEAR_OPS = LinearDecay().ops_per_step()  # 16
POLICIES = {"unrolled": Unrolled(), "twolevel4": TwoLevel(4), "recursive44": Recursive((4, 4))}
PARAMS = {"k": jnp.asarray(1.0)}


def _u0(n=8, dtype=jnp.float64):
    """Phase 00 probe state ``1 + 0.5 sin(linspace(0, 6, n))``."""
    return (1.0 + 0.5 * jnp.sin(jnp.linspace(0.0, 6.0, n))).astype(dtype)


def _tree(dtype=jnp.float64):
    """Return a two-leaf state PyTree with leaves of different ranks."""
    return {"a": _u0(3, dtype), "b": jnp.asarray([[1.0, -2.0], [0.5, 4.0]], dtype)}


def _single(policy, model, s, p, n_steps=N_STEPS):
    return policy.rollout(model, RK4(), s, t0=0, dt=DT, n_steps=n_steps, params=p)


def _ens(policy, model, states0, p, batch_params=False, n_steps=N_STEPS):
    return ensemble_rollout(policy, model, RK4(), states0, p, dt=DT, n_steps=n_steps, batch_params=batch_params)


def test_perturbed_states_formula():
    """Section 3.13: member m of leaf i is ``state0_i (1 + scale xi)`` with ``xi = normal(split(key, 2)[i])``."""
    s0 = _tree()
    out = perturbed_states(jax.random.key(7), s0, 5, 0.01)
    keys = jax.random.split(jax.random.key(7), 2)
    for i, (got, leaf) in enumerate(zip(jax.tree.leaves(out), jax.tree.leaves(s0), strict=True)):
        xi = jax.random.normal(keys[i], (5, *leaf.shape), leaf.dtype)
        want = leaf * (1.0 + 0.01 * xi)
        assert got.shape == (5, *leaf.shape)
        assert_array_roundoff(got, want, n_ops=3, dtype="float64", label=f"ensembles.perturbed.leaf{i}")
    assert jax.tree.structure(out) == jax.tree.structure(s0)


def test_perturbed_states_zero_scale_copies():
    """With ``scale = 0`` every member is the unperturbed state exactly (``1 + 0 xi = 1``)."""
    s0 = _tree()
    out = perturbed_states(jax.random.key(0), s0, 3, 0.0)
    for got, leaf in zip(jax.tree.leaves(out), jax.tree.leaves(s0), strict=True):
        assert bool(jnp.array_equal(got, jnp.broadcast_to(leaf, got.shape)))


def test_perturbed_members_differ():
    """No member equals the unperturbed state (a normal draw is nonzero almost surely); members differ pairwise."""
    s0 = _tree()
    out = perturbed_states(jax.random.key(7), s0, 4, 0.01)
    for got, leaf in zip(jax.tree.leaves(out), jax.tree.leaves(s0), strict=True):
        for m in range(4):
            assert not bool(jnp.any(got[m] == leaf))
        assert not bool(jnp.array_equal(got[0], got[1]))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64, jnp.complex128])
def test_perturbed_states_dtype(dtype):
    """Leaf dtypes are kept; a complex leaf gets a real factor, so ``member / state0`` is real."""
    is_complex = bool(jnp.issubdtype(dtype, jnp.complexfloating))
    s0 = (_u0(6) * (1.0 + 1j) if is_complex else _u0(6)).astype(dtype)
    out = perturbed_states(jax.random.key(3), s0, 4, 0.1)
    assert out.dtype == dtype
    assert out.shape == (4, 6)
    if is_complex:
        ratio = out / s0
        scale_ref = jnp.abs(jnp.real(ratio))
        assert_array_roundoff(
            jnp.imag(ratio) + scale_ref, scale_ref, n_ops=4, dtype="float64", label="ensembles.perturbed.complex"
        )


def test_perturbed_states_jit_and_vmap():
    """Under jit the draws equal eager ones to round-off; vmap over keys gives independent ensembles."""
    s0 = _u0(6)
    eager = perturbed_states(jax.random.key(1), s0, 3, 0.05)
    jitted = jax.jit(lambda k, s: perturbed_states(k, s, 3, 0.05))(jax.random.key(1), s0)
    assert_array_roundoff(jitted, eager, n_ops=3, dtype="float64", label="ensembles.perturbed.jit")
    keys = jax.random.split(jax.random.key(2), 2)
    batched = jax.vmap(lambda k: perturbed_states(k, s0, 3, 0.05))(keys)
    assert batched.shape == (2, 3, 6)
    assert_array_roundoff(batched[1], perturbed_states(keys[1], s0, 3, 0.05), n_ops=3, dtype="float64", label="e.v")


def _rk4_factor(z):
    """RK4 stability polynomial ``R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24`` (Hairer and Wanner, Solving ODE II)."""
    return 1.0 + z + z**2 / 2.0 + z**3 / 6.0 + z**4 / 24.0


@pytest.mark.parametrize("name", sorted(POLICIES))
def test_linear_parameter_ensemble_closed_form(name):
    """RK4 on ``u' = -k u`` multiplies by ``R(-k dt)`` per step: member m is ``u0_m R(-k_m dt)^n`` exactly."""
    ks = jnp.asarray([0.5, 1.0, 2.0, 4.0])
    states0 = jnp.stack([_u0(8), 2.0 * _u0(8), -_u0(8), _u0(8) ** 2])
    out = _ens(POLICIES[name], LinearDecay(), states0, {"k": ks}, batch_params=True)
    want = states0 * (_rk4_factor(-ks * DT) ** N_STEPS)[:, None]
    assert out.shape == states0.shape
    assert_array_roundoff(out, want, n_ops=N_STEPS * LINEAR_OPS, dtype="float64", label=f"ensembles.linear.{name}")


@pytest.mark.parametrize("name", sorted(POLICIES))
def test_vmap_equals_loop(name):
    """The vmap transformation does not change the result: each member equals one jitted single rollout."""
    policy = POLICIES[name]
    states0 = perturbed_states(jax.random.key(7), _u0(8), 4, 0.01)
    out = jax.jit(lambda s: _ens(policy, CubicDecay(), s, PARAMS))(states0)
    one = jax.jit(lambda s: _single(policy, CubicDecay(), s, PARAMS))
    for m in range(4):
        ref = one(states0[m])
        diff = float(jnp.max(jnp.abs(out[m] - ref)))
        bitwise = bool(jnp.array_equal(out[m], ref))
        print(f"{name} member {m}: bitwise={bitwise} diff={diff} scale={float(jnp.max(jnp.abs(ref)))}")
        assert_array_roundoff(out[m], ref, n_ops=N_STEPS * CUBIC_OPS, dtype="float64", label=f"ensembles.loop.{name}")


def test_pytree_params_ensemble():
    """A two-leaf parameter PyTree batches leafwise; an extra batched leaf the model ignores does not change members."""
    ks = jnp.asarray([0.5, 1.0, 2.0])
    states0 = perturbed_states(jax.random.key(4), _u0(8), 3, 0.01)
    out = _ens(TwoLevel(4), CubicDecay(), states0, {"k": ks, "unused": jnp.arange(3.0)}, batch_params=True)
    for m in range(3):
        ref = _single(TwoLevel(4), CubicDecay(), states0[m], {"k": ks[m]})
        assert_array_roundoff(out[m], ref, n_ops=N_STEPS * CUBIC_OPS, dtype="float64", label="ensembles.params_tree")


def test_single_member_equals_single_rollout():
    """``M = 1``: the ensemble of one member is the single rollout (the leading axis has length 1)."""
    states0 = perturbed_states(jax.random.key(7), _u0(8), 1, 0.01)
    out = _ens(TwoLevel(4), CubicDecay(), states0, PARAMS)
    ref = _single(TwoLevel(4), CubicDecay(), states0[0], PARAMS)
    assert out.shape == (1, 8)
    assert_array_roundoff(out[0], ref, n_ops=N_STEPS * CUBIC_OPS, dtype="float64", label="ensembles.m1")


def test_members_independent():
    """Members are independent: changing member 0's initial state leaves members 1 to 3 bitwise unchanged."""
    states0 = perturbed_states(jax.random.key(7), _u0(8), 4, 0.01)
    run = jax.jit(lambda s: _ens(TwoLevel(4), CubicDecay(), s, PARAMS))
    a = run(states0)
    b = run(states0.at[0].multiply(1.5))
    assert not bool(jnp.array_equal(a[0], b[0]))
    assert bool(jnp.array_equal(a[1:], b[1:]))


def _mismatch_states():
    return {"a": jnp.ones((4, 3)), "b": jnp.ones((3, 3))}


INVALID = {
    "n_members_zero": (lambda: perturbed_states(jax.random.key(0), _u0(4), 0, 0.1), "n_members"),
    "n_members_negative": (lambda: perturbed_states(jax.random.key(0), _u0(4), -2, 0.1), "n_members"),
    "integer_leaf": (lambda: perturbed_states(jax.random.key(0), jnp.arange(4), 2, 0.1), "state0"),
    "states_leading_mismatch": (
        lambda: ensemble_rollout(TwoLevel(4), CubicDecay(), RK4(), _mismatch_states(), PARAMS, dt=DT, n_steps=N_STEPS),
        "leading",
    ),
    "states_scalar_leaf": (lambda: _ens(TwoLevel(4), CubicDecay(), jnp.asarray(1.0), PARAMS), "leading"),
    "states_empty_batch": (lambda: _ens(TwoLevel(4), CubicDecay(), jnp.ones((0, 8)), PARAMS), "n_members"),
    "params_leading_mismatch": (
        lambda: _ens(TwoLevel(4), LinearDecay(), jnp.ones((4, 8)), {"k": jnp.ones(3)}, batch_params=True),
        "leading",
    ),
    "params_scalar_leaf": (
        lambda: _ens(TwoLevel(4), LinearDecay(), jnp.ones((4, 8)), {"k": jnp.asarray(1.0)}, batch_params=True),
        "leading",
    ),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Section 3.13 ValueError rules: ``n_members < 1``; batched leaves with different leading lengths."""
    fn, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        fn()


def test_int_config_accepted():
    """Int ``scale`` and ``dt`` (``float | int``) are coerced: ``scale = 0`` and ``0.0`` agree bitwise, as do ``dt``."""
    s0 = _u0(6)
    a = perturbed_states(jax.random.key(0), s0, 2, 0)
    b = perturbed_states(jax.random.key(0), s0, 2, 0.0)
    assert bool(jnp.array_equal(a, b))
    one = ensemble_rollout(TwoLevel(1), LinearDecay(), RK4(), a, {"k": jnp.asarray(0.1)}, dt=1, n_steps=2)
    ref = ensemble_rollout(TwoLevel(1), LinearDecay(), RK4(), a, {"k": jnp.asarray(0.1)}, dt=1.0, n_steps=2)
    assert bool(jnp.array_equal(one, ref))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", sorted(POLICIES))
def test_dtype_and_jit_equals_eager(name, dtype):
    """Dtype contract: float32 stays float32 (float64 too); the jitted ensemble equals the eager one."""
    policy = POLICIES[name]
    states0 = perturbed_states(jax.random.key(7), _u0(8, dtype), 3, 0.01)
    assert states0.dtype == dtype
    p = {"k": jnp.asarray(1.0, dtype)}
    eager = _ens(policy, CubicDecay(), states0, p)
    jitted = eqx.filter_jit(lambda pol, s: _ens(pol, CubicDecay(), s, p))(policy, states0)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert eager.shape == states0.shape
    tag = np.dtype(dtype).name
    assert_array_roundoff(jitted, eager, n_ops=N_STEPS * CUBIC_OPS, dtype=tag, label=f"ensembles.jit.{name}.{tag}")


@pytest.mark.parametrize("name", sorted(POLICIES))
def test_check_grads(name):
    """AD modes are the policy's (vmap commutes with jvp and vjp): fwd and rev match finite differences, order 1."""
    policy = POLICIES[name]
    states0 = perturbed_states(jax.random.key(7), _u0(4), 2, 0.01)
    ks = jnp.asarray([0.5, 2.0])
    # check_grads feeds NumPy arrays to the function; the beartype hook needs jax arrays (contract section 2.1).
    check_grads(
        lambda s, k: _ens(policy, CubicDecay(), jnp.asarray(s), {"k": jnp.asarray(k)}, batch_params=True),
        (states0, ks),
        order=1,
        modes=("fwd", "rev"),
    )


def test_no_retracing():
    """Repeated calls with the same shapes, policy and step count reuse one trace (eqx.debug.assert_max_traces)."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(s):
        return _ens(TwoLevel(4), CubicDecay(), s, PARAMS)

    a = run(perturbed_states(jax.random.key(1), _u0(8), 3, 0.01))
    b = run(perturbed_states(jax.random.key(2), _u0(8), 3, 0.01))
    assert a.shape == b.shape == (3, 8)
    assert not bool(jnp.array_equal(a, b))
