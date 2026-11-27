"""cfdlab.uq.montecarlo: plain Monte Carlo estimates with standard errors (Phase 11 section 3.9)."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from jaxtyping import Array, Float

from cfdlab.testing.tolerances import assert_array_roundoff, assert_statistical
from cfdlab.uq.montecarlo import MCEstimate, mc_estimate

pytestmark = pytest.mark.unit

# Linear map f(xi) = A xi + c (d = 3, m = 2): E f = c, Var f_i = |A_i|^2, so sigma = (|A_0|, |A_1|).
A_LIN = np.asarray([[1.0, 0.5, -0.2], [0.0, 0.8, 0.3]])
C_LIN = np.asarray([0.3, -1.0])
SIGMA = np.linalg.norm(A_LIN, axis=1)


def _linear(xi):
    return jnp.asarray(A_LIN, xi.dtype) @ xi + jnp.asarray(C_LIN, xi.dtype)


class _Affine(eqx.Module):
    """Parametrised model f(xi; theta) = (sin(theta_0) xi_0 + theta_1 xi_1^2, exp(theta_0) + theta_1 xi_0)."""

    theta: Float[Array, " 2"]

    def __call__(self, xi: Float[Array, " d"]) -> Float[Array, " 2"]:
        t = self.theta
        return jnp.stack([jnp.sin(t[0]) * xi[0] + t[1] * xi[1] ** 2, jnp.exp(t[0]) + t[1] * xi[0]])


THETA = jnp.asarray([0.4, -0.7])


def test_hand_values_against_numpy():
    """Sample mean (1/n) sum f(xi_k) and SE = std(ddof = 1) / sqrt(n) on the draws xi = normal(key, (n, d))."""
    key, n = jax.random.key(7), 50
    est = mc_estimate(_linear, key, n, 3)
    xi = np.asarray(jax.random.normal(key, (n, 3)))
    vals = xi @ A_LIN.T + C_LIN
    assert_array_roundoff(est.mean, vals.mean(axis=0), n_ops=4 * n, dtype="float64", label="mc_mean_np")
    se = vals.std(axis=0, ddof=1) / math.sqrt(n)
    assert_array_roundoff(est.standard_error, se, n_ops=8 * n, dtype="float64", label="mc_se_np")
    assert est.n == n


def test_constant_model_zero_error():
    """A constant f has mean equal to the constant exactly and zero sample variance, so SE = 0 exactly."""
    est = mc_estimate(lambda xi: jnp.full((2,), 1.5, xi.dtype), jax.random.key(0), 16, 4)
    assert jnp.array_equal(est.mean, jnp.full((2,), 1.5))
    assert jnp.array_equal(est.standard_error, jnp.zeros((2,)))


def test_two_sample_hand_case():
    """Two samples, f(xi) = xi_0: mean (x + y) / 2 and SE = |x - y| / 2 (std ddof = 1 is |x - y| / sqrt 2)."""
    key = jax.random.key(11)
    x, y = (float(v) for v in jax.random.normal(key, (2, 1))[:, 0])
    est = mc_estimate(lambda xi: xi[:1], key, 2, 1)
    assert_array_roundoff(est.mean, [(x + y) / 2.0], n_ops=4, dtype="float64", label="mc_n2_mean")
    assert_array_roundoff(est.standard_error, [abs(x - y) / 2.0], n_ops=12, dtype="float64", label="mc_n2_se")


@pytest.mark.parametrize("comp", [0, 1])
def test_unbiased_mean(comp):
    """Unbiasedness of the sample mean (Caflisch 1998): R = 256 replicate means of A xi + c average to c."""
    keys = jax.random.split(jax.random.key(3), 256)
    means = jax.vmap(lambda k: mc_estimate(_linear, k, 64, 3).mean)(keys)
    assert_statistical(np.asarray(means[:, comp]), target=float(C_LIN[comp]), label=f"mc_unbiased_{comp}")


@pytest.mark.parametrize("comp", [0, 1])
def test_standard_error_calibrated(comp):
    """The sigma / sqrt(n) law (Caflisch 1998): n SE^2 is the unbiased sample variance, E[n SE^2] = sigma^2."""
    keys = jax.random.split(jax.random.key(4), 256)
    n = 64
    se = jax.vmap(lambda k: mc_estimate(_linear, k, n, 3).standard_error)(keys)
    assert_statistical(np.asarray(n * se[:, comp] ** 2), target=float(SIGMA[comp] ** 2), label=f"mc_se_cal_{comp}")


def test_error_matches_standard_error():
    """E[(mean - c)^2 - SE^2] = sigma^2 / n - sigma^2 / n = 0: the reported SE matches the realised error."""
    keys = jax.random.split(jax.random.key(5), 256)
    ests = jax.vmap(lambda k: mc_estimate(_linear, k, 64, 3))(keys)
    defect = (ests.mean[:, 0] - C_LIN[0]) ** 2 - ests.standard_error[:, 0] ** 2
    assert_statistical(np.asarray(defect), target=0.0, label="mc_err_vs_se")


def test_fixed_key_deterministic_and_keys_differ():
    """Explicit PRNG keys: the same key gives bitwise-equal estimates; a different key gives different draws."""
    a = mc_estimate(_linear, jax.random.key(2), 32, 3)
    b = mc_estimate(_linear, jax.random.key(2), 32, 3)
    c = mc_estimate(_linear, jax.random.key(9), 32, 3)
    assert jnp.array_equal(a.mean, b.mean)
    assert jnp.array_equal(a.standard_error, b.standard_error)
    assert not jnp.array_equal(a.mean, c.mean)


def test_shapes_jit_equals_eager_and_vmap():
    """Shape contract (m,) mean and SE, static n; jit equals eager; vmap over keys equals a Python loop."""
    f = _Affine(THETA)
    est = mc_estimate(f, jax.random.key(1), 40, 2)
    assert isinstance(est, MCEstimate)
    assert est.mean.shape == (2,)
    assert est.standard_error.shape == (2,)
    jitted = jax.jit(lambda k: mc_estimate(f, k, 40, 2))(jax.random.key(1))
    assert_array_roundoff(jitted.mean, est.mean, n_ops=200, dtype="float64", label="mc_jit_mean")
    assert_array_roundoff(jitted.standard_error, est.standard_error, n_ops=400, dtype="float64", label="mc_jit_se")
    keys = jax.random.split(jax.random.key(6), 3)
    vm = jax.vmap(lambda k: mc_estimate(f, k, 40, 2).mean)(keys)
    assert vm.shape == (3, 2)
    loop = jnp.stack([mc_estimate(f, k, 40, 2).mean for k in keys])
    assert_array_roundoff(vm, loop, n_ops=200, dtype="float64", label="mc_vmap")


def test_dtype_follows_model_output():
    """Draws use the default float dtype; the estimate keeps the model's output dtype (float32 stays float32)."""
    est32 = mc_estimate(lambda xi: _linear(xi).astype(jnp.float32), jax.random.key(1), 32, 3)
    assert est32.mean.dtype == jnp.float32
    assert est32.standard_error.dtype == jnp.float32
    est64 = mc_estimate(_linear, jax.random.key(1), 32, 3)
    assert est64.mean.dtype == jnp.float64
    assert_array_roundoff(est32.mean, est64.mean, n_ops=4 * 32, dtype="float32", label="mc_f32_mean")


def test_check_grads_mean():
    """d/dtheta of the MC mean (fixed key, common random numbers) passes check_grads fwd and rev at order 2."""
    key = jax.random.key(8)
    check_grads(jax.jit(lambda t: mc_estimate(_Affine(t), key, 32, 2).mean), (THETA,), order=2, modes=("fwd", "rev"))


def test_check_grads_standard_error():
    """d/dtheta of the MC standard error (nonzero sample variance) passes check_grads fwd and rev at order 1."""
    key = jax.random.key(8)
    se = jax.jit(lambda t: mc_estimate(_Affine(t), key, 32, 2).standard_error)
    check_grads(se, (THETA,), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """A jitted estimate traces once over repeated keys and model parameters of equal shape (assert_max_traces)."""

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(t, k):
        return mc_estimate(_Affine(t), k, 16, 2).mean

    for s in range(3):
        run(THETA + s, jax.random.key(s)).block_until_ready()


def test_int_config_accepted():
    """Configuration n and d is int; integer calls with equal arguments agree bitwise."""
    a = mc_estimate(_linear, jax.random.key(0), 8, 3)
    b = mc_estimate(_linear, jax.random.key(0), int(np.int64(8)), int(np.int64(3)))
    assert jnp.array_equal(a.mean, b.mean)
    assert a.n == 8


@pytest.mark.parametrize(
    ("n", "d", "match"),
    [(1, 3, "n"), (0, 3, "n"), (8, 0, "d"), (8, -1, "d")],
    ids=["n_lt_2", "n_zero", "d_lt_1", "d_negative"],
)
def test_invalid_config_raises(n, d, match):
    """ValueError rules of section 3.9: n >= 2 (the ddof = 1 variance needs two samples), d >= 1."""
    with pytest.raises(ValueError, match=match):
        mc_estimate(_linear, jax.random.key(0), n, d)
