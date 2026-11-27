"""cfdlab.uq.hmc_bridge: ParameterSpec bijections and HMC log-density adapters (Phase 11 section 3.12)."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import ParameterSpec
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.uq.hmc_bridge import (
    from_unconstrained,
    log_abs_det_jacobian,
    logdensity_fn,
    potential_fn,
    to_unconstrained,
)

pytestmark = pytest.mark.unit

LOWER = (0.0, 0.0, -1.0, 0.5)
UPPER = (0.0, 0.0, 2.0, 0.75)
SPEC = ParameterSpec(
    names=("a", "nu", "c", "p"),
    transforms=("identity", "log", "logit", "logit"),
    lower=jnp.asarray(LOWER),
    upper=jnp.asarray(UPPER),
)
Z0 = jnp.asarray([0.3, -0.8, 1.7, -2.4])
Z_GRID = [Z0, jnp.asarray([-4.0, 3.0, -6.0, 5.0]), jnp.asarray([2.5, 0.0, 0.0, 0.0])]


def _spec(transforms, lower, upper, names=None):
    n = len(transforms)
    return ParameterSpec(
        names=names if names is not None else tuple(f"x{i}" for i in range(n)),
        transforms=transforms,
        lower=jnp.asarray(lower, dtype=float),
        upper=jnp.asarray(upper, dtype=float),
    )


def _gauss(theta):
    """Gaussian log density with mean (0.2, 1.0, 0.5, 0.6) and precision diag(1, 2, 3, 4)."""
    mu = jnp.asarray([0.2, 1.0, 0.5, 0.6], theta.dtype)
    prec = jnp.asarray([1.0, 2.0, 3.0, 4.0], theta.dtype)
    return -0.5 * jnp.sum(prec * (theta - mu) ** 2)


def test_hand_values():
    """Bijections at hand points: identity, theta = exp z, theta = lower + (upper - lower) sigmoid(z) at z = 0."""
    z = jnp.asarray([0.3, math.log(2.0), 0.0, 0.0])
    theta = from_unconstrained(SPEC, z)
    assert_array_roundoff(theta, [0.3, 2.0, 0.5, 0.625], n_ops=8, dtype="float64", label="hmc_hand_theta")
    # log-Jacobian: 0 + z_1 + (log 3 - 2 log 2) + (log 0.25 - 2 log 2).
    expected = math.log(2.0) + math.log(3.0) - 2 * math.log(2.0) + math.log(0.25) - 2 * math.log(2.0)
    ladj = float(log_abs_det_jacobian(SPEC, z))
    assert_roundoff(ladj - expected, scale=8 * math.log(2.0), n_ops=16, dtype="float64", label="hmc_hand_ladj")


@pytest.mark.parametrize("k", range(len(Z_GRID)))
def test_round_trip_from_z(k):
    """Bijection identity to_unconstrained(from_unconstrained(z)) = z at round-off (logit via log(t-l) - log(u-t))."""
    z = Z_GRID[k]
    back = to_unconstrained(SPEC, from_unconstrained(SPEC, z))
    assert_array_roundoff(back, z, n_ops=32, dtype="float64", label=f"hmc_rt_z{k}")


@pytest.mark.parametrize("k", range(len(Z_GRID)))
def test_round_trip_from_theta(k):
    """Bijection identity from_unconstrained(to_unconstrained(theta)) = theta at round-off on the constrained side."""
    theta = from_unconstrained(SPEC, Z_GRID[k])
    back = from_unconstrained(SPEC, to_unconstrained(SPEC, theta))
    assert_array_roundoff(back, theta, n_ops=32, dtype="float64", label=f"hmc_rt_t{k}")


@pytest.mark.parametrize("k", range(len(Z_GRID)))
def test_log_abs_det_matches_jacfwd(k):
    """Change of variables: log_abs_det_jacobian(z) = log |det d theta / d z| from jax.jacfwd at round-off."""
    z = Z_GRID[k]
    jac = jax.jacfwd(lambda v: from_unconstrained(SPEC, v))(z)
    _, logdet = np.linalg.slogdet(np.asarray(jac))
    ladj = float(log_abs_det_jacobian(SPEC, z))
    scale = float(np.sum(np.abs(np.log(np.abs(np.diag(np.asarray(jac))))))) + 1.0
    assert_roundoff(ladj - float(logdet), scale=scale, n_ops=64, dtype="float64", label=f"hmc_ladj_jac{k}")


def test_identity_logdensity_bitwise():
    """With identity transforms the Jacobian term is 0, so logdensity_fn(spec, lp) equals lp bitwise."""
    spec = _spec(("identity",) * 4, [0.0] * 4, [0.0] * 4)
    ld = logdensity_fn(spec, _gauss)
    for z in Z_GRID:
        assert jnp.array_equal(ld(z), _gauss(z))
        assert jnp.array_equal(from_unconstrained(spec, z), z)
        assert jnp.array_equal(log_abs_det_jacobian(spec, z), jnp.zeros((), z.dtype))


def test_logdensity_and_potential_conventions():
    """Change of variables: blackjax logdensity = lp(theta(z)) + log|J(z)|; numpyro potential = -logdensity."""
    ld = logdensity_fn(SPEC, _gauss)
    pot = potential_fn(SPEC, _gauss)
    for k, z in enumerate(Z_GRID):
        expected = _gauss(from_unconstrained(SPEC, z)) + log_abs_det_jacobian(SPEC, z)
        assert_roundoff(
            float(ld(z) - expected), scale=float(jnp.abs(expected)) + 1.0, n_ops=8, dtype="float64", label=f"ld{k}"
        )
        assert jnp.array_equal(pot(z), -ld(z))


def test_logit_extreme_finite_and_bounded():
    """Stable sigmoid exp(-softplus(-z)): at |z| = 800 theta is finite and in [lower, upper], log|J| is finite."""
    spec = _spec(("logit", "logit"), [0.1, -3.0], [0.3, 7.0])
    for s in (800.0, -800.0):
        z = jnp.asarray([s, s])
        theta = from_unconstrained(spec, z)
        assert bool(jnp.all(jnp.isfinite(theta)))
        assert bool(jnp.all(theta >= spec.lower))
        assert bool(jnp.all(theta <= spec.upper))
        ladj = log_abs_det_jacobian(spec, z)
        assert bool(jnp.isfinite(ladj))
        assert float(ladj) < -1500.0  # log|J| ~ -|z| per logit entry
        assert bool(jnp.isfinite(logdensity_fn(spec, lambda t: -jnp.sum(t**2))(z)))
    edge = from_unconstrained(spec, jnp.asarray([800.0, -800.0]))
    assert jnp.array_equal(edge, jnp.asarray([0.3, -3.0]))


def test_shapes_jit_equals_eager_and_vmap():
    """Shape contract (n,) -> (n,) and () ; jit equals eager; vmap over a batch of z equals a Python loop."""
    zs = jnp.stack(Z_GRID)
    ld = logdensity_fn(SPEC, _gauss)
    assert from_unconstrained(SPEC, Z0).shape == (4,)
    assert to_unconstrained(SPEC, from_unconstrained(SPEC, Z0)).shape == (4,)
    assert log_abs_det_jacobian(SPEC, Z0).shape == ()
    assert ld(Z0).shape == ()
    jitted = jax.jit(lambda s, z: logdensity_fn(s, _gauss)(z))(SPEC, Z0)
    assert_roundoff(float(jitted - ld(Z0)), scale=float(jnp.abs(ld(Z0))), n_ops=64, dtype="float64", label="hmc_jit")
    jt = jax.jit(from_unconstrained)(SPEC, Z0)
    assert_array_roundoff(jt, from_unconstrained(SPEC, Z0), n_ops=8, dtype="float64", label="hmc_jit_theta")
    vm = jax.vmap(ld)(zs)
    assert vm.shape == (len(Z_GRID),)
    loop = jnp.stack([ld(z) for z in Z_GRID])
    assert_array_roundoff(vm, loop, n_ops=64, dtype="float64", label="hmc_vmap_ld")
    vt = jax.vmap(lambda z: from_unconstrained(SPEC, z))(zs)
    assert vt.shape == (len(Z_GRID), 4)
    assert_array_roundoff(
        vt, jnp.stack([from_unconstrained(SPEC, z) for z in Z_GRID]), n_ops=8, dtype="float64", label="hmc_vmap_theta"
    )


def test_float32_stays_float32():
    """Dtype-generic: float32 z (float64 bounds) gives float32 theta, z and log-Jacobian, close to float64."""
    z32 = Z0.astype(jnp.float32)
    theta32 = from_unconstrained(SPEC, z32)
    assert theta32.dtype == jnp.float32
    assert to_unconstrained(SPEC, theta32).dtype == jnp.float32
    ladj32 = log_abs_det_jacobian(SPEC, z32)
    assert ladj32.dtype == jnp.float32
    assert logdensity_fn(SPEC, _gauss)(z32).dtype == jnp.float32
    assert_array_roundoff(theta32, from_unconstrained(SPEC, Z0), n_ops=8, dtype="float32", label="hmc_f32_theta")
    ref = float(log_abs_det_jacobian(SPEC, Z0))
    assert_roundoff(float(ladj32) - ref, scale=abs(ref) + 4.0, n_ops=16, dtype="float32", label="hmc_f32_ladj")


def test_check_grads_logdensity():
    """d/dz of the blackjax log density and of the bijection passes check_grads fwd and rev at order 2."""
    check_grads(jax.jit(logdensity_fn(SPEC, _gauss)), (Z0,), order=2, modes=("fwd", "rev"))
    check_grads(jax.jit(lambda z: from_unconstrained(SPEC, z)), (Z0,), order=2, modes=("fwd", "rev"))


def test_no_retrace():
    """A jitted log density traces once over repeated z and bounds of equal shape (assert_max_traces)."""

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(lower, upper, z):
        spec = ParameterSpec(names=SPEC.names, transforms=SPEC.transforms, lower=lower, upper=upper)
        return logdensity_fn(spec, _gauss)(z)

    for s in range(3):
        run(SPEC.lower - s, SPEC.upper + s, Z0 + s).block_until_ready()


def test_int_config_accepted():
    """Integer-valued bounds lower = 0, upper = 2 (from Python ints): logit at z = 0 gives theta = 1 exactly."""
    spec = _spec(("logit",), [0], [2])
    assert jnp.array_equal(from_unconstrained(spec, jnp.zeros((1,))), jnp.ones((1,)))
    assert jnp.array_equal(to_unconstrained(spec, jnp.ones((1,))), jnp.zeros((1,)))


@pytest.mark.parametrize(
    ("spec", "x", "match"),
    [
        (_spec(("identity", "logit"), [0.0, 1.0], [0.0, 1.0]), jnp.zeros(2), "lower"),
        (_spec(("identity", "logit"), [0.0, 2.0], [0.0, 1.0]), jnp.zeros(2), "lower"),
        (_spec(("logit",), [-np.inf], [1.0]), jnp.zeros(1), "finite"),
        (SPEC, jnp.zeros(3), "names"),
        (_spec(("log", "log"), [0.0], [0.0]), jnp.zeros(2), "lower"),
        (_spec(("log",), [0.0], [0.0], names=("a", "b")), jnp.zeros(2), "transforms"),
    ],
    ids=[
        "logit_equal_bounds",
        "logit_lower_gt_upper",
        "logit_infinite",
        "shape_short",
        "bounds_shape",
        "transforms_len",
    ],
)
@pytest.mark.parametrize("fn", ["from", "to", "ladj", "logdensity", "potential"])
def test_invalid_config_raises(spec, x, match, fn):
    """ValueError rules of section 3.12: logit entries need lower < upper (finite); theta and z match spec.names."""
    call = {
        "from": lambda: from_unconstrained(spec, x),
        "to": lambda: to_unconstrained(spec, x),
        "ladj": lambda: log_abs_det_jacobian(spec, x),
        "logdensity": lambda: logdensity_fn(spec, _gauss)(x),
        "potential": lambda: potential_fn(spec, _gauss)(x),
    }[fn]
    with pytest.raises(ValueError, match=match):
        call()


def test_module_imports_no_sampler_library():
    """Contract decision 6 / Q3: the bridge imports neither blackjax nor numpyro (neither is installed)."""
    import sys

    import cfdlab.uq.hmc_bridge as mod

    assert "blackjax" not in sys.modules
    assert "numpyro" not in sys.modules
    assert "run_nuts" not in mod.__all__
