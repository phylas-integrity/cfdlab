"""cfdlab.sph.eos: Tait (Cole) equation of state for weakly compressible SPH (Monaghan 1994).

Sections: hand values, inverse at round-off in both directions, monotonicity, then the unit checklist (invalid
config, int config, shape/dtype/jit/vmap, check_grads, retracing).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.sph.eos import TaitEOS
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff

pytestmark = pytest.mark.unit

GAMMAS = [1.0, 2.0, 7.0]


def test_hand_values():
    """Tait law p = B ((rho/rho0)^gamma - 1), B = rho0 c0^2 / gamma (Monaghan 1994, eq. 3.4).

    rho0 = 1000, c0 = 10, gamma = 2: B = 5e4, p(2000) = 1.5e5, p(1000) = 0, p(500) = -3.75e4; gamma = 1 is the linear
    law p = c0^2 (rho - rho0); the default gamma is 7.
    """
    eos = TaitEOS(rho0=1000.0, c0=10.0, gamma=2.0)
    assert_roundoff(eos.B - 5.0e4, scale=5.0e4, n_ops=4, dtype="float64", label="tait_B")
    rho = jnp.asarray([2000.0, 1000.0, 500.0])
    p_ref = np.array([1.5e5, 0.0, -3.75e4])
    assert_array_roundoff(eos.pressure(rho), p_ref, n_ops=6, dtype="float64", label="tait_p_hand")
    assert_array_roundoff(eos.density(jnp.asarray(p_ref)), np.asarray(rho), n_ops=8, dtype="float64", label="tait_rho")
    lin = TaitEOS(rho0=2.0, c0=3.0, gamma=1.0)
    assert_array_roundoff(lin.pressure(jnp.asarray([2.5])), np.array([4.5]), n_ops=6, dtype="float64", label="lin")
    assert TaitEOS(rho0=1.0, c0=1.0).gamma == 7.0


@pytest.mark.parametrize("gamma", GAMMAS)
def test_inverse_roundoff(gamma):
    """Density is the inverse of pressure: rho0 (p/B + 1)^(1/gamma) recovers rho, and p(rho(p)) recovers p.

    Round-off scale rule (section 2.2): the pressure of rho near rho0 is a cancellation of B (rho/rho0)^gamma and B,
    so the scale of p(rho(p)) - p is their summed magnitude B ((rho/rho0)^gamma + 1) = |p + B| + B.
    """
    eos = TaitEOS(rho0=1000.0, c0=20.0, gamma=gamma)
    rho = jnp.asarray(np.linspace(0.8, 1.25, 451) * 1000.0)
    back = eos.density(eos.pressure(rho))
    assert_array_roundoff(back, rho, n_ops=24, dtype="float64", label=f"tait_inverse_rho_g{gamma}")
    p = eos.pressure(rho)
    p2 = np.asarray(eos.pressure(eos.density(p)))
    scale = np.abs(np.asarray(p) + eos.B) + eos.B
    i = int(np.argmax(np.abs(p2 - np.asarray(p)) / scale))
    assert_roundoff(p2[i] - float(p[i]), scale=float(scale[i]), n_ops=24, dtype="float64", label=f"tait_inv_p_g{gamma}")


@pytest.mark.parametrize("gamma", GAMMAS)
def test_monotone(gamma):
    """Thermodynamic stability: dp/drho = c0^2 (rho/rho0)^(gamma-1) > 0, equal to c0^2 at rho0 (sound speed)."""
    eos = TaitEOS(rho0=1000.0, c0=20.0, gamma=gamma)
    rho = jnp.asarray(np.linspace(0.8, 1.25, 46) * 1000.0)
    dp = jnp.diag(jax.jacfwd(eos.pressure)(rho))
    assert_positive(np.asarray(dp), scale=400.0, label=f"tait_dpdrho_g{gamma}")
    c2 = float(jax.jacfwd(eos.pressure)(jnp.asarray([1000.0]))[0, 0])
    assert_roundoff(c2 - 400.0, scale=400.0, n_ops=8, dtype="float64", label=f"tait_c0sq_g{gamma}")


def test_density_below_cavitation_is_zero():
    """For p <= -B the inverse has no real root; density returns 0 there with finite gradients (guarded power)."""
    eos = TaitEOS(rho0=1.0, c0=1.0, gamma=7.0)
    p = jnp.asarray([-2.0 * eos.B, -eos.B])
    assert jnp.array_equal(eos.density(p), jnp.zeros(2))
    g = jax.grad(lambda q: jnp.sum(eos.density(jnp.asarray(q))))(p)
    assert bool(jnp.all(jnp.isfinite(g)))


@pytest.mark.parametrize(
    ("rule", "kwargs"),
    [
        ("rho0", {"rho0": 0.0, "c0": 1.0}),
        ("c0", {"rho0": 1.0, "c0": -1.0}),
        ("gamma", {"rho0": 1.0, "c0": 1.0, "gamma": 0.5}),
    ],
    ids=["rho0", "c0", "gamma"],
)
def test_invalid_config_raises(rule, kwargs):
    """Section 2.2 ValueError rules for TaitEOS: rho0 <= 0; c0 <= 0; gamma < 1."""
    with pytest.raises(ValueError, match=rule):
        TaitEOS(**kwargs)


def test_int_config_accepted():
    """Integer rho0, c0 and gamma are coerced to float and give the same law as the float configuration."""
    a, b = TaitEOS(rho0=1000, c0=10, gamma=7), TaitEOS(rho0=1000.0, c0=10.0, gamma=7.0)
    assert isinstance(a.rho0, float)
    assert isinstance(a.gamma, float)
    rho = jnp.asarray([990.0, 1010.0])
    assert jnp.array_equal(a.pressure(rho), b.pressure(rho))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_shape_dtype_jit_vmap(dtype):
    """Pressure and density keep shape and dtype (float32 stays float32); jit, vmap and eager agree."""
    eos = TaitEOS(rho0=1000.0, c0=10.0)
    tag = str(np.dtype(dtype))
    rho = jnp.asarray(np.linspace(950.0, 1050.0, 12), dtype=dtype)
    for fn, arg in ((eos.pressure, rho), (eos.density, eos.pressure(rho))):
        eager = fn(arg)
        jitted = jax.jit(fn)(arg)
        vm = jax.vmap(fn)(arg.reshape(3, 4)).reshape(12)
        assert eager.shape == (12,)
        assert eager.dtype == dtype
        assert jitted.dtype == dtype
        assert vm.dtype == dtype
        assert_array_roundoff(jitted, eager, n_ops=16, dtype=tag, label=f"tait_jit_{tag}")
        assert_array_roundoff(vm, eager, n_ops=16, dtype=tag, label=f"tait_vmap_{tag}")


def test_check_grads():
    """Pressure and density are smooth for rho > 0 and p > -B: fwd and rev derivatives pass check_grads."""
    eos = TaitEOS(rho0=1000.0, c0=10.0)
    rho = jnp.asarray([960.0, 1000.0, 1040.0])
    check_grads(lambda a: eos.pressure(jnp.asarray(a)), (rho,), order=1, modes=("fwd", "rev"))
    check_grads(lambda a: eos.density(jnp.asarray(a)), (eos.pressure(rho),), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    eos = TaitEOS(rho0=1000.0, c0=10.0)

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(rho):
        return eos.density(eos.pressure(rho))

    jr = jax.jit(run)
    jr(jnp.full((4,), 1000.0))
    jr(jnp.full((4,), 1010.0))
