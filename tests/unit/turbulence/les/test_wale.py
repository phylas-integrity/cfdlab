"""cfdlab.turbulence.les.wale: WALE eddy viscosity (design section 3.6, P10-C06 part).

Hand values in solid rotation and axisymmetric strain, the exact zero in pure shear (g g = 0) and the round-off zero
in rotated shear, the solid-rotation control, the g = 0 guard, shapes and dtypes (float32 stays float32, jit equals
eager, vmap), invalid configuration, gradients and retracing.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff
from cfdlab.turbulence.les.base import AbstractEddyViscosity
from cfdlab.turbulence.les.wale import WALE, WALECoefficients

pytestmark = pytest.mark.unit

_ROT = jnp.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])  # solid rotation about e_3
_AXI = jnp.asarray([[1.0, 0.0, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, -0.5]])  # axisymmetric strain


def _c(cw: float = 0.5, dtype=jnp.float64) -> WALECoefficients:
    return WALECoefficients(C_w=jnp.asarray(cw, dtype))


def _rotations(rng: np.random.Generator, n: int) -> np.ndarray:
    """Random proper rotations by QR of Gaussian matrices (sign-fixed so det = +1)."""
    q, r = np.linalg.qr(rng.standard_normal((n, 3, 3)))
    q = q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
    det = np.linalg.det(q)
    q[:, :, 0] *= det[:, None]
    return q


def _random_g(seed: int, n: int) -> jax.Array:
    return jnp.asarray(np.random.default_rng(seed).standard_normal((3, 3, n)))


def test_wale_is_final_eddy_viscosity():
    """Abstract/final pattern: WALE implements AbstractEddyViscosity and has no abstract members."""
    assert issubclass(WALE, AbstractEddyViscosity)
    assert not getattr(WALE, "__abstractmethods__", frozenset())


def test_default_coefficients():
    """Nicoud and Ducros 1999: default C_w = 0.5 as a scalar float array."""
    c = WALE().default_coefficients()
    assert isinstance(c, WALECoefficients)
    assert c.C_w.shape == ()
    assert float(c.C_w) == 0.5


def test_wale_solid_rotation_hand_value():
    """Solid rotation (S = 0): Sd = diag(-1/3, -1/3, 2/3), Sd:Sd = 2/3, nu_t = (C_w Delta)^2 (2/3)^(1/4) by hand."""
    cw, delta = 0.5, 2.0
    nu = WALE()(_ROT, delta, _c(cw))
    ref = (cw * delta) ** 2 * (2.0 / 3.0) ** 0.25
    assert nu.shape == ()
    assert_roundoff(abs(float(nu) - ref), scale=ref, n_ops=64, dtype="float64", label="wale_rotation_hand")


def test_wale_axisymmetric_strain_hand_value():
    """Axisymmetric strain diag(1, -1/2, -1/2): S:S = 3/2, Sd = diag(1/2, -1/4, -1/4), Sd:Sd = 3/8 by hand."""
    cw, delta = 0.5, 0.25
    nu = WALE()(_AXI, delta, _c(cw))
    ssd, ss = 0.375, 1.5
    ref = (cw * delta) ** 2 * ssd**1.5 / (ss**2.5 + ssd**1.25)
    assert_roundoff(abs(float(nu) - ref), scale=ref, n_ops=64, dtype="float64", label="wale_axi_hand")


def test_wale_zero_in_pure_shear():
    """Nicoud and Ducros 1999: g = a e_1 e_2^T gives g g = 0 exactly, so Sd = 0 and nu_t == 0 bitwise."""
    a = np.random.default_rng(3).standard_normal(32)
    g = jnp.zeros((3, 3, 32)).at[0, 1].set(jnp.asarray(a))
    nu = WALE()(g, 1.5, _c())
    assert nu.shape == (32,)
    assert bool(jnp.all(nu == 0.0))


def test_wale_zero_in_rotated_shear():
    """Frame invariance of the WALE invariants: g = R a e_1 e_2^T R^T gives nu_t at round-off of (C_w Delta)^2 |g|."""
    rng = np.random.default_rng(5)
    n = 32
    a = rng.standard_normal(n)
    r = _rotations(rng, n)
    g0 = np.zeros((n, 3, 3))
    g0[:, 0, 1] = a
    g = np.einsum("nij,njk,nlk->iln", r, g0, r)
    cw, delta = 0.5, 1.5
    nu = WALE()(jnp.asarray(g), delta, _c(cw))
    for i in range(n):
        scale = (cw * delta) ** 2 * abs(float(a[i]))
        assert_roundoff(abs(float(nu[i])), scale=scale, n_ops=64, dtype="float64", label="wale_rotated_shear")


def test_wale_control_nonzero_in_solid_rotation():
    """Control (Nicoud and Ducros 1999, the point of Sd): WALE is positive in random solid rotations, where S = 0."""
    w = np.random.default_rng(6).standard_normal((3, 32))
    g = jnp.zeros((3, 3, 32))
    g = g.at[0, 1].set(-w[2]).at[1, 0].set(w[2]).at[0, 2].set(w[1]).at[2, 0].set(-w[1])
    g = g.at[1, 2].set(-w[0]).at[2, 1].set(w[0])
    nu = WALE()(g, 1.0, _c())
    assert_positive(nu, scale=float(np.max(np.sum(w * w, axis=0))), label="wale_rotation_control")


def test_wale_zero_gradient_guard():
    """Nicoud and Ducros 1999 limit g = 0: both terms vanish and nu_t = 0 by the guard (finite, no 0/0)."""
    nu = WALE()(jnp.zeros((3, 3, 4)), 1.0, _c())
    assert bool(jnp.all(nu == 0.0))


def test_wale_nonnegative_random_gradients():
    """nu_t >= 0 (ratio of nonnegative invariants): positive on 64 random general gradients."""
    g = _random_g(7, 64)
    nu = WALE()(g, 1.0, _c())
    assert_positive(nu, scale=float(jnp.max(jnp.abs(g))), label="wale_nonnegative")


def test_wale_scaling_laws():
    """Dimensional form: nu_t is quadratic in C_w Delta and homogeneous of degree 1 in g (|g| has units 1/s)."""
    g = _random_g(8, 16)
    base = WALE()(g, 1.0, _c(0.5))
    assert_array_roundoff(WALE()(g, 2.0, _c(0.5)), 4.0 * base, n_ops=64, dtype="float64", label="wale_delta_sq")
    assert_array_roundoff(WALE()(g, 1.0, _c(1.0)), 4.0 * base, n_ops=64, dtype="float64", label="wale_cw_sq")
    assert_array_roundoff(WALE()(3.0 * g, 1.0, _c(0.5)), 3.0 * base, n_ops=64, dtype="float64", label="wale_deg1")


def test_int_config_accepted():
    """Integer delta is coerced with float(): same nu_t as the float delta (section 2.1 int rule)."""
    g = _random_g(9, 8)
    assert_array_roundoff(WALE()(g, 2, _c()), WALE()(g, 2.0, _c()), n_ops=1, dtype="float64", label="wale_int")


def test_shapes_dtypes_jit_vmap():
    """Shape and dtype contract: float32 stays float32, float64 stays float64; jit equals eager; vmap equals loop."""
    g = _random_g(10, 12).reshape(3, 3, 3, 4)
    for dt in (jnp.float32, jnp.float64):
        nu = WALE()(g.astype(dt), 1.0, _c(0.5, dt))
        assert nu.dtype == dt
        assert nu.shape == (3, 4)
    eager = WALE()(g, 1.0, _c())
    jitted = eqx.filter_jit(lambda x: WALE()(x, 1.0, _c()))(g)
    assert_array_roundoff(jitted, eager, n_ops=64, dtype="float64", label="wale_jit")
    batch = jnp.stack([g, 2.0 * g])
    vm = jax.vmap(lambda x: WALE()(x, 1.0, _c()))(batch)
    assert vm.shape == (2, 3, 4)
    for i in range(2):
        assert_array_roundoff(vm[i], WALE()(batch[i], 1.0, _c()), n_ops=64, dtype="float64", label="wale_vmap")


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: WALE()(jnp.zeros((3, 3, 2)), 0.0, _c()), "delta"),
        (lambda: WALE()(jnp.zeros((3, 3, 2)), -1.0, _c()), "delta"),
    ],
    ids=["delta_zero", "delta_negative"],
)
def test_invalid_config_raises(call, match):
    """ValueError rule: delta must be > 0 (zero and negative values)."""
    with pytest.raises(ValueError, match=match):
        call()


def test_check_grads():
    """WALE is smooth away from g = 0 and Sd = 0: check_grads order 1 (fwd and rev) in g and C_w, float64."""
    g = _random_g(11, 6)
    check_grads(jax.jit(lambda x: WALE()(x, 1.0, _c())), (g,), order=1, modes=["fwd", "rev"])
    check_grads(
        jax.jit(lambda cw: WALE()(g, 1.0, WALECoefficients(C_w=cw))), (jnp.asarray(0.5),), order=1, modes=["fwd", "rev"]
    )


def test_coefficient_gradient_hand_value():
    """nu_t = C_w^2 F(g, Delta), so d nu_t / d C_w = 2 nu_t / C_w (jax.grad at round-off, P10-C05 path)."""
    g = _random_g(12, 1)[..., 0]
    cw = jnp.asarray(0.5)
    nu, d = jax.value_and_grad(lambda c: WALE()(g, 1.0, WALECoefficients(C_w=c)))(cw)
    ref = 2.0 * float(nu) / 0.5
    assert_roundoff(abs(float(d) - ref), scale=abs(ref), n_ops=64, dtype="float64", label="wale_dcw")


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(x, cw):
        return WALE()(x, 1.0, WALECoefficients(C_w=cw))

    for seed in range(3):
        run(_random_g(seed, 4), jnp.asarray(0.5 + 0.1 * seed))
