"""cfdlab.turbulence.les.smagorinsky: the Smagorinsky eddy viscosity (design sections 3.6 and 8, P10-C06 part).

nu_t = (C_s Delta)^2 |S|, |S| = sqrt(2 S:S) (Smagorinsky 1963; Pope 2000 eq. 13.127). Solid rotation gives nu_t = 0
bitwise, pure shear gives the hand value, frame invariance under rotations, homogeneity in C_s and Delta, the default
coefficient set, shapes and dtypes (float32 stays float32, jit equals eager, vmap), invalid configuration, gradients
and retracing.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.spectral.cases import random_velocity3d
from cfdlab.spectral.fourier import FourierGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive
from cfdlab.turbulence.les.base import AbstractEddyViscosity, velocity_gradient
from cfdlab.turbulence.les.smagorinsky import Smagorinsky, SmagorinskyCoefficients

pytestmark = pytest.mark.unit

_NOPS = 24  # 9 products, 8 sums, sqrt, two scalings: entries of 2 S:S then the prefactor


def _coeffs(c_s: float = 0.17, dtype=jnp.float64) -> SmagorinskyCoefficients:
    return SmagorinskyCoefficients(c_s=jnp.asarray(c_s, dtype))


def _rotations(rng: np.random.Generator, n: int) -> np.ndarray:
    """N random proper rotations (QR of Gaussian matrices, sign-fixed, det = +1)."""
    out = []
    for _ in range(n):
        q, r = np.linalg.qr(rng.standard_normal((3, 3)))
        q = q * np.sign(np.diag(r))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        out.append(q)
    return np.stack(out, axis=-1)  # (3, 3, n)


def _random_g(seed: int, n: int = 32) -> jax.Array:
    return jnp.asarray(np.random.default_rng(seed).standard_normal((3, 3, n)))


def test_smagorinsky_zero_in_solid_rotation():
    """Solid rotation g = W antisymmetric (random rotation vector, 32 points): S = 0 in IEEE arithmetic, nu_t == 0.

    Control (Smagorinsky 1963): pure shear g = a e_1 e_2^T gives nu_t = (C_s Delta)^2 |a| > 0.
    """
    rng = np.random.default_rng(20)
    om = rng.standard_normal((3, 32))
    zero = np.zeros(32)
    w = np.stack([np.stack([zero, -om[2], om[1]]), np.stack([om[2], zero, -om[0]]), np.stack([-om[1], om[0], zero])])
    nu_t = Smagorinsky()(jnp.asarray(w), 0.5, _coeffs())
    assert nu_t.shape == (32,)
    assert bool(jnp.all(nu_t == 0.0))
    a = rng.standard_normal(32)
    shear = np.zeros((3, 3, 32))
    shear[0, 1] = a
    ctrl = Smagorinsky()(jnp.asarray(shear), 0.5, _coeffs())
    assert_positive(ctrl, scale=(0.17 * 0.5) ** 2 * float(np.max(np.abs(a))), label="les_smag_shear_control")


def test_smagorinsky_pure_shear_hand_value():
    """Pure shear g = a e_1 e_2^T: S:S = a^2 / 2, |S| = |a|, nu_t = (C_s Delta)^2 |a| (Pope 2000 section 13.4)."""
    a = jnp.asarray([-3.0, -0.25, 0.5, 2.0, 7.0])
    g = jnp.zeros((3, 3, 5)).at[0, 1].set(a)
    got = Smagorinsky()(g, 0.25, _coeffs(0.2))
    ref = (0.2 * 0.25) ** 2 * jnp.abs(a)
    assert_array_roundoff(got, ref, n_ops=_NOPS, dtype="float64", label="les_smag_shear")


def test_smagorinsky_general_hand_value():
    """|S| = sqrt(2 S:S) on random g against the NumPy formula S = (g + g^T) / 2 (Smagorinsky 1963)."""
    g = np.random.default_rng(21).standard_normal((3, 3, 32))
    s = (g + np.swapaxes(g, 0, 1)) / 2
    ref = (0.17 * 0.1) ** 2 * np.sqrt(2 * np.einsum("ijp,ijp->p", s, s))
    got = Smagorinsky()(jnp.asarray(g), 0.1, _coeffs())
    assert_array_roundoff(got, jnp.asarray(ref), n_ops=_NOPS, dtype="float64", label="les_smag_numpy")


def test_smagorinsky_frame_invariance():
    """Frame invariance: nu_t(R g R^T) = nu_t(g) for random proper rotations R (|S| is a tensor invariant)."""
    rng = np.random.default_rng(22)
    g = _random_g(23)
    r = jnp.asarray(_rotations(rng, 32))
    gr = jnp.einsum("ikp,klp,jlp->ijp", r, g, r)
    a, b = Smagorinsky()(g, 0.3, _coeffs()), Smagorinsky()(gr, 0.3, _coeffs())
    assert_array_roundoff(a, b, n_ops=_NOPS + 36, dtype="float64", label="les_smag_frame")


def test_smagorinsky_homogeneity():
    """nu_t is quadratic in C_s and in Delta and linear in g: scaling by 2 multiplies by 4, 4 and 2 exactly."""
    g = _random_g(24)
    base = Smagorinsky()(g, 0.3, _coeffs(0.1))
    assert_array_roundoff(
        Smagorinsky()(g, 0.3, _coeffs(0.2)), 4 * base, n_ops=_NOPS, dtype="float64", label="les_smag_hom_cs"
    )
    assert_array_roundoff(
        Smagorinsky()(g, 0.6, _coeffs(0.1)), 4 * base, n_ops=_NOPS, dtype="float64", label="les_smag_hom_delta"
    )
    assert_array_roundoff(
        Smagorinsky()(2 * g, 0.3, _coeffs(0.1)), 2 * base, n_ops=_NOPS, dtype="float64", label="les_smag_hom_g"
    )


def test_default_coefficients():
    """Default C_s = 0.17 (conventional value, unverified; Phase 10 amendment 6), a scalar float array."""
    c = Smagorinsky().default_coefficients()
    assert isinstance(c, SmagorinskyCoefficients)
    assert c.c_s.shape == ()
    assert float(c.c_s) == 0.17
    assert isinstance(Smagorinsky(), AbstractEddyViscosity)


def test_int_config_accepted():
    """Integer Delta is coerced with float() (section 2.1 int rule): delta = 2 equals delta = 2.0."""
    g = _random_g(25)
    a, b = Smagorinsky()(g, 2, _coeffs()), Smagorinsky()(g, 2.0, _coeffs())
    assert_array_roundoff(a, b, n_ops=1, dtype="float64", label="les_smag_int")


def test_smagorinsky_on_spectral_field():
    """Wiring with velocity_gradient on a random N = 8 field: nu_t >= 0 everywhere, equal to the NumPy formula."""
    grid = FourierGrid(shape=(8, 8, 8), lower=(0.0,) * 3, upper=(2 * math.pi,) * 3)
    g = velocity_gradient(random_velocity3d(grid, seed=26, k0=2, amp=1.0, mean=(0.0, 0.0, 0.0)), grid)
    got = Smagorinsky()(g, 2 * math.pi / 8, _coeffs())
    assert got.shape == (8, 8, 8)
    gn = np.asarray(g)
    s = (gn + np.swapaxes(gn, 0, 1)) / 2
    ref = (0.17 * 2 * math.pi / 8) ** 2 * np.sqrt(2 * np.einsum("ij...,ij...->...", s, s))
    assert_array_roundoff(got, jnp.asarray(ref), n_ops=_NOPS, dtype="float64", label="les_smag_field")
    assert_positive(got, scale=float(np.max(ref)), label="les_smag_field_positive")


def test_shapes_dtypes_jit_vmap():
    """Shape and dtype contract: float32 stays float32, float64 stays float64; jit equals eager; vmap equals loop."""
    g = _random_g(27, 6).reshape(3, 3, 2, 3)
    for dt in (jnp.float32, jnp.float64):
        out = Smagorinsky()(g.astype(dt), 0.3, _coeffs(dtype=dt))
        assert out.shape == (2, 3)
        assert out.dtype == dt
    assert Smagorinsky()(g.astype(jnp.float32), 0.3, _coeffs()).dtype == jnp.float32
    assert Smagorinsky()(g[:, :, 0, 0], 0.3, _coeffs()).shape == ()
    eager = Smagorinsky()(g, 0.3, _coeffs())
    jitted = eqx.filter_jit(Smagorinsky())(g, 0.3, _coeffs())
    assert_array_roundoff(jitted, eager, n_ops=_NOPS, dtype="float64", label="les_smag_jit")
    batch = jnp.stack([_random_g(28), _random_g(29)])
    vm = jax.vmap(lambda x: Smagorinsky()(x, 0.3, _coeffs()))(batch)
    assert vm.shape == (2, 32)
    for i in range(2):
        one = Smagorinsky()(batch[i], 0.3, _coeffs())
        assert_array_roundoff(vm[i], one, n_ops=_NOPS, dtype="float64", label="les_smag_vmap")


@pytest.mark.parametrize("delta", [0.0, -1.0], ids=["zero", "negative"])
def test_invalid_config_raises(delta):
    """ValueError rule of Smagorinsky: the filter width delta must be > 0."""
    with pytest.raises(ValueError, match="delta"):
        Smagorinsky()(_random_g(30), delta, _coeffs())


def test_wrong_coefficient_set_raises():
    """The coefficient set must be a SmagorinskyCoefficients (TypeError names the class)."""

    class _Other(eqx.Module):
        c_w: jax.Array

    with pytest.raises(TypeError, match="SmagorinskyCoefficients"):
        Smagorinsky()(_random_g(31), 0.3, _Other(jnp.asarray(0.5)))


def test_check_grads():
    """nu_t is smooth where S != 0: check_grads order 1 and 2 (fwd and rev) in g and in C_s, float64."""
    g = _random_g(32, 8)
    check_grads(jax.jit(lambda x: Smagorinsky()(x, 0.3, _coeffs())), (g,), order=2, modes=["fwd", "rev"])
    check_grads(
        jax.jit(lambda cs: Smagorinsky()(g, 0.3, SmagorinskyCoefficients(c_s=cs))),
        (jnp.asarray(0.17),),
        order=2,
        modes=["fwd", "rev"],
    )


def test_gradient_finite_at_zero_strain():
    """At S = 0 (solid rotation) no derivative is claimed, but the jnp.where guard keeps jvp and grad finite (zero)."""
    w = jnp.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    f = lambda x: Smagorinsky()(x, 0.3, _coeffs())  # noqa: E731
    gr = jax.grad(f)(w)
    _, tan = jax.jvp(f, (w,), (jnp.ones_like(w),))
    assert bool(jnp.all(gr == 0.0))
    assert bool(tan == 0.0)


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(x, cs):
        return Smagorinsky()(x, 0.3, SmagorinskyCoefficients(c_s=cs))

    for seed in range(3):
        run(_random_g(40 + seed), jnp.asarray(0.1 + 0.01 * seed))
