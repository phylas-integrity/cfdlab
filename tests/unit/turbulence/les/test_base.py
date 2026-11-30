"""cfdlab.turbulence.les.base: velocity_gradient, strain_rate and AbstractEddyViscosity (design section 3.6).

Hand values of the spectral velocity gradient on the Taylor-Green and ABC fields and on an anisotropic box (axis
order), the exact symmetric split of the strain rate, the abstract eddy-viscosity interface, shapes and dtypes
(float32 stays float32, jit equals eager, vmap), invalid configuration, gradients and retracing.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from jaxtyping import Array, Float

from cfdlab.spectral.cases import random_velocity3d
from cfdlab.spectral.fourier import FourierGrid, to_spectral
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.turbulence.les.base import AbstractEddyViscosity, strain_rate, velocity_gradient

pytestmark = pytest.mark.unit


def _grid(n: int = 8) -> FourierGrid:
    return FourierGrid(shape=(n, n, n), lower=(0.0,) * 3, upper=(2 * math.pi,) * 3)


def _xyz(g: FourierGrid):
    c = g.coordinates("node")
    return c[..., 0], c[..., 1], c[..., 2]


def _fft_ops(g: FourierGrid) -> int:
    """Operation count of one forward and one inverse FFT per entry (5 N log2 N each, per point)."""
    return 10 * math.ceil(math.log2(math.prod(g.shape)))


class _ProbeCoefficients(eqx.Module):
    c: Float[Array, ""]


class _Probe(AbstractEddyViscosity):
    """Test-only final subclass: nu_t = (c Delta)^2 sqrt(2 S:S), the Smagorinsky form, to exercise the interface."""

    def __call__(self, g: Float[Array, "3 3 *pts"], delta: float | int, c: eqx.Module) -> Float[Array, "*pts"]:
        s = strain_rate(g)
        cd = c.c * float(delta)  # pyright: ignore[reportAttributeAccessIssue]  # why: probe coefficient set
        return cd * cd * jnp.sqrt(2.0 * jnp.sum(s * s, axis=(0, 1)))


def test_velocity_gradient_taylor_green():
    """Taylor-Green (Brachet et al. 1983): all nine entries of g_ij = du_i/dx_j by hand, and trace g = div u = 0."""
    g = _grid()
    x, y, z = _xyz(g)
    sx, cx, sy, cy, sz, cz = jnp.sin(x), jnp.cos(x), jnp.sin(y), jnp.cos(y), jnp.sin(z), jnp.cos(z)
    u = jnp.stack([sx * cy * cz, -cx * sy * cz, jnp.zeros_like(x)])
    zero = jnp.zeros_like(x)
    ref = jnp.stack(
        [
            jnp.stack([cx * cy * cz, -sx * sy * cz, -sx * cy * sz]),
            jnp.stack([sx * sy * cz, -cx * cy * cz, cx * sy * sz]),
            jnp.stack([zero, zero, zero]),
        ]
    )
    got = velocity_gradient(to_spectral(u, g), g)
    assert got.shape == (3, 3, 8, 8, 8)
    assert_array_roundoff(got, ref, n_ops=_fft_ops(g), dtype="float64", label="les_grad_tg")
    trace = float(jnp.max(jnp.abs(got[0, 0] + got[1, 1] + got[2, 2])))
    assert_roundoff(trace, scale=1.0, n_ops=_fft_ops(g) + 2, dtype="float64", label="les_grad_tg_div")


def test_velocity_gradient_abc():
    """ABC flow A = B = C = 1 (Dombre et al. 1986): u = (sin z + cos y, sin x + cos z, sin y + cos x) by hand."""
    g = _grid()
    x, y, z = _xyz(g)
    u = jnp.stack([jnp.sin(z) + jnp.cos(y), jnp.sin(x) + jnp.cos(z), jnp.sin(y) + jnp.cos(x)])
    zero = jnp.zeros_like(x)
    ref = jnp.stack(
        [
            jnp.stack([zero, -jnp.sin(y), jnp.cos(z)]),
            jnp.stack([jnp.cos(x), zero, -jnp.sin(z)]),
            jnp.stack([-jnp.sin(x), jnp.cos(y), zero]),
        ]
    )
    got = velocity_gradient(to_spectral(u, g), g)
    assert_array_roundoff(got, ref, n_ops=_fft_ops(g), dtype="float64", label="les_grad_abc")


def test_velocity_gradient_axis_order_anisotropic_box():
    """Chain rule on a box (2 pi, 4 pi, 2 pi) with shape (8, 6, 4): u = (sin(y / 2), cos z, sin x), axis order."""
    g = FourierGrid(shape=(8, 6, 4), lower=(0.0, 0.0, 0.0), upper=(2 * math.pi, 4 * math.pi, 2 * math.pi))
    x, y, z = _xyz(g)
    u = jnp.stack([jnp.sin(y / 2), jnp.cos(z), jnp.sin(x)])
    ref = jnp.zeros((3, 3, *g.shape)).at[0, 1].set(0.5 * jnp.cos(y / 2)).at[1, 2].set(-jnp.sin(z))
    ref = ref.at[2, 0].set(jnp.cos(x))
    got = velocity_gradient(to_spectral(u, g), g)
    assert got.shape == (3, 3, 8, 6, 4)
    assert_array_roundoff(got, ref, n_ops=_fft_ops(g), dtype="float64", label="les_grad_box")


def test_int_config_accepted():
    """Integer grid bounds are coerced by FourierGrid: same gradient as the float bounds (section 2.1 int rule)."""
    gi = FourierGrid(shape=(8, 8, 8), lower=(0, 0, 0), upper=(6, 6, 6))
    gf = FourierGrid(shape=(8, 8, 8), lower=(0.0, 0.0, 0.0), upper=(6.0, 6.0, 6.0))
    s = random_velocity3d(gf, seed=1, k0=2, amp=1.0, mean=(0.0, 0.0, 0.0))
    a, b = velocity_gradient(s, gi), velocity_gradient(s, gf)
    assert_array_roundoff(a, b, n_ops=1, dtype="float64", label="les_grad_int")
    probe = _Probe()(a, 2, _ProbeCoefficients(jnp.asarray(0.1)))
    assert_array_roundoff(
        probe, _Probe()(a, 2.0, _ProbeCoefficients(jnp.asarray(0.1))), n_ops=1, dtype="float64", label="les_probe_int"
    )


def test_strain_rate_hand_values():
    """S = (g + g^T) / 2 by hand on g = [[1,2,3],[4,5,6],[7,8,9]] (exact in IEEE arithmetic), broadcast over points."""
    g0 = jnp.arange(1.0, 10.0).reshape(3, 3)
    ref = jnp.asarray([[1.0, 3.0, 5.0], [3.0, 5.0, 7.0], [5.0, 7.0, 9.0]])
    assert bool(jnp.all(strain_rate(g0) == ref))
    g = jnp.broadcast_to(g0[:, :, None, None], (3, 3, 2, 5))
    out = strain_rate(g)
    assert out.shape == (3, 3, 2, 5)
    assert bool(jnp.all(out == ref[:, :, None, None]))


def test_strain_rate_symmetric_split():
    """Cauchy-Stokes split: S is symmetric bitwise, S(W) = 0 bitwise for antisymmetric W, S(A) = A for symmetric A."""
    rng = np.random.default_rng(4)
    a = jnp.asarray(rng.standard_normal((3, 3, 32)))
    s = strain_rate(a)
    assert bool(jnp.all(s == jnp.swapaxes(s, 0, 1)))
    w = a - jnp.swapaxes(a, 0, 1)
    assert bool(jnp.all(strain_rate(w) == 0.0))
    sym = a + jnp.swapaxes(a, 0, 1)
    assert bool(jnp.all(strain_rate(sym) == sym))
    rot = (a - jnp.swapaxes(a, 0, 1)) / 2
    assert_array_roundoff(s + rot, a, n_ops=4, dtype="float64", label="les_strain_split")
    assert_array_roundoff(jnp.trace(s), jnp.trace(a), n_ops=4, dtype="float64", label="les_strain_trace")


def test_abstract_eddy_viscosity_interface():
    """Abstract/final pattern: AbstractEddyViscosity cannot be instantiated; a final subclass is callable."""
    with pytest.raises(TypeError, match="abstract"):
        AbstractEddyViscosity()  # pyright: ignore[reportAbstractUsage]  # why: asserting the abstract guard
    assert AbstractEddyViscosity.__abstractmethods__ == frozenset({"__call__"})
    g0 = jnp.asarray([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])  # pure shear: 2 S:S = 1
    nu_t = _Probe()(g0, 2.0, _ProbeCoefficients(jnp.asarray(0.5)))
    assert nu_t.shape == ()
    assert_roundoff(abs(float(nu_t) - 1.0), scale=1.0, n_ops=12, dtype="float64", label="les_probe_shear")


def test_shapes_dtypes_jit_vmap():
    """Shape and dtype contract: complex64 gives float32, complex128 float64; jit equals eager; vmap equals the loop."""
    g = _grid()
    base = random_velocity3d(g, seed=2, k0=2, amp=1.0, mean=(0.1, 0.0, -0.1))
    for real, cplx in ((jnp.float32, jnp.complex64), (jnp.float64, jnp.complex128)):
        grad = velocity_gradient(base.astype(cplx), g)
        assert grad.dtype == real
        assert strain_rate(grad).dtype == real
        assert _Probe()(grad, 1.0, _ProbeCoefficients(jnp.asarray(0.1, real))).dtype == real
    eager = velocity_gradient(base, g)
    jitted = eqx.filter_jit(velocity_gradient)(base, g)
    assert_array_roundoff(jitted, eager, n_ops=_fft_ops(g), dtype="float64", label="les_grad_jit")
    assert_array_roundoff(
        eqx.filter_jit(strain_rate)(eager), strain_rate(eager), n_ops=2, dtype="float64", label="les_strain_jit"
    )
    batch = jnp.stack([base, random_velocity3d(g, seed=3, k0=2, amp=1.0, mean=(0.0, 0.0, 0.0))])
    vm = jax.vmap(lambda v: velocity_gradient(v, g))(batch)
    assert vm.shape == (2, 3, 3, 8, 8, 8)
    vs = jax.vmap(strain_rate)(vm)
    for i in range(2):
        one = velocity_gradient(batch[i], g)
        assert_array_roundoff(vm[i], one, n_ops=_fft_ops(g), dtype="float64", label="les_grad_vmap")
        assert_array_roundoff(vs[i], strain_rate(one), n_ops=2, dtype="float64", label="les_strain_vmap")


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (
            lambda: velocity_gradient(
                jnp.zeros((3, 8, 5), jnp.complex128), FourierGrid((8, 8), (0.0, 0.0), (1.0, 1.0))
            ),
            "ndim",
        ),
        (lambda: velocity_gradient(jnp.zeros((3, 4, 4, 3), jnp.complex128), _grid()), "s"),
    ],
    ids=["ndim", "spectral_shape"],
)
def test_invalid_config_raises(call, match):
    """ValueError rules of velocity_gradient: grid.ndim != 3; trailing shape of s not grid.spectral_shape()."""
    with pytest.raises(ValueError, match=match):
        call()


def test_check_grads():
    """velocity_gradient and strain_rate are linear maps: check_grads order 1 (fwd and rev) in float64."""
    g = _grid(4)
    u = jnp.asarray(np.random.default_rng(10).standard_normal((3, 4, 4, 4)))
    check_grads(jax.jit(lambda v: velocity_gradient(to_spectral(v, g), g)), (u,), order=1, modes=["fwd", "rev"])
    a = jnp.asarray(np.random.default_rng(11).standard_normal((3, 3, 5)))
    check_grads(jax.jit(strain_rate), (a,), order=1, modes=["fwd", "rev"])


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    g = _grid()

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(s):
        return strain_rate(velocity_gradient(s, g))

    for seed in range(3):
        run(random_velocity3d(g, seed=seed, k0=2, amp=1.0, mean=(0.0, 0.0, 0.0)))
