"""cfdlab.turbulence.les.filters: box, Gaussian and spectral cutoff filters (design section 3.5, P10-C06 part).

Hand values of the transfer functions, mean preservation (G(0) = 1), linearity and commutation with the Fourier
derivative at round-off, idempotence of the sharp cutoff (and its failure for the smooth filters), the second
moment G''(0) = -Delta^2 / 12, shapes and dtypes (complex64 stays complex64, jit equals eager, vmap), invalid
configuration, gradients and retracing.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.spectral.fourier import FourierGrid, fourier_derivative, to_physical, to_spectral
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff, roundoff_atol
from cfdlab.turbulence.les.filters import AbstractFilter, BoxFilter, GaussianFilter, SpectralCutoff

pytestmark = pytest.mark.unit

N = 16
DELTA = 2 * (2 * math.pi / N)  # twice the grid spacing on a 2 pi box: pi / DELTA = 4
FILTERS = [BoxFilter(DELTA), GaussianFilter(DELTA), SpectralCutoff(DELTA)]
IDS = ["box", "gaussian", "cutoff"]
N_OPS_FFT = 10 * N**3 * math.ceil(math.log2(N**3))  # contract section 8: 10 N^3 log2 N^3 (FFT count)


def _grid(n: int = N) -> FourierGrid:
    return FourierGrid(shape=(n, n, n), lower=(0.0,) * 3, upper=(2 * math.pi,) * 3)


def _field(seed: int, lead: tuple[int, ...] = (), n: int = N) -> jax.Array:
    """Random physical field with nonzero mean 0.7 (every mode populated)."""
    return jnp.asarray(0.7 + np.random.default_rng(seed).standard_normal((*lead, n, n, n)))


def _apply(f: AbstractFilter, u: jax.Array, g: FourierGrid) -> jax.Array:
    return to_physical(f(to_spectral(u, g), g), g)


def test_transfer_hand_values():
    """Sagaut (2006) section 2.1 transfer functions by hand on a 2 pi box with N = 8 and Delta = pi / 2."""
    g = _grid(8)
    d = math.pi / 2
    gb, gg, gc = (np.asarray(F(d).transfer(g)) for F in (BoxFilter, GaussianFilter, SpectralCutoff))
    assert gb.shape == gg.shape == gc.shape == (8, 8, 5)
    # box at k = (2, 0, 0): sinc(k Delta / 2) = sin(pi / 2) / (pi / 2) = 2 / pi; at (2, 2, 0): (2 / pi)^2
    assert_roundoff(float(gb[2, 0, 0]) - 2 / math.pi, scale=1.0, n_ops=8, dtype="float64", label="box_hand_1")
    assert_roundoff(float(gb[2, 2, 0]) - (2 / math.pi) ** 2, scale=1.0, n_ops=16, dtype="float64", label="box_hand_2")
    # box at k = (0, 0, 4) (rfft Nyquist): sin(pi) / pi = 0 up to the rounding of pi
    assert_roundoff(float(gb[0, 0, 4]), scale=1.0, n_ops=8, dtype="float64", label="box_hand_zero")
    # Gaussian: |k|^2 Delta^2 / 24 = 1 needs |k|^2 = 96 / pi^2; at k = (2, 0, 0): exp(-pi^2 / 24)
    assert_roundoff(
        float(gg[2, 0, 0]) - math.exp(-(math.pi**2) / 24), scale=1.0, n_ops=8, dtype="float64", label="gauss_hand"
    )
    assert_roundoff(
        float(gg[1, 1, 1]) - math.exp(-3 * math.pi**2 / 96), scale=1.0, n_ops=12, dtype="float64", label="gauss_hand_3"
    )
    # cutoff pi / Delta = 2: keep max |n_d| <= 2; full axes n in -4..3 (5 kept), rfft axis 0..4 (3 kept)
    assert int(jnp.sum(gc)) == 5 * 5 * 3
    assert float(gc[2, 2, 2]) == 1.0
    assert float(gc[3, 0, 0]) == 0.0
    for t in (gb, gg, gc):
        assert float(t[0, 0, 0]) == 1.0


def test_symbol_scalar_and_ndim():
    """symbol(k) on scalar wavenumbers matches transfer(grid) on a 1D grid (tensor-product structure)."""
    g1 = FourierGrid(shape=(8,), lower=(0.0,), upper=(2 * math.pi,))
    for f in FILTERS:
        t = f.transfer(g1)
        assert t.shape == (5,)
        ref = jnp.stack([f.symbol((jnp.asarray(float(k)),)) for k in range(5)])
        assert_array_roundoff(t, ref, n_ops=8, dtype="float64", label="symbol_1d")


@pytest.mark.parametrize("f", FILTERS, ids=IDS)
def test_mean_preserved(f):
    """G(0) = 1 (Sagaut 2006, normalization): the volume mean of the filtered field equals that of the field."""
    g = _grid()
    u = _field(0)
    ubar = _apply(f, u, g)
    assert_roundoff(
        float(jnp.mean(ubar) - jnp.mean(u)), scale=float(jnp.max(jnp.abs(u))), n_ops=N_OPS_FFT, dtype="float64",
        label=f"filter_mean_{type(f).__name__}",
    )  # fmt: skip


@pytest.mark.parametrize("f", FILTERS, ids=IDS)
def test_linearity(f):
    """Filtering is a Fourier multiplier, hence linear: F(a u + b v) = a F(u) + b F(v) (Pope 2000, eq. 13.10)."""
    g = _grid()
    u, v = _field(1), _field(2)
    a, b = 1.3, -0.4
    lhs = _apply(f, a * u + b * v, g)
    rhs = a * _apply(f, u, g) + b * _apply(f, v, g)
    assert_array_roundoff(lhs, rhs, n_ops=N_OPS_FFT, dtype="float64", label=f"filter_linear_{type(f).__name__}")


@pytest.mark.parametrize("f", FILTERS, ids=IDS)
@pytest.mark.parametrize("orders", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 1)])
def test_commutes_with_derivative(f, orders):
    """Homogeneous filters commute with differentiation (Pope 2000, section 13.2): F(D u) = D F(u)."""
    g = _grid()
    s = to_spectral(_field(3), g)
    lhs = to_physical(f(fourier_derivative(s, g, orders), g), g)
    rhs = to_physical(fourier_derivative(f(s, g), g, orders), g)
    assert_array_roundoff(lhs, rhs, n_ops=N_OPS_FFT, dtype="float64", label=f"filter_commute_{type(f).__name__}")


def test_cutoff_idempotent():
    """The sharp spectral cutoff is a projector, G^2 = G (Pope 2000, section 13.2): F(F(u)) = F(u) at round-off."""
    g = _grid()
    f = SpectralCutoff(DELTA)
    u = _field(4)
    once = _apply(f, u, g)
    twice = to_physical(f(f(to_spectral(u, g), g), g), g)
    assert_array_roundoff(twice, once, n_ops=N_OPS_FFT, dtype="float64", label="cutoff_idempotent")


@pytest.mark.parametrize("f", FILTERS[:2], ids=IDS[:2])
def test_smooth_filters_not_idempotent(f):
    """Control: box and Gaussian have G^2 != G away from k = 0, so the defect of F(F(u)) - F(u) exceeds round-off."""
    g = _grid()
    u = _field(4)
    once = _apply(f, u, g)
    twice = to_physical(f(f(to_spectral(u, g), g), g), g)
    scale = float(jnp.max(jnp.abs(once)))
    defect = float(jnp.max(jnp.abs(twice - once)))
    tol = roundoff_atol(N_OPS_FFT, scale, "float64")
    assert_positive(defect - tol, scale=scale, label=f"not_idempotent_{type(f).__name__}")


@pytest.mark.parametrize("f", FILTERS[:2], ids=IDS[:2])
def test_second_moment(f):
    """Second moment of the filter kernel (Sagaut 2006, eq. 2.21): G''(0) = -Delta^2 / 12 for box and Gaussian."""
    one = jax.grad(lambda k: f.symbol((k, 0.0 * k, 0.0 * k)))
    g2 = float(jax.grad(one)(jnp.asarray(0.0)))
    ref = -(DELTA**2) / 12
    assert_roundoff(g2 - ref, scale=DELTA**2 / 12, n_ops=16, dtype="float64", label=f"moment2_{type(f).__name__}")


def test_int_config_accepted():
    """Integer widths are coerced to float (section 2.1 int rule): same transfer as the float widths."""
    g = _grid(8)
    for F in (BoxFilter, GaussianFilter, SpectralCutoff):
        fi, ff = F(1), F(1.0)
        assert isinstance(fi.width, float)
        assert bool(jnp.all(fi.transfer(g) == ff.transfer(g)))


def test_abstract_filter_interface():
    """Abstract/final pattern: AbstractFilter cannot be instantiated; symbol is the only abstract method."""
    with pytest.raises(TypeError, match="abstract"):
        AbstractFilter()  # pyright: ignore[reportAbstractUsage, reportCallIssue]  # why: asserting the abstract guard
    assert AbstractFilter.__abstractmethods__ >= frozenset({"symbol"})


@pytest.mark.parametrize("f", FILTERS, ids=IDS)
def test_shapes_dtypes_jit_vmap(f):
    """Shape and dtype contract: complex64 stays complex64 (complex128 too); jit equals eager; vmap equals the loop."""
    g = _grid(8)
    s = to_spectral(_field(5, (3,), n=8), g)
    assert f.transfer(g).shape == g.spectral_shape()
    for cplx in (jnp.complex64, jnp.complex128):
        out = f(s.astype(cplx), g)
        assert out.dtype == cplx
        assert out.shape == (3, 8, 8, 5)
    eager = f(s, g)
    jitted = eqx.filter_jit(lambda a: f(a, g))(s)
    assert_array_roundoff(jitted, eager, n_ops=2, dtype="float64", label="filter_jit")
    vm = jax.vmap(lambda a: f(a, g))(s)
    for i in range(3):
        assert_array_roundoff(vm[i], f(s[i], g), n_ops=2, dtype="float64", label="filter_vmap")


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: BoxFilter(0.0), "width"),
        (lambda: GaussianFilter(-1.0), "width"),
        (lambda: SpectralCutoff(float("inf")), "width"),
        (lambda: BoxFilter(1.0)(jnp.zeros((4, 4, 4), jnp.complex128), _grid(8)), "s"),
    ],
    ids=["width_zero", "width_negative", "width_inf", "spectral_shape"],
)
def test_invalid_config_raises(call, match):
    """ValueError rules: width must be finite and > 0; the trailing shape of s must be grid.spectral_shape()."""
    with pytest.raises(ValueError, match=match):
        call()


@pytest.mark.parametrize("f", FILTERS, ids=IDS)
def test_check_grads_linear(f):
    """The filter is linear in the field: check_grads order 1 (fwd and rev) in float64 on u -> F(u)."""
    g = _grid(4)
    u = jnp.asarray(np.random.default_rng(6).standard_normal((4, 4, 4)))
    check_grads(jax.jit(lambda v: _apply(f, v, g)), (u,), order=1, modes=["fwd", "rev"])


# 10.4 s measured for box on the loaded laptop (2026-11-28), hence slow
@pytest.mark.parametrize("f", [pytest.param(FILTERS[0], marks=pytest.mark.slow), FILTERS[1]], ids=IDS[:2])
def test_check_grads_symbol(f):
    """Box and Gaussian symbols are smooth in k: check_grads order 2 (fwd and rev) at k = (0.7, -1.1, 0.3)."""
    k = (jnp.asarray(0.7), jnp.asarray(-1.1), jnp.asarray(0.3))
    check_grads(jax.jit(lambda *a: f.symbol(a)), k, order=2, modes=["fwd", "rev"])


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    g = _grid(8)
    f = GaussianFilter(DELTA)

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(s):
        return f(s, g)

    for seed in range(3):
        run(to_spectral(_field(seed, n=8), g))
