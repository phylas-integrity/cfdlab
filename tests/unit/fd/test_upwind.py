"""Unit tests of the upwind-biased first-derivative stencils (Fornberg 1988, doi:10.1090/S0025-5718-1988-0935077-0)."""

import math
from fractions import Fraction

import equinox as eqx
import hypothesis.strategies as st
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from jax.test_util import check_grads

from cfdlab.fd.upwind import UpwindDifference
from cfdlab.fd.weights import upwind_weights
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.unit

CONFIGS = [(1, 1), (1, -1), (3, 1), (3, -1)]
IDS = [f"q{q}d{d:+d}" for q, d in CONFIGS]


def _pad(u, halo, axis=0):
    """Periodic padding of ``halo`` cells on both sides of ``axis``."""
    lo = jnp.take(u, jnp.arange(u.shape[axis] - halo, u.shape[axis]), axis=axis)
    hi = jnp.take(u, jnp.arange(halo), axis=axis)
    return jnp.concatenate([lo, u, hi], axis)


def _grid(n=16, halo=2):
    return UniformGrid(shape=(n,), lower=(-1.0,), upper=(1.0,), halo=halo)


def _stretched(n=32, halo=2):
    return StretchedGrid(shape=(n,), lower=(0.0,), upper=(1.0,), maps=("tanh",), betas=(1.5,), halo=halo)


def _abs_sum(s):
    return sum(abs(float(w)) for w in s.weights)


@pytest.mark.parametrize(("q", "d"), CONFIGS, ids=IDS)
def test_weights_match_merged_table(q, d):
    """Fornberg (1988): stencil properties expose the exact rational upwind weights without a local table."""
    s = UpwindDifference(order=q, axis=0, direction=d)
    offsets, weights = upwind_weights(q, d)
    assert s.offsets == offsets
    assert s.weights == weights
    assert all(isinstance(w, Fraction) for w in s.weights)
    assert s.halo == max(abs(o) for o in offsets)
    assert s.halo == (1 if q == 1 else 2)


def test_hand_values_first_order():
    """First-order upwind: (u_i - u_{i-1})/h for direction +1 and (u_{i+1} - u_i)/h for -1 (Taylor series)."""
    g = _grid(4, halo=1)  # h = 0.5
    u = jnp.array([1.0, 4.0, 9.0, 16.0])
    padded = jnp.array([0.0, 1.0, 4.0, 9.0, 16.0, 25.0])
    plus = UpwindDifference(order=1, axis=0, direction=1).apply_padded(padded, g)
    minus = UpwindDifference(order=1, axis=0, direction=-1).apply_padded(padded, g)
    assert plus.shape == u.shape
    np.testing.assert_array_equal(np.asarray(plus), np.array([1.0, 3.0, 5.0, 7.0]) * 2.0)
    np.testing.assert_array_equal(np.asarray(minus), np.array([3.0, 5.0, 7.0, 9.0]) * 2.0)


def test_hand_values_third_order():
    """Third-order upwind (u_{i-2} - 6 u_{i-1} + 3 u_i + 2 u_{i+1})/(6h): exact on u = x and u = x^2 by hand."""
    g = UniformGrid(shape=(8,), lower=(0.0,), upper=(8.0,), halo=2)  # h = 1
    plus = UpwindDifference(order=3, axis=0, direction=1)
    minus = UpwindDifference(order=3, axis=0, direction=-1)
    lin = jnp.arange(-2.0, 10.0)
    ones = jnp.ones(8)
    assert_array_roundoff(plus.apply_padded(lin, g), ones, n_ops=6, dtype="float64", label="hand lin +")
    assert_array_roundoff(minus.apply_padded(lin, g), ones, n_ops=6, dtype="float64", label="hand lin -")
    sq = lin**2  # sq[k] = (k - 2)^2, interior index i = 2 is sq[4] = 4
    # plus at i = 2: (0 - 6 * 1 + 3 * 4 + 2 * 9) / 6 = 4 ; minus: (-2 * 1 - 3 * 4 + 6 * 9 - 16) / 6 = 4
    assert_roundoff(float(plus.apply_padded(sq, g)[2]) - 4.0, scale=4.0, n_ops=6, dtype="float64", label="hand sq +")
    assert_roundoff(float(minus.apply_padded(sq, g)[2]) - 4.0, scale=4.0, n_ops=6, dtype="float64", label="hand sq -")


@pytest.mark.parametrize(("q", "d"), CONFIGS, ids=IDS)
def test_mirror_antisymmetry(q, d):
    """Mirror law w'_j = -w_{-j}: D_{-d}(u) = -reverse(D_d(reverse u)) on a periodic grid."""
    g = _grid(16)
    u = jnp.sin(3.0 * g.coordinates("cell")[..., 0]) + 0.3
    a = UpwindDifference(order=q, axis=0, direction=-d).apply_periodic(u, g)
    b = -UpwindDifference(order=q, axis=0, direction=d).apply_periodic(u[::-1], g)[::-1]
    assert_array_roundoff(a, b, n_ops=4, dtype="float64", label=f"mirror q{q}d{d}")


@pytest.mark.parametrize(("q", "d"), CONFIGS, ids=IDS)
def test_periodic_equals_padded_and_constant_is_killed(q, d):
    """Consistency: apply_periodic equals apply_padded on wrapped data; sum_j w_j = 0 annihilates constants."""
    g = _grid(16)
    s = UpwindDifference(order=q, axis=0, direction=d)
    u = jnp.cos(g.coordinates("cell")[..., 0] * 2.0)
    assert_array_roundoff(
        s.apply_periodic(u, g), s.apply_padded(_pad(u, s.halo), g), n_ops=4, dtype="float64", label="path"
    )
    assert sum(s.weights) == 0
    c = s.apply_periodic(jnp.full((16,), 3.7), g)
    scale = 3.7 * _abs_sum(s) / g.spacing[0]
    assert_roundoff(float(jnp.max(jnp.abs(c))), scale=scale, n_ops=4, dtype="float64", label=f"const q{q}d{d}")


@pytest.mark.parametrize(("q", "d"), CONFIGS, ids=IDS)
@given(
    coef=st.lists(st.floats(-1.0, 1.0).filter(lambda v: v == 0.0 or abs(v) > 1e-3), min_size=4, max_size=4),
    pad_extra=st.integers(0, 2),
)
def test_polynomial_exactness_uniform(q, d, coef, pad_extra):
    """Taylor consistency: the order-q upwind stencil differentiates degree <= q polynomials exactly (to round-off)."""
    g = _grid(16)
    s = UpwindDifference(order=q, axis=0, direction=d)
    h = g.spacing[0]
    halo = s.halo + pad_extra
    x = -1.0 + h * (np.arange(-halo, 16 + halo) + 0.5)
    c = np.array(coef[: q + 1])
    poly = np.polynomial.Polynomial(c)
    out = s.apply_padded(jnp.asarray(poly(x)), g)
    ref = poly.deriv()(np.asarray(g.coordinates("cell")[..., 0]))
    scale = _abs_sum(s) * float(np.max(np.abs(poly(x)))) / h
    defect = float(np.max(np.abs(np.asarray(out) - ref)))
    assert_roundoff(
        defect,
        scale=scale + float(np.max(np.abs(ref))),
        # n_ops = stencil length (len(w)) + q + 1 extra terms for the polynomial evaluation; /h and the reference
        # derivative are covered by C_ROUNDOFF = 10 (convention as in test_exactness.py)
        n_ops=len(s.weights) + q + 1,
        dtype="float64",
        label=f"exact q{q}d{d}",
    )


@pytest.mark.parametrize(("q", "d"), CONFIGS, ids=IDS)
def test_degree_above_q_not_exact(q, d):
    """Truncation: x^{q+1} is not differentiated exactly (error far above round-off), so the order is exactly q."""
    g = _grid(16)
    s = UpwindDifference(order=q, axis=0, direction=d)
    h = g.spacing[0]
    x = -1.0 + h * (jnp.arange(-s.halo, 16 + s.halo) + 0.5)
    out = s.apply_padded(x ** (q + 1), g)
    err = float(jnp.max(jnp.abs(out - (q + 1) * g.coordinates("cell")[..., 0] ** q)))
    bound = float(np.finfo(np.float64).eps) / 2 * _abs_sum(s) / h
    assert err > 1000 * bound


@pytest.mark.parametrize(("q", "d"), CONFIGS, ids=IDS)
def test_stretched_chain_rule(q, d):
    """Chain rule du/dx = (du/dxi)/(dx/dxi): the xi-stencil divided by the analytic Jacobian on a StretchedGrid."""
    n = 32
    g = _stretched(n)
    s = UpwindDifference(order=q, axis=0, direction=d)
    u = jnp.sin(2.0 * (jnp.arange(n) + 0.5) / n)
    out = s.apply_periodic(u, g)
    offsets, weights = upwind_weights(q, d)
    xi_deriv = sum(float(w) * jnp.roll(u, -o) for o, w in zip(offsets, weights, strict=True)) * n
    manual = xi_deriv / g.jacobian("cell")[..., 0]
    assert_array_roundoff(out, manual, n_ops=len(weights) + 2, dtype="float64", label="stretched chain")


def test_stretched_uniform_map_equals_uniform_grid():
    """A StretchedGrid with the identity map reproduces the UniformGrid result."""
    gu = UniformGrid(shape=(16,), lower=(0.0,), upper=(1.0,), halo=2)
    gs = StretchedGrid(shape=(16,), lower=(0.0,), upper=(1.0,), maps=("uniform",), betas=(0.0,), halo=2)
    u = jnp.sin(jnp.arange(16.0))
    s = UpwindDifference(order=3, axis=0, direction=1)
    assert_array_roundoff(
        s.apply_periodic(u, gs), s.apply_periodic(u, gu), n_ops=6, dtype="float64", label="uniform map"
    )


@pytest.mark.parametrize("axis", [0, 1])
def test_multi_axis_components_and_padding(axis):
    """Leading axes are grid axes, trailing axes are components; padding on other axes is trimmed symmetrically."""
    g = UniformGrid(shape=(6, 5), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=2)
    u = jax.random.normal(jax.random.key(1), (6, 5, 3))
    s = UpwindDifference(order=3, axis=axis, direction=-1)
    per = s.apply_periodic(u, g)
    assert per.shape == u.shape
    ref = (
        sum(float(w) * jnp.roll(u, -o, axis=axis) for o, w in zip(s.offsets, s.weights, strict=True)) / g.spacing[axis]
    )
    assert_array_roundoff(per, ref, n_ops=6, dtype="float64", label="axis")
    padded = jnp.pad(u, ((2, 2), (2, 2), (0, 0)), mode="wrap")
    assert_array_roundoff(s.apply_padded(padded, g), per, n_ops=6, dtype="float64", label="all-axis padding")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(("q", "d"), CONFIGS, ids=IDS)
def test_dtype_jit_vmap(q, d, dtype):
    """Contract: dtype preserved, jit equals eager, vmap over a batch equals the loop (uniform and stretched)."""
    name = str(np.dtype(dtype))
    for g in (_grid(16), _stretched(16)):
        s = UpwindDifference(order=q, axis=0, direction=d)
        u = jnp.sin(jnp.arange(16.0)).astype(dtype)
        eager = s.apply_periodic(u, g)
        assert eager.dtype == dtype
        assert eager.shape == u.shape
        assert s.apply_padded(_pad(u, s.halo), g).dtype == dtype
        jitted = eqx.filter_jit(lambda a, s=s, g=g: s.apply_periodic(a, g))(u)
        assert jitted.dtype == dtype
        assert_array_roundoff(jitted, eager, n_ops=8, dtype=name, label="jit")
        batch = jnp.stack([u, 2 * u, u + 1])
        vm = jax.vmap(lambda a, s=s, g=g: s.apply_periodic(a, g))(batch)
        loop = jnp.stack([s.apply_periodic(b, g) for b in batch])
        assert vm.dtype == dtype
        assert_array_roundoff(vm, loop, n_ops=8, dtype=name, label="vmap")


@pytest.mark.parametrize(("q", "d"), CONFIGS, ids=IDS)
def test_no_retracing(q, d):
    """Static configuration: repeated calls with equal shapes trace once."""
    g = _grid(16)
    s = UpwindDifference(order=q, axis=0, direction=d)

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(a):
        return s.apply_periodic(a, g)

    fj = jax.jit(f)
    u = jnp.arange(16.0)
    for k in range(3):
        fj(u + k)


@pytest.mark.parametrize(("q", "d"), CONFIGS, ids=IDS)
def test_check_grads(q, d):
    """The stencil is linear in u: forward and reverse derivatives pass check_grads (orders 1 and 2)."""
    g = _stretched(12)
    s = UpwindDifference(order=q, axis=0, direction=d)
    u = jnp.cos(jnp.arange(12.0))
    check_grads(lambda a: s.apply_periodic(jnp.asarray(a), g), (u,), order=2, modes=["fwd", "rev"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"order": 2, "axis": 0, "direction": 1},
        {"order": 1, "axis": 0, "direction": 0},
        {"order": 3, "axis": 0, "direction": 2},
        {"order": 1, "axis": -1, "direction": 1},
    ],
)
def test_invalid_config_raises(kwargs):
    """Static configuration is validated: unsupported order, direction or negative axis raises ValueError."""
    with pytest.raises(ValueError, match=r"order|direction|axis"):
        UpwindDifference(**kwargs)


def test_invalid_application_raises():
    """Axis beyond grid ndim, too-small or odd padding, wrong shape and wrong rank raise ValueError."""
    g = _grid(8)
    s = UpwindDifference(order=3, axis=0, direction=1)
    with pytest.raises(ValueError, match="axis"):
        UpwindDifference(order=1, axis=1, direction=1).apply_periodic(jnp.zeros(8), g)
    with pytest.raises(ValueError, match=r"halo|pad"):
        s.apply_padded(jnp.zeros(10), g)  # one ghost cell per side, stencil needs two
    with pytest.raises(ValueError, match=r"halo|pad"):
        s.apply_padded(jnp.zeros(13), g)  # odd extension
    with pytest.raises(ValueError, match="shape"):
        s.apply_periodic(jnp.zeros(7), g)
    with pytest.raises(ValueError, match=r"rank|ndim"):
        s.apply_periodic(jnp.zeros(()), g)


@pytest.mark.parametrize(("q", "d"), CONFIGS, ids=IDS)
def test_smooth_derivative_order(q, d):
    """Truncation error is O(h^q) on sin(x) (Fornberg 1988 design order of the upwind stencil)."""
    hs, errs = [], []
    for n in (64, 128, 256, 512):
        g = UniformGrid(shape=(n,), lower=(0.0,), upper=(2 * math.pi,), halo=2)
        x = g.coordinates("cell")[..., 0]
        du = UpwindDifference(order=q, axis=0, direction=d).apply_periodic(jnp.sin(x), g)
        hs.append(float(g.spacing[0]))
        errs.append(float(jnp.max(jnp.abs(du - jnp.cos(x)))))
    assert_convergence_order(hs, errs, expected=float(q), reference_abs=1.0, label=f"upwind q{q}d{d}")
