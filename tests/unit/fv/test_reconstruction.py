"""Unit tests of the FV reconstructions of contract docs/design/phase-03.md section 4.2.

van Leer 1979; Harten et al. 1987; Shu and Osher 1989; Jiang and Shu 1996; Borges et al. 2008.
"""

from fractions import Fraction

import equinox as eqx
import hypothesis.strategies as st
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from jax.test_util import check_grads

from cfdlab.fv.reconstruction.constant import AbstractReconstruction, PiecewiseConstant, cells, check_padded
from cfdlab.fv.reconstruction.eno import ENO
from cfdlab.fv.reconstruction.limiters import MC, Minmod, Superbee, VanLeer
from cfdlab.fv.reconstruction.linear import UpwindLinear, face_coefficients
from cfdlab.fv.reconstruction.muscl import MUSCL
from cfdlab.fv.reconstruction.weno import WENO5JS, WENO5Z
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

# Every reconstruction with the polynomial degree it reproduces exactly (section 4.2).
RECONS = {
    "pc": (PiecewiseConstant(), 0),
    "muscl_minmod": (MUSCL(Minmod()), 1),
    "muscl_vanleer": (MUSCL(VanLeer()), 1),
    "muscl_superbee": (MUSCL(Superbee()), 1),
    "muscl_mc": (MUSCL(MC()), 1),
    "eno2": (ENO(2), 1),
    "eno3": (ENO(3), 2),
    "linear1": (UpwindLinear(1), 0),
    "linear3": (UpwindLinear(3), 2),
    "linear5": (UpwindLinear(5), 4),
    "weno5js": (WENO5JS(1e-6), 2),
    "weno5z": (WENO5Z(1e-40, 1), 2),
}
IDS = list(RECONS)
H = Fraction(1, 8)
# Integer polynomial coefficients (ascending powers) of the three components, cut to the tested degree.
POLY = ([3, -2, 5, 1, -1], [-1, 4, -3, 2, 1], [2, 1, 1, -1, 2])


def _antideriv(coefs, x):
    return sum(Fraction(c, k + 1) * x ** (k + 1) for k, c in enumerate(coefs))


def _poly(coefs, x):
    return sum(c * x**k for k, c in enumerate(coefs))


def _exact_poly_data(recon, degree, n=12):
    """Cell averages and face values of polynomials of `degree`, in exact Fraction arithmetic, then float64."""
    g = recon.halo
    m = n + 2 * g
    x0 = Fraction(-3, 4)
    w = np.empty((m, 3))
    faces = np.empty((n + 1, 3))
    for c, full in enumerate(POLY):
        coefs = full[: degree + 1]
        for j in range(m):
            xl, xr = x0 + j * H, x0 + (j + 1) * H
            w[j, c] = float((_antideriv(coefs, xr) - _antideriv(coefs, xl)) / H)
        for k in range(n + 1):
            faces[k, c] = float(_poly(coefs, x0 + (g + k) * H))
    return w, faces


def _random(recon, n=10, ncomp=3, seed=0, dtype=None):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n + 2 * recon.halo, ncomp)).astype(dtype or np.float64)


@pytest.mark.parametrize("name", IDS)
def test_polynomial_exactness(name):
    """Polynomial reproduction: face values exact on cell averages of degree-k polynomials (scale max|w|, n_ops 60)."""
    recon, degree = RECONS[name]
    assert isinstance(recon, AbstractReconstruction)
    w, faces = _exact_poly_data(recon, degree)
    wm, wp = recon(jnp.asarray(w))
    scale = float(np.max(np.abs(w)))
    for side, out in (("minus", wm), ("plus", wp)):
        err = float(np.max(np.abs(np.asarray(out) - faces)))
        assert_roundoff(err, scale=scale, n_ops=60, dtype="float64", label=f"{name} exact deg{degree} {side}")


@pytest.mark.parametrize("name", IDS)
def test_mirror_symmetry(name):
    """Reflection x -> -x: R(reverse(w)) = (reverse(w_plus), reverse(w_minus)) on random data (n_ops 60)."""
    recon, _ = RECONS[name]
    w = jnp.asarray(_random(recon, seed=1))
    wm, wp = recon(w)
    rm, rp = recon(w[::-1])
    assert_array_roundoff(rm, wp[::-1], n_ops=60, dtype="float64", label=f"{name} mirror minus")
    assert_array_roundoff(rp, wm[::-1], n_ops=60, dtype="float64", label=f"{name} mirror plus")


def test_orders_and_halos():
    """Static contract of section 4.2: design order and halo of every reconstruction."""
    expected = {
        "pc": (1, 1),
        "muscl_minmod": (2, 2),
        "eno2": (2, 2),
        "eno3": (3, 3),
        "linear1": (1, 1),
        "linear3": (3, 2),
        "linear5": (5, 3),
        "weno5js": (5, 3),
        "weno5z": (5, 3),
    }
    for name, (order, halo) in expected.items():
        recon = RECONS[name][0]
        assert (recon.order, recon.halo) == (order, halo), name


def test_upwind_linear_coefficients():
    """Fixed upwind-biased stencils: order 3 (-1/6, 5/6, 1/3), order 5 (2, -13, 47, 27, -3)/60, order 1 (1,)."""
    assert UpwindLinear(1).coefficients() == (Fraction(1),)
    assert UpwindLinear(3).coefficients() == (Fraction(-1, 6), Fraction(5, 6), Fraction(1, 3))
    assert UpwindLinear(5).coefficients() == tuple(Fraction(c, 60) for c in (2, -13, 47, 27, -3))
    # ENO candidate stencils of order 2 by hand: w_i + (w_i - w_{i-1})/2 and (w_i + w_{i+1})/2.
    assert face_coefficients(2, -1) == (Fraction(-1, 2), Fraction(3, 2))
    assert face_coefficients(2, 0) == (Fraction(1, 2), Fraction(1, 2))
    # Consistency: every stencil's coefficients sum to one.
    for k in (1, 2, 3, 4, 5):
        for s in range(-(k - 1), 1):
            assert sum(face_coefficients(k, s)) == 1


def test_hand_values_pc_muscl_eno():
    """Hand values: piecewise constant copies cells; minmod MUSCL on (0, 1, 3, 4, 4); ENO2 avoids a jump."""
    wm, wp = PiecewiseConstant()(jnp.array([[1.0], [2.0], [4.0]]))
    np.testing.assert_array_equal(np.asarray(wm)[:, 0], [1.0, 2.0])
    np.testing.assert_array_equal(np.asarray(wp)[:, 0], [2.0, 4.0])
    # minmod slopes of cells 1, 2, 3: 1, 1, 0, so faces 1.5 | 2.5 and 3.5 | 4.
    wm, wp = MUSCL(Minmod())(jnp.array([[0.0], [1.0], [3.0], [4.0], [4.0]]))
    np.testing.assert_array_equal(np.asarray(wm)[:, 0], [1.5, 3.5])
    np.testing.assert_array_equal(np.asarray(wp)[:, 0], [2.5, 4.0])
    # ENO2 at a jump 0 | 10: both cells next to the jump pick the stencil away from it, so no overshoot.
    wm, wp = ENO(2)(jnp.array([[0.0], [0.0], [0.0], [10.0], [10.0]]))
    np.testing.assert_array_equal(np.asarray(wm)[:, 0], [0.0, 0.0])
    np.testing.assert_array_equal(np.asarray(wp)[:, 0], [0.0, 10.0])


def test_hand_values_weno():
    """Jiang-Shu and Borges weights by hand at eps = 1 on (0, 0, 0, 0, 1): w_minus = -9/740 (JS), -33/884 (Z)."""
    w = jnp.array([[0.0], [0.0], [0.0], [0.0], [0.0], [1.0], [1.0]])  # face 1 sees cells 1..5 = (0, 0, 0, 0, 1)
    for recon, hand in ((WENO5JS(1.0), -9.0 / 740.0), (WENO5Z(1.0, 1), -33.0 / 884.0)):
        val = float(recon(w)[0][1, 0])
        assert_roundoff(val - hand, scale=1.0, n_ops=60, dtype="float64", label=f"{type(recon).__name__} hand")


@pytest.mark.parametrize("weno", [WENO5JS(1e100), WENO5Z(1e100, 1)], ids=["js", "z"])
def test_upwind5_equals_weno_with_ideal_weights(weno):
    """Linear limit: with eps >> beta the weights are d = (1, 6, 3)/10 and WENO5 equals UpwindLinear(5) (n_ops 60)."""
    w = jnp.asarray(_random(weno, n=16, seed=2))
    lin = UpwindLinear(5)
    scale = float(jnp.max(jnp.abs(w)))
    for a, b, side in zip(weno(w), lin(w), ("minus", "plus"), strict=True):
        err = float(jnp.max(jnp.abs(a - b)))
        assert_roundoff(err, scale=scale, n_ops=60, dtype="float64", label=f"weno ideal weights {side}")


LIMITERS = {"minmod": Minmod(), "vanleer": VanLeer(), "superbee": Superbee(), "mc": MC()}
CELL = st.floats(-10.0, 10.0, allow_nan=False, allow_infinity=False, allow_subnormal=False, width=64)
MUSCL_JIT = {k: eqx.filter_jit(MUSCL(v)) for k, v in LIMITERS.items()}


@pytest.mark.parametrize("lim", list(LIMITERS))
@given(vals=st.lists(CELL, min_size=8, max_size=8))
def test_muscl_face_values_between_neighbours(lim, vals):
    """TVD slope (Sweby region): every MUSCL face value lies between the two cell averages sharing the face."""
    w = np.asarray(vals)[:, None]
    wm, wp = MUSCL_JIT[lim](jnp.asarray(w))
    g = 2
    for k in range(wm.shape[0]):
        lo, hi = min(w[g - 1 + k, 0], w[g + k, 0]), max(w[g - 1 + k, 0], w[g + k, 0])
        scale = abs(w[g - 1 + k, 0]) + abs(w[g + k, 0])
        for side, val in (("minus", float(wm[k, 0])), ("plus", float(wp[k, 0]))):
            excess = max(val - hi, lo - val, 0.0)
            assert_roundoff(excess, scale=scale, n_ops=8, dtype="float64", label=f"{lim} {side} in range")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", IDS)
def test_shape_dtype_jit_vmap(name, dtype):
    """Face convention: (n + 2g, ncomp) in, two (n + 1, ncomp) out; dtype kept; jit equals eager; vmap equals loop."""
    recon, _ = RECONS[name]
    dname = str(np.dtype(dtype))
    n = 9
    w = jnp.asarray(_random(recon, n=n, ncomp=3, seed=3, dtype=np.dtype(dtype)))
    wm, wp = recon(w)
    assert wm.shape == wp.shape == (n + 1, 3)
    assert wm.dtype == wp.dtype == dtype
    jm, jp = eqx.filter_jit(recon)(w)
    assert jm.dtype == dtype
    assert_array_roundoff(jm, wm, n_ops=60, dtype=dname, label=f"{name} jit minus")
    assert_array_roundoff(jp, wp, n_ops=60, dtype=dname, label=f"{name} jit plus")
    batch = jnp.stack([w, 2.0 * w - 1.0, w[::-1]])
    vm, vp = jax.vmap(recon)(batch)
    assert vm.shape == (3, n + 1, 3)
    loop = [recon(b) for b in batch]
    assert_array_roundoff(vm, jnp.stack([x[0] for x in loop]), n_ops=60, dtype=dname, label=f"{name} vmap minus")
    assert_array_roundoff(vp, jnp.stack([x[1] for x in loop]), n_ops=60, dtype=dname, label=f"{name} vmap plus")


@pytest.mark.parametrize("weno", [WENO5JS(1e-6), WENO5Z(1e-40, 1)], ids=["js", "z"])
def test_weno_float32_constant_data_finite(weno):
    """Section 2.1 tiny guard: eps = 1e-40 flushes to 0 in float32, yet constant data (beta = tau = 0) stay finite."""
    w = jnp.full((11, 2), 0.75, dtype=jnp.float32)
    wm, wp = weno(w)
    assert wm.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(wm)) & jnp.all(jnp.isfinite(wp)))
    assert_array_roundoff(wm, jnp.full_like(wm, 0.75), n_ops=60, dtype="float32", label="weno f32 constant")


@pytest.mark.parametrize("name", IDS)
def test_check_grads_generic(name):
    """Piecewise smooth: check_grads (fwd and rev, order 1) on generic random data with no tied switch."""
    recon, _ = RECONS[name]
    w = jnp.asarray(_random(recon, n=6, ncomp=2, seed=4))
    check_grads(lambda x: jnp.concatenate(recon(jnp.asarray(x))), (w,), order=1, modes=["fwd", "rev"])


@pytest.mark.parametrize("name", IDS)
def test_no_retracing(name):
    """No static configuration varies between calls: equal shapes trace once."""
    recon, _ = RECONS[name]

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(w):
        return recon(w)

    fj = jax.jit(f)
    for k in range(3):
        fj(jnp.asarray(_random(recon, n=5, seed=10 + k)))


INVALID = {
    "eno_order": (lambda: ENO(4), "ENO order"),
    "linear_order": (lambda: UpwindLinear(2), "UpwindLinear order"),
    "weno5js_eps": (lambda: WENO5JS(0.0), "eps must be > 0"),
    "weno5z_eps": (lambda: WENO5Z(-1.0, 1), "eps must be > 0"),
    "weno5z_q": (lambda: WENO5Z(1e-40, 0), "q must be >= 1"),
    "too_few_cells": (lambda: WENO5JS(1e-6)(jnp.zeros((6, 1))), "at least 2 halo"),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Section 2.3 rules: ENO order in (2, 3), UpwindLinear order in (1, 3, 5), WENO eps > 0, WENO-Z q >= 1."""
    build, msg = INVALID[rule]
    with pytest.raises(ValueError, match=msg):
        build()


def test_int_eps_coerced_and_eno_halo():
    """Static float configuration: int eps is coerced with float(); ENO.halo is set to its order."""
    assert isinstance(WENO5JS(1).eps, float)
    assert isinstance(WENO5Z(1, 2).eps, float)
    assert ENO(3).halo == 3


@pytest.mark.parametrize("halo", [1, 2, 3])
def test_check_padded_counts_interior_and_rejects_too_few(halo):
    """Padded layout of the face convention: n = m - 2 halo interior cells; m = 2 halo (no interior cell) raises."""
    for n in (1, 4):
        w = jnp.zeros((n + 2 * halo, 2))
        assert check_padded(w, halo) == n
    with pytest.raises(ValueError, match="2 halo"):
        check_padded(jnp.zeros((2 * halo, 2)), halo)


@pytest.mark.parametrize("halo", [1, 2, 3])
def test_cells_shifted_slice(halo):
    """Stencil primitive: entry j - (halo - 1) of cells(w, halo, k) is w[j + k] for every |k| <= halo - 1."""
    n = 5
    m = n + 2 * halo
    w = jnp.stack([jnp.arange(m, dtype=jnp.float64), 10.0 * jnp.arange(m, dtype=jnp.float64)], axis=-1)
    for k in range(-(halo - 1), halo):
        out = cells(w, halo, k)
        assert out.shape == (n + 2, 2)
        js = np.arange(halo - 1, halo + n + 1)
        assert np.array_equal(np.asarray(out), np.asarray(w)[js + k])
