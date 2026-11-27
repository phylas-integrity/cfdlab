"""Unit tests of the slope limiters (Sweby 1984 doi:10.1137/0721062; van Leer 1974, 1977; Roe 1986)."""

import equinox as eqx
import hypothesis.strategies as st
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from jax.test_util import check_grads

from cfdlab.fv.reconstruction.limiters import MC, AbstractLimiter, Minmod, Superbee, VanLeer
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

LIMITERS = {"minmod": Minmod(), "vanleer": VanLeer(), "superbee": Superbee(), "mc": MC()}
IDS = list(LIMITERS)
# XLA on CPU flushes subnormal floats to zero, so differences below 1e-300 (where a halved difference could be
# subnormal) are excluded; zero itself stays in the strategy.
DIFF = st.floats(-10.0, 10.0, allow_nan=False, allow_infinity=False, width=64).filter(
    lambda v: v == 0.0 or abs(v) >= 1e-300
)
NONZERO = DIFF.filter(lambda v: abs(v) > 1e-6)

# phi at r = -1, 0, 1/4, 1/2, 1, 3/2, 2, 3, 10 by hand from the Sweby forms of section 4.1.
R_POINTS = np.array([-1.0, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 10.0])
PHI_HAND = {
    "minmod": [0.0, 0.0, 0.25, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0],
    "vanleer": [0.0, 0.0, 0.4, 2.0 / 3.0, 1.0, 1.2, 4.0 / 3.0, 1.5, 20.0 / 11.0],
    "superbee": [0.0, 0.0, 0.5, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0],
    "mc": [0.0, 0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.0],
}


@pytest.mark.parametrize("name", IDS)
def test_phi_hand_values(name):
    """Sweby (1984) forms: minmod max(0, min(1, r)), van Leer (r + |r|)/(1 + |r|), superbee, MC by hand."""
    lim = LIMITERS[name]
    assert isinstance(lim, AbstractLimiter)
    out = lim.phi(jnp.asarray(R_POINTS))
    assert_array_roundoff(out, np.array(PHI_HAND[name]), n_ops=4, dtype="float64", label=f"{name} phi hand")


@pytest.mark.parametrize("name", IDS)
def test_slope_hand_values(name):
    """Division-free slopes (section 4.1) at (a, b) = (1, 2), (2, 1), (-1, -3), (1, -1), (0, 1) by hand."""
    lim = LIMITERS[name]
    a = jnp.array([1.0, 2.0, -1.0, 1.0, 0.0])
    b = jnp.array([2.0, 1.0, -3.0, -1.0, 1.0])
    hand = {
        "minmod": [1.0, 1.0, -1.0, 0.0, 0.0],
        "vanleer": [4.0 / 3.0, 4.0 / 3.0, -1.5, 0.0, 0.0],
        "superbee": [2.0, 2.0, -2.0, 0.0, 0.0],
        "mc": [1.5, 1.5, -2.0, 0.0, 0.0],
    }[name]
    assert_array_roundoff(lim.slope(a, b), np.array(hand), n_ops=8, dtype="float64", label=f"{name} slope hand")


@pytest.mark.parametrize("name", IDS)
@given(a=NONZERO, b=DIFF)
def test_slope_matches_phi(name, a, b):
    """Sweby form and slope form agree: slope(a, b) = phi(b/a) a for a != 0 (scale |a| + |b|, n_ops 8)."""
    lim = LIMITERS[name]
    s = float(lim.slope(jnp.array(a), jnp.array(b)))
    ref = float(lim.phi(jnp.array(b / a))) * a
    assert_roundoff(s - ref, scale=abs(a) + abs(b), n_ops=8, dtype="float64", label=f"{name} slope=phi a")


@pytest.mark.parametrize("name", IDS)
@given(a=DIFF, b=DIFF)
def test_slope_tvd_region_and_symmetry(name, a, b):
    """Sweby TVD region in slope form: zero unless a b > 0, same sign, |slope| <= 2 min(|a|, |b|); symmetric in a, b."""
    lim = LIMITERS[name]
    s = float(lim.slope(jnp.array(a), jnp.array(b)))
    if np.sign(a) * np.sign(b) <= 0.0:  # signs, not the product, which underflows for tiny a, b
        assert s == 0.0
    else:
        assert s * a >= 0.0
        excess = max(abs(s) - 2.0 * min(abs(a), abs(b)), 0.0)
        assert_roundoff(excess, scale=abs(a) + abs(b), n_ops=8, dtype="float64", label=f"{name} tvd region")
        below = max(min(abs(a), abs(b)) - abs(s), 0.0)  # every limiter lies above minmod (second-order region)
        assert_roundoff(below, scale=abs(a) + abs(b), n_ops=8, dtype="float64", label=f"{name} above minmod")
    swapped = float(lim.slope(jnp.array(b), jnp.array(a)))
    assert_roundoff(s - swapped, scale=abs(a) + abs(b), n_ops=8, dtype="float64", label=f"{name} symmetric")


@pytest.mark.parametrize("name", IDS)
def test_phi_of_one_is_one(name):
    """Second-order consistency: phi(1) = 1, so slope(a, a) = a on linear data."""
    lim = LIMITERS[name]
    assert_roundoff(float(lim.phi(jnp.array(1.0))) - 1.0, scale=1.0, n_ops=4, dtype="float64", label=f"{name} phi1")
    s = float(lim.slope(jnp.array(0.3), jnp.array(0.3)))
    assert_roundoff(s - 0.3, scale=0.6, n_ops=8, dtype="float64", label=f"{name} slope(a, a)")


@pytest.mark.parametrize("name", IDS)
def test_reverse_cotangents_finite_at_zero_product(name):
    """Double-where pattern: reverse-mode gradients of slope are finite at a b = 0 and at a = b = 0."""
    lim = LIMITERS[name]
    grad = jax.grad(lim.slope, argnums=(0, 1))
    for a, b in ((0.0, 1.0), (1.0, 0.0), (0.0, 0.0), (1.0, -1.0)):
        ga, gb = grad(jnp.array(a), jnp.array(b))
        assert np.isfinite(float(ga))
        assert np.isfinite(float(gb))
    gphi = jax.grad(lim.phi)(jnp.array(-1.0))
    assert np.isfinite(float(gphi))


@pytest.mark.parametrize("name", IDS)
def test_check_grads_generic(name):
    """Piecewise smooth: check_grads (fwd and rev, order 1) at generic points away from every kink."""
    lim = LIMITERS[name]
    a = jnp.array([0.7, -0.4, 1.3, 0.2])
    b = jnp.array([1.9, -1.1, 0.29, 0.13])  # r = b/a = 2.71, 2.75, 0.223, 0.65: no kink nearby
    check_grads(lambda x, y: lim.slope(jnp.asarray(x), jnp.asarray(y)), (a, b), order=1, modes=["fwd", "rev"])
    check_grads(lambda r: lim.phi(jnp.asarray(r)), (b / a,), order=1, modes=["fwd", "rev"])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", IDS)
def test_dtype_jit_vmap(name, dtype):
    """Contract: dtype preserved, jit equals eager, shapes broadcast, vmap over a batch axis equals the loop."""
    lim = LIMITERS[name]
    dname = str(np.dtype(dtype))
    a = jnp.array([[0.5, -1.0, 2.0], [1.0, 0.0, -0.3]], dtype=dtype)
    b = jnp.array([[1.5, -0.5, -2.0], [0.25, 1.0, -0.9]], dtype=dtype)
    eager = lim.slope(a, b)
    jitted = eqx.filter_jit(lim.slope)(a, b)
    assert eager.shape == a.shape
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert lim.phi(a).dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=8, dtype=dname, label=f"{name} jit")
    vm = jax.vmap(lim.slope)(a, b)
    loop = jnp.stack([lim.slope(x, y) for x, y in zip(a, b, strict=True)])
    assert_array_roundoff(vm, loop, n_ops=8, dtype=dname, label=f"{name} vmap")


@pytest.mark.parametrize("name", IDS)
def test_no_retracing(name):
    """No static configuration varies between calls: equal shapes trace once."""
    lim = LIMITERS[name]

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(a, b):
        return lim.slope(a, b) + lim.phi(a)

    fj = jax.jit(f)
    for k in range(3):
        fj(jnp.arange(4.0) + k, jnp.ones(4))


def test_limiters_are_distinct_and_fieldless():
    """Each limiter is a final, field-free module; equal instances compare equal."""
    for lim in LIMITERS.values():
        assert type(lim)() == lim
        assert jax.tree.leaves(lim) == []
