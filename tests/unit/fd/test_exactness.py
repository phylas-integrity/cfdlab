"""P01-C06 polynomial exactness (Fornberg 1988, doi:10.1090/S0025-5718-1988-0935077-0; Lele 1992)."""

import hypothesis.strategies as st
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given

from cfdlab.fd.central import CentralDifference
from cfdlab.fd.compact import CompactDifference
from cfdlab.fd.upwind import UpwindDifference
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_roundoff, unit_roundoff

pytestmark = pytest.mark.unit

N = 16
H = 2.0 / N
# Truncation margin of contract section 10 (P01-C06): a degree-above-p monomial must err by more than
# TRUNCATION_MARGIN times the round-off bound, so the test cannot pass on round-off alone.
TRUNCATION_MARGIN = 1000.0
# Smallest non-zero |coefficient| generated. Hypothesis found that subnormal coefficients make the
# polynomial products underflow, which is a representation limit and not stencil round-off, so
# such values are excluded (zero itself is kept).
MIN_COEF = 1e-6
# Coefficients in [-1, 1], zero or at least MIN_COEF in magnitude.
_COEFF = st.floats(-1.0, 1.0).filter(lambda c: c == 0.0 or abs(c) >= MIN_COEF)


def _grid(halo):
    return UniformGrid(shape=(N,), lower=(-1.0,), upper=(1.0,), halo=halo)


def _nodes(halo):
    """Return padded cell centers on [-1, 1] (``halo`` ghost cells per side) and the interior ones."""
    x = -1.0 + (np.arange(N + 2 * halo) - halo + 0.5) * H
    return x, x[halo:-halo]


def _sum_abs(weights):
    return float(sum(abs(float(w)) for w in weights))


# Convention for every n_ops below: n_ops = stencil length (number of terms summed); the final
# division by h^d and the evaluation of the reference polynomial derivative are covered by C_ROUNDOFF = 10.
def _check_exact(stencil, deriv, degree_max, coeffs, d, n_ops, label):
    """Apply ``stencil`` to a sampled polynomial and assert round-off agreement with its exact derivative."""
    g = _grid(stencil.halo)
    x, xi = _nodes(stencil.halo)
    poly = np.polynomial.Polynomial(coeffs[: degree_max + 1])
    out = np.asarray(stencil.apply_padded(jnp.asarray(poly(x)), g))
    ref = poly.deriv(deriv)(xi)
    assert out.shape == (N,)
    scale = _sum_abs(stencil.weights) * float(np.max(np.abs(poly(x)))) / H**d
    assert_roundoff(
        float(np.max(np.abs(out - ref))),
        scale=scale,
        n_ops=n_ops,
        dtype="float64",
        label=label,
    )


@pytest.mark.parametrize("p", [2, 4, 6])
@given(coeffs=st.lists(_COEFF, min_size=7, max_size=7))
def test_central_first_derivative_exact(p, coeffs):
    """Taylor consistency (Fornberg 1988): the order-p central first derivative is exact for degree <= p."""
    s = CentralDifference(order=p, axis=0, derivative=1)
    # n_ops = stencil length; the /h^d scaling and the reference derivative are covered by C_ROUNDOFF = 10
    _check_exact(s, 1, p, coeffs, 1, p + 1, f"central1_p{p}")


@pytest.mark.parametrize("p", [2, 4, 6])
@given(coeffs=st.lists(_COEFF, min_size=8, max_size=8))
def test_central_second_derivative_exact(p, coeffs):
    """Symmetric second-derivative stencils gain one degree by symmetry: exact for degree <= p + 1."""
    s = CentralDifference(order=p, axis=0, derivative=2)
    # n_ops = stencil length; the /h^d scaling and the reference derivative are covered by C_ROUNDOFF = 10
    _check_exact(s, 2, p + 1, coeffs, 2, p + 1, f"central2_p{p}")


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("q", [1, 3])
@given(coeffs=st.lists(_COEFF, min_size=4, max_size=4))
def test_upwind_exact(q, direction, coeffs):
    """Taylor consistency: the order-q upwind-biased first derivative is exact for degree <= q, both directions."""
    s = UpwindDifference(order=q, axis=0, direction=direction)
    # n_ops = stencil length; the /h^d scaling and the reference derivative are covered by C_ROUNDOFF = 10
    _check_exact(s, 1, q, coeffs, 1, q + 1, f"upwind_q{q}d{direction:+d}")


@pytest.mark.parametrize("p", [4, 6])
@given(coeffs=st.lists(_COEFF, min_size=7, max_size=7))
def test_compact_relation_exact(p, coeffs):
    """Lele (1992) order conditions: relation_residual(f, f') with exact f' is round-off for degree <= p."""
    op = CompactDifference(order=p, axis=0)
    alpha = float(op.lhs[0])
    g = _grid(op.halo)
    x, _ = _nodes(op.halo)
    poly = np.polynomial.Polynomial(coeffs[: p + 1])
    f, df = poly(x), poly.deriv()(x)
    res = np.asarray(op.relation_residual(jnp.asarray(f), jnp.asarray(df), g))
    scale = (1 + 2 * alpha) * float(np.max(np.abs(df))) + _sum_abs(op.rhs_weights) * float(np.max(np.abs(f))) / H
    assert res.shape == (N,)
    # n_ops = 10 (compact residual: 5-term rhs plus 3-term lhs, scale carries both); /h covered by C_ROUNDOFF = 10
    assert_roundoff(float(np.max(np.abs(res))), scale=scale, n_ops=10, dtype="float64", label=f"compact_rel_p{p}")


def _above_p_case(kind, p):
    """Return (stencil-like object, degree k, derivative order d) for the fixed-monomial truncation test."""
    if kind == "central1":
        return CentralDifference(order=p, axis=0, derivative=1), p + 1, 1
    if kind == "central2":
        return CentralDifference(order=p, axis=0, derivative=2), p + 2, 2
    if kind in ("upwind+", "upwind-"):
        return UpwindDifference(order=p, axis=0, direction=1 if kind == "upwind+" else -1), p + 1, 1
    return CompactDifference(order=p, axis=0), p + 1, 1


_CASES = (
    [("central1", p) for p in (2, 4, 6)]
    + [("central2", p) for p in (2, 4, 6)]
    + [(k, q) for k in ("upwind+", "upwind-") for q in (1, 3)]
    + [("compact", p) for p in (4, 6)]
)


@pytest.mark.parametrize(("kind", "p"), _CASES, ids=[f"{k}-p{p}" for k, p in _CASES])
def test_degree_above_p_not_exact(kind, p):
    """Truncation (Taylor): the fixed first non-exact monomial errs by over TRUNCATION_MARGIN x the round-off bound."""
    s, k, d = _above_p_case(kind, p)
    g = _grid(s.halo)
    x, xi = _nodes(s.halo)
    f = x**k
    if kind == "compact":
        err = float(np.max(np.abs(np.asarray(s.relation_residual(jnp.asarray(f), jnp.asarray(k * x ** (k - 1)), g)))))
        weights = s.rhs_weights
    else:
        out = np.asarray(s.apply_padded(jnp.asarray(f), g))
        ref = np.prod([k - i for i in range(d)]) * xi ** (k - d)
        err = float(np.max(np.abs(out - ref)))
        weights = s.weights
    bound = unit_roundoff("float64") * _sum_abs(weights) * float(np.max(np.abs(f))) / H**d
    assert err > TRUNCATION_MARGIN * bound
