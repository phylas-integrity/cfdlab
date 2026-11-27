"""cfdlab.uq.pce: Hermite polynomial chaos on total-degree sets, sparse-grid projection (Phase 11 section 3.8)."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from numpy.polynomial import hermite_e

from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, assert_positive, assert_roundoff
from cfdlab.uq.pce import PolynomialChaos, fit_pce, hermite_basis, total_degree_indices
from cfdlab.uq.sparse_grids import QuadratureRule, gauss_hermite, smolyak_gauss_hermite

pytestmark = pytest.mark.unit

# Linear-Gaussian map y = A xi + b (d = 3, m = 2): E y = b, Cov y = A A^T.
A_LIN = np.asarray([[1.0, 0.5, -0.2], [0.0, 0.8, 0.3]])
B_LIN = np.asarray([0.3, -1.0])
# Quadratic form y = xi^T Q xi: E y = tr Q = 3.5, Var y = 2 tr Q^2 = 11.86 (contract P11-C06).
Q_QUAD = np.asarray([[1.0, 0.3, 0.0], [0.3, 2.0, -0.5], [0.0, -0.5, 0.5]])


def _linear(xi):
    return jnp.asarray(A_LIN, xi.dtype) @ xi + jnp.asarray(B_LIN, xi.dtype)


def _quadratic(xi):
    return jnp.atleast_1d(xi @ jnp.asarray(Q_QUAD, xi.dtype) @ xi)


def _abs_w(rule):
    return float(jnp.sum(jnp.abs(rule.weights)))


def _cast(rule, dtype):
    return QuadratureRule(points=rule.points.astype(dtype), weights=rule.weights.astype(dtype))


@pytest.mark.parametrize(("d", "p"), [(1, 0), (1, 4), (2, 3), (3, 2), (4, 3), (6, 2)])
def test_total_degree_count_and_order(d, p):
    """Total-degree set {a in N^d : |a| <= p} has binom(d + p, p) members; graded order, zero index first."""
    idx = total_degree_indices(d, p)
    assert len(idx) == math.comb(d + p, p)
    assert len(set(idx)) == len(idx)
    assert idx[0] == (0,) * d
    assert all(len(a) == d and min(a) >= 0 and sum(a) <= p for a in idx)
    degrees = [sum(a) for a in idx]
    assert degrees == sorted(degrees)
    for k in range(len(idx) - 1):
        if degrees[k] == degrees[k + 1]:
            assert idx[k] > idx[k + 1]


def test_total_degree_hand_values():
    """Hand set d = 2, p = 2 in graded order (descending lexicographic within a degree)."""
    assert total_degree_indices(2, 2) == ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
    assert total_degree_indices(1, 3) == ((0,), (1,), (2,), (3,))
    assert total_degree_indices(3, 0) == ((0, 0, 0),)


def test_hermite_basis_hand_values():
    """Orthonormal He_n / sqrt(n!) at x = 2: 1, 2, 3 / sqrt 2, 2 / sqrt 6; tensor product (1, 2) at (2, -1)."""
    xi = jnp.asarray([[2.0]])
    got = hermite_basis(xi, ((0,), (1,), (2,), (3,)))
    assert got.shape == (1, 4)
    assert_array_roundoff(
        got[0], [1.0, 2.0, 3.0 / math.sqrt(2.0), 2.0 / math.sqrt(6.0)], n_ops=12, dtype="float64", label="he1"
    )
    xy = jnp.asarray([[2.0, -1.0]])
    # psi_1(2) psi_2(-1) = 2 * (1 - 1) / sqrt 2 = 0; psi_2(2) psi_1(-1) = (3 / sqrt 2)(-1).
    got2 = hermite_basis(xy, ((1, 2), (2, 1), (0, 0)))
    assert_array_roundoff(got2[0], [0.0, -3.0 / math.sqrt(2.0), 1.0], n_ops=12, dtype="float64", label="he2")


@pytest.mark.parametrize("n_max", [1, 5, 10])
def test_hermite_basis_matches_numpy(n_max):
    """Three-term recurrence He_{n+1} = x He_n - n He_{n-1} equals numpy hermeval, divided by sqrt(n!)."""
    x = jnp.linspace(-3.0, 3.0, 13)
    got = np.asarray(hermite_basis(x[:, None], tuple((n,) for n in range(n_max + 1))))
    for n in range(n_max + 1):
        ref = hermite_e.hermeval(np.asarray(x), [0.0] * n + [1.0]) / math.sqrt(math.factorial(n))
        assert_array_roundoff(got[:, n], ref, n_ops=8 * (n + 1), dtype="float64", label=f"he_np_{n}")


@pytest.mark.parametrize(("d", "p"), [(1, 4), (2, 3), (3, 2)])
def test_orthonormality_under_gaussian(d, p):
    """E[Psi_a Psi_b] = delta_ab under N(0, I_d) (Wiener-Askey, Hermite member), by a rule exact to degree 2p."""
    rule = smolyak_gauss_hermite(d, p)
    idx = total_degree_indices(d, p)
    psi = hermite_basis(rule.points, idx)
    gram = (psi * rule.weights[:, None]).T @ psi
    scale = float(jnp.max(jnp.abs(rule.weights[:, None] * psi**2).sum(axis=0)))
    err = float(jnp.max(jnp.abs(gram - jnp.eye(len(idx)))))
    assert_roundoff(err, scale=scale, n_ops=8 * rule.weights.shape[0], dtype="float64", label=f"gram_{d}_{p}")


def test_fit_hand_values_1d():
    """x^2 = He_0 + sqrt 2 psi_2 (He_2 = x^2 - 1): coefficients (1, 0, sqrt 2), mean 1, variance E x^4 - 1 = 2."""
    pce = fit_pce(lambda x: x**2, gauss_hermite(3), 2)
    assert isinstance(pce, PolynomialChaos)
    assert pce.indices == ((0,), (1,), (2,))
    assert pce.coefficients.shape == (3, 1)
    assert_array_roundoff(pce.coefficients[:, 0], [1.0, 0.0, math.sqrt(2.0)], n_ops=40, dtype="float64", label="c1d")
    assert_array_roundoff(pce.mean(), [1.0], n_ops=40, dtype="float64", label="mean1d")
    assert_array_roundoff(pce.covariance(), [[2.0]], n_ops=40, dtype="float64", label="var1d")


@pytest.mark.parametrize(("p", "ell"), [(1, 1), (2, 1), (2, 2)], ids=["p1l1", "p2l1", "p2l2"])
def test_linear_gaussian_moments(p, ell):
    """Linear map y = A xi + b (degree r = 1): exact projection when 2 ell + 1 >= r + p; E y = b, Cov y = A A^T."""
    rule = smolyak_gauss_hermite(3, ell)
    pce = fit_pce(_linear, rule, p)
    n_q = rule.weights.shape[0]
    n_ops = n_q * (len(pce.indices) + 8)
    assert_array_roundoff(pce.mean(), B_LIN, n_ops=n_ops, dtype="float64", label=f"lin_mean_{p}_{ell}")
    assert_array_roundoff(pce.covariance(), A_LIN @ A_LIN.T, n_ops=n_ops, dtype="float64", label=f"lin_cov_{p}_{ell}")
    assert_array_roundoff(pce.coefficients[1:4], A_LIN.T, n_ops=n_ops, dtype="float64", label=f"lin_c1_{p}_{ell}")
    hi = float(jnp.max(jnp.abs(pce.coefficients[4:]))) if p >= 2 else 0.0
    ymax = float(jnp.max(jnp.abs(jax.vmap(_linear)(rule.points))))
    assert_roundoff(hi, scale=_abs_w(rule) * ymax, n_ops=n_ops, dtype="float64", label=f"lin_hi_{p}_{ell}")


def test_quadratic_moments_and_negative_control():
    """Quadratic form y = xi^T Q xi: E y = tr Q = 3.5, Var y = 2 tr Q^2 = 11.86 (p = 2, ell = 2).

    Negative control: with ell = 1 the degree-4 products are not integrated and the variance is 8.75.
    """
    assert_roundoff(abs(float(np.trace(Q_QUAD)) - 3.5), scale=3.5, n_ops=4, dtype="float64", label="trq")
    var_exact = 2.0 * float(np.trace(Q_QUAD @ Q_QUAD))
    assert_roundoff(abs(var_exact - 11.86), scale=11.86, n_ops=16, dtype="float64", label="trq2")
    rule = smolyak_gauss_hermite(3, 2)
    pce = fit_pce(_quadratic, rule, 2)
    n_ops = rule.weights.shape[0] * (len(pce.indices) + 16)
    assert_array_roundoff(pce.mean(), [3.5], n_ops=n_ops, dtype="float64", label="quad_mean")
    assert_array_roundoff(pce.covariance(), [[var_exact]], n_ops=n_ops, dtype="float64", label="quad_var")
    bad_rule = smolyak_gauss_hermite(3, 1)
    bad = fit_pce(_quadratic, bad_rule, 2)
    miss = abs(float(bad.covariance()[0, 0]) - var_exact)
    with pytest.raises(ToleranceError):
        assert_roundoff(miss, scale=var_exact, n_ops=n_ops, dtype="float64", label="quad_var_ell1")
    assert_positive([miss - 1.0], scale=1.0, label="quad_var_ell1_order_one")


def test_polynomial_reproduction():
    """A degree-3 polynomial in d = 2 is in the span: p = 3 and ell = 3 (2 ell + 1 = 7 >= r + p = 6) reproduce it."""

    def f(x):
        return jnp.stack([1.0 + x[0] ** 3 - 2.0 * x[0] * x[1] ** 2, x[1] ** 2 - 0.5 * x[0]])

    pce = fit_pce(f, smolyak_gauss_hermite(2, 3), 3)
    xi = jax.random.normal(jax.random.key(0), (17, 2))
    want = jax.vmap(f)(xi)
    got = pce(xi)
    assert got.shape == (17, 2)
    assert_array_roundoff(got, want, n_ops=400, dtype="float64", label="reproduce")


def test_p0_mean_only():
    """Degree p = 0 keeps only the constant: mean E f, covariance the zero matrix of shape (m, m)."""
    pce = fit_pce(_linear, smolyak_gauss_hermite(3, 1), 0)
    assert pce.indices == ((0, 0, 0),)
    assert_array_roundoff(pce.mean(), B_LIN, n_ops=40, dtype="float64", label="p0_mean")
    cov = pce.covariance()
    assert cov.shape == (2, 2)
    assert jnp.array_equal(cov, jnp.zeros((2, 2)))


def _theta_map(theta):
    """Return a nonlinear-in-theta, polynomial-in-xi model y(xi; theta) (degree 2 in xi, d = 2, m = 2)."""

    def f(x):
        return jnp.stack(
            [jnp.sin(theta[0]) * x[0] + theta[1] ** 2 * x[0] * x[1], jnp.exp(theta[0]) + theta[1] * x[1] ** 2]
        )

    return f


THETA = jnp.asarray([0.4, -0.7])
RULE22 = smolyak_gauss_hermite(2, 2)


def _fit_theta(theta):
    return fit_pce(_theta_map(theta), RULE22, 2)


def test_shapes_and_jit_equals_eager():
    """Shape contract (b, m) coefficients, (q, m) evaluations, (m,) mean, (m, m) covariance; jit equals eager."""
    pce = _fit_theta(THETA)
    assert pce.coefficients.shape == (6, 2)
    assert pce.mean().shape == (2,)
    assert pce.covariance().shape == (2, 2)
    jitted = jax.jit(lambda t: _fit_theta(t).coefficients)(THETA)
    assert_array_roundoff(jitted, pce.coefficients, n_ops=200, dtype="float64", label="jit_fit")
    xi = jax.random.normal(jax.random.key(1), (5, 2))
    assert pce(xi).shape == (5, 2)
    assert_array_roundoff(
        eqx.filter_jit(lambda m, x: m(x))(pce, xi), pce(xi), n_ops=200, dtype="float64", label="jit_call"
    )


def test_vmap_fit_and_call():
    """Vmap over theta of fit_pce and over xi batches of evaluation and basis equals the stacked loop."""
    thetas = jnp.stack([THETA, 2.0 * THETA, -THETA])
    fit = jax.jit(lambda t: _fit_theta(t).coefficients)
    vm = jax.vmap(fit)(thetas)
    assert vm.shape == (3, 6, 2)
    assert_array_roundoff(vm, jnp.stack([fit(t) for t in thetas]), n_ops=200, dtype="float64", label="vmap_fit")
    pce = _fit_theta(THETA)
    call = eqx.filter_jit(lambda m, x: m(x))
    xis = jax.random.normal(jax.random.key(2), (4, 5, 2))
    vc = jax.vmap(pce)(xis)
    assert vc.shape == (4, 5, 2)
    assert_array_roundoff(vc, jnp.stack([call(pce, x) for x in xis]), n_ops=200, dtype="float64", label="vmap_call")
    vb = jax.vmap(lambda x: hermite_basis(x, pce.indices))(xis)
    assert vb.shape == (4, 5, 6)


def test_float32_stays_float32():
    """A float32 rule and float32 model give float32 coefficients, evaluations, mean, covariance and basis."""
    rule = _cast(smolyak_gauss_hermite(3, 1), jnp.float32)
    pce = fit_pce(_linear, rule, 1)
    xi = jnp.zeros((2, 3), jnp.float32)
    assert pce.coefficients.dtype == jnp.float32
    assert pce(xi).dtype == jnp.float32
    assert pce.mean().dtype == jnp.float32
    assert pce.covariance().dtype == jnp.float32
    assert hermite_basis(xi, pce.indices).dtype == jnp.float32
    assert_array_roundoff(pce.mean(), B_LIN, n_ops=40, dtype="float32", label="f32_mean")


def test_check_grads_fit():
    """fit_pce is linear in the f values: forward and reverse derivatives in theta pass check_grads (orders 1, 2)."""
    check_grads(jax.jit(lambda t: _fit_theta(t).coefficients), (THETA,), order=2, modes=("fwd", "rev"))
    check_grads(jax.jit(lambda t: _fit_theta(t).covariance()), (THETA,), order=1, modes=("fwd", "rev"))


def test_check_grads_call():
    """PolynomialChaos.__call__ is polynomial in xi (orders 1, 2) and linear in the coefficients: check_grads."""
    pce = _fit_theta(THETA)
    xi = jax.random.normal(jax.random.key(3), (4, 2))
    check_grads(eqx.filter_jit(pce), (xi,), order=2, modes=("fwd", "rev"))
    call_c = jax.jit(lambda c: PolynomialChaos(indices=pce.indices, coefficients=c)(xi))
    check_grads(call_c, (pce.coefficients,), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """A jitted fit and a jitted evaluation trace once over repeated calls of equal shape (assert_max_traces)."""

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(t):
        return _fit_theta(t).covariance()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def call(m, x):
        return m(x)

    pce = _fit_theta(THETA)
    for k in range(3):
        run(THETA + k)
        call(pce, jnp.full((3, 2), float(k)))


def test_int_config_accepted():
    """All configuration is int (d, p); integer calls are deterministic: two builds agree bitwise."""
    assert total_degree_indices(4, 3) == total_degree_indices(4, 3)
    a = fit_pce(_linear, smolyak_gauss_hermite(3, 1), 1)
    b = fit_pce(_linear, smolyak_gauss_hermite(3, 1), 1)
    assert a.indices == b.indices
    assert jnp.array_equal(a.coefficients, b.coefficients)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: total_degree_indices(0, 2), "d"),
        (lambda: total_degree_indices(2, -1), "p"),
        (lambda: fit_pce(_linear, smolyak_gauss_hermite(3, 1), -1), "p"),
        (lambda: fit_pce(_linear, smolyak_gauss_hermite(3, 1), 1)(jnp.zeros((2, 2))), "dimension"),
        (lambda: hermite_basis(jnp.zeros((2, 3)), ((0, 0), (1, 0))), "dimension"),
    ],
    ids=["d", "p", "fit_p", "call_dimension", "basis_dimension"],
)
def test_invalid_config_raises(call, match):
    """ValueError rules of section 3.8: d >= 1, p >= 0, rule (or xi) dimension equal to the index dimension."""
    with pytest.raises(ValueError, match=match):
        call()
