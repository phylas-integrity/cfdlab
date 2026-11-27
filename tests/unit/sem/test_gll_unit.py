"""cfdlab.sem.gll: Legendre recurrence, Gauss-Lobatto-Legendre nodes, weights and differentiation matrix."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpy.polynomial.legendre as npl
import pytest
from jax.test_util import check_grads

from cfdlab.sem.gll import gll_differentiation_matrix, gll_nodes_weights, legendre
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

PS = [1, 2, 3, 4, 8, 16, 32, 64]


@pytest.mark.parametrize("p", PS)
def test_gll_weights_sum(p):
    """GLL quadrature integrates the constant exactly: sum_i w_i = 2 (Canuto et al. 2006, section 2.2.3)."""
    _, w = gll_nodes_weights(p)
    assert_roundoff(float(jnp.sum(w)) - 2.0, scale=2.0, n_ops=p + 1, dtype="float64", label=f"gll_wsum_p{p}")


@pytest.mark.parametrize("p", PS)
def test_gll_weights_positive(p):
    """GLL weights are positive and symmetric, nodes antisymmetric with exact endpoints -1 and 1 (bitwise)."""
    x, w = gll_nodes_weights(p)
    x, w = np.asarray(x), np.asarray(w)
    assert x.shape == (p + 1,)
    assert w.shape == (p + 1,)
    assert np.all(w > 0.0)
    assert x[0] == -1.0
    assert x[-1] == 1.0
    assert np.all(np.diff(x) > 0.0)
    assert np.array_equal(x, -x[::-1])
    assert np.array_equal(w, w[::-1])


@pytest.mark.parametrize("p", [2, 3, 4, 8, 16])
def test_interior_nodes_are_roots_of_legendre_derivative(p):
    """Interior GLL nodes are the zeros of P_p' (Deville, Fischer and Mund 2002, section 2.4); NumPy legder."""
    x, _ = gll_nodes_weights(p)
    xi = np.asarray(x)[1:-1]
    dp = npl.legder(np.eye(p + 1)[p])
    resid = np.max(np.abs(npl.legval(xi, dp)))
    scale = float(np.sum(np.abs(dp)))
    assert_roundoff(resid, scale=scale, n_ops=4 * (p + 1), dtype="float64", label=f"gll_roots_p{p}")


@pytest.mark.parametrize("p", [1, 2, 4, 8])
def test_quadrature_exact_to_degree_2p_minus_1(p):
    """GLL quadrature with p + 1 points is exact for x^k, k <= 2p - 1: int_{-1}^{1} x^k = 2/(k+1) for even k, else 0."""
    x, w = gll_nodes_weights(p)
    x, w = np.asarray(x), np.asarray(w)
    for k in range(2 * p):
        exact = 0.0 if k % 2 else 2.0 / (k + 1)
        assert_roundoff(float(w @ x**k) - exact, scale=2.0, n_ops=p + 1, dtype="float64", label=f"gll_exact_p{p}_k{k}")


def test_hand_values():
    """Hand values. p = 1: nodes (-1, 1), weights (1, 1); p = 2: nodes (-1, 0, 1), weights (1/3, 4/3, 1/3) (Simpson)."""
    x1, w1 = gll_nodes_weights(1)
    assert np.array_equal(np.asarray(x1), [-1.0, 1.0])
    assert_array_roundoff(w1, [1.0, 1.0], n_ops=2, dtype="float64", label="gll_w_p1")
    x2, w2 = gll_nodes_weights(2)
    assert_array_roundoff(x2, [-1.0, 0.0, 1.0], n_ops=2, dtype="float64", label="gll_x_p2")
    assert_array_roundoff(w2, [1 / 3, 4 / 3, 1 / 3], n_ops=3, dtype="float64", label="gll_w_p2")
    d1 = gll_differentiation_matrix(1)
    assert_array_roundoff(d1, [[-0.5, 0.5], [-0.5, 0.5]], n_ops=2, dtype="float64", label="gll_D_p1")
    d2 = gll_differentiation_matrix(2)
    expected = [[-1.5, 2.0, -0.5], [-0.5, 0.0, 0.5], [0.5, -2.0, 1.5]]
    assert_array_roundoff(d2, expected, n_ops=4, dtype="float64", label="gll_D_p2")


@pytest.mark.parametrize("p", [1, 2, 3, 5, 8, 16])
def test_differentiation_exact_on_polynomials(p):
    """The GLL collocation derivative is exact on polynomials of degree <= p (Lagrange interpolation identity)."""
    x, _ = gll_nodes_weights(p)
    d = np.asarray(gll_differentiation_matrix(p))
    x = np.asarray(x)
    assert d.shape == (p + 1, p + 1)
    for k in range(p + 1):
        exact = k * x ** max(k - 1, 0)
        assert_roundoff(
            float(np.max(np.abs(d @ x**k - exact))),
            scale=float(np.max(np.abs(d) @ np.abs(x**k))),
            n_ops=4 * (p + 1),
            dtype="float64",
            label=f"gll_D_exact_p{p}_k{k}",
        )


def test_legendre_hand_values_and_numpy():
    """Bonnet three-term recurrence: P_0 = 1, P_1 = x, P_2 = (3x^2 - 1)/2, P_3 = (5x^3 - 3x)/2; P_p(1) = 1."""
    x = jnp.linspace(-1.0, 1.0, 11)
    xn = np.asarray(x)
    assert jnp.array_equal(legendre(0, x), jnp.ones(11))
    assert jnp.array_equal(legendre(1, x), x)
    assert_array_roundoff(legendre(2, x), (3 * xn**2 - 1) / 2, n_ops=6, dtype="float64", label="P2")
    assert_array_roundoff(legendre(3, x), (5 * xn**3 - 3 * xn) / 2, n_ops=9, dtype="float64", label="P3")
    for p in (5, 12, 30):
        assert_array_roundoff(
            legendre(p, x), npl.legval(xn, np.eye(p + 1)[p]), n_ops=4 * p, dtype="float64", label=f"P{p}_numpy"
        )
        assert float(legendre(p, jnp.ones(1))[0]) == 1.0


def test_legendre_dtype_jit_vmap_grads():
    """float32 stays float32; jit equals eager; vmap equals batch; d/dx P_p passes check_grads fwd and rev."""
    x = jnp.asarray(np.random.default_rng(0).uniform(-1.0, 1.0, (4, 7)))
    assert legendre(6, x[0].astype(jnp.float32)).dtype == jnp.float32
    assert legendre(6, x[0]).dtype == jnp.float64
    jitted = jax.jit(lambda v: legendre(6, v))(x[0])
    assert_array_roundoff(jitted, legendre(6, x[0]), n_ops=24, dtype="float64", label="legendre_jit")
    vm = jax.vmap(lambda v: legendre(6, v))(x)
    assert vm.shape == (4, 7)
    assert_array_roundoff(vm, jnp.stack([legendre(6, r) for r in x]), n_ops=24, dtype="float64", label="leg_vmap")
    check_grads(jax.jit(lambda v: legendre(5, v)), (x[0],), order=2, modes=["fwd", "rev"])
    assert gll_nodes_weights(4)[0].dtype == jnp.float64
    assert gll_differentiation_matrix(4).dtype == jnp.float64


def test_no_retrace():
    """Repeated jitted legendre calls with equal shapes trace once (eqx.debug.assert_max_traces)."""

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(v):
        return legendre(7, v)

    for seed in range(3):
        run(jnp.asarray(np.random.default_rng(seed).uniform(-1.0, 1.0, 5)))


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: gll_nodes_weights(0), "p"),
        (lambda: gll_differentiation_matrix(0), "p"),
        (lambda: legendre(-1, jnp.zeros(3)), "p"),
    ],
    ids=["nodes_p0", "matrix_p0", "legendre_negative"],
)
def test_invalid_config_raises(call, match):
    """ValueError rules of section 2.2: p >= 1 for the GLL rule and matrix; p >= 0 for the Legendre recurrence."""
    with pytest.raises(ValueError, match=match):
        call()
