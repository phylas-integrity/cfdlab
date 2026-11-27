"""cfdlab.fem.quadrature: Golub-Welsch Gauss-Jacobi, Gauss-Legendre, conical triangle and tensor rules (P07-C01)."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.special as sps
import sympy as sp

from cfdlab.fem.quadrature import QuadratureRule, gauss_jacobi, gauss_legendre, quadrilateral_rule, triangle_rule
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

GL_NS = [1, 2, 3, 4, 5, 8, 12]
TRI_NS = [1, 2, 3, 4, 5, 6, 8, 10]
QUAD_NS = [1, 2, 3, 4, 6]


def _np(rule):
    return np.asarray(rule.points, dtype=np.float64), np.asarray(rule.weights, dtype=np.float64)


@pytest.mark.parametrize("n", GL_NS)
def test_gauss_legendre_exact(n):
    """Gauss-Legendre with n points is exact for x^m, m <= 2n - 1 (Golub and Welsch 1969): int x^m = 2/(m+1), even m."""
    x, w = _np(gauss_legendre(n))
    x = x[:, 0]
    for m in range(2 * n):
        exact = 0.0 if m % 2 else 2.0 / (m + 1)
        q = float(w @ x**m)
        scale = float(np.sum(w * np.abs(x) ** m))
        assert_roundoff(abs(q - exact), scale=scale, n_ops=n, dtype="float64", label=f"gl_n{n}_m{m}")


def _monic_legendre_norm(n):
    """E_n = int_{-1}^{1} pi_n(x)^2 dx for the monic Legendre polynomial pi_n, computed exactly with SymPy."""
    x = sp.Symbol("x")
    p = sp.legendre(n, x)
    pi_n = sp.expand(p / sp.Poly(p, x).LC())
    e_n = sp.integrate(pi_n**2, (x, -1, 1))
    closed = sp.Integer(2) ** (2 * n + 1) * sp.factorial(n) ** 4 / ((2 * n + 1) * sp.factorial(2 * n) ** 2)
    assert sp.simplify(e_n - closed) == 0
    return float(e_n)


@pytest.mark.parametrize("n", GL_NS)
def test_gauss_legendre_fails_at_2n(n):
    """Gauss remainder: int x^{2n} - Q(x^{2n}) = int pi_n^2 (monic Legendre), since Q annihilates pi_n^2."""
    x, w = _np(gauss_legendre(n))
    x = x[:, 0]
    defect = 2.0 / (2 * n + 1) - float(w @ x ** (2 * n))
    e_n = _monic_legendre_norm(n)
    assert_roundoff(abs(defect - e_n), scale=2.0, n_ops=n, dtype="float64", label=f"gl_remainder_n{n}")
    with pytest.raises(ToleranceError):
        assert_roundoff(defect, scale=2.0, n_ops=n, dtype="float64", label=f"gl_fails_n{n}")


@pytest.mark.parametrize("n", TRI_NS)
def test_triangle_rule_exact(n):
    """Conical product rule (Stroud; Duffy 1982) is exact to degree 2n - 1: int_T xi^a eta^b = a! b! / (a + b + 2)!."""
    pts, w = _np(triangle_rule(n))
    for a in range(2 * n):
        for b in range(2 * n - a):
            f = pts[:, 0] ** a * pts[:, 1] ** b
            exact = math.factorial(a) * math.factorial(b) / math.factorial(a + b + 2)
            scale = float(np.sum(w * np.abs(f)))
            err = abs(float(w @ f) - exact)
            assert_roundoff(err, scale=scale, n_ops=n * n, dtype="float64", label=f"tri_{n}_{a}_{b}")


@pytest.mark.parametrize("n", TRI_NS)
def test_triangle_rule_fails_at_2n(n):
    """The v-factor v^{2n} of eta^{2n} exceeds Gauss-Legendre degree 2n - 1, so degree 2n fails; w > 0, sum 1/2."""
    pts, w = _np(triangle_rule(n))
    f = pts[:, 1] ** (2 * n)
    exact = 1.0 / ((2 * n + 1) * (2 * n + 2))
    with pytest.raises(ToleranceError):
        assert_roundoff(
            abs(float(w @ f) - exact),
            scale=float(np.sum(w * np.abs(f))),
            n_ops=n * n,
            dtype="float64",
            label=f"tri_fails_n{n}",
        )
    assert np.all(w > 0.0)
    assert_roundoff(abs(float(np.sum(w)) - 0.5), scale=0.5, n_ops=n * n, dtype="float64", label=f"tri_wsum_n{n}")
    assert np.all(pts >= 0.0)
    assert np.all(pts[:, 0] + pts[:, 1] <= 1.0)


@pytest.mark.parametrize("n", QUAD_NS)
def test_quadrilateral_rule_exact(n):
    """Tensor Gauss-Legendre is exact for x^a y^b, a, b <= 2n - 1, and fails for x^{2n} (Gauss remainder)."""
    pts, w = _np(quadrilateral_rule(n))

    def mono(k):
        return 0.0 if k % 2 else 2.0 / (k + 1)

    for a in range(2 * n):
        for b in range(2 * n):
            f = pts[:, 0] ** a * pts[:, 1] ** b
            scale = float(np.sum(w * np.abs(f)))
            err = abs(float(w @ f) - mono(a) * mono(b))
            assert_roundoff(err, scale=scale, n_ops=n * n, dtype="float64", label=f"quad_{n}_{a}_{b}")
    f = pts[:, 0] ** (2 * n)
    with pytest.raises(ToleranceError):
        assert_roundoff(
            abs(float(w @ f) - 2.0 * mono(2 * n)),
            scale=float(np.sum(w * np.abs(f))),
            n_ops=n * n,
            dtype="float64",
            label=f"quad_fails_n{n}",
        )


def test_hand_values():
    """Hand values of GL(1), GL(2), GJ(1, a, b), triangle_rule(1) and quadrilateral_rule(1).

    GL(1) = {0; 2}, GL(2) = {-+1/sqrt 3; 1, 1}; GJ(1, a, b) node (b - a)/(a + b + 2), weight mu_0;
    triangle_rule(1) is the centroid (1/3, 1/3) with weight 1/2; quadrilateral_rule(1) the origin with weight 4.
    """
    x1, w1 = _np(gauss_legendre(1))
    assert np.array_equal(x1, [[0.0]])
    assert_array_roundoff(w1, [2.0], n_ops=2, dtype="float64", label="gl1_w")
    x2, w2 = _np(gauss_legendre(2))
    r3 = 1.0 / math.sqrt(3.0)
    assert_array_roundoff(x2[:, 0], [-r3, r3], n_ops=8, dtype="float64", label="gl2_x")
    assert_array_roundoff(w2, [1.0, 1.0], n_ops=8, dtype="float64", label="gl2_w")
    xj, wj = gauss_jacobi(1, 1.0, 0.5)
    mu0 = 2.0**2.5 * math.gamma(2.0) * math.gamma(1.5) / math.gamma(3.5)
    assert_array_roundoff(xj, [(0.5 - 1.0) / 3.5], n_ops=4, dtype="float64", label="gj1_x")
    assert_array_roundoff(wj, [mu0], n_ops=8, dtype="float64", label="gj1_w")
    pt, wt = _np(triangle_rule(1))
    assert_array_roundoff(pt, [[1 / 3, 1 / 3]], n_ops=4, dtype="float64", label="tri1_x")
    assert_array_roundoff(wt, [0.5], n_ops=4, dtype="float64", label="tri1_w")
    pq, wq = _np(quadrilateral_rule(1))
    assert np.array_equal(pq, [[0.0, 0.0]])
    assert_array_roundoff(wq, [4.0], n_ops=4, dtype="float64", label="quad1_w")


@pytest.mark.parametrize(("alpha", "beta"), [(0.0, 0.0), (1.0, 0.0), (0.5, 2.0), (-0.5, -0.5), (-0.7, 0.3)])
@pytest.mark.parametrize("n", [1, 2, 5, 9])
def test_gauss_jacobi_matches_scipy(n, alpha, beta):
    """Golub-Welsch nodes and weights agree with scipy.special.roots_jacobi for the weight (1 - x)^a (1 + x)^b."""
    x, w = gauss_jacobi(n, alpha, beta)
    xs, ws = sps.roots_jacobi(n, alpha, beta)
    assert x.shape == (n,)
    assert w.shape == (n,)
    assert np.all(np.diff(np.asarray(x)) > 0.0)
    assert_array_roundoff(x, xs, n_ops=8 * n, dtype="float64", label=f"gj_x_{n}_{alpha}_{beta}")
    assert_array_roundoff(w, ws, n_ops=8 * n, dtype="float64", label=f"gj_w_{n}_{alpha}_{beta}")
    exact = float(sps.beta(alpha + 1, beta + 1) * 2 ** (alpha + beta + 1))
    assert_roundoff(abs(float(jnp.sum(w)) - exact), scale=exact, n_ops=n, dtype="float64", label=f"gj_mu0_{n}")


def test_shapes_dtypes_and_degree():
    """Shape contract: points (q, dim), weights (q,); degree 2n - 1; default float dtype (float64 under x64)."""
    for n in (1, 3, 4):
        gl, tri, quad = gauss_legendre(n), triangle_rule(n), quadrilateral_rule(n)
        assert isinstance(gl, QuadratureRule)
        assert gl.points.shape == (n, 1)
        assert gl.weights.shape == (n,)
        assert tri.points.shape == (n * n, 2)
        assert tri.weights.shape == (n * n,)
        assert quad.points.shape == (n * n, 2)
        assert quad.weights.shape == (n * n,)
        assert gl.degree == tri.degree == quad.degree == 2 * n - 1
        for r in (gl, tri, quad):
            assert r.points.dtype == jnp.float64
            assert r.weights.dtype == jnp.float64
    x, w = gauss_jacobi(3, 1, 0)
    assert x.dtype == jnp.float64
    assert w.dtype == jnp.float64


def test_int_config_accepted():
    """Exponents alpha, beta are float | int: integer exponents give the same rule as float ones (stored as float)."""
    xi, wi = gauss_jacobi(4, 1, 0)
    xf, wf = gauss_jacobi(4, 1.0, 0.0)
    assert jnp.array_equal(xi, xf)
    assert jnp.array_equal(wi, wf)


def test_float32_rule_use_jit_and_vmap():
    """Jitted integration equals eager (rule as jit argument); float32 integrands stay float32; vmap over integrands."""
    rule = triangle_rule(3)

    def integrate(r, c):
        return jnp.sum(r.weights.astype(c.dtype) * (c[0] + c[1] * r.points[:, 0].astype(c.dtype) ** 2))

    c = jnp.asarray([0.3, 1.7])
    eager = integrate(rule, c)
    jitted = jax.jit(integrate)(rule, c)
    assert_array_roundoff(jitted, eager, n_ops=9, dtype="float64", label="quad_jit")
    assert integrate(rule, c.astype(jnp.float32)).dtype == jnp.float32
    cs = jnp.stack([c, 2 * c, -c])
    vm = jax.vmap(lambda cc: integrate(rule, cc))(cs)
    assert vm.shape == (3,)
    assert_array_roundoff(vm, jnp.stack([integrate(rule, cc) for cc in cs]), n_ops=9, dtype="float64", label="q_vmap")
    exact = 0.3 * 0.5 + 1.7 * 2.0 / 24.0
    assert_roundoff(abs(float(eager) - exact), scale=1.0, n_ops=9, dtype="float64", label="quad_hand")


def test_no_retrace():
    """A jitted integration with equal rule shapes traces once (eqx.debug.assert_max_traces)."""

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(r):
        return jnp.sum(r.weights * r.points[:, 0])

    for _ in range(3):
        run(quadrilateral_rule(3))


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: gauss_jacobi(0), "n"),
        (lambda: gauss_jacobi(2, -1.0, 0.0), "alpha"),
        (lambda: gauss_jacobi(2, 0.0, -1.5), "beta"),
        (lambda: gauss_legendre(0), "n"),
        (lambda: triangle_rule(0), "n"),
        (lambda: quadrilateral_rule(-2), "n"),
    ],
    ids=["jacobi_n0", "jacobi_alpha", "jacobi_beta", "legendre_n0", "triangle_n0", "quad_negative"],
)
def test_invalid_config_raises(call, match):
    """ValueError rules of section 2.2: n >= 1; alpha > -1 and beta > -1 (integrable Jacobi weight)."""
    with pytest.raises(ValueError, match=match):
        call()
