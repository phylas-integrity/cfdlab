"""cfdlab.uq.sparse_grids: Golub-Welsch probabilists' Gauss-Hermite and Smolyak sparse grids (Phase 11 section 3.7)."""

import itertools
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial import hermite_e

from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, assert_positive, assert_roundoff
from cfdlab.uq.sparse_grids import QuadratureRule, gauss_hermite, smolyak_gauss_hermite

pytestmark = pytest.mark.unit

GH_MS = [1, 2, 3, 4, 5, 8, 12]
# Contract section 3.7, measured for d = 3: (ell, points, sum |w|).
D3_TABLE = [(0, 1, 1.0), (1, 7, 5.0), (2, 25, 13.0)]


def _np(rule):
    return np.asarray(rule.points, dtype=np.float64), np.asarray(rule.weights, dtype=np.float64)


def _dfact(k):
    """Double factorial k!! with (-1)!! = 1."""
    return math.prod(range(k, 0, -2)) if k > 0 else 1


def _gauss_moment(alpha):
    """E prod xi_j^a_j for xi ~ N(0, I): prod (a_j - 1)!! for even a_j, 0 if any a_j is odd."""
    return float(math.prod(0 if a % 2 else _dfact(a - 1) for a in alpha))


def _multi_indices(d, degree):
    return [a for a in itertools.product(range(degree + 1), repeat=d) if sum(a) == degree]


def _monomial_defects(rule, degree):
    """Per monomial of total degree ``degree``: (|Q(x^a) - E x^a|, sum |w| |x^a|)."""
    pts, w = _np(rule)
    out = []
    for a in _multi_indices(pts.shape[1], degree):
        f = np.prod(pts ** np.asarray(a, dtype=np.float64), axis=1)
        out.append((abs(float(w @ f) - _gauss_moment(a)), float(np.sum(np.abs(w) * np.abs(f)))))
    return out


@pytest.mark.parametrize("m", GH_MS)
def test_gauss_hermite_matches_numpy(m):
    """Golub-Welsch nodes and weights equal numpy hermegauss (weight exp(-x^2/2)) with weights over sqrt(2 pi)."""
    rule = gauss_hermite(m)
    xs, ws = hermite_e.hermegauss(m)
    assert rule.points.shape == (m, 1)
    assert rule.weights.shape == (m,)
    assert np.all(np.diff(np.asarray(rule.points[:, 0])) > 0.0)
    assert_array_roundoff(rule.points[:, 0], xs, n_ops=8 * m, dtype="float64", label=f"gh_x_{m}")
    assert_array_roundoff(rule.weights, ws / math.sqrt(2.0 * math.pi), n_ops=8 * m, dtype="float64", label=f"gh_w_{m}")


@pytest.mark.parametrize("m", GH_MS)
def test_gauss_hermite_exact_to_2m_minus_1(m):
    """m-point Gauss rule for N(0, 1) is exact for x^k, k <= 2m - 1 (E x^k = (k - 1)!!, k even); weights sum to 1."""
    pts, w = _np(gauss_hermite(m))
    x = pts[:, 0]
    assert np.all(w > 0.0)
    for k in range(2 * m):
        q = float(w @ x**k)
        scale = float(np.sum(w * np.abs(x) ** k))
        assert_roundoff(abs(q - _gauss_moment((k,))), scale=scale, n_ops=8 * m, dtype="float64", label=f"gh_{m}_{k}")


@pytest.mark.parametrize("m", GH_MS)
def test_gauss_hermite_remainder_at_2m(m):
    """Gauss remainder: E x^{2m} - Q(x^{2m}) = E He_m^2 = m! (Q annihilates the square of the monic He_m)."""
    pts, w = _np(gauss_hermite(m))
    x = pts[:, 0]
    defect = _gauss_moment((2 * m,)) - float(w @ x ** (2 * m))
    scale = _gauss_moment((2 * m,))
    assert_roundoff(abs(defect - math.factorial(m)), scale=scale, n_ops=8 * m, dtype="float64", label=f"gh_rem_{m}")
    with pytest.raises(ToleranceError):
        assert_roundoff(defect, scale=scale, n_ops=8 * m, dtype="float64", label=f"gh_fails_{m}")


@pytest.mark.parametrize(("ell", "n_points", "abs_sum"), D3_TABLE, ids=["ell0", "ell1", "ell2"])
def test_smolyak_d3_exactness_table(ell, n_points, abs_sum):
    """Novak-Ritter exactness of Smolyak rules from Gauss rules: degree 2 ell + 1 exact, degree 2 ell + 2 not (d = 3).

    Measured table of contract section 3.7: 1, 7, 25 points with sum |w| = 1, 5, 13; weights sum to 1.
    """
    rule = smolyak_gauss_hermite(3, ell)
    pts, w = _np(rule)
    assert pts.shape == (n_points, 3)
    assert w.shape == (n_points,)
    assert_roundoff(abs(float(np.sum(np.abs(w))) - abs_sum), scale=abs_sum, n_ops=n_points, dtype="float64", label="l1")
    assert_roundoff(abs(float(np.sum(w)) - 1.0), scale=abs_sum, n_ops=n_points, dtype="float64", label=f"wsum_{ell}")
    for degree in range(2 * ell + 2):
        for err, scale in _monomial_defects(rule, degree):
            assert_roundoff(err, scale=scale, n_ops=8 * n_points, dtype="float64", label=f"smol3_{ell}_deg{degree}")
    misses = _monomial_defects(rule, 2 * ell + 2)
    worst, worst_scale = max(misses)
    with pytest.raises(ToleranceError):
        assert_roundoff(worst, scale=worst_scale, n_ops=8 * n_points, dtype="float64", label=f"smol3_{ell}_miss")
    assert_positive([worst - 0.5], scale=1.0, label=f"smol3_{ell}_miss_order_one")


@pytest.mark.parametrize(("d", "ell"), [(2, 0), (2, 1), (2, 3), (4, 1), (4, 2)])
def test_smolyak_general_exactness(d, ell):
    """General Novak-Ritter degree 2 ell + 1 for d = 2 and 4: every monomial up to that total degree is exact."""
    rule = smolyak_gauss_hermite(d, ell)
    n_points = rule.weights.shape[0]
    for degree in range(2 * ell + 2):
        for err, scale in _monomial_defects(rule, degree):
            assert_roundoff(err, scale=scale, n_ops=8 * n_points, dtype="float64", label=f"smol{d}_{ell}_deg{degree}")
    worst, worst_scale = max(_monomial_defects(rule, 2 * ell + 2))
    with pytest.raises(ToleranceError):
        assert_roundoff(worst, scale=worst_scale, n_ops=8 * n_points, dtype="float64", label=f"smol{d}_{ell}_miss")


@pytest.mark.parametrize("ell", [0, 1, 2, 4])
def test_smolyak_d1_is_gauss_hermite(ell):
    """For d = 1 the Smolyak sum has one term, i = ell + 1, coefficient binom(0, 0) = 1: Q = gauss_hermite(ell + 1)."""
    s, g = smolyak_gauss_hermite(1, ell), gauss_hermite(ell + 1)
    assert s.points.shape == g.points.shape == (ell + 1, 1)
    assert_array_roundoff(s.points, g.points, n_ops=8, dtype="float64", label=f"d1_x_{ell}")
    assert_array_roundoff(s.weights, g.weights, n_ops=8, dtype="float64", label=f"d1_w_{ell}")


def test_hand_values():
    """Hand rules: GH(1) = {0; 1}, GH(2) = {-1, 1; 1/2, 1/2}, GH(3) = {-sqrt 3, 0, sqrt 3; 1/6, 2/3, 1/6}.

    Smolyak d = 3, ell = 1 (q = 4): the tensors i = (2, 1, 1) and permutations with coefficient +1 give six
    axis points (+-1 on one axis) of weight 1/2; i = (1, 1, 1) with coefficient -binom(2, 1) = -2 gives the
    origin weight -2 (the 2-point rule has no centre node), so sum |w| = 5 and sum w = 1.
    """
    p1, w1 = _np(gauss_hermite(1))
    assert_array_roundoff(p1, [[0.0]], n_ops=2, dtype="float64", label="gh1_x")
    assert_array_roundoff(w1, [1.0], n_ops=2, dtype="float64", label="gh1_w")
    p2, w2 = _np(gauss_hermite(2))
    assert_array_roundoff(p2[:, 0], [-1.0, 1.0], n_ops=8, dtype="float64", label="gh2_x")
    assert_array_roundoff(w2, [0.5, 0.5], n_ops=8, dtype="float64", label="gh2_w")
    p3, w3 = _np(gauss_hermite(3))
    r3 = math.sqrt(3.0)
    assert_array_roundoff(p3[:, 0], [-r3, 0.0, r3], n_ops=12, dtype="float64", label="gh3_x")
    assert_array_roundoff(w3, [1 / 6, 2 / 3, 1 / 6], n_ops=12, dtype="float64", label="gh3_w")
    ps, ws = _np(smolyak_gauss_hermite(3, 1))
    centre = np.flatnonzero(np.all(ps == 0.0, axis=1))
    assert centre.size == 1
    assert_array_roundoff(ws[centre], [-2.0], n_ops=8, dtype="float64", label="smol_centre")
    axis = np.delete(np.arange(7), centre)
    assert_array_roundoff(np.sort(np.abs(ps[axis]).sum(axis=1)), np.ones(6), n_ops=8, dtype="float64", label="ax_x")
    assert_array_roundoff(ws[axis], np.full(6, 0.5), n_ops=8, dtype="float64", label="smol_axis_w")


def test_points_are_distinct_after_merge():
    """Coincident tensor nodes are merged (equal to 14 decimals, summed weights): no two points of a rule coincide."""
    for d, ell in [(2, 3), (3, 2), (4, 2)]:
        pts, _ = _np(smolyak_gauss_hermite(d, ell))
        keys = {tuple(np.round(p, 14) + 0.0) for p in pts}
        assert len(keys) == pts.shape[0]


def test_shapes_and_dtypes():
    """Shape contract: points (q, d), weights (q,), QuadratureRule instances in the default float (float64 here)."""
    for rule, d in [(gauss_hermite(4), 1), (smolyak_gauss_hermite(2, 2), 2), (smolyak_gauss_hermite(5, 1), 5)]:
        assert isinstance(rule, QuadratureRule)
        assert rule.points.ndim == 2
        assert rule.points.shape[1] == d
        assert rule.weights.shape == (rule.points.shape[0],)
        assert rule.points.dtype == jnp.float64
        assert rule.weights.dtype == jnp.float64


def test_int_config_accepted():
    """All configuration is int (m, d, ell); integer calls are deterministic: two builds agree bitwise."""
    a, b = smolyak_gauss_hermite(3, 2), smolyak_gauss_hermite(3, 2)
    assert jnp.array_equal(a.points, b.points)
    assert jnp.array_equal(a.weights, b.weights)
    assert jnp.array_equal(gauss_hermite(5).weights, gauss_hermite(5).weights)


def test_rule_use_jit_vmap_float32():
    """E[c0 + c1 x1^2 + c2 x1 x2] = c0 + c1 under N(0, I): jit equals eager, vmap over c, float32 stays float32."""
    rule = smolyak_gauss_hermite(2, 1)

    def expect(r, c):
        x = r.points.astype(c.dtype)
        return jnp.sum(r.weights.astype(c.dtype) * (c[0] + c[1] * x[:, 0] ** 2 + c[2] * x[:, 0] * x[:, 1]))

    c = jnp.asarray([0.3, 1.7, -0.4])
    eager = expect(rule, c)
    assert_array_roundoff(jax.jit(expect)(rule, c), eager, n_ops=40, dtype="float64", label="sg_jit")
    assert_roundoff(abs(float(eager) - 2.0), scale=5.0 * 2.4, n_ops=40, dtype="float64", label="sg_hand")
    assert expect(rule, c.astype(jnp.float32)).dtype == jnp.float32
    cs = jnp.stack([c, 2 * c, -c])
    vm = jax.vmap(lambda cc: expect(rule, cc))(cs)
    assert vm.shape == (3,)
    assert_array_roundoff(vm, jnp.stack([expect(rule, cc) for cc in cs]), n_ops=40, dtype="float64", label="sg_vmap")


def test_no_retrace():
    """A jitted expectation over rules of equal shape traces once (eqx.debug.assert_max_traces)."""

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(r):
        return jnp.sum(r.weights * r.points[:, 0] ** 2)

    for _ in range(3):
        run(smolyak_gauss_hermite(3, 2))


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: gauss_hermite(0), "m"),
        (lambda: smolyak_gauss_hermite(0, 1), "d"),
        (lambda: smolyak_gauss_hermite(2, -1), "ell"),
    ],
    ids=["m", "d", "ell"],
)
def test_invalid_config_raises(call, match):
    """ValueError rules of section 3.7: m >= 1, d >= 1, ell >= 0."""
    with pytest.raises(ValueError, match=match):
        call()
