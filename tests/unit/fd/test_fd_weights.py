"""Exact rational finite-difference weights (Fornberg 1988, doi:10.1090/S0025-5718-1988-0935077-0)."""

import math
from fractions import Fraction

import hypothesis.strategies as st
import pytest
import sympy as sp
from hypothesis import given

from cfdlab.fd.weights import central_weights, fornberg_weights, solve_rational, staggered_weights, upwind_weights

pytestmark = pytest.mark.unit

F = Fraction


def _fr(*xs):
    return tuple(F(x) for x in xs)


def _rat(q):
    return sp.Rational(q.numerator, q.denominator)


def _sympy_weights(derivative, x0, points):
    table = sp.finite_diff_weights(derivative, [_rat(p) for p in points], _rat(x0))
    return tuple(F(int(w.p), int(w.q)) for w in table[derivative][-1])


def _moment(w, offsets, k):
    return sum(wj * F(oj) ** k for wj, oj in zip(w, offsets, strict=True))


def _monomial_derivative(k, derivative, x0):
    if k < derivative:
        return F(0)
    return F(math.factorial(k), math.factorial(k - derivative)) * F(x0) ** (k - derivative)


POINT_SETS = [
    tuple(F(k) for k in range(-4, 5)),
    tuple(F(2 * k - 1, 2) for k in range(-3, 6)),
    _fr(F(-3, 2), -1, 0, F(1, 3), F(7, 4), 3, 5, F(11, 2), 8),
    _fr(0, 1, 3, 4, 9, 10, 11, 14, 20),
]


@pytest.mark.parametrize("derivative", [0, 1, 2])
@pytest.mark.parametrize("x0", [F(0), F(1, 3), F(-5, 2)], ids=str)
@pytest.mark.parametrize("pts", POINT_SETS, ids=["int", "half", "irregular", "gaps"])
def test_fornberg_matches_sympy(derivative, x0, pts):
    """Fornberg (1988) recursion equals SymPy finite_diff_weights in exact arithmetic, up to 9 points."""
    for n in range(derivative + 1, 10):
        got = fornberg_weights(derivative, x0, pts[:n])
        assert got == _sympy_weights(derivative, x0, pts[:n])
        assert all(isinstance(w, Fraction) for w in got)


def test_fornberg_hand_values():
    """Taylor-series hand values: forward difference, three-point second derivative, midpoint interpolation."""
    assert fornberg_weights(1, F(0), _fr(0, 1)) == _fr(-1, 1)
    assert fornberg_weights(2, F(0), _fr(-1, 0, 1)) == _fr(1, -2, 1)
    assert fornberg_weights(0, F(0), _fr(F(-1, 2), F(1, 2))) == _fr(F(1, 2), F(1, 2))
    assert fornberg_weights(0, F(2), _fr(2)) == _fr(1)
    # Lagrange extrapolation to x0 = 2 from nodes 0, 1: p(2) = -u0 + 2 u1
    assert fornberg_weights(0, F(2), _fr(0, 1)) == _fr(-1, 2)


@given(
    pts=st.sets(st.integers(-20, 20), min_size=3, max_size=9),
    num=st.integers(-30, 30),
    den=st.integers(1, 7),
    derivative=st.integers(0, 2),
)
def test_fornberg_exact_on_polynomials(pts, num, den, derivative):
    """Taylor consistency: weights differentiate every monomial of degree < n exactly at any x0."""
    xs = tuple(F(p) for p in sorted(pts))
    x0 = F(num, den)
    w = fornberg_weights(derivative, x0, xs)
    assert len(w) == len(xs)
    for k in range(len(xs)):
        assert _moment(w, xs, k) == _monomial_derivative(k, derivative, x0)


# (numerators, common denominator)
FIRST = {2: ((-1, 0, 1), 2), 4: ((1, -8, 0, 8, -1), 12), 6: ((-1, 9, -45, 0, 45, -9, 1), 60)}
SECOND = {2: ((1, -2, 1), 1), 4: ((-1, 16, -30, 16, -1), 12), 6: ((2, -27, 270, -490, 270, -27, 2), 180)}


@pytest.mark.parametrize("order", [2, 4, 6])
@pytest.mark.parametrize("derivative", [1, 2])
def test_central_weights_closed_form_tables(order, derivative):
    """Fornberg (1988) Table 1: classical central first and second derivative weights."""
    offsets, weights = central_weights(order, derivative)
    m = order // 2
    assert offsets == tuple(range(-m, m + 1))
    num, den = (FIRST if derivative == 1 else SECOND)[order]
    assert weights == tuple(F(a, den) for a in num)


@pytest.mark.parametrize("order", [2, 4, 6])
@pytest.mark.parametrize("derivative", [1, 2])
def test_central_weights_symmetry_and_accuracy(order, derivative):
    """Central stencils: (anti)symmetry gives D 1 = 0; Taylor moment conditions fix the order exactly."""
    offsets, w = central_weights(order, derivative)
    sign = -1 if derivative == 1 else 1
    assert all(w[i] == sign * w[-1 - i] for i in range(len(w)))
    assert sum(w) == 0
    # exact through degree order + derivative - 1; the next moment is the leading truncation term
    top = order + derivative - 1
    for k in range(top + 1):
        assert _moment(w, offsets, k) == (math.factorial(derivative) if k == derivative else 0)
    assert _moment(w, offsets, top + 1) != 0


@pytest.mark.parametrize(
    ("order", "derivative", "expected"),
    [
        (2, 1, _fr(-1, 1)),
        (2, 0, _fr(F(1, 2), F(1, 2))),
        (4, 1, _fr(F(1, 24), F(-27, 24), F(27, 24), F(-1, 24))),
        (4, 0, _fr(F(-1, 16), F(9, 16), F(9, 16), F(-1, 16))),
    ],
)
def test_staggered_weights_hand_values(order, derivative, expected):
    """Staggered stencils at half-integer offsets: classical 2- and 4-point derivative and interpolant."""
    offsets, weights = staggered_weights(order, derivative)
    m = order // 2
    assert offsets == tuple(F(2 * k - 1, 2) for k in range(-m + 1, m + 1))
    assert weights == expected


@pytest.mark.parametrize("order", [2, 4, 6])
@pytest.mark.parametrize("derivative", [0, 1])
def test_staggered_weights_exactness_and_symmetry(order, derivative):
    """Staggered stencils of p points: exact for degree <= p - 1, and p for the antisymmetric derivative."""
    offsets, w = staggered_weights(order, derivative)
    assert len(w) == order
    assert all(o.denominator == 2 for o in offsets)
    sign = -1 if derivative == 1 else 1
    assert all(w[i] == sign * w[-1 - i] for i in range(order))
    top = order if derivative == 1 else order - 1
    for k in range(top + 1):
        assert _moment(w, offsets, k) == _monomial_derivative(k, derivative, 0)


def test_upwind_weights_hand_values():
    """Upwind-biased first derivatives (Fornberg 1988): backward Euler difference and the third-order stencil."""
    assert upwind_weights(1, 1) == ((-1, 0), _fr(-1, 1))
    assert upwind_weights(3, 1) == ((-2, -1, 0, 1), _fr(F(1, 6), -1, F(1, 2), F(1, 3)))
    assert upwind_weights(1, -1) == ((0, 1), _fr(-1, 1))
    assert upwind_weights(3, -1) == ((-1, 0, 1, 2), _fr(F(-1, 3), F(-1, 2), 1, F(-1, 6)))


@pytest.mark.parametrize("order", [1, 3])
def test_upwind_mirror_and_order(order):
    """Direction -1 is the mirror image w'_j = -w_{-j}; moment conditions give design order p."""
    off_p, w_p = upwind_weights(order, 1)
    off_m, w_m = upwind_weights(order, -1)
    assert off_m == tuple(-o for o in reversed(off_p))
    assert w_m == tuple(-w for w in reversed(w_p))
    for offsets, w in ((off_p, w_p), (off_m, w_m)):
        for k in range(order + 1):
            assert _moment(w, offsets, k) == (1 if k == 1 else 0)
        assert _moment(w, offsets, order + 1) != 0


def test_solve_rational_hand_value():
    """Exact Gaussian elimination on a 2x2 system with a zero leading pivot (needs row pivoting)."""
    a = ((F(0), F(2)), (F(3), F(1)))
    b = (F(4), F(5))
    assert solve_rational(a, b) == _fr(1, 2)
    assert a == ((F(0), F(2)), (F(3), F(1)))  # inputs untouched


@given(
    entries=st.lists(st.integers(-9, 9), min_size=16, max_size=16),
    x=st.lists(st.integers(-9, 9), min_size=4, max_size=4),
)
def test_solve_rational_residual_zero(entries, x):
    """Linear algebra over Q: A x = b with known x returns x exactly when A is nonsingular, else ValueError."""
    a = tuple(tuple(F(entries[4 * i + j]) for j in range(4)) for i in range(4))
    xs = tuple(F(v) for v in x)
    b = tuple(sum(a[i][j] * xs[j] for j in range(4)) for i in range(4))
    if sp.Matrix(4, 4, entries).det() == 0:
        with pytest.raises(ValueError, match="singular"):
            solve_rational(a, b)
    else:
        assert solve_rational(a, b) == xs


INVALID = {
    "neg_derivative": lambda: fornberg_weights(-1, F(0), _fr(0, 1, 2)),
    "too_few_points": lambda: fornberg_weights(2, F(0), _fr(0, 1)),
    "no_points": lambda: fornberg_weights(1, F(0), ()),
    "duplicate_points": lambda: fornberg_weights(1, F(0), _fr(0, 1, 1)),
    "central_odd_order": lambda: central_weights(3, 1),
    "central_big_order": lambda: central_weights(8, 1),
    "central_zero_order": lambda: central_weights(0, 1),
    "central_derivative_0": lambda: central_weights(2, 0),
    "central_derivative_3": lambda: central_weights(2, 3),
    "staggered_odd_order": lambda: staggered_weights(3, 1),
    "staggered_derivative_2": lambda: staggered_weights(2, 2),
    "staggered_neg_derivative": lambda: staggered_weights(2, -1),
    "upwind_order_2": lambda: upwind_weights(2, 1),
    "upwind_direction_0": lambda: upwind_weights(3, 0),
    "singular": lambda: solve_rational(((F(1), F(2)), (F(2), F(4))), _fr(1, 2)),
    "non_square": lambda: solve_rational(((F(1), F(2)),), _fr(1)),
    "rhs_length": lambda: solve_rational(((F(1), F(2)), (F(3), F(4))), _fr(1)),
    "empty": lambda: solve_rational((), ()),
}


@pytest.mark.parametrize("name", list(INVALID))
def test_invalid_arguments_raise_value_error(name):
    """Invalid static configuration raises ValueError with a message (contract section 6.2)."""
    with pytest.raises(ValueError, match=r"\S"):
        INVALID[name]()


def test_weights_are_deterministic_and_hashable():
    """Pure functions: repeated calls return equal tuples of Fractions (safe as static module fields)."""
    a = central_weights(6, 1)
    assert a == central_weights(6, 1)
    assert hash(a) == hash(central_weights(6, 1))
