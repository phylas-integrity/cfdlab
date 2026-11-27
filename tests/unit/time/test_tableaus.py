"""cfdlab.time.tableaus and cfdlab.time._pytree: Runge-Kutta order conditions and stability functions.

Laws checked: the classical order conditions of Butcher (2016), section 31, verified exactly in
rational (and, for the algebraic gamma, radical or minimal-polynomial) arithmetic with SymPy;
the stability function R(z) = 1 + z b^T (I - zA)^{-1} 1 against closed forms; the IMEX
order-three coupling conditions of Kennedy and Carpenter (2003); the Higham gamma_s row-sum
bound used at construction. No reference-registry key is used (all values are derived).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from jax.test_util import check_grads

from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time._pytree import lincomb, tree_add
from cfdlab.time.tableaus import (
    ARK3_EXPLICIT,
    ARK3_IMPLICIT,
    ARS222_EXPLICIT,
    ARS222_IMPLICIT,
    CRANK_NICOLSON,
    FORWARD_EULER,
    RK2_MIDPOINT,
    RK4_CLASSICAL,
    SDIRK2_ALEXANDER,
    SDIRK3_ALEXANDER,
    SSPRK2_TABLEAU,
    SSPRK3_TABLEAU,
    WILLIAMSON_LSRK3,
    WILLIAMSON_LSRK3_A,
    WILLIAMSON_LSRK3_B,
    ButcherTableau,
    coupling_conditions,
    order_conditions,
    stability_function,
)

pytestmark = pytest.mark.unit

R = sp.Rational
G = sp.Symbol("g")
SQRT2 = sp.sqrt(2)
G2 = 1 - 1 / SQRT2
D222 = 1 - 1 / (2 * G2)
MINPOLY3 = G**3 - 3 * G**2 + R(3, 2) * G - R(1, 6)
# Exact-arithmetic residual bound for the ARK3 rationals, which Kennedy and Carpenter print to ~1e-26.
PRINTED_RATIONAL_RESIDUAL = 1.0e-24
# Smallest observed violation of the next-order conditions by any of the 13 tableaus (order p < 4).
NEXT_ORDER_MIN_FAILURE = 1.7e-2


def _m(rows):
    return sp.Matrix(rows)


# Independent exact transcriptions: name -> (A, b, c, reducer kind).
EXACT = {
    "FORWARD_EULER": ([[0]], [1], [0], "id"),
    "RK2_MIDPOINT": ([[0, 0], [R(1, 2), 0]], [0, 1], [0, R(1, 2)], "id"),
    "RK4_CLASSICAL": (
        [[0, 0, 0, 0], [R(1, 2), 0, 0, 0], [0, R(1, 2), 0, 0], [0, 0, 1, 0]],
        [R(1, 6), R(1, 3), R(1, 3), R(1, 6)],
        [0, R(1, 2), R(1, 2), 1],
        "id",
    ),
    "WILLIAMSON_LSRK3": (
        [[0, 0, 0], [R(1, 3), 0, 0], [R(-3, 16), R(15, 16), 0]],
        [R(1, 6), R(3, 10), R(8, 15)],
        [0, R(1, 3), R(3, 4)],
        "id",
    ),
    "SSPRK2_TABLEAU": ([[0, 0], [1, 0]], [R(1, 2), R(1, 2)], [0, 1], "id"),
    "SSPRK3_TABLEAU": (
        [[0, 0, 0], [1, 0, 0], [R(1, 4), R(1, 4), 0]],
        [R(1, 6), R(1, 6), R(2, 3)],
        [0, 1, R(1, 2)],
        "id",
    ),
    "SDIRK2_ALEXANDER": ([[G2, 0], [1 - G2, G2]], [1 - G2, G2], [G2, 1], "sqrt2"),
    "SDIRK3_ALEXANDER": (
        [[G, 0, 0], [(1 - G) / 2, G, 0], [-(6 * G**2 - 16 * G + 1) / 4, (6 * G**2 - 20 * G + 5) / 4, G]],
        [-(6 * G**2 - 16 * G + 1) / 4, (6 * G**2 - 20 * G + 5) / 4, G],
        [G, (1 + G) / 2, 1],
        "cubic",
    ),
    "CRANK_NICOLSON": ([[0, 0], [R(1, 2), R(1, 2)]], [R(1, 2), R(1, 2)], [0, 1], "id"),
    "ARS222_EXPLICIT": ([[0, 0, 0], [G2, 0, 0], [D222, 1 - D222, 0]], [D222, 1 - D222, 0], [0, G2, 1], "sqrt2"),
    "ARS222_IMPLICIT": ([[0, 0, 0], [0, G2, 0], [0, 1 - G2, G2]], [0, 1 - G2, G2], [0, G2, 1], "sqrt2"),
}
GK = R(1767732205903, 4055673282236)
ARK3_B = [R(1471266399579, 7840856788654), R(-4482444167858, 7529755066697), R(11266239266428, 11593286722821), GK]
ARK3_C = [0, 2 * GK, R(3, 5), 1]
EXACT["ARK3_EXPLICIT"] = (
    [
        [0, 0, 0, 0],
        [R(1767732205903, 2027836641118), 0, 0, 0],
        [R(5535828885825, 10492691773637), R(788022342437, 10882634858940), 0, 0],
        [R(6485989280629, 16251701735622), R(-4246266847089, 9704473918619), R(10755448449292, 10357097424841), 0],
    ],
    ARK3_B,
    ARK3_C,
    "ark3",
)
EXACT["ARK3_IMPLICIT"] = (
    [
        [0, 0, 0, 0],
        [GK, GK, 0, 0],
        [R(2746238789719, 10658868560708), R(-640167445237, 6845629431997), GK, 0],
        [*ARK3_B[:3], GK],
    ],
    ARK3_B,
    ARK3_C,
    "ark3",
)
TABLEAUS = {
    "FORWARD_EULER": FORWARD_EULER,
    "RK2_MIDPOINT": RK2_MIDPOINT,
    "RK4_CLASSICAL": RK4_CLASSICAL,
    "WILLIAMSON_LSRK3": WILLIAMSON_LSRK3,
    "SSPRK2_TABLEAU": SSPRK2_TABLEAU,
    "SSPRK3_TABLEAU": SSPRK3_TABLEAU,
    "SDIRK2_ALEXANDER": SDIRK2_ALEXANDER,
    "SDIRK3_ALEXANDER": SDIRK3_ALEXANDER,
    "CRANK_NICOLSON": CRANK_NICOLSON,
    "ARS222_EXPLICIT": ARS222_EXPLICIT,
    "ARS222_IMPLICIT": ARS222_IMPLICIT,
    "ARK3_EXPLICIT": ARK3_EXPLICIT,
    "ARK3_IMPLICIT": ARK3_IMPLICIT,
}
NAMES = sorted(TABLEAUS)


def _exact_conditions(a, b, c, p):
    """Exact order-condition residuals (lhs - rhs) up to order p, as SymPy expressions."""
    A, bv, cv = _m(a), _m(b), _m(c)
    ones = sp.ones(len(b), 1)
    ac = A * cv
    cc = sp.Matrix([x * x for x in cv])
    out = [(bv.T * ones)[0] - 1]
    if p >= 2:
        out.append((bv.T * cv)[0] - R(1, 2))
    if p >= 3:
        out += [(bv.T * cc)[0] - R(1, 3), (bv.T * ac)[0] - R(1, 6)]
    if p >= 4:
        c3 = sp.Matrix([x**3 for x in cv])
        cac = sp.Matrix([x * y for x, y in zip(cv, ac, strict=True)])
        out += [
            (bv.T * c3)[0] - R(1, 4),
            (bv.T * cac)[0] - R(1, 8),
            (bv.T * (A * cc))[0] - R(1, 12),
            (bv.T * (A * ac))[0] - R(1, 24),
        ]
    return out


def _reduce(expr, kind):
    """Reduce an exact residual to a canonical form (0 iff it vanishes in the algebraic field)."""
    if kind == "id":
        return sp.nsimplify(expr)
    if kind == "sqrt2":
        return sp.simplify(expr)
    if kind == "cubic":
        return sp.rem(sp.expand(expr), MINPOLY3, G)
    return expr  # ark3: rational, compared at the printed-precision level by the caller


def _row_sum_defect(a, c):
    return max(abs(float(sum(row) - ci)) for row, ci in zip(a, c, strict=True))


@pytest.mark.parametrize("name", NAMES)
def test_order_conditions_exact(name):
    """Butcher order conditions to the stated order hold exactly (rational, sqrt(2) or cubic-root field)."""
    a, b, c, kind = EXACT[name]
    t = TABLEAUS[name]
    for res in _exact_conditions(a, b, c, t.order):
        red = _reduce(res, kind)
        if kind == "ark3":
            assert_roundoff(float(red), scale=1.0, n_ops=1, dtype="float64", label=f"{name}_exact_residual")
            assert abs(float(red)) <= PRINTED_RATIONAL_RESIDUAL
        else:
            assert red == 0


@pytest.mark.parametrize("name", NAMES)
def test_row_sums_equal_c_exactly(name):
    """A 1 = c in exact arithmetic (the consistency that the constructor checks in floats)."""
    a, _, c, kind = EXACT[name]
    for row, ci in zip(a, c, strict=True):
        red = _reduce(sum(row) - ci, kind)
        if kind == "ark3":
            assert abs(float(red)) <= PRINTED_RATIONAL_RESIDUAL
        else:
            assert red == 0


@pytest.mark.parametrize("name", NAMES)
def test_order_conditions(name):
    """Float tableau meets every order condition to round-off and fails the next order (Butcher 2016, sec. 31)."""
    t = TABLEAUS[name]
    for key, res in order_conditions(t, t.order).items():
        assert_roundoff(res, scale=1.0, n_ops=20, dtype="float64", label=f"{name}:{key}")
    if t.order < 4:
        nxt = order_conditions(t, t.order + 1)
        worst = max(abs(v) for v in nxt.values())
        assert worst >= NEXT_ORDER_MIN_FAILURE, (name, worst)
    else:
        # Order-5 conditions for RK4 (b.c^4 = 1/5 and b.A^3 c = 1/120 are the two violated ones).
        a, b, c = (np.asarray(x) for x in (t.a, t.b, t.c))
        worst = max(abs(b @ c**4 - 0.2), abs(b @ (a @ (a @ (a @ c))) - 1.0 / 120.0))
        assert worst >= 8.0e-3, worst


@pytest.mark.parametrize("name", NAMES)
def test_float_tableau_is_rounded_exact(name):
    """Each stored coefficient is the correctly rounded exact value (rational ones bitwise)."""
    a, b, c, kind = EXACT[name]
    t = TABLEAUS[name]
    subs = {G: sp.Float("0.43586652150845899941601945119355684", 40)}
    for got, want in [
        (np.asarray(t.a).ravel(), sp.Matrix(a)),
        (np.asarray(t.b), sp.Matrix(b)),
        (np.asarray(t.c), sp.Matrix(c)),
    ]:
        ref = np.array([float(sp.N(x.subs(subs), 40)) for x in want])
        if kind == "id":
            assert np.array_equal(got, ref)
        else:
            assert_array_roundoff(got, ref, n_ops=2, dtype="float64", label=f"{name}_coeffs")


def test_orders_listed():
    """Stored classical orders match the contract list."""
    assert {n: TABLEAUS[n].order for n in NAMES} == {
        "FORWARD_EULER": 1,
        "RK2_MIDPOINT": 2,
        "RK4_CLASSICAL": 4,
        "WILLIAMSON_LSRK3": 3,
        "SSPRK2_TABLEAU": 2,
        "SSPRK3_TABLEAU": 3,
        "SDIRK2_ALEXANDER": 2,
        "SDIRK3_ALEXANDER": 3,
        "CRANK_NICOLSON": 2,
        "ARS222_EXPLICIT": 2,
        "ARS222_IMPLICIT": 2,
        "ARK3_EXPLICIT": 3,
        "ARK3_IMPLICIT": 3,
    }


def test_williamson_tableau_values():
    """Williamson (1980) 2N coefficients and the derived Butcher form of the contract (hand values)."""
    assert WILLIAMSON_LSRK3_A == (0.0, -5.0 / 9.0, -153.0 / 128.0)
    assert WILLIAMSON_LSRK3_B == (1.0 / 3.0, 15.0 / 16.0, 8.0 / 15.0)
    assert WILLIAMSON_LSRK3.a == ((0.0, 0.0, 0.0), (1.0 / 3.0, 0.0, 0.0), (-3.0 / 16.0, 15.0 / 16.0, 0.0))
    assert WILLIAMSON_LSRK3.b == (1.0 / 6.0, 3.0 / 10.0, 8.0 / 15.0)
    assert WILLIAMSON_LSRK3.c == (0.0, 1.0 / 3.0, 3.0 / 4.0)


def test_sdirk_gamma_values():
    """SDIRK gammas: 1 - 1/sqrt(2) and the root 0.43586652150845899942 of x^3 - 3x^2 + 3x/2 - 1/6."""
    assert_roundoff(
        SDIRK2_ALEXANDER.a[0][0] - (1.0 - 1.0 / np.sqrt(2.0)), scale=1.0, n_ops=2, dtype="float64", label="g2"
    )
    g3 = SDIRK3_ALEXANDER.a[0][0]
    assert g3 == float("0.43586652150845899942")
    poly = g3**3 - 3 * g3**2 + 1.5 * g3 - 1.0 / 6.0
    assert_roundoff(poly, scale=1.0, n_ops=6, dtype="float64", label="g3_cubic")
    assert ARS222_IMPLICIT.a[1][1] == SDIRK2_ALEXANDER.a[0][0]
    assert ARK3_IMPLICIT.a[1][1] == float(GK) == ARK3_IMPLICIT.a[3][3]


def test_ars222_globally_stiffly_accurate():
    """ARS(2,2,2): the last row of both parts equals b (Ascher, Ruuth, Spiteri 1997, sec. 2.6)."""
    assert ARS222_EXPLICIT.a[2] == ARS222_EXPLICIT.b
    assert ARS222_IMPLICIT.a[2] == ARS222_IMPLICIT.b
    assert ARS222_EXPLICIT.b == (ARS222_EXPLICIT.b[0], ARS222_EXPLICIT.b[1], 0.0)
    assert ARK3_IMPLICIT.a[3] == ARK3_IMPLICIT.b


def test_ark3_coupling_conditions():
    """ARK3(2)4L[2]SA meets the order-3 IMEX coupling conditions, in floats and in exact rationals."""
    res = coupling_conditions(ARK3_EXPLICIT, ARK3_IMPLICIT)
    assert len(res) == 8
    for key, v in res.items():
        assert_roundoff(v, scale=1.0, n_ops=20, dtype="float64", label=f"ark3_coupling:{key}")
    ae, be, ce, _ = EXACT["ARK3_EXPLICIT"]
    ai, bi, ci, _ = EXACT["ARK3_IMPLICIT"]
    AE, AI = _m(ae), _m(ai)
    cvec = _m(ce)
    exact = [
        (_m(be).T * _m(ci))[0] - R(1, 2),
        (_m(bi).T * cvec)[0] - R(1, 2),
        (_m(be).T * (AI * cvec))[0] - R(1, 6),
        (_m(bi).T * (AE * cvec))[0] - R(1, 6),
    ]
    for e in exact:
        assert abs(float(e)) <= PRINTED_RATIONAL_RESIDUAL


def test_coupling_conditions_detect_mismatch():
    """A perturbed implicit part violates the coupling conditions by the perturbation (sensitivity check)."""
    bad = ButcherTableau(
        a=ARK3_IMPLICIT.a, b=(*ARK3_IMPLICIT.b[:3], ARK3_IMPLICIT.b[3] + 1.0e-3), c=ARK3_IMPLICIT.c, order=3
    )
    res = coupling_conditions(ARK3_EXPLICIT, bad)
    assert abs(res["max|b_E - b_I|"]) >= 9.0e-4
    assert abs(res["b_I.c_E = 1/2"]) >= 9.0e-4


def test_ars222_shares_nodes_and_weights():
    """ARS(2,2,2) parts share c exactly and have equal order-2 mixed conditions at round-off."""
    res = coupling_conditions(ARS222_EXPLICIT, ARS222_IMPLICIT)
    assert res["max|c_E - c_I|"] == 0.0
    assert_roundoff(res["b_E.c_I = 1/2"], scale=1.0, n_ops=10, dtype="float64", label="ars222_bEcI")
    assert_roundoff(res["b_I.c_E = 1/2"], scale=1.0, n_ops=10, dtype="float64", label="ars222_bIcE")


# --------------------------------------------------------------------------------------------
# stability function
# --------------------------------------------------------------------------------------------

G2F = 1.0 - 1.0 / np.sqrt(2.0)
G3F = SDIRK3_ALEXANDER.a[0][0]
EXP3 = [1.0, 1.0, 1.0 / 2.0, 1.0 / 6.0]
EXP4 = [*EXP3, 1.0 / 24.0]
# name -> (numerator coefficients P, denominator coefficients Q) of R = P/Q in ascending powers of z
CLOSED_FORMS = {
    "FORWARD_EULER": ([1.0, 1.0], [1.0]),
    "RK2_MIDPOINT": ([1.0, 1.0, 0.5], [1.0]),
    "SSPRK2_TABLEAU": ([1.0, 1.0, 0.5], [1.0]),
    "ARS222_EXPLICIT": ([1.0, 1.0, 0.5], [1.0]),
    "SSPRK3_TABLEAU": (EXP3, [1.0]),
    "WILLIAMSON_LSRK3": (EXP3, [1.0]),
    "RK4_CLASSICAL": (EXP4, [1.0]),
    "CRANK_NICOLSON": ([1.0, 0.5], [1.0, -0.5]),
    "SDIRK2_ALEXANDER": ([1.0, 1.0 - 2.0 * G2F], [1.0, -2.0 * G2F, G2F**2]),
    "ARS222_IMPLICIT": ([1.0, 1.0 - 2.0 * G2F], [1.0, -2.0 * G2F, G2F**2]),
    "SDIRK3_ALEXANDER": (
        [1.0, 1.0 - 3.0 * G3F, 0.5 - 3.0 * G3F + 3.0 * G3F**2],
        [1.0, -3.0 * G3F, 3.0 * G3F**2, -(G3F**3)],
    ),
}
IMPLICIT_NAMES = {"CRANK_NICOLSON", "SDIRK2_ALEXANDER", "ARS222_IMPLICIT", "SDIRK3_ALEXANDER"}
Z_BOX = [x + 1j * y for x in np.linspace(-4.0, 1.0, 11) for y in np.linspace(-4.0, 4.0, 17)]
Z_NEG = [-x + 0j for x in (1e2, 1e3, 1e4, 1e5, 1e6)]
Z_IMAG = [1j * y for y in np.logspace(-2, 4, 13)]


def _poly(coefs, z):
    return sum(c * z**k for k, c in enumerate(coefs))


@pytest.mark.parametrize("name", sorted(CLOSED_FORMS))
def test_stability_function_matches_closed_form(name):
    """R(z) = 1 + z b^T (I - zA)^{-1} 1 equals the literature closed form (Hairer and Wanner II, sec. IV.3)."""
    p, q = CLOSED_FORMS[name]
    t = TABLEAUS[name]
    pts = Z_BOX + (Z_NEG + Z_IMAG if name in IMPLICIT_NAMES else [])
    for z in pts:
        got = stability_function(t, z)
        want = _poly(p, z) / _poly(q, z)
        scale = (
            sum(abs(c) * abs(z) ** k for k, c in enumerate(p))
            + abs(want) * sum(abs(c) * abs(z) ** k for k, c in enumerate(q))
        ) / abs(_poly(q, z))
        # The solve (I - zA) y = 1 has condition number up to 1 + |z| ||A||_inf; it multiplies the bound.
        scale *= 1.0 + abs(z) * max(sum(abs(x) for x in row) for row in t.a)
        assert_roundoff(abs(got - want), scale=scale, n_ops=8 * len(t.b) + 8, dtype="float64", label=f"R_{name}")


def test_stability_function_hand_values():
    """R(0) = 1 for every tableau; forward Euler at z = 1/2 is 3/2; RK4 at z = -1 is 3/8 (hand computed)."""
    for t in TABLEAUS.values():
        assert stability_function(t, 0.0) == 1.0
    assert stability_function(FORWARD_EULER, 0.5) == 1.5
    defect = abs(stability_function(RK4_CLASSICAL, -1.0) - 0.375)
    assert_roundoff(defect, scale=1.0, n_ops=40, dtype="float64", label="rk4_hand")


def test_ark3_parts_stability_has_order_three():
    """ARK3 parts: R(z) - exp(z) = O(z^4); the error ratio between z = 0.1 and 0.05 is about 2^4."""
    for t in (ARK3_EXPLICIT, ARK3_IMPLICIT):
        e1 = abs(stability_function(t, 0.1) - np.exp(0.1))
        e2 = abs(stability_function(t, 0.05) - np.exp(0.05))
        slope = np.log2(e1 / e2)
        assert 3.7 < slope < 4.3, slope  # slope 4 = order + 1


# --------------------------------------------------------------------------------------------
# invalid configuration
# --------------------------------------------------------------------------------------------


def _bad(rule):
    a, b, c = ((0.0, 0.0), (0.5, 0.0)), (0.0, 1.0), (0.0, 0.5)
    if rule == "non_square":
        return lambda: ButcherTableau(a=((0.0, 0.0), (0.5,)), b=b, c=c, order=2)
    if rule == "len_b":
        return lambda: ButcherTableau(a=a, b=(1.0,), c=c, order=2)
    if rule == "len_c":
        return lambda: ButcherTableau(a=a, b=b, c=(0.0, 0.5, 1.0), order=2)
    if rule == "row_sum":
        return lambda: ButcherTableau(a=((0.0, 0.0), (0.5 + 1.0e-9, 0.0)), b=b, c=c, order=2)
    if rule == "order_p_low":
        return lambda: order_conditions(RK4_CLASSICAL, 0)
    if rule == "order_p_high":
        return lambda: order_conditions(RK4_CLASSICAL, 5)
    if rule == "coupling_stages":
        return lambda: coupling_conditions(ARS222_EXPLICIT, ARK3_IMPLICIT)
    if rule == "lincomb_empty":
        return lambda: lincomb((), ())
    return lambda: lincomb((1.0, 2.0), (jnp.ones(2),))


@pytest.mark.parametrize(
    ("rule", "match"),
    [
        ("non_square", "square"),
        ("len_b", r"len\(b\)"),
        ("len_c", r"len\(c\)"),
        ("row_sum", "row sum"),
        ("order_p_low", "p must be"),
        ("order_p_high", "p must be"),
        ("coupling_stages", "stage counts"),
        ("lincomb_empty", "coeffs"),
        ("lincomb_mismatch", "coeffs"),
    ],
)
def test_invalid_config_raises(rule, match):
    """Each ValueError rule of the contract fires with a message naming the offending field."""
    with pytest.raises(ValueError, match=match):
        _bad(rule)()


def test_row_sum_bound_accepts_roundoff():
    """A row sum off by one unit in the last place passes; the gamma_s bound is a round-off bound, not zero."""
    c2 = float(np.nextafter(0.5, 1.0))
    t = ButcherTableau(a=((0.0, 0.0), (0.5, 0.0)), b=(0.0, 1.0), c=(0.0, c2), order=2)
    assert t.c[1] == c2
    assert _row_sum_defect(t.a, t.c) > 0.0


def test_tableau_is_frozen():
    """ButcherTableau is frozen plain data: attribute assignment raises."""
    with pytest.raises(AttributeError):
        FORWARD_EULER.order = 2  # pyright: ignore[reportAttributeAccessIssue]  # why: asserting immutability


# --------------------------------------------------------------------------------------------
# _pytree
# --------------------------------------------------------------------------------------------


def _tree(k):
    return {"u": jnp.arange(4.0) + k, "v": (jnp.full((2, 3), 1.0 + k),)}


def test_lincomb_hand_value():
    """lincomb((2, -1), (x, y)) = 2 x - y leafwise (hand computed on small integers)."""
    out = lincomb((2.0, -1.0), (_tree(0.0), _tree(1.0)))
    assert jnp.array_equal(out["u"], jnp.asarray([-1.0, 0.0, 1.0, 2.0]))
    assert jnp.array_equal(out["v"][0], jnp.full((2, 3), 0.0))
    s = tree_add(_tree(0.0), _tree(1.0))
    assert jnp.array_equal(s["u"], jnp.asarray([1.0, 3.0, 5.0, 7.0]))


def test_lincomb_jit_vmap_float32():
    """Jit equals eager, float32 stays float32 with Python-float coefficients, vmap maps over a batch axis."""
    x = {"u": jnp.linspace(0.0, 1.0, 5, dtype=jnp.float32)}
    y = {"u": jnp.linspace(1.0, 3.0, 5, dtype=jnp.float32)}
    eager = lincomb((0.25, 0.75), (x, y))
    jitted = jax.jit(lambda a, b: lincomb((0.25, 0.75), (a, b)))(x, y)
    assert eager["u"].dtype == jnp.float32
    assert jitted["u"].dtype == jnp.float32
    assert_array_roundoff(jitted["u"], eager["u"], n_ops=4, dtype="float32", label="lincomb_jit")
    batch = {"u": jnp.stack([x["u"], 2 * x["u"]])}
    out = jax.vmap(lambda a: lincomb((0.5, 2.0), (a, a)))(batch)
    assert out["u"].shape == (2, 5)
    assert_array_roundoff(out["u"], 2.5 * batch["u"], n_ops=4, dtype="float32", label="lincomb_vmap")
    s = jax.vmap(tree_add)(batch, batch)
    assert_array_roundoff(s["u"], 2 * batch["u"], n_ops=2, dtype="float32", label="tree_add_vmap")


def test_lincomb_traced_coefficient_grads():
    """d/dc of lincomb is the combined leaves; check_grads (fwd and rev, order 2) on coefficients and trees."""

    def f(c0, c1, x, y):
        return lincomb((c0, c1), (x, y))

    args = (jnp.asarray(0.3), jnp.asarray(-1.2), jnp.linspace(0.1, 1.0, 4), jnp.linspace(1.0, 2.0, 4))
    check_grads(f, args, order=2, modes=("fwd", "rev"))


def test_lincomb_no_retrace():
    """Repeated jitted calls with equal structure trace once (eqx.debug.assert_max_traces)."""

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(c, a, b):
        return lincomb((c, 1.0), (a, b))

    f = jax.jit(run)
    for k in range(3):
        f(jnp.asarray(0.1 * k), _tree(0.0), _tree(1.0))
