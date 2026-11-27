"""P02-C02: linear stability of the time steppers (cfdlab.time.explicit, ssp, implicit, imex, tableaus).

Laws checked: one step of each stepper on the Dahlquist test equation ``y' = z y`` (``LinearTest``,
``dt = 1``, ``y0 = (1, 0)``) returns ``R(z)``, the stability function of its tableau (Dahlquist
1963; Hairer and Wanner 1996, section IV.2-IV.3), compared with closed forms from the literature;
``R(z) - exp(z) = O(z^{p+1})`` exactly (SymPy series of the exact tableaus); the imaginary-axis
stability limits ``2 sqrt(2)`` (RK4) and ``sqrt(3)`` (three-stage, third-order RK), derived exactly
with SymPy from ``|R(iy)|^2`` and found on the steppers by bisection; ``|R(iy)| > 1`` for forward
Euler and RK2; A-stability (``|R(z)| <= 1`` on ``Re z <= 0``) and L-stability (``R(z) -> 0`` as
``z -> -inf``, first order in ``1/x``) of the implicit methods; Crank-Nicolson is not L-stable
(``|R(-x)| -> 1``); the BDF2 step map has eigenvalues equal to the roots of
``(3/2 - z) r^2 - 2 r + 1/2 = 0`` (Hairer and Wanner 1996, section V.1), with
``max |r| = (2 (3/2 + x))^(-1/2)`` on the negative real axis.

Registry-free: no ``reference()`` call. The RK4 limit is derived in the test (KICKOFF Appendix G
route, design section 10, P02-C02); the reference key ``hairer_wanner_rk4_imag_limit`` is not used.

Round-off scales. Explicit methods use the contract scale
``S_R = (sum_k |p_k||z|^k + |R(z)| sum_k |q_k||z|^k)/|Q(z)|`` for ``R = P/Q``, ``n_ops = 8 s + 8``.
Every method that solves a stage from ``base`` (the implicit methods and the implicit part of the
IMEX pairs) uses ``max(S_R, 2 max_i |base_i|)`` on every point set (amendment 11, extended to
``Z_imag`` and all point sets by the conductor's ruling of 2026-11-19, amendments 17-19): the one
Newton step from the mandated guess ``base_i`` cancels terms of size ``|base_i|``, so the attained round-off is about
``u |base|``. Measured: Crank-Nicolson at ``z = 1e4 i`` 4.4e-13 against a contract-scale tolerance of
5.3e-14 (``|base| = 5e3``), ARK3 implicit 4.7e-13 against 2.6e-17 (``|base| = 4.4e3``). The base of
stage ``i`` on ``y' = z y`` is ``(1 - z a_ii) Y_i`` with ``Y = (I - z A)^{-1} 1``.

``Z_box`` contains ``z = 1``, the pole of backward Euler's ``R(z) = 1/(1 - z)``; there the test
asserts that the stepper raises (``DenseLU(throw=True)`` reports a non-finite solve) instead of
comparing values (conductor ruling of 2026-11-19, amendments 17-19).

References
----------
- Dahlquist, G., 1963, A special stability problem for linear multistep methods, BIT 3, 27-43,
  doi:10.1007/BF01963532
- Hairer, E. and Wanner, G., 1996, Solving Ordinary Differential Equations II, 2nd ed., Springer,
  doi:10.1007/978-3-642-05221-7 (sections IV.2, IV.3, V.1)
- Butcher, J. C., 2016, Numerical Methods for Ordinary Differential Equations, 3rd ed., Wiley,
  doi:10.1002/9781119121534
- Alexander, R., 1977, SIAM J. Numer. Anal. 14, 1006-1021, doi:10.1137/0714068
- Ascher, U. M., Ruuth, S. J. and Spiteri, R. J., 1997, Appl. Numer. Math. 25, 151-167,
  doi:10.1016/S0168-9274(97)00056-1
- Kennedy, C. A. and Carpenter, M. H., 2003, Appl. Numer. Math. 44, 139-181,
  doi:10.1016/S0168-9274(02)00138-1
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from cfdlab.linalg.dense import DenseLU
from cfdlab.nonlinear.linearized import OneStepNewton
from cfdlab.testing.problems import LinearTest
from cfdlab.testing.tolerances import assert_convergence_order, assert_roundoff, roundoff_atol
from cfdlab.time.explicit import RK2, RK4, ForwardEuler, LowStorageRK3
from cfdlab.time.imex import IMEXARK3, IMEXARS222
from cfdlab.time.implicit import BDF2, SDIRK2, SDIRK3, BackwardEuler, BDF2State, CrankNicolson
from cfdlab.time.ssp import SSPRK2, SSPRK3
from cfdlab.time.tableaus import (
    ARK3_EXPLICIT,
    ARK3_IMPLICIT,
    ARS222_IMPLICIT,
    CRANK_NICOLSON,
    SDIRK2_ALEXANDER,
    SDIRK3_ALEXANDER,
    ButcherTableau,
    stability_function,
)

pytestmark = pytest.mark.unit

SOLVER = OneStepNewton(linear_solver=DenseLU(throw=True), tags=frozenset())
G2 = 1.0 - 1.0 / math.sqrt(2.0)
G3 = 0.43586652150845899942
# Exact-arithmetic bound for the ARK3 rationals, which Kennedy and Carpenter print to about 1e-26
# (the same bound as tests/unit/time/test_tableaus.py, amendments 17-19).
PRINTED_RATIONAL_RESIDUAL = 1.0e-24
# Contract value (section 10, P02-C02): Crank-Nicolson keeps |R(-1e6)| above this, so it is not L-stable.
CN_NOT_L_STABLE_THRESHOLD = 0.9999
BISECTION_STEPS = 200
# Number of operations of the imaginary-axis limit measurement (contract, section 10, P02-C02).
LIMIT_N_OPS = 40

# Point sets (contract, section 10, P02-C02).
_XB, _YB = np.meshgrid(np.linspace(-4.0, 1.0, 11), np.linspace(-4.0, 4.0, 17), indexing="ij")
Z_BOX = (_XB + 1j * _YB).ravel()
Z_IMAG = 1j * np.logspace(-2.0, 4.0, 13)
X_NEG = np.array([1.0e2, 1.0e3, 1.0e4, 1.0e5, 1.0e6])
Z_NEG = -X_NEG + 0j


def _f(k):
    return 1.0 / math.factorial(k)


def _det_pq(t: ButcherTableau):
    """``P(z) = det(I - zA + z 1 b^T)``, ``Q(z) = det(I - zA)`` (HW II, IV.3, Prop. 3.2), ascending coefficients.

    Used only for the round-off scale of the ARK3 parts (computed from the exact binary values of the
    float tableau); their ``R(z)`` itself comes from ``stability_function`` as the contract says.
    """
    z = sp.Symbol("z")
    a = sp.Matrix(t.a).applyfunc(sp.Rational)
    b = sp.Matrix(t.b).applyfunc(sp.Rational)
    n = a.shape[0]
    q = sp.Poly((sp.eye(n) - z * a).det(method="berkowitz"), z)
    p = sp.Poly((sp.eye(n) - z * a + z * sp.ones(n, 1) * b.T).det(method="berkowitz"), z)
    return [float(c) for c in reversed(p.all_coeffs())], [float(c) for c in reversed(q.all_coeffs())]


_SD2_P, _SD2_Q = [1.0, 1.0 - 2.0 * G2], [1.0, -2.0 * G2, G2**2]
# name -> (stepper, LinearTest part, stages s, (P, Q) closed form or None, stage tableau A or None,
# tableau for stability_function or None). A stage tableau marks a stage-solving (implicit) method.
METHODS = {
    "ForwardEuler": (ForwardEuler(), "explicit", 1, ([1.0, 1.0], [1.0]), None, None),
    "RK2": (RK2(), "explicit", 2, ([_f(k) for k in range(3)], [1.0]), None, None),
    "SSPRK2": (SSPRK2(), "explicit", 2, ([_f(k) for k in range(3)], [1.0]), None, None),
    "ARS222_explicit": (IMEXARS222(solver=SOLVER), "explicit", 3, ([_f(k) for k in range(3)], [1.0]), None, None),
    "SSPRK3": (SSPRK3(), "explicit", 3, ([_f(k) for k in range(4)], [1.0]), None, None),
    "LowStorageRK3": (LowStorageRK3(), "explicit", 3, ([_f(k) for k in range(4)], [1.0]), None, None),
    "RK4": (RK4(), "explicit", 4, ([_f(k) for k in range(5)], [1.0]), None, None),
    "ARK3_explicit": (IMEXARK3(solver=SOLVER), "explicit", 4, _det_pq(ARK3_EXPLICIT), None, ARK3_EXPLICIT),
    "BackwardEuler": (BackwardEuler(solver=SOLVER), "implicit", 1, ([1.0], [1.0, -1.0]), ((1.0,),), None),
    "CrankNicolson": (CrankNicolson(solver=SOLVER), "implicit", 2, ([1.0, 0.5], [1.0, -0.5]), CRANK_NICOLSON.a, None),
    "SDIRK2": (SDIRK2(solver=SOLVER), "implicit", 2, (_SD2_P, _SD2_Q), SDIRK2_ALEXANDER.a, None),
    "SDIRK3": (
        SDIRK3(solver=SOLVER),
        "implicit",
        3,
        ([1.0, 1.0 - 3.0 * G3, 0.5 - 3.0 * G3 + 3.0 * G3**2], [1.0, -3.0 * G3, 3.0 * G3**2, -(G3**3)]),
        SDIRK3_ALEXANDER.a,
        None,
    ),
    "ARS222_implicit": (IMEXARS222(solver=SOLVER), "implicit", 3, (_SD2_P, _SD2_Q), ARS222_IMPLICIT.a, None),
    "ARK3_implicit": (IMEXARK3(solver=SOLVER), "implicit", 4, _det_pq(ARK3_IMPLICIT), ARK3_IMPLICIT.a, ARK3_IMPLICIT),
}
NAMES = list(METHODS)
IMPLICIT_NAMES = [n for n in NAMES if METHODS[n][4] is not None]
A_STABLE = ["BackwardEuler", "CrankNicolson", "SDIRK2", "SDIRK3", "ARS222_implicit", "ARK3_implicit"]
L_STABLE = ["BackwardEuler", "SDIRK2", "SDIRK3", "ARS222_implicit", "ARK3_implicit"]


def _params(z):
    return {"z": jnp.asarray([z.real, z.imag])}


def _measure(name, zs):
    """Return ``R(z)`` measured by one step from ``(1, 0)`` with ``dt = 1``, for every ``z`` in ``zs`` (vmapped)."""
    st, part = METHODS[name][0], METHODS[name][1]
    model = LinearTest(part=part)
    y0 = jnp.asarray([1.0, 0.0])

    def one(zr, zi):
        p = {"z": jnp.stack([zr, zi])}
        y, _ = st.step(model, y0, st.init(model, y0, 0.0, 1.0, p), 0.0, 1.0, p)
        return y

    zs = np.asarray(zs, dtype=complex)
    out = np.asarray(jax.jit(jax.vmap(one))(jnp.asarray(zs.real), jnp.asarray(zs.imag)))
    return out[:, 0] + 1j * out[:, 1]


def _poly(c, z):
    return sum(ck * z**k for k, ck in enumerate(c))


def _closed_form(name, z):
    """Return ``R(z)`` (closed form, or ``stability_function`` for ARK3) and the contract scale ``S_R``."""
    (p, q), tab = METHODS[name][3], METHODS[name][5]
    r = stability_function(tab, z) if tab is not None else _poly(p, z) / _poly(q, z)
    num = _poly([abs(c) for c in p], abs(z)) + abs(r) * _poly([abs(c) for c in q], abs(z))
    return r, num / abs(_poly(q, z))


def _max_stage_base(name, z):
    """Return ``max_i |base_i|`` for ``y' = z y``, ``y0 = 1``.

    ``Y = (I - z A)^{-1} 1`` and ``base_i = (1 - z a_ii) Y_i``.
    """
    a = np.asarray(METHODS[name][4], dtype=float)
    y = np.linalg.solve(np.eye(a.shape[0]) - z * a, np.ones(a.shape[0]))
    return float(np.max(np.abs((1.0 - z * np.diag(a)) * y)))


def _scale(name, z):
    """Return the round-off scale: ``S_R`` (explicit) or ``max(S_R, 2 max_i |base_i|)`` (stage solves)."""
    r, s_r = _closed_form(name, z)
    if METHODS[name][4] is not None:
        s_r = max(s_r, 2.0 * _max_stage_base(name, z))
    return r, s_r


def _n_ops(name):
    return 8 * METHODS[name][2] + 8


def _is_pole(name, z):
    """``Q(z) = 0`` to round-off: ``|Q(z)| <= roundoff_atol(2 deg Q, sum_k |q_k||z|^k)``."""
    q = METHODS[name][3][1]
    return abs(_poly(q, z)) <= roundoff_atol(2 * len(q), _poly([abs(c) for c in q], abs(z)), "float64")


def _point_sets(name):
    """``Z_box`` for every method, plus ``Z_imag`` and ``Z_neg`` for the stage-solving ones."""
    sets = {"Z_box": Z_BOX}
    if METHODS[name][4] is not None:
        sets |= {"Z_imag": Z_IMAG, "Z_neg": Z_NEG}
    return sets


@pytest.mark.parametrize("name", NAMES)
def test_stability_function_matches_closed_form(name):
    """One step on ``y' = z y`` equals ``R(z) y0`` with the literature closed form (HW II, IV.2-IV.3).

    Closed forms: ``1 + z`` (ForwardEuler), ``1 + z + z^2/2`` (RK2, SSPRK2, ARS222 explicit),
    ``sum_{k<=3} z^k/k!`` (SSPRK3, LowStorageRK3), ``sum_{k<=4} z^k/k!`` (RK4), ``1/(1 - z)``
    (BackwardEuler), ``(1 + z/2)/(1 - z/2)`` (CrankNicolson), ``(1 + (1 - 2g) z)/(1 - g z)^2`` (SDIRK2,
    ARS222 implicit), ``(1 + (1 - 3g) z + (1/2 - 3g + 3g^2) z^2)/(1 - g z)^3`` (SDIRK3); ARK3 parts
    against ``stability_function`` of the tableau. Points of ``Z_box`` where ``R`` has a pole
    (``z = 1`` for BackwardEuler, none for the others) are checked by
    ``test_stepper_raises_at_pole``. Round-off: the module docstring scales, ``n_ops = 8 s + 8``.
    """
    for label, pts in _point_sets(name).items():
        zs = np.asarray([z for z in pts if not _is_pole(name, z)])
        got = _measure(name, zs)
        for z, g in zip(zs, got, strict=True):
            r, scale = _scale(name, z)
            assert_roundoff(abs(g - r), scale=scale, n_ops=_n_ops(name), dtype="float64", label=f"{name}_{label}_{z}")


def test_stepper_raises_at_pole():
    """Backward Euler raises at ``z = 1``, the pole of ``R(z) = 1/(1 - z)`` in ``Z_box``.

    The stage matrix ``I - M`` is singular there and ``DenseLU(throw=True)`` raises
    (conductor ruling of 2026-11-19, amendments 17-19). No other method
    has a pole in ``Z_box`` (SDIRK poles ``1/g`` are 3.41, 2.29 and ARK3 ``1/gamma`` is 2.29).
    """
    poles = {name: [complex(z) for z in Z_BOX if _is_pole(name, z)] for name in NAMES}
    assert poles == {name: ([1.0 + 0.0j] if name == "BackwardEuler" else []) for name in NAMES}
    st = METHODS["BackwardEuler"][0]
    model = LinearTest(part="implicit")
    y0 = jnp.asarray([1.0, 0.0])
    with pytest.raises(eqx.EquinoxRuntimeError, match="non-finite"):
        st.step(model, y0, None, 0.0, 1.0, _params(1.0 + 0.0j))


# Independent exact transcriptions (A, b, order, reducer) of the Runge-Kutta tableaus of design
# section 3.1; ``g`` is the SDIRK3 root of its minimal polynomial (Alexander 1977).
R_ = sp.Rational
G_SYM = sp.Symbol("g")
SQRT2 = sp.sqrt(2)
G2_EX = 1 - 1 / SQRT2
D222 = 1 - 1 / (2 * G2_EX)
MINPOLY3 = G_SYM**3 - 3 * G_SYM**2 + R_(3, 2) * G_SYM - R_(1, 6)
GK = R_(1767732205903, 4055673282236)
ARK3_B = [R_(1471266399579, 7840856788654), R_(-4482444167858, 7529755066697), R_(11266239266428, 11593286722821), GK]
_A31_3 = -(6 * G_SYM**2 - 16 * G_SYM + 1) / 4
_A32_3 = (6 * G_SYM**2 - 20 * G_SYM + 5) / 4
EXACT = {
    "FORWARD_EULER": ([[0]], [1], 1, "rational"),
    "RK2_MIDPOINT": ([[0, 0], [R_(1, 2), 0]], [0, 1], 2, "rational"),
    "RK4_CLASSICAL": (
        [[0, 0, 0, 0], [R_(1, 2), 0, 0, 0], [0, R_(1, 2), 0, 0], [0, 0, 1, 0]],
        [R_(1, 6), R_(1, 3), R_(1, 3), R_(1, 6)],
        4,
        "rational",
    ),
    "WILLIAMSON_LSRK3": (
        [[0, 0, 0], [R_(1, 3), 0, 0], [R_(-3, 16), R_(15, 16), 0]],
        [R_(1, 6), R_(3, 10), R_(8, 15)],
        3,
        "rational",
    ),
    "SSPRK2_TABLEAU": ([[0, 0], [1, 0]], [R_(1, 2), R_(1, 2)], 2, "rational"),
    "SSPRK3_TABLEAU": (
        [[0, 0, 0], [1, 0, 0], [R_(1, 4), R_(1, 4), 0]],
        [R_(1, 6), R_(1, 6), R_(2, 3)],
        3,
        "rational",
    ),
    "SDIRK2_ALEXANDER": ([[G2_EX, 0], [1 - G2_EX, G2_EX]], [1 - G2_EX, G2_EX], 2, "sqrt2"),
    "SDIRK3_ALEXANDER": (
        [[G_SYM, 0, 0], [(1 - G_SYM) / 2, G_SYM, 0], [_A31_3, _A32_3, G_SYM]],
        [_A31_3, _A32_3, G_SYM],
        3,
        "cubic",
    ),
    "CRANK_NICOLSON": ([[0, 0], [R_(1, 2), R_(1, 2)]], [R_(1, 2), R_(1, 2)], 2, "rational"),
    "ARS222_EXPLICIT": ([[0, 0, 0], [G2_EX, 0, 0], [D222, 1 - D222, 0]], [D222, 1 - D222, 0], 2, "sqrt2"),
    "ARS222_IMPLICIT": ([[0, 0, 0], [0, G2_EX, 0], [0, 1 - G2_EX, G2_EX]], [0, 1 - G2_EX, G2_EX], 2, "sqrt2"),
    "ARK3_EXPLICIT": (
        [
            [0, 0, 0, 0],
            [R_(1767732205903, 2027836641118), 0, 0, 0],
            [R_(5535828885825, 10492691773637), R_(788022342437, 10882634858940), 0, 0],
            [
                R_(6485989280629, 16251701735622),
                R_(-4246266847089, 9704473918619),
                R_(10755448449292, 10357097424841),
                0,
            ],
        ],
        ARK3_B,
        3,
        "ark3",
    ),
    "ARK3_IMPLICIT": (
        [
            [0, 0, 0, 0],
            [GK, GK, 0, 0],
            [R_(2746238789719, 10658868560708), R_(-640167445237, 6845629431997), GK, 0],
            [*ARK3_B[:3], GK],
        ],
        ARK3_B,
        3,
        "ark3",
    ),
}
# The z^{p+1} coefficient of an ARK3 part must exceed the printed-rational bound by this factor
# (a named threshold that defines "nonzero" for the printed rationals, not an assertion tolerance).
NONZERO_FACTOR = 1.0e12


def _reduce(expr, kind):
    """Canonical form of an exact coefficient: zero iff it vanishes in the field of the tableau."""
    if kind == "sqrt2":
        return sp.nsimplify(sp.radsimp(sp.expand(expr)))
    if kind == "cubic":
        return sp.rem(sp.expand(expr), MINPOLY3, G_SYM)
    return sp.nsimplify(sp.expand(expr))


@pytest.mark.parametrize("name", sorted(EXACT))
def test_tableau_stability_is_order_p(name):
    """``R(z) - exp(z) = C z^{p+1} + O(z^{p+2})`` with ``C != 0`` (HW II, IV.2; Butcher 2016, section 238).

    ``R(z) = det(I - zA + z 1 b^T)/det(I - zA)`` in exact arithmetic (rationals, ``sqrt(2)``, or the
    SDIRK3 root reduced modulo its minimal polynomial); the SymPy series coefficients of ``z^0..z^p``
    vanish and that of ``z^{p+1}`` does not. The ARK3 rationals are printed to about 1e-26 by
    Kennedy and Carpenter, so their low coefficients are bounded by ``PRINTED_RATIONAL_RESIDUAL``
    (conductor ruling of 2026-11-19, amendments 17-19) and the ``z^{p+1}`` coefficient must exceed
    that bound by ``NONZERO_FACTOR``.
    """
    a, b, p, kind = EXACT[name]
    z = sp.Symbol("z")
    am, bm = sp.Matrix(a), sp.Matrix(b)
    n = am.shape[0]
    num = (sp.eye(n) - z * am + z * sp.ones(n, 1) * bm.T).det(method="berkowitz")
    den = (sp.eye(n) - z * am).det(method="berkowitz")
    ser = sp.series(num / den - sp.exp(z), z, 0, p + 2).removeO()
    coeffs = [_reduce(ser.coeff(z, k), kind) for k in range(p + 2)]
    lead = coeffs[p + 1]
    if kind == "ark3":
        for k, c in enumerate(coeffs[: p + 1]):
            assert_roundoff(float(c), scale=1.0, n_ops=1, dtype="float64", label=f"{name}_z{k}")
            assert abs(float(c)) <= PRINTED_RATIONAL_RESIDUAL, (name, k, float(c))
        assert abs(float(lead)) > NONZERO_FACTOR * PRINTED_RATIONAL_RESIDUAL, (name, float(lead))
    else:
        assert all(c == 0 for c in coeffs[: p + 1]), (name, coeffs)
        assert lead != 0, (name, lead)


def _abs_r_imag(name):
    """Return ``y -> |R(iy)|`` measured on the stepper (one jitted step per call)."""
    st, part = METHODS[name][0], METHODS[name][1]
    model = LinearTest(part=part)
    y0 = jnp.asarray([1.0, 0.0])

    @jax.jit
    def one(y):
        p = {"z": jnp.stack([jnp.zeros_like(y), y])}
        out, _ = st.step(model, y0, st.init(model, y0, 0.0, 1.0, p), 0.0, 1.0, p)
        return out

    def mod(y):
        out = np.asarray(one(jnp.asarray(y)))
        return math.hypot(float(out[0]), float(out[1]))

    return mod


def _bisect_unit_modulus(name, lo, hi):
    """Bisection for ``|R(iy)| = 1`` on ``[lo, hi]`` (``|R| <= 1`` at ``lo``, ``> 1`` at ``hi``)."""
    mod = _abs_r_imag(name)
    assert mod(lo) <= 1.0 < mod(hi), (name, mod(lo), mod(hi))
    for _ in range(BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if mod(mid) > 1.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _imag_axis_limit(order):
    """SymPy: ``|R(iy)|^2`` of ``R = sum_{k<=order} z^k/k!`` and its positive roots of ``|R(iy)| = 1``."""
    y = sp.Symbol("y", positive=True)
    r = sp.expand(sum((sp.I * y) ** k / sp.factorial(k) for k in range(order + 1)))
    mod2 = sp.expand(sp.re(r) ** 2 + sp.im(r) ** 2)
    return y, mod2, sp.solve(sp.Eq(mod2, 1), y)


def test_rk4_imaginary_axis_limit():
    """RK4 imaginary-axis limit ``y* = 2 sqrt(2)`` (HW II, IV.2, Theorem 2.2: ``s = p = 4`` fixes ``R``).

    Registry-free (KICKOFF Appendix G derivation route; no ``reference()`` call). SymPy derives
    ``|R(iy)|^2 = 1 - y^6/72 + y^8/576`` and ``|R(iy)|^2 - 1 = y^6 (y^2 - 8)/576``, whose only positive root
    is exactly ``2 sqrt(2)``. Measured: bisection on ``[2.5, 3.0]``, 200 steps, on ``|R(iy)|`` of the
    ``RK4`` stepper; round-off ``scale = sum_k y*^k/k! = 14.3``, ``n_ops = 40`` (contract; prototype
    -4.4e-16).
    """
    y, mod2, roots = _imag_axis_limit(4)
    assert sp.expand(mod2 - (1 - y**6 / 72 + y**8 / 576)) == 0
    assert sp.expand(mod2 - 1 - y**6 * (y**2 - 8) / 576) == 0
    assert roots == [2 * sp.sqrt(2)]
    y_star = float(roots[0])
    scale = sum(y_star**k / math.factorial(k) for k in range(5))
    y_meas = _bisect_unit_modulus("RK4", 2.5, 3.0)
    assert_roundoff(y_meas - y_star, scale=scale, n_ops=LIMIT_N_OPS, dtype="float64", label="rk4_imag_limit")


@pytest.mark.parametrize("name", ["SSPRK3", "LowStorageRK3"])
def test_rk3_imaginary_axis_limit(name):
    """Three-stage third-order RK imaginary-axis limit ``sqrt(3)`` (derived, Appendix G rule; no registry key).

    SymPy: ``|R(iy)|^2 = 1 - y^4/12 + y^6/36`` with ``R = sum_{k<=3} z^k/k!``, positive root of ``|R| = 1``
    exactly ``sqrt(3)``. Round-off ``scale = sum_{k<=3} 3^{k/2}/k!``, ``n_ops = 40``.
    """
    y, mod2, roots = _imag_axis_limit(3)
    assert sp.expand(mod2 - (1 - y**4 / 12 + y**6 / 36)) == 0
    assert roots == [sp.sqrt(3)]
    scale = sum(3.0 ** (k / 2) / math.factorial(k) for k in range(4))
    # Bracket [1.5, 2.0], not the contract's "as above" [2.5, 3.0]: that interval does not contain
    # sqrt(3) = 1.732 (conductor ruling of 2026-11-19, amendments 17-19).
    y_meas = _bisect_unit_modulus(name, 1.5, 2.0)
    assert_roundoff(y_meas - math.sqrt(3.0), scale=scale, n_ops=LIMIT_N_OPS, dtype="float64", label=f"{name}_imag")


def _mod2_forward_euler(y):
    return 1.0 + y**2


def _mod2_rk2(y):
    return 1.0 + y**4 / 4.0


@pytest.mark.parametrize(("name", "mod2"), [("ForwardEuler", _mod2_forward_euler), ("RK2", _mod2_rk2)])
def test_explicit_unstable_on_imaginary_axis(name, mod2):
    """``|R(iy)| > 1`` for every ``y > 0`` (derived: ``|R(iy)|^2 = 1 + y^2`` and ``1 + y^4/4``).

    On ``Z_imag`` the measured ``|R(iy)|^2`` equals the derived value at round-off (``scale = |R|^2``,
    ``n_ops = 2 (8 s + 8)``) and ``|R(iy)|^2 - 1`` exceeds the round-off tolerance (the growth is resolved).
    """
    got = _measure(name, Z_IMAG)
    n_ops = 2 * _n_ops(name)
    for z, g in zip(Z_IMAG, got, strict=True):
        m2, want = abs(g) ** 2, mod2(z.imag)
        assert_roundoff(m2 - want, scale=want, n_ops=n_ops, dtype="float64", label=f"{name}_mod2_{z}")
        assert m2 - 1.0 > roundoff_atol(n_ops, want, "float64"), (name, z, m2)


@pytest.mark.parametrize("name", A_STABLE)
def test_a_stability(name):
    """A-stability: ``|R(z)| <= 1`` for ``Re z <= 0`` (HW II, IV.3, Definition 3.3).

    ``max(|R(z)| - 1, 0)`` is at round-off on ``Z_imag`` and on the ``Re z < 0`` points of ``Z_box``
    (scale ``max(S_R, 2 max_i |base_i|)``, module docstring; ``n_ops = 8 s + 8``). Prototype:
    ``max |R(iy)|`` on ``[0, 100]`` is 1.000000000000000 for SDIRK2, SDIRK3, ARS222-I, ARK3-I.
    """
    zs = np.concatenate([Z_IMAG, Z_BOX[Z_BOX.real < 0.0]])
    got = _measure(name, zs)
    for z, g in zip(zs, got, strict=True):
        _, scale = _scale(name, z)
        excess = max(abs(g) - 1.0, 0.0)
        assert_roundoff(excess, scale=scale, n_ops=_n_ops(name), dtype="float64", label=f"{name}_A_{z}")


@pytest.mark.parametrize("name", L_STABLE)
def test_l_stability(name):
    """L-stability: A-stable and ``R(z) -> 0`` as ``z -> -inf`` (HW II, IV.3, Definition 3.7).

    ``|R(-x)| = O(1/x)``: ``assert_convergence_order(hs = 1/x, errs = |R(-x)|, expected = 1,
    reference_abs = 1)`` on ``Z_neg`` (prototype ``x |R(-x)|``: ARK3-I 2.65 to 2.87, ARS222-I 4.41 to
    4.83; ``x = 1e8`` is excluded, contract).
    """
    errs = np.abs(_measure(name, Z_NEG))
    assert_convergence_order(1.0 / X_NEG, errs, expected=1.0, reference_abs=1.0, label=f"{name}_L_stability")


def test_crank_nicolson_not_l_stable():
    """Negative control: Crank-Nicolson is A-stable but not L-stable, ``|R(-x)| -> 1`` (HW II, IV.3).

    ``|R(-x)| = |x/2 - 1|/(1 + x/2)`` at round-off on ``Z_neg`` (scale ``max(S_R, 2 max_i |base_i|)``,
    ``n_ops = 24``) and ``|R(-1e6)| > 0.9999`` (contract threshold).
    """
    got = _measure("CrankNicolson", Z_NEG)
    for x, z, g in zip(X_NEG, Z_NEG, got, strict=True):
        _, scale = _scale("CrankNicolson", z)
        want = abs(x / 2.0 - 1.0) / (1.0 + x / 2.0)
        assert_roundoff(abs(g) - want, scale=scale, n_ops=_n_ops("CrankNicolson"), dtype="float64", label=f"CN_{x}")
    assert abs(got[-1]) > CN_NOT_L_STABLE_THRESHOLD


BDF2_N_OPS = 20


def _bdf2_matrix():
    """Return ``z -> J``, the 4 x 4 real matrix of the started BDF2 map ``(y_n, y_{n-1}) -> (y_{n+1}, y_n)``."""
    st = BDF2(solver=SOLVER)
    model = LinearTest(part="implicit")

    @jax.jit
    def jac(zr, zi):
        p = {"z": jnp.stack([zr, zi])}

        def step_map(v):
            y, ss = st.step(model, v[:2], BDF2State(previous=v[2:], started=jnp.asarray(True)), 0.0, 1.0, p)
            return jnp.concatenate([y, ss.previous])

        return jax.jacfwd(step_map)(jnp.asarray([1.0, 0.0, 0.5, 0.2]))

    return jac


def test_bdf2_roots():
    """BDF2 step map eigenvalues are the roots of ``(3/2 - z) r^2 - 2 r + 1/2 = 0`` (HW II, V.1).

    The started map on ``(y_n, y_{n-1})`` (real form, 4 x 4, from ``jax.jacfwd``) has eigenvalues
    ``r(z)`` and ``r(conj z)``: sorted moduli at round-off (``scale = 1 + |z|``, ``n_ops = 20``) on
    ``Z_imag`` and ``Z_neg``. A-stability: ``max(max |r| - 1, 0)`` at round-off on ``Z_imag``
    (prototype ``max |r|`` 0.933, 0.301, 0.023 at ``y = 1, 10, 1000``). On ``Z_neg`` (``x > 1/2``) the
    roots are complex with equal moduli and product ``1/(2 (3/2 + x))``, so
    ``max |r| = (2 (3/2 + x))^(-1/2)`` exactly, checked at round-off, and its decay in ``1/x`` has
    order 0.5 (``assert_convergence_order``, ``reference_abs = 1``).
    """
    jac = _bdf2_matrix()
    max_r = {}
    for z in np.concatenate([Z_IMAG, Z_NEG]):
        ev = np.sort(np.abs(np.linalg.eigvals(np.asarray(jac(z.real, z.imag)))))
        roots = np.concatenate([np.roots([1.5 - z, -2.0, 0.5]), np.roots([1.5 - np.conj(z), -2.0, 0.5])])
        want = np.sort(np.abs(roots))
        scale = 1.0 + abs(z)
        assert_roundoff(
            float(np.max(np.abs(ev - want))), scale=scale, n_ops=BDF2_N_OPS, dtype="float64", label=f"bdf2_{z}"
        )
        max_r[complex(z)] = float(ev[-1])
        if z.real == 0.0:
            excess = max(float(ev[-1]) - 1.0, 0.0)
            assert_roundoff(excess, scale=scale, n_ops=BDF2_N_OPS, dtype="float64", label=f"bdf2_A_{z}")
    decay = []
    for x, z in zip(X_NEG, Z_NEG, strict=True):
        closed = (2.0 * (1.5 + x)) ** -0.5
        got = max_r[complex(z)]
        assert_roundoff(got - closed, scale=1.0 + abs(z), n_ops=BDF2_N_OPS, dtype="float64", label=f"bdf2_closed_{x}")
        decay.append(got)
    assert_convergence_order(1.0 / X_NEG, decay, expected=0.5, reference_abs=1.0, label="bdf2_root_decay")
