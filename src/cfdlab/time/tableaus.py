"""Butcher tableaus, order conditions and stability functions for the Phase 02 time steppers.

Discretization: none. The module holds plain frozen coefficient data for explicit, low-storage,
strong-stability-preserving (SSP), diagonally implicit (DIRK) and additive (IMEX) Runge-Kutta
methods, plus NumPy helpers that evaluate the classical order conditions up to order four, the
order-three IMEX coupling conditions and the linear stability function. Design order: the
methods listed below are exact in their literature order; rational tableaus are built from
exact ``fractions.Fraction`` values and converted to ``float`` once, algebraic ones (powers of
``sqrt(2)`` and the cubic root of Alexander's SDIRK3) from ``Fraction`` approximations carrying
at least 40 digits. AD modes: not applicable (pure Python and NumPy, no traced values).
Invariants: every row sum of ``a`` equals ``c`` to the Higham ``gamma_s`` round-off bound
(enforced at construction), and every tableau meets its order conditions to round-off while
failing the next order (checked in tests/unit/time/test_tableaus.py in exact arithmetic).
Limitations: order conditions are implemented for ``p <= 4`` only; the ARK3(2)4L[2]SA
coefficients are the printed rationals, whose row sums vanish only to about 1e-26 (see ``_ARK3_I``).

Sources of each tableau (DOIs).

References
----------
- Butcher, J. C., 1963, Coefficients for the study of Runge-Kutta integration processes,
  J. Austral. Math. Soc. 3, 185-201, doi:10.1017/S1446788700027932 (classical RK4, midpoint,
  order conditions).
- Butcher, J. C., 2016, Numerical Methods for Ordinary Differential Equations, 3rd ed., Wiley,
  doi:10.1002/9781119121534 (order conditions, stability function).
- Williamson, J. H., 1980, Low-storage Runge-Kutta schemes, J. Comput. Phys. 35, 48-56,
  doi:10.1016/0021-9991(80)90033-9 (2N-storage RK3).
- Shu, C.-W. and Osher, S., 1988, Efficient implementation of essentially non-oscillatory
  shock-capturing schemes, J. Comput. Phys. 77, 439-471, doi:10.1016/0021-9991(88)90177-5
  (SSP-RK2 and SSP-RK3).
- Gottlieb, S., Shu, C.-W. and Tadmor, E., 2001, Strong stability-preserving high-order time
  discretization methods, SIAM Rev. 43, 89-112, doi:10.1137/S003614450036757X.
- Alexander, R., 1977, Diagonally implicit Runge-Kutta methods for stiff O.D.E.'s, SIAM J.
  Numer. Anal. 14, 1006-1021, doi:10.1137/0714068 (SDIRK2 and SDIRK3).
- Ascher, U. M., Ruuth, S. J. and Spiteri, R. J., 1997, Implicit-explicit Runge-Kutta methods
  for time-dependent partial differential equations, Appl. Numer. Math. 25, 151-167,
  doi:10.1016/S0168-9274(97)00056-1 (ARS(2,2,2), section 2.6).
- Kennedy, C. A. and Carpenter, M. H., 2003, Additive Runge-Kutta schemes for
  convection-diffusion-reaction equations, Appl. Numer. Math. 44, 139-181,
  doi:10.1016/S0168-9274(02)00138-1 (ARK3(2)4L[2]SA, Appendix C).
- Higham, N. J., 2002, Accuracy and Stability of Numerical Algorithms, 2nd ed., SIAM,
  doi:10.1137/1.9780898718027 (gamma_n bound).
"""

import dataclasses
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import numpy.typing as npt

__all__ = [
    "ARK3_EXPLICIT",
    "ARK3_IMPLICIT",
    "ARS222_EXPLICIT",
    "ARS222_IMPLICIT",
    "CRANK_NICOLSON",
    "FORWARD_EULER",
    "RK2_MIDPOINT",
    "RK4_CLASSICAL",
    "SDIRK2_ALEXANDER",
    "SDIRK3_ALEXANDER",
    "SSPRK2_TABLEAU",
    "SSPRK3_TABLEAU",
    "WILLIAMSON_LSRK3",
    "WILLIAMSON_LSRK3_A",
    "WILLIAMSON_LSRK3_B",
    "ButcherTableau",
    "coupling_conditions",
    "order_conditions",
    "stability_function",
]

_F64 = npt.NDArray[np.float64]


def _gamma_s(s: int) -> float:
    """Return ``gamma_s = s u / (1 - s u)`` for float64 (Higham 2002, Lemma 3.1), ``u = eps / 2``."""
    nu = s * float(np.finfo(np.float64).eps) / 2.0
    return nu / (1.0 - nu)


@dataclasses.dataclass(frozen=True, slots=True)
class ButcherTableau:
    """Coefficients ``(a, b, c)`` of an s-stage Runge-Kutta method with its classical order.

    Parameters
    ----------
    a : tuple of tuple of float
        ``s x s`` stage matrix (strictly lower triangular for explicit methods, lower
        triangular with a diagonal for DIRK methods).
    b : tuple of float
        Weights, length ``s``.
    c : tuple of float
        Nodes, length ``s``; equal to the row sums of ``a`` up to round-off.
    order : int
        Classical order of the method.

    Raises
    ------
    ValueError
        If ``a`` is not square, ``len(b) != s``, ``len(c) != s``, or a row sum of ``a`` differs
        from ``c`` by more than ``2 gamma_s (sum_j |a_ij| + |c_i|)`` with ``gamma_s = s u / (1 - s u)``
        and ``u`` the float64 unit round-off (computed from ``numpy.finfo``).

    Notes
    -----
    The stage equations are ``Y_i = y_n + dt sum_j a_ij F(Y_j, t_n + c_j dt)`` and
    ``y_{n+1} = y_n + dt sum_i b_i F(Y_i, t_n + c_i dt)``.

    References
    ----------
    - Butcher, J. C., 2016, Numerical Methods for Ordinary Differential Equations, 3rd ed.,
      Wiley, doi:10.1002/9781119121534
    """

    a: tuple[tuple[float, ...], ...]
    b: tuple[float, ...]
    c: tuple[float, ...]
    order: int

    def __post_init__(self) -> None:
        """Validate shapes and the row-sum condition ``A 1 = c`` to the round-off bound."""
        s = len(self.a)
        if any(len(row) != s for row in self.a):
            raise ValueError(f"a must be square (s x s with s={s}); row lengths {[len(r) for r in self.a]}")
        if len(self.b) != s:
            raise ValueError(f"len(b) = {len(self.b)} != s = {s}")
        if len(self.c) != s:
            raise ValueError(f"len(c) = {len(self.c)} != s = {s}")
        g = _gamma_s(s)
        for i, row in enumerate(self.a):
            bound = 2.0 * g * (sum(abs(x) for x in row) + abs(self.c[i]))
            diff = abs(sum(row) - self.c[i])
            if diff > bound:
                raise ValueError(f"row sum of a (row {i}) differs from c[{i}] by {diff:.3e} > bound {bound:.3e}")


def _build(
    a: tuple[tuple[Fraction, ...], ...], b: tuple[Fraction, ...], c: tuple[Fraction, ...], order: int
) -> ButcherTableau:
    """Convert exact Fraction coefficients to floats once (correct rounding)."""
    return ButcherTableau(
        a=tuple(tuple(float(x) for x in row) for row in a),
        b=tuple(float(x) for x in b),
        c=tuple(float(x) for x in c),
        order=order,
    )


def _arrays(t: ButcherTableau) -> tuple[_F64, _F64, _F64]:
    return np.asarray(t.a, dtype=np.float64), np.asarray(t.b, dtype=np.float64), np.asarray(t.c, dtype=np.float64)


def order_conditions(t: ButcherTableau, p: int) -> dict[str, float]:
    """Return the signed residuals (lhs minus rhs) of every order condition up to order ``p``.

    Parameters
    ----------
    t : ButcherTableau
        Tableau to test.
    p : int
        Highest order, ``1 <= p <= 4``.

    Returns
    -------
    dict of str to float
        One entry per rooted tree of order ``<= p``; the key names the condition,
        for example ``"b.A.c = 1/6"``. A method has order ``p`` iff all residuals vanish.

    Raises
    ------
    ValueError
        If ``p`` is outside ``1..4``.

    Notes
    -----
    With ``c = A 1`` the conditions are ``sum_i b_i = 1`` (order 1), ``b.c = 1/2`` (2),
    ``b.c^2 = 1/3`` and ``b.A c = 1/6`` (3), and ``b.c^3 = 1/4``, ``b.(c * A c) = 1/8``,
    ``b.A c^2 = 1/12``, ``b.A A c = 1/24`` (4); see Butcher (2016), section 31.

    References
    ----------
    - Butcher, J. C., 2016, Numerical Methods for Ordinary Differential Equations, 3rd ed.,
      Wiley, doi:10.1002/9781119121534
    """
    if not 1 <= p <= 4:
        raise ValueError(f"p must be in 1..4, got {p}")
    a, b, c = _arrays(t)
    ac = a @ c
    res: dict[str, float] = {"sum b = 1": float(b.sum() - 1.0)}
    if p >= 2:
        res["b.c = 1/2"] = float(b @ c - 1.0 / 2.0)
    if p >= 3:
        res["b.c^2 = 1/3"] = float(b @ (c * c) - 1.0 / 3.0)
        res["b.A.c = 1/6"] = float(b @ ac - 1.0 / 6.0)
    if p >= 4:
        res["b.c^3 = 1/4"] = float(b @ c**3 - 1.0 / 4.0)
        res["b.(c*A.c) = 1/8"] = float(b @ (c * ac) - 1.0 / 8.0)
        res["b.A.c^2 = 1/12"] = float(b @ (a @ (c * c)) - 1.0 / 12.0)
        res["b.A.A.c = 1/24"] = float(b @ (a @ ac) - 1.0 / 24.0)
    return res


def coupling_conditions(explicit: ButcherTableau, implicit: ButcherTableau) -> dict[str, float]:
    """Return residuals of the IMEX conditions up to order 3 that mix the two tableaus.

    Parameters
    ----------
    explicit, implicit : ButcherTableau
        Explicit and implicit parts of an additive Runge-Kutta method with the same number of stages.

    Returns
    -------
    dict of str to float
        Signed residuals: ``max |c_E - c_I|`` and ``max |b_E - b_I|`` (shared nodes and weights),
        the mixed order-2 conditions ``b_E.c_I = 1/2`` and ``b_I.c_E = 1/2``, the mixed order-3
        bushy conditions ``b_X.(c_E * c_I) = 1/3`` and the mixed tall conditions
        ``b_E.A_I.c = 1/6`` and ``b_I.A_E.c = 1/6``. Together with ``order_conditions`` of each part
        they are the order-3 conditions of the additive method.

    Raises
    ------
    ValueError
        If the stage counts differ.

    References
    ----------
    - Kennedy, C. A. and Carpenter, M. H., 2003, Appl. Numer. Math. 44, 139-181,
      doi:10.1016/S0168-9274(02)00138-1
    """
    if len(explicit.b) != len(implicit.b):
        raise ValueError(f"stage counts differ: {len(explicit.b)} vs {len(implicit.b)}")
    ae, be, ce = _arrays(explicit)
    ai, bi, ci = _arrays(implicit)
    return {
        "max|c_E - c_I|": float(np.max(np.abs(ce - ci))),
        "max|b_E - b_I|": float(np.max(np.abs(be - bi))),
        "b_E.c_I = 1/2": float(be @ ci - 1.0 / 2.0),
        "b_I.c_E = 1/2": float(bi @ ce - 1.0 / 2.0),
        "b_E.(c_E*c_I) = 1/3": float(be @ (ce * ci) - 1.0 / 3.0),
        "b_I.(c_E*c_I) = 1/3": float(bi @ (ce * ci) - 1.0 / 3.0),
        "b_E.A_I.c = 1/6": float(be @ (ai @ ce) - 1.0 / 6.0),
        "b_I.A_E.c = 1/6": float(bi @ (ae @ ci) - 1.0 / 6.0),
    }


def stability_function(t: ButcherTableau, z: complex | float) -> complex:
    """Evaluate ``R(z) = 1 + z b^T (I - z A)^{-1} 1`` of the method on ``y' = lambda y``, ``z = lambda dt``.

    Parameters
    ----------
    t : ButcherTableau
        Method.
    z : complex or float
        Point ``lambda dt`` of the complex plane.

    Returns
    -------
    complex
        The stability function value.

    Raises
    ------
    numpy.linalg.LinAlgError
        If ``I - z A`` is singular.

    References
    ----------
    - Butcher, J. C., 2016, Numerical Methods for Ordinary Differential Equations, 3rd ed.,
      Wiley, doi:10.1002/9781119121534
    """
    a, b, _ = _arrays(t)
    s = a.shape[0]
    y = np.linalg.solve(np.eye(s, dtype=np.complex128) - complex(z) * a, np.ones(s, dtype=np.complex128))
    return complex(1.0 + complex(z) * (b @ y))


# ---------------------------------------------------------------------------------------------
# Exact constants. Digits of sqrt(2) and of the SDIRK3 root come from 50-digit decimals.

_ZERO = Fraction(0)
_ONE = Fraction(1)
_HALF = Fraction(1, 2)


def _sqrt2() -> Fraction:
    with localcontext() as ctx:
        ctx.prec = 60
        return Fraction(Decimal(2).sqrt())


_G2 = _ONE - 1 / _sqrt2()  # 1 - 1/sqrt(2), SDIRK2 and ARS(2,2,2)
# Root of x^3 - 3x^2 + 3x/2 - 1/6 in (0.4, 0.5) (Alexander 1977), 20 digits as printed, refined below.
_G3_0 = Fraction("0.43586652150845899941601945119355684")


def _refine_cubic_root(g: Fraction) -> Fraction:
    """Newton steps in exact rational arithmetic on x^3 - 3x^2 + 3x/2 - 1/6 (quadratic convergence)."""
    for _ in range(3):
        f = g**3 - 3 * g**2 + Fraction(3, 2) * g - Fraction(1, 6)
        df = 3 * g**2 - 6 * g + Fraction(3, 2)
        g = Fraction(round((g - f / df) * 10**60), 10**60)
    return g


_G3 = _refine_cubic_root(_G3_0)

FORWARD_EULER: ButcherTableau = _build(((_ZERO,),), (_ONE,), (_ZERO,), 1)
"""Forward Euler (Butcher 1963, doi:10.1017/S1446788700027932)."""

RK2_MIDPOINT: ButcherTableau = _build(((_ZERO, _ZERO), (_HALF, _ZERO)), (_ZERO, _ONE), (_ZERO, _HALF), 2)
"""Explicit midpoint rule (Butcher 1963, doi:10.1017/S1446788700027932)."""

RK4_CLASSICAL: ButcherTableau = _build(
    (
        (_ZERO, _ZERO, _ZERO, _ZERO),
        (_HALF, _ZERO, _ZERO, _ZERO),
        (_ZERO, _HALF, _ZERO, _ZERO),
        (_ZERO, _ZERO, _ONE, _ZERO),
    ),
    (Fraction(1, 6), Fraction(1, 3), Fraction(1, 3), Fraction(1, 6)),
    (_ZERO, _HALF, _HALF, _ONE),
    4,
)
"""Classical fourth-order Runge-Kutta (Butcher 1963, doi:10.1017/S1446788700027932)."""

_WILL_A_F = (_ZERO, Fraction(-5, 9), Fraction(-153, 128))
_WILL_B_F = (Fraction(1, 3), Fraction(15, 16), Fraction(8, 15))
WILLIAMSON_LSRK3_A: tuple[float, float, float] = (0.0, float(_WILL_A_F[1]), float(_WILL_A_F[2]))
"""Williamson 2N coefficients A = (0, -5/9, -153/128) (Williamson 1980, doi:10.1016/0021-9991(80)90033-9)."""
WILLIAMSON_LSRK3_B: tuple[float, float, float] = (float(_WILL_B_F[0]), float(_WILL_B_F[1]), float(_WILL_B_F[2]))
"""Williamson 2N coefficients B = (1/3, 15/16, 8/15) (Williamson 1980, doi:10.1016/0021-9991(80)90033-9)."""


def _williamson_to_butcher(a2n: tuple[Fraction, ...], b2n: tuple[Fraction, ...]) -> ButcherTableau:
    """Unroll ``q_i = A_i q_{i-1} + dt f_{i-1}``, ``u_i = u_{i-1} + B_i q_i`` into Butcher form, exactly.

    The coefficient of ``dt f_j`` in ``u_i`` is ``sum_{l=j..i} B_l prod_{m=j+1..l} A_m``.
    """
    s = len(a2n)

    def weight(i: int, j: int) -> Fraction:
        """Coefficient of ``dt f_j`` in ``u_i`` (0-based stages, ``j <= i``)."""
        total = _ZERO
        for k in range(j, i + 1):
            prod = b2n[k]
            for m in range(j + 1, k + 1):
                prod *= a2n[m]
            total += prod
        return total

    a = tuple(tuple(weight(i - 1, j) if j < i else _ZERO for j in range(s)) for i in range(s))
    b = tuple(weight(s - 1, j) for j in range(s))
    c = tuple(sum(row, _ZERO) for row in a)
    return _build(a, b, c, 3)


WILLIAMSON_LSRK3: ButcherTableau = _williamson_to_butcher(_WILL_A_F, _WILL_B_F)
"""Butcher form of the Williamson 2N RK3, a = ((0,0,0),(1/3,0,0),(-3/16,15/16,0)), b = (1/6,3/10,8/15)."""

SSPRK2_TABLEAU: ButcherTableau = _build(((_ZERO, _ZERO), (_ONE, _ZERO)), (_HALF, _HALF), (_ZERO, _ONE), 2)
"""SSP-RK2 (Heun; Shu and Osher 1988, doi:10.1016/0021-9991(88)90177-5)."""

SSPRK3_TABLEAU: ButcherTableau = _build(
    (
        (_ZERO, _ZERO, _ZERO),
        (_ONE, _ZERO, _ZERO),
        (Fraction(1, 4), Fraction(1, 4), _ZERO),
    ),
    (Fraction(1, 6), Fraction(1, 6), Fraction(2, 3)),
    (_ZERO, _ONE, _HALF),
    3,
)
"""SSP-RK3 (Shu and Osher 1988, doi:10.1016/0021-9991(88)90177-5; Gottlieb et al. 2001, doi:10.1137/S003614450036757X)."""  # noqa: E501

SDIRK2_ALEXANDER: ButcherTableau = _build(
    ((_G2, _ZERO), (_ONE - _G2, _G2)),
    (_ONE - _G2, _G2),
    (_G2, _ONE),
    2,
)
"""L-stable two-stage SDIRK, gamma = 1 - 1/sqrt(2) (Alexander 1977, doi:10.1137/0714068)."""

_A31_3 = -(6 * _G3**2 - 16 * _G3 + 1) / 4
_A32_3 = (6 * _G3**2 - 20 * _G3 + 5) / 4
SDIRK3_ALEXANDER: ButcherTableau = _build(
    (
        (_G3, _ZERO, _ZERO),
        ((_ONE - _G3) / 2, _G3, _ZERO),
        (_A31_3, _A32_3, _G3),
    ),
    (_A31_3, _A32_3, _G3),
    (_G3, (_ONE + _G3) / 2, _ONE),
    3,
)
"""L-stable three-stage SDIRK, gamma = 0.43586652150845899942 (Alexander 1977, doi:10.1137/0714068)."""

CRANK_NICOLSON: ButcherTableau = _build(((_ZERO, _ZERO), (_HALF, _HALF)), (_HALF, _HALF), (_ZERO, _ONE), 2)
"""Trapezoidal rule as a two-stage ESDIRK (Butcher 2016, doi:10.1002/9781119121534)."""

_D222 = _ONE - 1 / (2 * _G2)
ARS222_EXPLICIT: ButcherTableau = _build(
    (
        (_ZERO, _ZERO, _ZERO),
        (_G2, _ZERO, _ZERO),
        (_D222, _ONE - _D222, _ZERO),
    ),
    (_D222, _ONE - _D222, _ZERO),
    (_ZERO, _G2, _ONE),
    2,
)
"""Explicit part of ARS(2,2,2) (Ascher, Ruuth and Spiteri 1997, section 2.6, doi:10.1016/S0168-9274(97)00056-1)."""

ARS222_IMPLICIT: ButcherTableau = _build(
    (
        (_ZERO, _ZERO, _ZERO),
        (_ZERO, _G2, _ZERO),
        (_ZERO, _ONE - _G2, _G2),
    ),
    (_ZERO, _ONE - _G2, _G2),
    (_ZERO, _G2, _ONE),
    2,
)
"""Implicit part of ARS(2,2,2) (Ascher, Ruuth and Spiteri 1997, section 2.6, doi:10.1016/S0168-9274(97)00056-1)."""

# Kennedy and Carpenter 2003, Appendix C, ARK3(2)4L[2]SA. gamma = 1767732205903/4055673282236.
_GK = Fraction(1767732205903, 4055673282236)
_ARK3_B = (
    Fraction(1471266399579, 7840856788654),
    Fraction(-4482444167858, 7529755066697),
    Fraction(11266239266428, 11593286722821),
    _GK,
)
_ARK3_C = (_ZERO, 2 * _GK, Fraction(3, 5), _ONE)
_ARK3_E = (
    (_ZERO, _ZERO, _ZERO, _ZERO),
    (Fraction(1767732205903, 2027836641118), _ZERO, _ZERO, _ZERO),
    (Fraction(5535828885825, 10492691773637), Fraction(788022342437, 10882634858940), _ZERO, _ZERO),
    (
        Fraction(6485989280629, 16251701735622),
        Fraction(-4246266847089, 9704473918619),
        Fraction(10755448449292, 10357097424841),
        _ZERO,
    ),
)
# a31 as printed in Kennedy and Carpenter, NASA/TM-2001-211038, Appendix D, table ARK3(2)4L[2]SA - ESDIRK
# (journal version: Appendix C); read from the scanned page image (the PDF text layer is unreliable).
# Its row sum a31 + a32 + gamma - c3 is -7.4e-27 in exact arithmetic (printed rationals are rounded).
_ARK3_I = (
    (_ZERO, _ZERO, _ZERO, _ZERO),
    (_GK, _GK, _ZERO, _ZERO),
    (Fraction(2746238789719, 10658868560708), Fraction(-640167445237, 6845629431997), _GK, _ZERO),
    (*_ARK3_B[:3], _GK),
)

ARK3_EXPLICIT: ButcherTableau = _build(_ARK3_E, _ARK3_B, _ARK3_C, 3)
"""Explicit part of ARK3(2)4L[2]SA (Kennedy and Carpenter 2003, Appendix C, doi:10.1016/S0168-9274(02)00138-1)."""

ARK3_IMPLICIT: ButcherTableau = _build(_ARK3_I, _ARK3_B, _ARK3_C, 3)
"""ESDIRK part of ARK3(2)4L[2]SA (Kennedy and Carpenter 2003, Appendix C, doi:10.1016/S0168-9274(02)00138-1)."""
