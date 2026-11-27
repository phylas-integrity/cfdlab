# why: jax.numpy signatures are partially Unknown to pyright (docs/decisions/tooling.md)
# pyright: reportUnknownMemberType=false
"""Exponential time differencing: ETD1, ETDRK2, ETDRK3 and ETDRK4 with contour phi functions.

Discretization: the semi-discrete system ``ds/dt = L s + N(s, t)`` with an injected diagonal
linear operator ``L`` (``DiagonalLinearOperator``) treated exactly and ``N = explicit_rhs`` treated
explicitly (Cox and Matthews 2002). The phi functions ``phi_k(z) = (e^z - sum_{m<k} z^m/m!)/z^k``
are evaluated by the contour average of Kassam and Trefethen (2005), section 3, on the full circle
of ``n_points`` points and radius ``radius`` around each ``z``. Design order: 1, 2, 3, 4 for ETD1,
ETDRK2, ETDRK3, ETDRK4 (non-stiff limit; Cox-Matthews ETDRK4 can show order reduction at
intermediate stiffness, Hochbruck and Ostermann 2010). AD modes: forward and reverse (pure jnp;
the coefficients differentiate through the contour average, including with respect to the
eigenvalues). Invariants: exact for ``N`` constant in time and state (variation of constants);
at ``L = 0`` the methods reduce to forward Euler, Heun, Kutta's third-order method and classical
RK4; float32 states stay float32 when ``L`` is float32 and ``dt`` is a Python float.
Limitations: ``L`` must be diagonal and broadcastable to every state leaf; the stepper state
(``ETDCoefficients``) is valid only for the ``dt`` passed to ``init``; the steppers never evaluate
``implicit_rhs``, so consistency ``implicit_rhs(s) == L s`` is the caller's responsibility
(``check_linear_part``); a complex ``z`` at distance exactly ``radius`` from 0 along a contour
node direction puts a node at 0 and gives non-finite values; ``Re z`` large enough to overflow
``exp`` is not supported.

References
----------
- Cox, S. M. and Matthews, P. C., 2002, Exponential time differencing for stiff systems,
  Journal of Computational Physics 176, 430-455, doi:10.1006/jcph.2002.6995.
- Kassam, A.-K. and Trefethen, L. N., 2005, Fourth-order time-stepping for stiff PDEs, SIAM
  Journal on Scientific Computing 26, 1214-1233, doi:10.1137/S1064827502410633.
- Hochbruck, M. and Ostermann, A., 2010, Exponential integrators, Acta Numerica 19, 209-286,
  doi:10.1017/S0962492910000048.
"""

import math
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, ScalarLike, Shaped

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, Params, PyTree

__all__ = [
    "ETD1",
    "ETDRK2",
    "ETDRK3",
    "ETDRK4",
    "DiagonalLinearOperator",
    "ETDCoefficients",
    "check_linear_part",
    "phi_functions",
]

MAX_PHI_ORDER = 3  # direct formulas are used up to phi_3
MIN_POINTS = 8  # smallest admissible contour size


def _check_contour(n_points: int, radius: float) -> None:
    if n_points < MIN_POINTS or n_points % 2 != 0:
        raise ValueError(f"n_points must be even and >= {MIN_POINTS}; got {n_points}")
    if not radius > 0:
        raise ValueError(f"radius must be > 0; got {radius}")


class DiagonalLinearOperator(eqx.Module):
    """Final. Diagonal linear operator ``L s = eigenvalues * s``, applied leafwise.

    Parameters
    ----------
    eigenvalues : Array
        Real or complex diagonal of ``L``, broadcastable to every state leaf.
    """

    eigenvalues: Shaped[Array, "*shape"]

    def apply(self, s: PyTree) -> PyTree:
        """Return ``eigenvalues * s`` leaf by leaf.

        Parameters
        ----------
        s : PyTree
            State whose every leaf broadcasts against ``eigenvalues``.

        Returns
        -------
        PyTree
            ``L s`` with the structure of ``s``.
        """
        ev = self.eigenvalues

        def mul(x: Any) -> Any:
            return ev * x

        return jax.tree.map(mul, s)


def phi_functions(
    z: Shaped[Array, "*shape"], *, n_max: int, n_points: int, radius: float
) -> tuple[Shaped[Array, "*shape"], ...]:
    r"""Return ``(phi_0(z), ..., phi_{n_max}(z))`` by the Kassam-Trefethen contour average.

    Parameters
    ----------
    z : Array
        Real or complex arguments.
    n_max : int
        Highest phi index, ``0 <= n_max <= 3``.
    n_points : int
        Contour points ``M``, even and at least 8.
    radius : float
        Contour radius ``r > 0``.

    Returns
    -------
    tuple of Array
        ``n_max + 1`` arrays of the shape of ``z``; real for real input, otherwise complex, with
        the precision of ``z``.

    Raises
    ------
    ValueError
        If ``n_max`` is outside ``[0, 3]``, ``n_points < 8`` or odd, or ``radius <= 0``.

    Notes
    -----
    ``phi_0(z) = e^z`` is evaluated directly. For ``k >= 1``,

    .. math::

        \phi_k(z) = \frac{1}{M} \sum_{j=1}^{M} \phi_k(z + r w_j), \quad
        w_j = e^{2 \pi i (j - 1/2)/M}, \quad
        \phi_k(t) = \frac{e^t - \sum_{m<k} t^m/m!}{t^k},

    the trapezoidal rule for the Cauchy integral of the entire function ``phi_k`` on the circle
    of radius ``r`` around ``z`` (Kassam and Trefethen 2005, section 3). Every node is at
    distance ``r`` from ``z``, so the direct formula is free of the cancellation it suffers near
    ``t = 0``. The full circle is used: the half circle with the real part taken is valid only
    for real ``z``. Real input returns the real part of the average.

    References
    ----------
    - Kassam, A.-K. and Trefethen, L. N., 2005, SIAM Journal on Scientific Computing 26,
      1214-1233, doi:10.1137/S1064827502410633.
    """
    if n_max < 0 or n_max > MAX_PHI_ORDER:
        raise ValueError(f"n_max must be in [0, {MAX_PHI_ORDER}]; got {n_max}")
    _check_contour(n_points, radius)
    z = jnp.asarray(z)
    if not jnp.issubdtype(z.dtype, jnp.inexact):
        z = z.astype(jnp.result_type(float))
    is_complex = bool(jnp.issubdtype(z.dtype, jnp.complexfloating))
    ctype = jnp.result_type(z, 1j)
    theta = 2.0 * np.pi * (np.arange(1, n_points + 1) - 0.5) / n_points
    nodes = jnp.asarray(radius * np.exp(1j * theta), dtype=ctype)
    t = z.astype(ctype)[..., None] + nodes
    et = jnp.exp(t)
    out: list[Array] = [jnp.exp(z)]
    partial = jnp.zeros_like(t)  # sum_{m<k} t^m / m!
    power = jnp.ones_like(t)  # t^{k-1}, then t^k
    for k in range(1, n_max + 1):
        partial = partial + power / float(math.factorial(k - 1))
        power = power * t
        mean = jnp.mean((et - partial) / power, axis=-1)
        out.append(mean if is_complex else jnp.real(mean))
    return tuple(out)


class ETDCoefficients(eqx.Module):
    """Final. Stepper state of every ETD method: coefficient arrays computed in ``init`` for one ``dt``.

    Parameters
    ----------
    values : tuple of Array
        Per-method coefficient arrays of the shape of ``L.eigenvalues`` (``dt`` factors included):
        ETD1 ``(e^z, dt phi_1)``; ETDRK2 ``(e^z, dt phi_1, dt phi_2)``; ETDRK3
        ``(e^{z/2}, dt/2 phi_1(z/2), e^z, dt phi_1, dt g_1, dt g_2, dt g_3)``; ETDRK4
        ``(e^{z/2}, dt/2 phi_1(z/2), e^z, dt f_1, dt f_2, dt f_3)``.
    """

    values: tuple[Shaped[Array, "*shape"], ...]


def _z(linear: DiagonalLinearOperator, dt: ScalarLike) -> tuple[Array, Array]:
    """Return ``(h, z = L h)`` with ``h = dt`` cast to the real precision of the eigenvalues."""
    ev = linear.eigenvalues
    rdtype = jnp.real(jnp.zeros((), jnp.result_type(ev, 1.0))).dtype
    h = jnp.asarray(dt, dtype=rdtype)
    return h, ev * h


def _combine(coeffs: tuple[Any, ...], trees: tuple[PyTree, ...]) -> PyTree:
    """Return ``sum_i coeffs[i] * trees[i]`` leafwise (array coefficients broadcast)."""

    def comb(*leaves: Any) -> Any:
        acc = coeffs[0] * leaves[0]
        for c, leaf in zip(coeffs[1:], leaves[1:], strict=True):
            acc = acc + c * leaf
        return acc

    return jax.tree.map(comb, *trees)


def _times(t: ScalarLike, dt: ScalarLike) -> tuple[Array, Array, Array]:
    tt, hh = jnp.asarray(t), jnp.asarray(dt)
    return tt, tt + 0.5 * hh, tt + hh


def check_linear_part(
    model: AbstractModel[Any], linear: DiagonalLinearOperator, s: PyTree, t: ScalarLike, params: Params
) -> Float[Array, ""]:
    """Return ``max |implicit_rhs(s, t) - L s|`` over every leaf of ``s``.

    Parameters
    ----------
    model : AbstractModel
        Model whose ``implicit_rhs`` should equal ``L s``.
    linear : DiagonalLinearOperator
        The operator injected into the ETD stepper.
    s : PyTree
        State with at least one leaf.
    t : ScalarLike
        Time.
    params : PyTree
        Physical parameters.

    Returns
    -------
    Array of shape ()
        The largest absolute mismatch (real).

    Notes
    -----
    The ETD steppers treat ``L`` exactly and never evaluate ``implicit_rhs``; this check keeps the
    model and the stepper consistent (0 up to round-off for a consistent pair).
    """
    imp = model.implicit_rhs(s, t, params)

    def defect(a: Any, b: Any) -> Any:
        return jnp.max(jnp.abs(a - b))

    leaves = jax.tree.leaves(jax.tree.map(defect, imp, linear.apply(s)))
    return jnp.max(jnp.stack(leaves))


def _full(
    linear: DiagonalLinearOperator, dt: ScalarLike, n_max: int, n_points: int, radius: float
) -> tuple[Array, ...]:
    """Return ``(h, phi_0(L h), ..., phi_{n_max}(L h))``."""
    h, z = _z(linear, dt)
    return (h, *phi_functions(z, n_max=n_max, n_points=n_points, radius=radius))


def _half(linear: DiagonalLinearOperator, h: Array, n_points: int, radius: float) -> tuple[Array, Array]:
    """Return ``(e^{z/2}, (h/2) phi_1(z/2))``."""
    e2, p1h = phi_functions(linear.eigenvalues * (0.5 * h), n_max=1, n_points=n_points, radius=radius)
    return e2, 0.5 * h * p1h


class ETD1(AbstractTimeStepper[PyTree, ETDCoefficients]):
    """Final. Exponential Euler (ETD1), order 1: ``s_new = e^z s + dt phi_1(z) N(s, t)``, ``z = L dt``.

    Parameters
    ----------
    linear : DiagonalLinearOperator
        The stiff linear part ``L``, treated exactly; ``model.implicit_rhs`` must equal ``L s``.
    n_points : int
        Contour points ``M`` of ``phi_functions``, even and at least 8.
    radius : float
        Contour radius ``r > 0``.

    Raises
    ------
    ValueError
        If ``n_points < 8`` or odd, or ``radius <= 0``.

    Notes
    -----
    Cox and Matthews (2002), doi:10.1006/jcph.2002.6995. At ``L = 0`` the method is forward Euler.
    """

    order: ClassVar[int] = 1
    linear: DiagonalLinearOperator
    n_points: int = eqx.field(static=True)
    radius: float = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the contour configuration (``n_points`` even and >= 8, ``radius > 0``)."""
        _check_contour(self.n_points, self.radius)

    def init(
        self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params
    ) -> ETDCoefficients:
        """Return ``(e^z, dt phi_1(z))`` for ``z = L dt``; valid for this ``dt`` only.

        Parameters
        ----------
        model, s, t0, params
            Unused: the coefficients depend on ``L`` and ``dt`` only.
        dt : ScalarLike
            Time step.

        Returns
        -------
        ETDCoefficients
            Coefficients of the shape of ``L.eigenvalues``.
        """
        h, e, p1 = _full(self.linear, dt, 1, self.n_points, self.radius)
        return ETDCoefficients((e, h * p1))

    def step(
        self, model: AbstractModel[Any], s: PyTree, ss: ETDCoefficients, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, ETDCoefficients]:
        """Advance one step from ``t`` to ``t + dt`` (``dt`` as given to ``init``).

        Parameters
        ----------
        model : AbstractModel
            Model; only ``explicit_rhs`` (``N``) is evaluated.
        s : PyTree
            State at ``t``.
        ss : ETDCoefficients
            Coefficients from ``init``.
        t, dt : ScalarLike
            Current time and time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of (PyTree, ETDCoefficients)
            State at ``t + dt`` and the unchanged coefficients.
        """
        e, c1 = ss.values
        n0 = model.explicit_rhs(s, t, params)
        return _combine((e, c1), (s, n0)), ss


class ETDRK2(AbstractTimeStepper[PyTree, ETDCoefficients]):
    """Final. ETDRK2 (Cox and Matthews 2002, eq. (22)), order 2.

    ``a = e^z s + dt phi_1(z) N_n``, ``s_new = a + dt phi_2(z) (N(a, t + dt) - N_n)``.

    Parameters
    ----------
    linear : DiagonalLinearOperator
        The stiff linear part ``L``, treated exactly; ``model.implicit_rhs`` must equal ``L s``.
    n_points : int
        Contour points ``M`` of ``phi_functions``, even and at least 8.
    radius : float
        Contour radius ``r > 0``.

    Raises
    ------
    ValueError
        If ``n_points < 8`` or odd, or ``radius <= 0``.

    Notes
    -----
    Doi:10.1006/jcph.2002.6995. At ``L = 0`` the method is Heun's method.
    """

    order: ClassVar[int] = 2
    linear: DiagonalLinearOperator
    n_points: int = eqx.field(static=True)
    radius: float = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the contour configuration (``n_points`` even and >= 8, ``radius > 0``)."""
        _check_contour(self.n_points, self.radius)

    def init(
        self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params
    ) -> ETDCoefficients:
        """Return ``(e^z, dt phi_1(z), dt phi_2(z))`` for ``z = L dt``; valid for this ``dt`` only.

        Parameters
        ----------
        model, s, t0, params
            Unused: the coefficients depend on ``L`` and ``dt`` only.
        dt : ScalarLike
            Time step.

        Returns
        -------
        ETDCoefficients
            Coefficients of the shape of ``L.eigenvalues``.
        """
        h, e, p1, p2 = _full(self.linear, dt, 2, self.n_points, self.radius)
        return ETDCoefficients((e, h * p1, h * p2))

    def step(
        self, model: AbstractModel[Any], s: PyTree, ss: ETDCoefficients, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, ETDCoefficients]:
        """Advance one step from ``t`` to ``t + dt`` (``dt`` as given to ``init``).

        Parameters
        ----------
        model : AbstractModel
            Model; only ``explicit_rhs`` (``N``) is evaluated.
        s : PyTree
            State at ``t``.
        ss : ETDCoefficients
            Coefficients from ``init``.
        t, dt : ScalarLike
            Current time and time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of (PyTree, ETDCoefficients)
            State at ``t + dt`` and the unchanged coefficients.
        """
        e, c1, c2 = ss.values
        t0, _, t1 = _times(t, dt)
        n0 = model.explicit_rhs(s, t0, params)
        a = _combine((e, c1), (s, n0))
        na = model.explicit_rhs(a, t1, params)
        return _combine((1.0, c2, -c2), (a, na, n0)), ss


class ETDRK3(AbstractTimeStepper[PyTree, ETDCoefficients]):
    """Final. ETDRK3 (Cox and Matthews 2002, eqs. (23)-(25)), order 3.

    ``a = e^{z/2} s + (dt/2) phi_1(z/2) N_n``, ``b = e^z s + dt phi_1(z) (2 N_a - N_n)``,
    ``s_new = e^z s + dt [g_1 N_n + g_2 N_a + g_3 N_b]`` with ``g_1 = phi_1 - 3 phi_2 + 4 phi_3``,
    ``g_2 = 4 phi_2 - 8 phi_3``, ``g_3 = 4 phi_3 - phi_2``; ``N_a`` at ``t + dt/2``, ``N_b`` at
    ``t + dt``.

    Parameters
    ----------
    linear : DiagonalLinearOperator
        The stiff linear part ``L``, treated exactly; ``model.implicit_rhs`` must equal ``L s``.
    n_points : int
        Contour points ``M`` of ``phi_functions``, even and at least 8.
    radius : float
        Contour radius ``r > 0``.

    Raises
    ------
    ValueError
        If ``n_points < 8`` or odd, or ``radius <= 0``.

    Notes
    -----
    Doi:10.1006/jcph.2002.6995. At ``L = 0`` the method is Kutta's third-order method.
    """

    order: ClassVar[int] = 3
    linear: DiagonalLinearOperator
    n_points: int = eqx.field(static=True)
    radius: float = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the contour configuration (``n_points`` even and >= 8, ``radius > 0``)."""
        _check_contour(self.n_points, self.radius)

    def init(
        self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params
    ) -> ETDCoefficients:
        """Return ``(e^{z/2}, dt/2 phi_1(z/2), e^z, dt phi_1, dt g_1, dt g_2, dt g_3)``, ``z = L dt``.

        Parameters
        ----------
        model, s, t0, params
            Unused: the coefficients depend on ``L`` and ``dt`` only.
        dt : ScalarLike
            Time step; the coefficients are valid for this ``dt`` only.

        Returns
        -------
        ETDCoefficients
            Coefficients of the shape of ``L.eigenvalues``.
        """
        h, e, p1, p2, p3 = _full(self.linear, dt, 3, self.n_points, self.radius)
        e2, q1 = _half(self.linear, h, self.n_points, self.radius)
        g1 = h * (p1 - 3.0 * p2 + 4.0 * p3)
        g2 = h * (4.0 * p2 - 8.0 * p3)
        g3 = h * (4.0 * p3 - p2)
        return ETDCoefficients((e2, q1, e, h * p1, g1, g2, g3))

    def step(
        self, model: AbstractModel[Any], s: PyTree, ss: ETDCoefficients, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, ETDCoefficients]:
        """Advance one step from ``t`` to ``t + dt`` (``dt`` as given to ``init``).

        Parameters
        ----------
        model : AbstractModel
            Model; only ``explicit_rhs`` (``N``) is evaluated.
        s : PyTree
            State at ``t``.
        ss : ETDCoefficients
            Coefficients from ``init``.
        t, dt : ScalarLike
            Current time and time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of (PyTree, ETDCoefficients)
            State at ``t + dt`` and the unchanged coefficients.
        """
        e2, q1, e, c1, g1, g2, g3 = ss.values
        t0, th, t1 = _times(t, dt)
        n0 = model.explicit_rhs(s, t0, params)
        a = _combine((e2, q1), (s, n0))
        na = model.explicit_rhs(a, th, params)
        b = _combine((e, 2.0 * c1, -c1), (s, na, n0))
        nb = model.explicit_rhs(b, t1, params)
        return _combine((e, g1, g2, g3), (s, n0, na, nb)), ss


class ETDRK4(AbstractTimeStepper[PyTree, ETDCoefficients]):
    """Final. ETDRK4 (Cox and Matthews 2002, eqs. (26)-(29); Kassam and Trefethen 2005, eq. (2.5)), order 4.

    ``a = e^{z/2} s + Q N_n``, ``b = e^{z/2} s + Q N_a``, ``c = e^{z/2} a + Q (2 N_b - N_n)`` with
    ``Q = (dt/2) phi_1(z/2)``, ``N_a, N_b`` at ``t + dt/2`` and ``N_c`` at ``t + dt``;
    ``s_new = e^z s + dt [f_1 N_n + 2 f_2 (N_a + N_b) + f_3 N_c]``, ``f_1 = phi_1 - 3 phi_2 + 4 phi_3``,
    ``f_2 = phi_2 - 2 phi_3``, ``f_3 = 4 phi_3 - phi_2``.

    Parameters
    ----------
    linear : DiagonalLinearOperator
        The stiff linear part ``L``, treated exactly; ``model.implicit_rhs`` must equal ``L s``.
    n_points : int
        Contour points ``M`` of ``phi_functions``, even and at least 8.
    radius : float
        Contour radius ``r > 0``.

    Raises
    ------
    ValueError
        If ``n_points < 8`` or odd, or ``radius <= 0``.

    Notes
    -----
    Doi:10.1006/jcph.2002.6995 and doi:10.1137/S1064827502410633. At ``L = 0`` the method is
    classical RK4. Known limitation: order reduction at intermediate stiffness (Hochbruck and
    Ostermann 2010, doi:10.1017/S0962492910000048), measured on Kuramoto-Sivashinsky with 128
    modes as local orders 2.3 to 3.6 for ``dt`` between 1/4 and 1/32.
    """

    order: ClassVar[int] = 4
    linear: DiagonalLinearOperator
    n_points: int = eqx.field(static=True)
    radius: float = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the contour configuration (``n_points`` even and >= 8, ``radius > 0``)."""
        _check_contour(self.n_points, self.radius)

    def init(
        self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params
    ) -> ETDCoefficients:
        """Return ``(e^{z/2}, dt/2 phi_1(z/2), e^z, dt f_1, dt f_2, dt f_3)`` for ``z = L dt``.

        Parameters
        ----------
        model, s, t0, params
            Unused: the coefficients depend on ``L`` and ``dt`` only.
        dt : ScalarLike
            Time step; the coefficients are valid for this ``dt`` only.

        Returns
        -------
        ETDCoefficients
            Coefficients of the shape of ``L.eigenvalues``.
        """
        h, e, p1, p2, p3 = _full(self.linear, dt, 3, self.n_points, self.radius)
        e2, q1 = _half(self.linear, h, self.n_points, self.radius)
        f1 = h * (p1 - 3.0 * p2 + 4.0 * p3)
        f2 = h * (p2 - 2.0 * p3)
        f3 = h * (4.0 * p3 - p2)
        return ETDCoefficients((e2, q1, e, f1, f2, f3))

    def step(
        self, model: AbstractModel[Any], s: PyTree, ss: ETDCoefficients, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, ETDCoefficients]:
        """Advance one step from ``t`` to ``t + dt`` (``dt`` as given to ``init``).

        Parameters
        ----------
        model : AbstractModel
            Model; only ``explicit_rhs`` (``N``) is evaluated.
        s : PyTree
            State at ``t``.
        ss : ETDCoefficients
            Coefficients from ``init``.
        t, dt : ScalarLike
            Current time and time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of (PyTree, ETDCoefficients)
            State at ``t + dt`` and the unchanged coefficients.
        """
        e2, q1, e, f1, f2, f3 = ss.values
        t0, th, t1 = _times(t, dt)
        n0 = model.explicit_rhs(s, t0, params)
        a = _combine((e2, q1), (s, n0))
        na = model.explicit_rhs(a, th, params)
        b = _combine((e2, q1), (s, na))
        nb = model.explicit_rhs(b, th, params)
        c = _combine((e2, 2.0 * q1, -q1), (a, nb, n0))
        nc = model.explicit_rhs(c, t1, params)
        return _combine((e, f1, 2.0 * f2, 2.0 * f2, f3), (s, n0, na, nb, nc)), ss
