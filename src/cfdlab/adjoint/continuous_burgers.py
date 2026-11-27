r"""Continuous adjoint of inviscid Burgers by characteristics, exact before the shock (Phase 11 section 3.4).

Problem: ``u_t + (u^2 / 2)_x = 0``, periodic on ``[lower, upper)``, smooth ``u0``, quantity of interest
``J(u0) = int w(x) u(x, T) dx``. The continuous adjoint solves ``lambda_t + u lambda_x = 0`` backward from
``lambda(x, T) = w(x)``, and ``dJ/du0 = lambda(., 0)``. Before the shock time ``T_s = 1 / max(-u0')`` the
characteristics ``X(x0, t) = x0 + u0(x0) t`` do not cross and ``lambda`` is constant along them, so
``lambda(x0, 0) = w(x0 + u0(x0) T)``.

Discretization: none for the pointwise adjoint (a closed form); the cell averages use ``n_gauss``-point
Gauss-Legendre quadrature per cell (Golub-Welsch nodes from NumPy ``leggauss``). Design order: exact pointwise;
the cell averages are exact for polynomial integrands of degree ``2 n_gauss - 1`` and of order ``2 n_gauss`` in
the cell width otherwise.

AD modes: not claimed (section 6); the functions are reference values for the P11-C04 gate. They are pure JAX
expressions of ``u0`` and ``w`` and do trace under ``jit`` and ``vmap`` with a static ``t_final``.

Invariants: ``lambda(., 0) = w`` at ``T = 0``; for ``T < T_s`` the first variation of ``J`` along a smooth periodic
``delta`` is ``int lambda delta`` (unit test, 4096-point change-of-variables identity).

Limitations: the formula is wrong after the shock (``t_final >= T_s``): characteristics cross, ``u`` is
discontinuous and the adjoint acquires an interior boundary condition on the shock (Giles and Pierce 2000). The
caller checks ``t_final < T_s`` with :func:`burgers_shock_time`; this module does not. ``u0`` and ``w`` must be
elementwise and ``w`` periodic on ``[lower, upper)`` (no wrapping of ``x0 + u0 T`` is done). The cell averages are
in the default float dtype.
"""

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

__all__ = ["burgers_shock_time", "characteristic_adjoint", "characteristic_adjoint_cell_averages"]


def burgers_shock_time(du0_dx: Float[Array, " m"]) -> float:
    r"""Return the first shock time ``1 / max(-du0_dx)`` of inviscid Burgers, or ``inf`` if no slope is negative.

    Parameters
    ----------
    du0_dx : Float[Array, " m"]
        Samples of the initial slope ``u0'``.

    Returns
    -------
    float
        :math:`T_s = 1 / \max_i(-u_0'(x_i))`, ``inf`` when ``du0_dx >= 0`` everywhere.

    Notes
    -----
    Along ``X(x0, t) = x0 + u0(x0) t`` the Jacobian ``dX/dx0 = 1 + u0'(x0) t`` first vanishes at
    :math:`t = -1 / u_0'(x_0)` for the most negative slope; on samples this is the sampled maximum, which
    approaches :math:`T_s` from above as the sampling is refined.

    References
    ----------
    - Whitham, G. B. (1974; reissued 1999). Linear and Nonlinear Waves, section 2.8. Wiley.
      https://doi.org/10.1002/9781118032954
    """
    steepest = float(jnp.max(-du0_dx))
    if steepest <= 0.0:
        return float("inf")
    return 1.0 / steepest


def characteristic_adjoint(
    u0: Callable[[Float[Array, "*x"]], Float[Array, "*x"]],
    w: Callable[[Float[Array, "*x"]], Float[Array, "*x"]],
    x: Float[Array, "*x"],
    t_final: float | int,
) -> Float[Array, "*x"]:
    r"""Return the continuous adjoint ``lambda(x, 0) = w(x + u0(x) T)`` of ``J = int w u(., T)``.

    Parameters
    ----------
    u0 : Callable
        Smooth elementwise initial state.
    w : Callable
        Smooth elementwise weight of the functional (periodic on the domain).
    x : ``Float[Array, "*x"]``
        Points at which the gradient ``dJ/du0`` is evaluated.
    t_final : float | int
        Final time ``T >= 0`` (static); valid only for ``T`` below the shock time.

    Returns
    -------
    ``Float[Array, "*x"]``
        :math:`\lambda(x, 0)`, the :math:`L^2` gradient of ``J`` with respect to ``u0``, same shape and dtype as ``x``.

    Raises
    ------
    ValueError
        If ``t_final < 0``.

    Notes
    -----
    The Lagrangian :math:`\int\!\!\int \lambda (u_t + u u_x)` integrated by parts gives the adjoint transport
    :math:`\lambda_t + u \lambda_x = 0` with :math:`\lambda(\cdot, T) = w`. ``lambda`` is constant along the
    characteristics of ``u``, which are straight lines :math:`X = x_0 + u_0(x_0) t` before the shock:

    .. math:: \lambda(x_0, 0) = w\bigl(x_0 + u_0(x_0) T\bigr), \qquad T < T_s .

    References
    ----------
    - Giles, M. B. and Pierce, N. A. (2000). An introduction to the adjoint approach to design. Flow, Turbulence
      and Combustion 65, 393-415. https://doi.org/10.1023/A:1011430410075
    - Whitham, G. B. (1974; reissued 1999). Linear and Nonlinear Waves, section 2.8. Wiley.
      https://doi.org/10.1002/9781118032954
    """
    t = float(t_final)
    if t < 0.0:
        raise ValueError(f"t_final: the adjoint runs backward from T >= 0, got t_final = {t}")
    return w(x + u0(x) * t)


def characteristic_adjoint_cell_averages(
    u0: Callable[..., Any],
    w: Callable[..., Any],
    *,
    n: int,
    lower: float | int,
    upper: float | int,
    t_final: float | int,
    n_gauss: int = 6,
) -> Float[Array, " n"]:
    r"""Return the Gauss-Legendre cell averages of the characteristic adjoint on ``n`` uniform cells.

    Parameters
    ----------
    u0 : Callable
        Smooth elementwise initial state.
    w : Callable
        Smooth elementwise weight of the functional (periodic on ``[lower, upper)``).
    n : int
        Number of uniform cells, ``n >= 2``.
    lower, upper : float | int
        Domain ends, ``upper > lower``.
    t_final : float | int
        Final time ``T >= 0``; valid only below the shock time.
    n_gauss : int, optional
        Gauss-Legendre points per cell (default 6), ``n_gauss >= 1``.

    Returns
    -------
    Float[Array, " n"]
        :math:`\bar\lambda_i \approx h^{-1} \int_{x_{i}}^{x_{i+1}} \lambda(x, 0)\, dx` in the default float dtype.

    Raises
    ------
    ValueError
        If ``t_final < 0``, ``n < 2``, ``upper <= lower`` or ``n_gauss < 1``.

    Notes
    -----
    With nodes :math:`\xi_k` and weights :math:`\omega_k` on :math:`[-1, 1]` (:math:`\sum_k \omega_k = 2`),
    cell :math:`i` of width :math:`h = (b - a) / n` and centre :math:`c_i = a + (i + 1/2) h`,

    .. math:: \bar\lambda_i = \tfrac12 \sum_{k} \omega_k\, \lambda\bigl(c_i + \tfrac{h}{2} \xi_k, 0\bigr),

    exact for polynomials of degree :math:`2 n_g - 1`.

    References
    ----------
    - Golub, G. H. and Welsch, J. H. (1969). Calculation of Gauss quadrature rules. Mathematics of Computation 23,
      221-230. https://doi.org/10.1090/S0025-5718-69-99647-1
    - Giles, M. B. and Pierce, N. A. (2000). An introduction to the adjoint approach to design. Flow, Turbulence
      and Combustion 65, 393-415. https://doi.org/10.1023/A:1011430410075
    """
    t, a, b = float(t_final), float(lower), float(upper)
    if t < 0.0:
        raise ValueError(f"t_final: the adjoint runs backward from T >= 0, got t_final = {t}")
    if n < 2:
        raise ValueError(f"n: need at least 2 cells, got n = {n}")
    if b <= a:
        raise ValueError(f"upper: need upper > lower, got lower = {a}, upper = {b}")
    if n_gauss < 1:
        raise ValueError(f"n_gauss: need at least 1 Gauss point per cell, got n_gauss = {n_gauss}")
    dtype = jnp.zeros(()).dtype
    nodes, weights = np.polynomial.legendre.leggauss(n_gauss)
    h = (b - a) / n
    centres = a + (np.arange(n) + 0.5) * h
    points = jnp.asarray(centres[:, None] + (0.5 * h) * nodes[None, :], dtype=dtype)
    lam = characteristic_adjoint(u0, w, points, t)
    return jnp.sum(lam * jnp.asarray(0.5 * weights, dtype=dtype), axis=1)
