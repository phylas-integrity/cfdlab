"""Physics-informed neural network for viscous Burgers, with the exact Cole-Hopf solution as reference.

Discretization
    Problem: ``u_t + u u_x = nu u_xx`` on ``[-1, 1] x [0, 1]``, ``u(x, 0) = -sin(pi x)``, ``u(+-1, t) = 0``.
    Exact solution by the Cole-Hopf transform ``u = -2 nu phi_x / phi`` (Hopf 1950, Cole 1951), which maps Burgers
    to the heat equation ``phi_t = nu phi_xx``. With ``a = 1 / (2 pi nu)`` the initial heat datum is
    ``phi_0 = exp(-a cos(pi x)) = I_0(a) + 2 sum_{n >= 1} (-1)^n I_n(a) cos(n pi x)`` (generating function of the
    modified Bessel functions ``I_n``), so ``phi = I_0(a) + 2 sum_{n=1}^{N} (-1)^n I_n(a) exp(-nu n^2 pi^2 t)
    cos(n pi x)`` truncated at ``N = n_terms``. The coefficients are ``scipy.special.ive(n, a) = e^{-a} I_n(a)`` in
    NumPy float64 (the common factor ``e^a`` cancels in ``phi_x / phi``); ``phi_x`` is the term-wise derivative.
    PINN (Raissi et al. 2019): the residual ``r = u_t + u u_x - nu u_xx`` of a scalar network ``(x, t) -> u`` by
    nested ``jax.grad``; the loss is the sum of the mean squared residual on the collocation points, the mean
    squared initial misfit and the mean squared boundary values.
Design order
    No order in ``h``. Every truncation of the series solves the heat equation term by term, so the Cole-Hopf
    ``u`` of any ``N`` satisfies Burgers exactly; ``N`` only sets the accuracy of the initial condition, whose
    error decays like ``I_{N+1}(a) / I_0(a)`` (faster than geometric).
AD modes
    ``burgers_cole_hopf``, ``burgers_residual`` and ``burgers_pinn_loss`` are ``jnp`` in ``x, t`` and the network
    parameters: ``jvp`` and reverse mode, including the nested ``jax.grad`` of the residual. The Bessel
    coefficients are constants (NumPy, not differentiated in ``nu``).
Invariants
    ``u(-x, t) = -u(x, t)`` and ``u(+-1, t) = 0`` for the series. Dtype-generic: coefficients and constants are cast
    to the dtype of ``x`` (or of the data), so float32 stays float32.
Limitations
    The series is evaluated by cancellation: at ``t = 0`` and ``x = 0`` the scaled ``phi`` is ``e^{-2a}``, so the
    relative accuracy of ``u`` degrades like ``eps e^{2a}``; for ``nu = 0.1 / pi`` (``a = 5``) this is about
    ``1e-12`` in float64, but small viscosities (``nu = 0.01 / pi``, ``a = 50``) are out of reach; use a
    quadrature of the Cole-Hopf integral there. The PINN problem is fixed to the domain and data above.

References
----------
- E. Hopf, The partial differential equation u_t + u u_x = mu u_xx, Commun. Pure Appl. Math. 3 (1950) 201-230,
  doi:10.1002/cpa.3160030302.
- J. D. Cole, On a quasi-linear parabolic equation occurring in aerodynamics, Q. Appl. Math. 9 (1951) 225-236,
  doi:10.1090/qam/42889.
- M. Raissi, P. Perdikaris, G. E. Karniadakis, Physics-informed neural networks, J. Comput. Phys. 378 (2019)
  686-707, doi:10.1016/j.jcp.2018.10.045.
"""

import math
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray, Scalar
from scipy.special import ive

from cfdlab.ml.layers import MLP

__all__ = [
    "PINN_E_BASE",
    "BurgersPINNData",
    "burgers_cole_hopf",
    "burgers_pinn_data",
    "burgers_pinn_loss",
    "burgers_residual",
]

PINN_E_BASE: float = 1.55e-4
"""Frozen P12-C05 baseline: twice the prototype relative L2 error 7.74e-5 (docs/decisions/ml.md)."""


def _check_nu(nu: float) -> None:
    if not nu > 0:
        raise ValueError(f"nu must be > 0, got {nu}")


def _check_count(name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")


def burgers_cole_hopf(
    x: Float[Array, "*p"], t: Float[Array, "*p"], nu: float | int, n_terms: int
) -> Float[Array, "*p"]:
    """Exact viscous Burgers solution for ``u0 = -sin(pi x)``, ``u(+-1, t) = 0`` by the Cole-Hopf series.

    Parameters
    ----------
    x, t : Float[Array, "*p"]
        Points in ``[-1, 1]`` and times ``t >= 0``, same shape; the dtype of ``x`` sets the computation dtype.
    nu : float | int
        Viscosity, ``> 0`` (static).
    n_terms : int
        Number ``N >= 1`` of cosine terms (static).

    Returns
    -------
    Float[Array, "*p"]
        ``u(x, t)``, same shape and dtype as ``x``.

    Raises
    ------
    ValueError
        If ``nu <= 0`` or ``n_terms < 1``.

    Notes
    -----
    ``a = 1 / (2 pi nu)``, ``c_0 = ive(0, a)``, ``c_n = 2 (-1)^n ive(n, a)``, ``k_n = n pi``,
    ``phi = c_0 + sum_n c_n exp(-nu k_n^2 t) cos(k_n x)``, ``phi_x = -sum_n c_n k_n exp(-nu k_n^2 t) sin(k_n x)``,
    ``u = -2 nu phi_x / phi``.

    References
    ----------
    - E. Hopf, Commun. Pure Appl. Math. 3 (1950) 201-230, doi:10.1002/cpa.3160030302.
    - J. D. Cole, Q. Appl. Math. 9 (1951) 225-236, doi:10.1090/qam/42889.
    """
    nu = float(nu)
    _check_nu(nu)
    _check_count("n_terms", n_terms)
    a = 1.0 / (2.0 * math.pi * nu)
    n = np.arange(1, n_terms + 1)
    dtype = x.dtype
    k = jnp.asarray(n * math.pi, dtype=dtype)
    c = jnp.asarray(2.0 * (-1.0) ** n * ive(n, a), dtype=dtype)
    c0 = jnp.asarray(ive(0, a), dtype=dtype)
    ce = c * jnp.exp(-nu * k**2 * t[..., None])
    kx = k * x[..., None]
    phi = c0 + jnp.sum(ce * jnp.cos(kx), axis=-1)
    phi_x = -jnp.sum(ce * k * jnp.sin(kx), axis=-1)
    return -2.0 * nu * phi_x / phi


def burgers_residual(net: Callable[[Float[Array, " 2"]], Scalar], x: Scalar, t: Scalar, nu: float | int) -> Scalar:
    """Burgers residual ``r = u_t + u u_x - nu u_xx`` of a scalar network ``u = net([x, t])`` by nested ``jax.grad``.

    Parameters
    ----------
    net : Callable[[Float[Array, " 2"]], Scalar]
        Scalar field of the stacked point ``[x, t]``.
    x, t : Scalar
        Evaluation point (floating 0-d arrays); batch by ``jax.vmap``.
    nu : float | int
        Viscosity, ``> 0`` (static).

    Returns
    -------
    Scalar
        The residual at ``(x, t)``.

    Raises
    ------
    ValueError
        If ``nu <= 0``.

    Notes
    -----
    ``u_x = d u / d x``, ``u_xx = d u_x / d x``, ``u_t = d u / d t``, each a reverse-mode ``jax.grad``.

    References
    ----------
    - M. Raissi, P. Perdikaris, G. E. Karniadakis, J. Comput. Phys. 378 (2019) 686-707,
      doi:10.1016/j.jcp.2018.10.045.
    """
    nu = float(nu)
    _check_nu(nu)

    def u(xx: Scalar, tt: Scalar) -> Scalar:
        return net(jnp.stack([xx, tt]))

    u_x = jax.grad(u, argnums=0)
    u_xx = jax.grad(u_x, argnums=0)
    u_t = jax.grad(u, argnums=1)
    return u_t(x, t) + u(x, t) * u_x(x, t) - nu * u_xx(x, t)


class BurgersPINNData(eqx.Module):
    """Final, plain. Collocation, initial and boundary points of the Burgers PINN.

    Attributes
    ----------
    xf, tf : Float[Array, " nf"]
        Interior collocation points ``(x, t)`` in ``[-1, 1) x [0, 1)``.
    xi : Float[Array, " ni"]
        Initial-condition abscissae ``linspace(-1, 1, n_i)`` at ``t = 0``.
    tb : Float[Array, " nb"]
        Boundary times in ``[0, 1)``, used at both ``x = -1`` and ``x = 1``.
    """

    xf: Float[Array, " nf"]
    tf: Float[Array, " nf"]
    xi: Float[Array, " ni"]
    tb: Float[Array, " nb"]


def burgers_pinn_data(key: PRNGKeyArray, n_f: int, n_i: int, n_b: int) -> BurgersPINNData:
    """Draw the PINN point sets: ``k1, k2, k3 = split(key, 3)``, uniform interior and boundary times.

    Parameters
    ----------
    key : PRNGKeyArray
        Key split into three.
    n_f, n_i, n_b : int
        Numbers of collocation, initial and boundary points, each ``>= 1`` (static).

    Returns
    -------
    BurgersPINNData
        ``xf = uniform(k1, (n_f,), -1, 1)``, ``tf = uniform(k2, (n_f,))``, ``xi = linspace(-1, 1, n_i)``,
        ``tb = uniform(k3, (n_b,))`` in the default floating dtype.

    Raises
    ------
    ValueError
        If any count is below 1.

    Notes
    -----
    Deterministic given ``key`` (explicit PRNG); no data depends on the network.
    """
    _check_count("n_f", n_f)
    _check_count("n_i", n_i)
    _check_count("n_b", n_b)
    k1, k2, k3 = jax.random.split(key, 3)
    return BurgersPINNData(
        xf=jax.random.uniform(k1, (n_f,), minval=-1.0, maxval=1.0),
        tf=jax.random.uniform(k2, (n_f,)),
        xi=jnp.linspace(-1.0, 1.0, n_i),
        tb=jax.random.uniform(k3, (n_b,)),
    )


def burgers_pinn_loss(net: MLP, data: BurgersPINNData, nu: float | int) -> Scalar:
    """PINN loss: mean squared Burgers residual plus initial and boundary misfits (Raissi et al. 2019).

    Parameters
    ----------
    net : MLP
        Network ``R^2 -> R^1``; ``u(x, t) = net([x, t])[0]``.
    data : BurgersPINNData
        Point sets; their dtype sets the computation dtype.
    nu : float | int
        Viscosity, ``> 0`` (static).

    Returns
    -------
    Scalar
        ``mean(r^2) + mean((u(xi, 0) + sin(pi xi))^2) + mean(concat(u(-1, tb), u(1, tb))^2)``.

    Raises
    ------
    ValueError
        If ``nu <= 0``.

    Notes
    -----
    ``r = u_t + u u_x - nu u_xx`` at ``(xf, tf)`` by ``burgers_residual`` under ``jax.vmap``.

    References
    ----------
    - M. Raissi, P. Perdikaris, G. E. Karniadakis, J. Comput. Phys. 378 (2019) 686-707,
      doi:10.1016/j.jcp.2018.10.045.
    """
    nu = float(nu)
    _check_nu(nu)

    def u(z: Float[Array, " 2"]) -> Scalar:
        return net(z)[0]

    def point(xx: Float[Array, " q"], tt: Float[Array, " q"]) -> Float[Array, " q"]:
        return jax.vmap(u)(jnp.stack([xx, tt], axis=-1))

    r = jax.vmap(lambda xx, tt: burgers_residual(u, xx, tt, nu))(data.xf, data.tf)
    u_i = point(data.xi, jnp.zeros_like(data.xi))
    u_b = jnp.concatenate([point(jnp.full_like(data.tb, -1.0), data.tb), point(jnp.ones_like(data.tb), data.tb)])
    return jnp.mean(r**2) + jnp.mean((u_i + jnp.sin(jnp.pi * data.xi)) ** 2) + jnp.mean(u_b**2)
