"""Exact solutions of the 2D incompressible Navier-Stokes equations, and MAC sampling.

Discretization: none. Each solution is a pure function ``(x, y, t, params) -> (u, v, p)`` of point
arrays, the exact velocity and kinematic pressure of

``u_t + (u . grad) u = -grad p + nu Lap u + f``, ``div u = 0``

with ``nu = params["nu"]`` (Kovasznay: ``nu = 1 / params["Re"]``). ``on_faces`` samples ``u`` at the
``"face0"`` and ``"face1"`` points of a 2D ``StaggeredGrid`` (the MAC velocity layout of Harlow and
Welch 1965).

Design order: not applicable (exact formulas).

AD modes: pure ``jax.numpy`` expressions, smooth in the coordinates, ``t > 0`` and the parameters;
forward and reverse mode, ``jit`` and ``vmap`` are supported.

Invariants: every solution is discretely divergence-free only up to the scheme's truncation error, but
exactly solenoidal and an exact solution of the PDE in the continuum (verified symbolically in SymPy by
tests/unit/verification/test_exact_incompressible.py). Taylor-Green decays as ``e^{-2 nu t}``; the others
are steady except Stokes' first problem.

Limitations: 2D only. Poiseuille and Couette are on the channel ``0 <= y <= 1``; Poiseuille is driven by
the body force ``params["force"] = (G, 0)`` with ``p = 0``; Couette has a lid speed ``params["U"]`` at
``y = 1``; Stokes' first problem is the similarity solution on a half-space ``y >= 0`` whose wall moves at
``params["U"]`` from ``t = 0`` and is singular at ``t = 0`` (use ``t > 0``).

References
----------
- Taylor, G. I. and Green, A. E. (1937). Mechanism of the production of small eddies from large ones.
  Proc. R. Soc. Lond. A 158, 499-521. doi:10.1098/rspa.1937.0036
- Kovasznay, L. I. G. (1948). Laminar flow behind a two-dimensional grid. Math. Proc. Cambridge
  Philos. Soc. 44, 58-62. doi:10.1017/S0305004100023999
- Stokes, G. G. (1851). On the effect of the internal friction of fluids on the motion of pendulums.
  Trans. Cambridge Philos. Soc. 9, part II, 8-106 (no DOI).
- Harlow, F. H. and Welch, J. E. (1965). Physics of Fluids 8, 2182. doi:10.1063/1.1761178
"""

import math
from collections.abc import Callable
from typing import TypeAlias

import jax.numpy as jnp
import jax.scipy.special as jsp
from jaxtyping import Array, Float, ScalarLike

from cfdlab.core.interfaces import Params
from cfdlab.grids.staggered import StaggeredGrid

__all__ = [
    "ExactSolution",
    "couette",
    "kovasznay",
    "on_faces",
    "poiseuille",
    "stokes_first_problem",
    "taylor_green",
]

UVP: TypeAlias = tuple[Float[Array, "*pts"], Float[Array, "*pts"], Float[Array, "*pts"]]
ExactSolution: TypeAlias = Callable[[Float[Array, "*pts"], Float[Array, "*pts"], ScalarLike, Params], UVP]
"""Callable ``(x, y, t, params) -> (u, v, p)`` on point arrays of equal shape."""

_TWO_PI = 2.0 * math.pi


def _t(t: ScalarLike, x: Float[Array, "*pts"]) -> Float[Array, ""]:
    """Time as a 0-d array in the dtype of ``x``."""
    return jnp.asarray(t, dtype=x.dtype)


def taylor_green(x: Float[Array, "*pts"], y: Float[Array, "*pts"], t: ScalarLike, params: Params) -> UVP:
    r"""Return the decaying Taylor-Green vortex on the periodic square ``[0, 2 pi]^2``.

    Parameters
    ----------
    x, y : Array
        Point coordinates (equal shapes).
    t : ScalarLike
        Time.
    params : dict
        ``params["nu"]``, the kinematic viscosity.

    Returns
    -------
    tuple of Array
        ``(u, v, p)`` in the dtype of ``x``.

    Notes
    -----
    .. math::

        u = \sin x \cos y \, e^{-2 \nu t}, \quad v = -\cos x \sin y \, e^{-2 \nu t}, \quad
        p = \tfrac14 (\cos 2x + \cos 2y) \, e^{-4 \nu t}

    References
    ----------
    - Taylor, G. I. and Green, A. E. (1937). doi:10.1098/rspa.1937.0036

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> u, v, p = taylor_green(jnp.array([jnp.pi / 2]), jnp.array([0.0]), 0.0, {"nu": 0.1})
    >>> round(float(u[0]), 6), abs(round(float(v[0]), 6))
    (1.0, 0.0)
    """
    decay = jnp.exp(-2.0 * params["nu"] * _t(t, x)).astype(x.dtype)
    u = jnp.sin(x) * jnp.cos(y) * decay
    v = -jnp.cos(x) * jnp.sin(y) * decay
    p = 0.25 * (jnp.cos(2.0 * x) + jnp.cos(2.0 * y)) * decay * decay
    return u, v, p


def kovasznay(x: Float[Array, "*pts"], y: Float[Array, "*pts"], t: ScalarLike, params: Params) -> UVP:
    r"""Return Kovasznay's steady flow behind a grid at Reynolds number ``params["Re"]``.

    Parameters
    ----------
    x, y : Array
        Point coordinates (equal shapes).
    t : ScalarLike
        Time (unused, the flow is steady).
    params : dict
        ``params["Re"]``; the viscosity is ``nu = 1 / Re``.

    Returns
    -------
    tuple of Array
        ``(u, v, p)`` in the dtype of ``x``.

    Notes
    -----
    With :math:`\lambda = Re/2 - \sqrt{Re^2/4 + 4 \pi^2}`:

    .. math::

        u = 1 - e^{\lambda x} \cos 2 \pi y, \quad v = \frac{\lambda}{2 \pi} e^{\lambda x} \sin 2 \pi y,
        \quad p = \tfrac12 (1 - e^{2 \lambda x})

    References
    ----------
    - Kovasznay, L. I. G. (1948). doi:10.1017/S0305004100023999

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> u, v, p = kovasznay(jnp.array([0.0]), jnp.array([0.0]), 0.0, {"Re": 40.0})
    >>> [abs(float(a[0])) for a in (u, v, p)]
    [0.0, 0.0, 0.0]
    """
    re = jnp.asarray(params["Re"], dtype=x.dtype)
    lam = 0.5 * re - jnp.sqrt(0.25 * re * re + 4.0 * math.pi**2)
    e = jnp.exp(lam * x)
    u = 1.0 - e * jnp.cos(_TWO_PI * y)
    v = lam / _TWO_PI * e * jnp.sin(_TWO_PI * y)
    p = 0.5 * (1.0 - e * e)
    return u, v, p


def poiseuille(x: Float[Array, "*pts"], y: Float[Array, "*pts"], t: ScalarLike, params: Params) -> UVP:
    r"""Return plane Poiseuille flow between no-slip walls ``y = 0`` and ``y = 1`` driven by a body force.

    Parameters
    ----------
    x, y : Array
        Point coordinates (equal shapes).
    t : ScalarLike
        Time (unused, the flow is steady).
    params : dict
        ``params["nu"]`` and ``params["force"] = (G, 0)``.

    Returns
    -------
    tuple of Array
        ``(u, v, p)`` in the dtype of ``x``; ``v = p = 0``.

    Notes
    -----
    .. math:: u = \frac{G}{2 \nu} y (1 - y), \quad 0 = \nu u'' + G

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> u, v, p = poiseuille(jnp.array([0.0]), jnp.array([0.5]), 0.0, {"nu": 0.1, "force": (1.0, 0.0)})
    >>> round(float(u[0]), 12)
    1.25
    """
    g = params["force"][0]
    u = g * y * (1.0 - y) / (2.0 * params["nu"]) + 0.0 * x
    z = jnp.zeros_like(u)
    return u.astype(x.dtype), z.astype(x.dtype), z.astype(x.dtype)


def couette(x: Float[Array, "*pts"], y: Float[Array, "*pts"], t: ScalarLike, params: Params) -> UVP:
    """Return plane Couette flow: wall at rest at ``y = 0``, lid speed ``params["U"]`` at ``y = 1``.

    Parameters
    ----------
    x, y : Array
        Point coordinates (equal shapes).
    t : ScalarLike
        Time (unused, the flow is steady).
    params : dict
        ``params["U"]``, the lid speed.

    Returns
    -------
    tuple of Array
        ``(u, v, p)`` in the dtype of ``x``; ``v = p = 0``.

    Notes
    -----
    .. math:: u = U y

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> float(couette(jnp.array([0.3]), jnp.array([0.5]), 0.0, {"U": 1.0})[0][0])
    0.5
    """
    u = params["U"] * y + 0.0 * x
    z = jnp.zeros_like(u)
    return u.astype(x.dtype), z.astype(x.dtype), z.astype(x.dtype)


def stokes_first_problem(x: Float[Array, "*pts"], y: Float[Array, "*pts"], t: ScalarLike, params: Params) -> UVP:
    r"""Return Stokes' first problem: a wall at ``y = 0`` impulsively set to speed ``params["U"]`` at ``t = 0``.

    Parameters
    ----------
    x, y : Array
        Point coordinates (equal shapes), ``y >= 0``.
    t : ScalarLike
        Time, ``t > 0`` (the similarity variable is singular at ``t = 0``).
    params : dict
        ``params["nu"]`` and ``params["U"]``.

    Returns
    -------
    tuple of Array
        ``(u, v, p)`` in the dtype of ``x``; ``v = p = 0``.

    Notes
    -----
    .. math:: u = U \operatorname{erfc}\left(\frac{y}{2 \sqrt{\nu t}}\right), \quad u_t = \nu u_{yy}

    ``erfc`` is ``jax.scipy.special.erfc``.

    References
    ----------
    - Stokes, G. G. (1851). Trans. Cambridge Philos. Soc. 9, part II, 8-106 (no DOI).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> float(stokes_first_problem(jnp.array([0.0]), jnp.array([0.0]), 0.25, {"nu": 0.01, "U": 1.0})[0][0])
    1.0
    """
    eta = y / (2.0 * jnp.sqrt(params["nu"] * _t(t, x)))
    u = params["U"] * jsp.erfc(eta) + 0.0 * x
    z = jnp.zeros_like(u)
    return u.astype(x.dtype), z.astype(x.dtype), z.astype(x.dtype)


def on_faces(
    fn: ExactSolution, grid: StaggeredGrid, t: ScalarLike, params: Params
) -> tuple[Float[Array, "*f0"], Float[Array, "*f1"]]:
    """Sample an exact velocity at the MAC points of a 2D staggered grid.

    Parameters
    ----------
    fn : callable
        Exact solution ``(x, y, t, params) -> (u, v, p)``.
    grid : StaggeredGrid
        2D staggered grid.
    t : ScalarLike
        Time.
    params : dict
        Parameters passed to ``fn``.

    Returns
    -------
    tuple of Array
        ``(u at "face0", v at "face1")`` with shapes ``point_shape(grid, f"face{d}")``, default float dtype.

    Raises
    ------
    ValueError
        If ``grid.ndim != 2``.

    Examples
    --------
    >>> g = StaggeredGrid(shape=(4, 3), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, False), halo=1)
    >>> [a.shape for a in on_faces(couette, g, 0.0, {"U": 1.0})]
    [(4, 3), (4, 4)]
    """
    if grid.ndim != 2:
        raise ValueError(f"on_faces needs a 2D StaggeredGrid, got ndim={grid.ndim}")
    x0 = grid.coordinates("face0")
    x1 = grid.coordinates("face1")
    u = fn(x0[..., 0], x0[..., 1], t, params)[0]
    v = fn(x1[..., 0], x1[..., 1], t, params)[1]
    return u, v
