"""Derived closed-form reference quantities of the Phase 7F coupling problems.

Discretization
    None (closed forms, docs/design/phase-7F.md section 3.12). Three model problems:

    Piston. Linear acoustics ``p_t + rho c^2 u_x = 0``, ``rho u_t + p_x = 0`` on ``[0, L_0]`` with a wall at
    ``x = 0`` and a piston of mass ``m`` on a spring ``k`` (unit area) at ``x = L_0``. The standing mode
    ``p = P cos(kappa x) cos(omega t)``, ``u = P / (rho c) sin(kappa x) sin(omega t)``,
    ``d = -P sin(kappa L_0) / (rho c omega) cos(omega t)``, ``kappa = omega / c``, satisfies the PDE, the wall and
    the kinematic condition ``d_t = u(L_0)`` identically, and the piston law ``m d_tt + k d = p(L_0)`` iff
    ``G(omega) = (m omega^2 - k) sin(omega L_0 / c) - rho c omega cos(omega L_0 / c) = 0``.

    Annulus. Potential ``phi = U cos(theta) (A r + B / r)`` between a cylinder of radius ``R`` moving with ``U``
    and a fixed concentric wall ``R_o``; the pressure force gives the added mass
    ``m_a = rho pi R^2 (R_o^2 + R^2) / (R_o^2 - R^2)``.

    Channel. Inviscid pressure in ``(0, L) x (0, H)`` under a wall acceleration ``sin(m pi x / L)`` at ``y = H``:
    ``p(x, H) = -rho_f (L / (m pi)) coth(m pi H / L) a``, so the added-mass operator has the continuous eigenvalues
    ``lambda_m = (L / (m pi)) coth(m pi H / L)`` (per unit fluid density), strictly decreasing in ``m``.

    Roots of ``G``: ``phi(omega) = tan(omega L_0 / c) - rho c omega / (m omega^2 - k)`` is strictly increasing on
    every interval between consecutive singular points (the poles ``omega = (j + 1/2) pi c / L_0`` of the tangent
    and ``omega_k = sqrt(k / m)``) and runs from ``-inf`` to ``+inf`` there, while on ``(0, b_1)`` it starts at
    ``phi(0) = 0``. So the ``j``-th positive root is the single zero of the smooth ``G`` between the ``j``-th and
    ``(j + 1)``-th singular points, found by Brent's method to ``4 eps |omega|``.
Design order
    Not applicable (exact). ``piston_frequencies`` is float64 NumPy (forward only, section 2.1).
AD modes
    ``piston_mode`` is a ``jax.numpy`` expression of ``(t, x)``: ``jvp``, reverse mode, ``vmap`` and ``jit`` work
    in the dtype of the inputs. The other three functions return float64 NumPy values or Python floats and are not
    traceable.
Invariants
    The piston mode satisfies the coupled problem exactly for any ``omega`` that is a root of ``G``.
Limitations
    ``piston_frequencies`` assumes ``omega_k`` does not coincide with a tangent pole (a measure-zero parameter
    set, where ``omega_k`` itself is a root on the bracket end). Static configuration is checked for value range
    only.

References
----------
- Piperno, S., Farhat, C. and Larrouturou, B. (1995). Partitioned procedures for the transient solution of
  coupled aeroelastic problems Part I. Comput. Methods Appl. Mech. Engrg. 124. doi:10.1016/0045-7825(95)92707-9
- Causin, P., Gerbeau, J.-F. and Nobile, F. (2005). Added-mass effect in the design of partitioned algorithms
  for fluid-structure problems. Comput. Methods Appl. Mech. Engrg. 194. doi:10.1016/j.cma.2004.12.005
- Brent, R. P. (1973). Algorithms for Minimization without Derivatives, chapter 4. Prentice-Hall (no DOI).
- Lamb, H. Hydrodynamics, potential flow of cylinders (book, no DOI).
"""

import itertools
import math

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, ScalarLike
from scipy.optimize import brentq

__all__ = ["annulus_added_mass", "channel_mode_added_mass", "piston_frequencies", "piston_mode"]


def _positive(**values: float) -> None:
    for name, value in values.items():
        if not value > 0.0:
            raise ValueError(f"{name} must be positive, got {value}")


def piston_frequencies(
    mass: float | int, stiffness: float | int, rho: float | int, c: float | int, length: float | int, n_roots: int
) -> np.ndarray:
    """Return the first positive roots of the piston frequency equation.

    Parameters
    ----------
    mass, stiffness : float
        Piston mass ``m`` and spring stiffness ``k`` (unit piston area), positive.
    rho, c, length : float
        Fluid density, sound speed and tube length ``L_0``, positive.
    n_roots : int
        Number of roots, at least 1.

    Returns
    -------
    numpy.ndarray of shape (n_roots,), float64
        Increasing roots of ``G(omega) = (m omega^2 - k) sin(omega L_0 / c) - rho c omega cos(omega L_0 / c)``.

    Raises
    ------
    ValueError
        If a parameter is not positive or ``n_roots < 1``.

    Notes
    -----
    The ``j``-th root is the unique zero of ``G`` between the ``j``-th and ``(j + 1)``-th points of the sorted set
    ``{(i + 1/2) pi c / L_0} U {sqrt(k / m)}`` (module docstring), refined by Brent's method with
    ``xtol = tiny`` and ``rtol = 4 eps``.

    References
    ----------
    - Piperno, Farhat and Larrouturou (1995), doi:10.1016/0045-7825(95)92707-9
    """
    m, k, r, cc, ell = float(mass), float(stiffness), float(rho), float(c), float(length)
    _positive(mass=m, stiffness=k, rho=r, c=cc, length=ell)
    if n_roots < 1:
        raise ValueError(f"n_roots must be at least 1, got {n_roots}")

    def g(w: float) -> float:
        theta = w * ell / cc
        return (m * w * w - k) * math.sin(theta) - r * cc * w * math.cos(theta)

    poles = [(i + 0.5) * math.pi * cc / ell for i in range(n_roots + 1)]
    points = sorted([*poles, math.sqrt(k / m)])[: n_roots + 1]
    info = np.finfo(np.float64)
    roots: list[float] = []
    for a, b in itertools.pairwise(points):
        root, result = brentq(g, a, b, xtol=float(info.tiny), rtol=np.float64(4.0 * info.eps), full_output=True)
        if not result.converged:  # pragma: no cover  # why: G changes sign once on each bracket (module docstring)
            raise RuntimeError(f"brentq did not converge on [{a}, {b}]: {result.flag}")
        roots.append(float(root))
    return np.asarray(roots, dtype=np.float64)


def piston_mode(
    t: ScalarLike,
    x: Float[Array, "*shape"],
    *,
    omega: float | int,
    amplitude: float | int,
    rho: float | int,
    c: float | int,
    length: float | int,
) -> tuple[Float[Array, "*shape"], Float[Array, "*shape"], Float[Array, ""], Float[Array, ""]]:
    """Evaluate the standing piston mode.

    Parameters
    ----------
    t : scalar
        Time.
    x : Array
        Positions in ``[0, L_0]``.
    omega : float
        Angular frequency, positive (a root of ``piston_frequencies`` for a solution of the coupled problem).
    amplitude : float
        Pressure amplitude ``P`` (any real).
    rho, c, length : float
        Fluid density, sound speed and tube length ``L_0``, positive.

    Returns
    -------
    p, u : Array of the shape of x
        ``P cos(kappa x) cos(omega t)`` and ``P / (rho c) sin(kappa x) sin(omega t)``, ``kappa = omega / c``.
    d, v : Array of shape ()
        Piston displacement ``-P sin(kappa L_0) / (rho c omega) cos(omega t)`` and velocity
        ``v = d_t = P sin(kappa L_0) / (rho c) sin(omega t)``.

    Raises
    ------
    ValueError
        If ``omega``, ``rho``, ``c`` or ``length`` is not positive.

    Notes
    -----
    The fields are in the result dtype of ``(t, x)``; ``d_t = u(L_0)`` holds identically.

    References
    ----------
    - Piperno, Farhat and Larrouturou (1995), doi:10.1016/0045-7825(95)92707-9
    """
    w, amp, r, cc, ell = float(omega), float(amplitude), float(rho), float(c), float(length)
    _positive(omega=w, rho=r, c=cc, length=ell)
    dtype = jnp.result_type(t, x)
    tt = jnp.asarray(t, dtype=dtype)
    xx = jnp.asarray(x, dtype=dtype)
    kappa = w / cc
    cos_t, sin_t = jnp.cos(w * tt), jnp.sin(w * tt)
    p = amp * jnp.cos(kappa * xx) * cos_t
    u = amp / (r * cc) * jnp.sin(kappa * xx) * sin_t
    s_end = math.sin(kappa * ell)
    d = -amp * s_end / (r * cc * w) * cos_t
    v = amp * s_end / (r * cc) * sin_t
    return p, u, d, v


def annulus_added_mass(radius: float | int, outer_radius: float | int, rho: float | int) -> float:
    """Return the potential-flow added mass of a cylinder in a fixed concentric annulus (per unit length).

    Parameters
    ----------
    radius : float
        Cylinder radius ``R``, positive.
    outer_radius : float
        Wall radius ``R_o > R``.
    rho : float
        Fluid density, positive.

    Returns
    -------
    float
        ``m_a = rho pi R^2 (R_o^2 + R^2) / (R_o^2 - R^2)``.

    Raises
    ------
    ValueError
        If ``R``, ``rho`` is not positive or ``R_o <= R``.

    Notes
    -----
    From ``phi = U cos(theta) (A r + B / r)``, ``phi_r(R) = U cos(theta)``, ``phi_r(R_o) = 0`` and
    ``p = -rho phi_t``; tends to ``rho pi R^2`` as ``R_o -> inf``.

    References
    ----------
    - Lamb, Hydrodynamics (book, no DOI).
    """
    rr, ro, dens = float(radius), float(outer_radius), float(rho)
    _positive(radius=rr, rho=dens)
    if not ro > rr:
        raise ValueError(f"outer_radius must exceed radius, got {ro} <= {rr}")
    return dens * math.pi * rr * rr * (ro * ro + rr * rr) / ((ro - rr) * (ro + rr))


def channel_mode_added_mass(length: float | int, height: float | int, mode: int) -> float:
    """Return the continuous added-mass eigenvalue of a channel mode (per unit fluid density).

    Parameters
    ----------
    length, height : float
        Channel length ``L`` and height ``H``, positive.
    mode : int
        Mode number ``m >= 1``.

    Returns
    -------
    float
        ``lambda_m = (L / (m pi)) coth(m pi H / L)``.

    Raises
    ------
    ValueError
        If ``L`` or ``H`` is not positive or ``mode < 1``.

    Notes
    -----
    Harmonic ``p = C cosh(m pi y / L) sin(m pi x / L)`` with ``p_y(x, 0) = 0`` and ``p_y(x, H) = -rho_f a``.

    References
    ----------
    - Causin, Gerbeau and Nobile (2005), doi:10.1016/j.cma.2004.12.005
    """
    ell, h = float(length), float(height)
    _positive(length=ell, height=h)
    if mode < 1:
        raise ValueError(f"mode must be at least 1, got {mode}")
    q = mode * math.pi * h / ell
    return ell / (mode * math.pi) / math.tanh(q)
