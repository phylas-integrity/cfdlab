"""Exact Riemann solver for the 1D Euler equations of an ideal gas (Toro 2009, chapter 4).

Discretization
    None: the self-similar solution ``W(x/t)`` of the Riemann problem with primitive states
    ``W_L = (rho_L, u_L, p_L)`` and ``W_R`` is computed exactly up to the Newton iteration for the
    star pressure. The pressure function is ``f(p) = f_L(p) + f_R(p) + u_R - u_L`` with, for
    ``K = L, R``, the shock branch ``f_K = (p - p_K) sqrt(A_K/(p + B_K))``, ``A_K = 2/((gamma + 1)
    rho_K)``, ``B_K = (gamma - 1)/(gamma + 1) p_K`` (``p > p_K``), and the rarefaction branch
    ``f_K = 2 c_K/(gamma - 1) ((p/p_K)^z - 1)``, ``z = (gamma - 1)/(2 gamma)`` (``p <= p_K``).
    Newton's method starts from the two-rarefaction guess
    ``p_TR = ((c_L + c_R - (gamma - 1)(u_R - u_L)/2)/(c_L/p_L^z + c_R/p_R^z))^(1/z)``, clipped from
    below at ``rtol p_TR`` as Toro's procedure clips a negative iterate. Then
    ``u_* = (u_L + u_R)/2 + (f_R(p_*) - f_L(p_*))/2``, star densities from the Rankine-Hugoniot
    (shock) or isentropic (rarefaction) relations, and Toro's sampling procedure gives ``W(xi)``.
    ``exact_cell_averages`` splits each cell at the wave positions ``x0 + t s`` and applies
    ``n_gauss``-point Gauss-Legendre quadrature on every piece to the conservative variables.

Design order
    Not applicable. The star state is exact to the Newton tolerance (relative change below
    ``rtol``); cell averages are exact on the constant pieces and Gauss-Legendre accurate (order
    ``2 n_gauss``) on the smooth rarefaction fans.

AD modes
    Not claimed: the Newton iteration is a forward-only ``lax.fori_loop`` with a static ``n_iter``,
    and the sampling switches between wave regions. These functions produce reference values only.

Invariants
    Mirror symmetry (reflecting and swapping the states keeps ``p_*``, flips ``u_*`` and swaps the
    star densities); Rankine-Hugoniot conditions across every shock; the Riemann invariants
    ``u +- 2c/(gamma - 1)`` and the entropy ``p/rho^gamma`` are constant through each fan; the
    wave speeds are ordered ``head_L <= tail_L <= u_* <= tail_R <= head_R``.

Limitations
    Ideal gas with constant ``gamma``. Vacuum-generating data (``u_R - u_L >= 2 (c_L + c_R)/(gamma -
    1)``, the pressure positivity condition) raise; initial vacuum states are not supported.
    ``exact_sample`` and ``exact_cell_averages`` iterate with ``N_ITER = 20`` and ``RTOL = 1e-15``.

References
----------
- Toro, E. F. (2009). Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., chapter 4.
  doi:10.1007/b79761
- Godunov, S. K. (1959). A difference method for numerical calculation of discontinuous solutions of
  the equations of hydrodynamics. Mat. Sb. 47(89), 271-306 (no DOI).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

__all__ = ["N_ITER", "RTOL", "StarState", "exact_cell_averages", "exact_sample", "exact_star_state", "wave_speeds"]

N_ITER: int = 20
"""Newton steps used by ``exact_sample``, ``wave_speeds`` and ``exact_cell_averages``."""
RTOL: float = 1e-15
"""Relative Newton tolerance used by ``exact_sample``, ``wave_speeds`` and ``exact_cell_averages``."""


class StarState(eqx.Module):
    """Final. Star region of an Euler Riemann problem (plain data).

    Parameters
    ----------
    p : scalar array
        Star pressure ``p_*``.
    u : scalar array
        Star (contact) velocity ``u_*``.
    rho_l, rho_r : scalar arrays
        Star densities left and right of the contact.
    iterations : int scalar array
        Newton steps until ``2 |p_{k+1} - p_k|/(p_{k+1} + p_k) < rtol`` (``n_iter`` if never reached).
    """

    p: Float[Array, ""]
    u: Float[Array, ""]
    rho_l: Float[Array, ""]
    rho_r: Float[Array, ""]
    iterations: Int[Array, ""]


def _concrete_flag(cond: Array) -> bool | None:
    """Return ``bool(cond)`` for concrete input, ``None`` when ``cond`` is traced (jit or vmap)."""
    try:
        return bool(cond)
    except jax.errors.ConcretizationTypeError:
        return None


def _check_gamma(gamma: float) -> None:
    if not gamma > 1.0:
        raise ValueError(f"gamma must be > 1, got {gamma}")


def _f_k(
    p: Float[Array, ""], rho: Float[Array, ""], pk: Float[Array, ""], ck: Float[Array, ""], gamma: float
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    """Return Toro's ``f_K(p)`` and its derivative ``f_K'(p)``."""
    a = 2.0 / ((gamma + 1.0) * rho)
    b = (gamma - 1.0) / (gamma + 1.0) * pk
    root = jnp.sqrt(a / (p + b))
    f_shock = (p - pk) * root
    df_shock = root * (1.0 - 0.5 * (p - pk) / (b + p))
    z = (gamma - 1.0) / (2.0 * gamma)
    ratio = p / pk
    f_rar = 2.0 * ck / (gamma - 1.0) * (ratio**z - 1.0)
    df_rar = ratio ** (-(gamma + 1.0) / (2.0 * gamma)) / (rho * ck)
    shock = p > pk
    return jnp.where(shock, f_shock, f_rar), jnp.where(shock, df_shock, df_rar)


def _star_density(p: Float[Array, ""], rho: Float[Array, ""], pk: Float[Array, ""], gamma: float) -> Float[Array, ""]:
    """Star density behind a shock (Rankine-Hugoniot) or a rarefaction (isentropic)."""
    g = (gamma - 1.0) / (gamma + 1.0)
    q = p / pk
    return jnp.where(p > pk, rho * (q + g) / (g * q + 1.0), rho * q ** (1.0 / gamma))


def exact_star_state(
    left: Float[Array, " 3"], right: Float[Array, " 3"], gamma: float, *, n_iter: int, rtol: float
) -> StarState:
    """Solve the star region of the Euler Riemann problem by Newton's method (Toro 2009, chapter 4).

    Parameters
    ----------
    left, right : arrays of shape (3,)
        Primitive states ``(rho, u, p)`` with ``rho, p > 0``.
    gamma : float
        Ratio of specific heats, ``> 1``.
    n_iter : int
        Number of Newton steps of the ``lax.fori_loop`` (static); converged iterates are frozen.
    rtol : float
        Relative tolerance on ``2 |p_{k+1} - p_k|/(p_{k+1} + p_k)``; also the clipping floor
        ``rtol p_TR`` of the iterate.

    Returns
    -------
    StarState
        ``p_*``, ``u_*``, the two star densities and the Newton step count.

    Raises
    ------
    ValueError
        If ``gamma <= 1``, ``n_iter < 1`` or ``rtol <= 0``, or (eagerly, on concrete input) if the
        data generate vacuum, ``u_R - u_L >= 2 (c_L + c_R)/(gamma - 1)``. Under ``jit`` the vacuum
        check raises through ``eqx.error_if`` (``EquinoxRuntimeError``).

    Notes
    -----
    Pressure function ``f(p) = f_L(p) + f_R(p) + u_R - u_L`` (module docstring); Newton update
    ``p_{k+1} = max(p_k - f(p_k)/f'(p_k), rtol p_TR)``; ``u_* = (u_L + u_R)/2 + (f_R(p_*) - f_L(p_*))/2``.

    References
    ----------
    - Toro (2009), chapter 4. doi:10.1007/b79761

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> st = exact_star_state(jnp.array([1.0, 0.0, 1.0]), jnp.array([1.0, 0.0, 1.0]), 1.4, n_iter=20, rtol=1e-15)
    >>> round(float(st.p), 12), float(st.u)
    (1.0, 0.0)
    """
    _check_gamma(gamma)
    if n_iter < 1:
        raise ValueError(f"n_iter must be >= 1, got {n_iter}")
    if not rtol > 0.0:
        raise ValueError(f"rtol must be > 0, got {rtol}")
    rho_l, u_l, p_l = left[0], left[1], left[2]
    rho_r, u_r, p_r = right[0], right[1], right[2]
    c_l = jnp.sqrt(gamma * p_l / rho_l)
    c_r = jnp.sqrt(gamma * p_r / rho_r)
    du = u_r - u_l
    vacuum = du >= 2.0 * (c_l + c_r) / (gamma - 1.0)
    msg = "Riemann data generate vacuum: u_R - u_L >= 2 (c_L + c_R)/(gamma - 1) (pressure positivity condition)"
    if _concrete_flag(vacuum) is True:
        raise ValueError(msg)
    z = (gamma - 1.0) / (2.0 * gamma)
    base = (c_l + c_r - 0.5 * (gamma - 1.0) * du) / (c_l / p_l**z + c_r / p_r**z)
    p_guess = jnp.maximum(base, jnp.zeros_like(base)) ** (1.0 / z)
    p_floor = rtol * p_guess
    p0 = jnp.maximum(p_guess, p_floor)
    p0 = eqx.error_if(p0, vacuum, msg)

    def body(
        _: Int[Array, ""], carry: tuple[Float[Array, ""], Int[Array, ""], Array]
    ) -> tuple[Float[Array, ""], Int[Array, ""], Array]:
        p, count, done = carry
        fl, dfl = _f_k(p, rho_l, p_l, c_l, gamma)
        fr, dfr = _f_k(p, rho_r, p_r, c_r, gamma)
        p_new = jnp.maximum(p - (fl + fr + du) / (dfl + dfr), p_floor)
        change = 2.0 * jnp.abs(p_new - p) / (p_new + p)
        p_next = jnp.where(done, p, p_new)
        count_next = jnp.where(done, count, count + 1)
        return p_next, count_next, jnp.logical_or(done, change < rtol)

    start = (p0, jnp.zeros((), dtype=jnp.int32), jnp.zeros((), dtype=bool))
    p_star, iterations, _ = jax.lax.fori_loop(0, n_iter, body, start)
    fl, _ = _f_k(p_star, rho_l, p_l, c_l, gamma)
    fr, _ = _f_k(p_star, rho_r, p_r, c_r, gamma)
    u_star = 0.5 * (u_l + u_r) + 0.5 * (fr - fl)
    return StarState(
        p=p_star,
        u=u_star,
        rho_l=_star_density(p_star, rho_l, p_l, gamma),
        rho_r=_star_density(p_star, rho_r, p_r, gamma),
        iterations=iterations,
    )


def _waves(
    left: Float[Array, " 3"], right: Float[Array, " 3"], gamma: float
) -> tuple[StarState, Float[Array, " 5"], Float[Array, ""], Float[Array, ""]]:
    """Return the star state, the five wave speeds and the two sound speeds."""
    st = exact_star_state(left, right, gamma, n_iter=N_ITER, rtol=RTOL)
    rho_l, u_l, p_l = left[0], left[1], left[2]
    rho_r, u_r, p_r = right[0], right[1], right[2]
    c_l = jnp.sqrt(gamma * p_l / rho_l)
    c_r = jnp.sqrt(gamma * p_r / rho_r)
    z = (gamma - 1.0) / (2.0 * gamma)
    w = (gamma + 1.0) / (2.0 * gamma)
    shock_l = u_l - c_l * jnp.sqrt(w * st.p / p_l + z)
    shock_r = u_r + c_r * jnp.sqrt(w * st.p / p_r + z)
    tail_l = st.u - c_l * (st.p / p_l) ** z
    tail_r = st.u + c_r * (st.p / p_r) ** z
    is_shock_l, is_shock_r = st.p > p_l, st.p > p_r
    speeds = jnp.stack(
        [
            jnp.where(is_shock_l, shock_l, u_l - c_l),
            jnp.where(is_shock_l, shock_l, tail_l),
            st.u,
            jnp.where(is_shock_r, shock_r, tail_r),
            jnp.where(is_shock_r, shock_r, u_r + c_r),
        ]
    )
    return st, speeds, c_l, c_r


def wave_speeds(left: Float[Array, " 3"], right: Float[Array, " 3"], gamma: float) -> Float[Array, " 5"]:
    """Return ``(head_L, tail_L, u_*, tail_R, head_R)`` of the exact solution (Toro 2009, chapter 4).

    Parameters
    ----------
    left, right : arrays of shape (3,)
        Primitive states ``(rho, u, p)``.
    gamma : float
        Ratio of specific heats, ``> 1``.

    Returns
    -------
    Array of shape (5,)
        Head and tail of the left wave, the contact speed, tail and head of the right wave. For a
        shock ``tail = head`` = the shock speed ``u_K -+ c_K sqrt((gamma + 1)/(2 gamma) p_*/p_K +
        (gamma - 1)/(2 gamma))``; for a rarefaction the head is ``u_K -+ c_K`` and the tail
        ``u_* -+ c_K (p_*/p_K)^z``.

    Raises
    ------
    ValueError
        As in ``exact_star_state``.
    """
    _check_gamma(gamma)
    return _waves(left, right, gamma)[1]


def exact_sample(
    left: Float[Array, " 3"], right: Float[Array, " 3"], gamma: float, xi: Float[Array, " *pts"]
) -> Float[Array, "*pts 3"]:
    """Sample the exact solution at ``xi = (x - x0)/t`` with Toro's procedure (Toro 2009, section 4.5).

    Parameters
    ----------
    left, right : arrays of shape (3,)
        Primitive states ``(rho, u, p)``.
    gamma : float
        Ratio of specific heats, ``> 1``.
    xi : array of shape ``(*pts,)``
        Similarity coordinates.

    Returns
    -------
    Array of shape ``(*pts, 3)``
        Primitive state ``(rho, u, p)`` at each ``xi``.

    Raises
    ------
    ValueError
        As in ``exact_star_state``.

    Notes
    -----
    Inside a left fan ``u = 2/(gamma + 1) (c_L + (gamma - 1) u_L/2 + xi)`` and
    ``rho = rho_L q^(2/(gamma - 1))``, ``p = p_L q^(2 gamma/(gamma - 1))`` with
    ``q = 2/(gamma + 1) + (gamma - 1)/((gamma + 1) c_L) (u_L - xi)``; the right fan mirrors it.
    Every region is evaluated and selected with ``jnp.where``.
    """
    _check_gamma(gamma)
    st, s, c_l, c_r = _waves(left, right, gamma)
    xi = xi.astype(left.dtype)
    g1, g2 = gamma - 1.0, gamma + 1.0
    rho_l, u_l, p_l = left[0], left[1], left[2]
    rho_r, u_r, p_r = right[0], right[1], right[2]
    q_l = jnp.maximum(2.0 / g2 + g1 / (g2 * c_l) * (u_l - xi), 0.0)
    fan_l = (rho_l * q_l ** (2.0 / g1), 2.0 / g2 * (c_l + 0.5 * g1 * u_l + xi), p_l * q_l ** (2.0 * gamma / g1))
    q_r = jnp.maximum(2.0 / g2 - g1 / (g2 * c_r) * (u_r - xi), 0.0)
    fan_r = (rho_r * q_r ** (2.0 / g1), 2.0 / g2 * (-c_r + 0.5 * g1 * u_r + xi), p_r * q_r ** (2.0 * gamma / g1))
    out = []
    for k, (wl, wr, star_l, star_r) in enumerate(
        zip(
            (rho_l, u_l, p_l),
            (rho_r, u_r, p_r),
            (st.rho_l, st.u, st.p),
            (st.rho_r, st.u, st.p),
            strict=True,
        )
    ):
        left_side = jnp.where(xi <= s[0], wl, jnp.where(xi >= s[1], star_l, fan_l[k]))
        right_side = jnp.where(xi >= s[4], wr, jnp.where(xi <= s[3], star_r, fan_r[k]))
        out.append(jnp.where(xi <= s[2], left_side, right_side))
    return jnp.stack(out, axis=-1)


def exact_cell_averages(
    left: Float[Array, " 3"],
    right: Float[Array, " 3"],
    gamma: float,
    edges: Float[Array, " n1"],
    t: float,
    x0: float,
    *,
    n_gauss: int,
) -> Float[Array, "n 3"]:
    """Return the conservative cell averages of the exact solution at time ``t``.

    Parameters
    ----------
    left, right : arrays of shape (3,)
        Primitive states ``(rho, u, p)``.
    gamma : float
        Ratio of specific heats, ``> 1``.
    edges : array of shape (n + 1,)
        Cell edges, strictly increasing.
    t : float
        Time, ``> 0``.
    x0 : float
        Initial position of the discontinuity.
    n_gauss : int
        Gauss-Legendre points per piece, ``>= 1``.

    Returns
    -------
    Array of shape (n, 3)
        Cell averages of ``(rho, rho u, E)``.

    Raises
    ------
    ValueError
        If ``gamma <= 1``, ``t <= 0``, ``n_gauss < 1``, or (on concrete input) ``edges`` is not
        strictly increasing; as in ``exact_star_state`` for vacuum data. Traced ``edges`` are checked
        through ``eqx.error_if``.

    Notes
    -----
    Each cell ``[e_i, e_{i+1}]`` is cut at the five wave positions ``x0 + t s_k`` clipped to the cell,
    giving six pieces (empty pieces have zero weight); on each piece the conservative state
    ``U(W((x - x0)/t))`` is integrated with ``n_gauss`` Gauss-Legendre points, so the quadrature never
    straddles a discontinuity or a kink.
    """
    _check_gamma(gamma)
    if not t > 0.0:
        raise ValueError(f"t must be > 0, got {t}")
    if n_gauss < 1:
        raise ValueError(f"n_gauss must be >= 1, got {n_gauss}")
    increasing = jnp.all(edges[1:] > edges[:-1])
    if _concrete_flag(increasing) is False:
        raise ValueError("edges must be strictly increasing")
    edges = eqx.error_if(edges, jnp.logical_not(increasing), "edges must be strictly increasing")
    s = wave_speeds(left, right, gamma)
    lo, hi = edges[:-1], edges[1:]
    cuts = jnp.clip(x0 + t * s[None, :], lo[:, None], hi[:, None])
    bounds = jnp.sort(jnp.concatenate([lo[:, None], cuts, hi[:, None]], axis=1), axis=1)  # (n, 7)
    a, b = bounds[:, :-1], bounds[:, 1:]  # (n, 6) pieces
    nodes, weights = np.polynomial.legendre.leggauss(n_gauss)
    nodes_j = jnp.asarray(nodes, dtype=edges.dtype)
    weights_j = jnp.asarray(weights, dtype=edges.dtype)
    x = 0.5 * (a + b)[..., None] + 0.5 * (b - a)[..., None] * nodes_j  # (n, 6, n_gauss)
    w = exact_sample(left, right, gamma, (x - x0) / t)
    rho, u, p = w[..., 0], w[..., 1], w[..., 2]
    cons = jnp.stack([rho, rho * u, p / (gamma - 1.0) + 0.5 * rho * u * u], axis=-1)
    piece = 0.5 * (b - a)[..., None] * jnp.sum(weights_j[:, None] * cons, axis=-2)  # (n, 6, 3)
    return jnp.sum(piece, axis=1) / (hi - lo)[:, None]
