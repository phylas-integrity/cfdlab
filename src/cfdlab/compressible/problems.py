"""Initial, boundary and exact data of the Phase 04 gate problems (pure functions of the grid and the gas).

Discretization
    None: data. Cell averages are exact (sinusoids, via ``sinc``), Gauss-Legendre tensor quadrature (vortex) or
    piecewise constant (Sedov, double rarefaction); point data are closed forms. Every builder works on any
    tensor-product grid (``UniformGrid`` or ``StretchedGrid``), reading the node coordinates; cell centres are
    node midpoints and widths node differences. Grid builders return conservative cell averages
    ``(rho, m_1..m_D, E)``; ``isentropic_vortex`` and the double-Mach functions return primitive point values
    ``(rho, v_1..v_D, p)`` (the ``StateGhost`` convention).

Design order
    Not applicable. The vortex averages carry the quadrature error ``O((h/2)^(2 n_gauss))`` relative to the exact
    average; everything else is exact up to round-off.

AD modes
    Not claimed (reference data); the functions are pure ``jax.numpy`` and differentiable where smooth.

Invariants
    The vortex is an exact translating solution of the Euler equations, the acoustic wave of the linearized
    equations, the Couette profile of the steady Navier-Stokes energy equation and the shock state of the
    Rankine-Hugoniot relations (each verified with SymPy or at round-off in tests/unit/compressible/
    test_problems.py).

Limitations
    ``vortex_cell_averages`` fixes the P04-C02 parameters (strength 5, mean flow (1, 1), centre at the domain
    midpoint of axes 0 and 1, periodic in the extents of axes 0 and 1); a 3D grid gets the planar vortex, uniform
    along ``x_2``. ``sedov_state`` needs an even number of cells per axis. ``double_mach_data`` fixes the
    Woodward-Colella configuration (Mach 10, 60 degrees, ``x_0 = 1/6``).

References
----------
- Shu, C.-W. (1998). Essentially non-oscillatory and weighted essentially non-oscillatory schemes for hyperbolic
  conservation laws. doi:10.1007/BFb0096355
- Yee, H. C., Sandham, N. D. and Djomehri, M. J. (1999). Low-dissipative high-order shock-capturing methods using
  characteristic-based filters. doi:10.1006/jcph.1998.6177
- Tam, C. K. W. and Webb, J. C. (1993). Dispersion-relation-preserving finite difference schemes for
  computational acoustics. doi:10.1006/jcph.1993.1142
- Schlichting, H. and Gersten, K. (2017). Boundary-Layer Theory, 9th ed., chapter 3. doi:10.1007/978-3-662-52919-5
- Toro, E. F. (2009). Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., chapters 3 and 4.
  doi:10.1007/b79761
- Woodward, P. and Colella, P. (1984). The numerical simulation of two-dimensional fluid flow with strong
  shocks. doi:10.1016/0021-9991(84)90142-6
- Taylor, G. I. (1950). The formation of a blast wave by a very intense explosion. I. Theoretical discussion.
  doi:10.1098/rspa.1950.0049
"""

import math
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
from jaxtyping import Array, Float, ScalarLike

from cfdlab.compressible.eos import IdealGas, primitive_to_conserved
from cfdlab.core.interfaces import AbstractGrid

__all__ = [
    "acoustic_plane_wave",
    "couette_temperature",
    "double_mach_data",
    "double_rarefaction_state",
    "isentropic_vortex",
    "normal_shock_state",
    "sedov_state",
    "vortex_cell_averages",
]

PointFn = Callable[[Float[Array, "*pts ndim"]], Float[Array, "*pts ncomp"]]
StateFn = Callable[[Float[Array, "*pts ndim"], ScalarLike, Any], Float[Array, "*pts ncomp"]]

VORTEX_BETA = 5.0  # P04-C02 vortex strength
VORTEX_VELOCITY = (1.0, 1.0)  # P04-C02 mean flow
DMR_MACH = 10.0
DMR_PRE = (1.4, 1.0)  # (rho, p) of the gas at rest ahead of the shock (sound speed 1 at gamma = 1.4)
DMR_X0 = 1.0 / 6.0


def _check_grid(grid: AbstractGrid, name: str) -> None:
    if any(n < 2 * grid.halo for n in grid.shape):
        raise ValueError(f"problems.{name}: every axis needs n_d >= 2 g = {2 * grid.halo} cells, got {grid.shape}")


def _axis_nodes(grid: AbstractGrid) -> list[Float[Array, " _"]]:
    """Return the 1D node coordinates of each axis of a tensor-product grid."""
    nodes = grid.coordinates("node")
    out: list[Float[Array, " _"]] = []
    for d in range(grid.ndim):
        idx = tuple(slice(None) if k == d else 0 for k in range(grid.ndim))
        out.append(nodes[idx][..., d])
    return out


def _centres_widths(grid: AbstractGrid) -> tuple[list[Float[Array, " _"]], list[Float[Array, " _"]]]:
    nodes = _axis_nodes(grid)
    return [0.5 * (x[1:] + x[:-1]) for x in nodes], [x[1:] - x[:-1] for x in nodes]


def _mesh(axes: list[Float[Array, " _"]]) -> Float[Array, "*n ndim"]:
    return jnp.stack(jnp.meshgrid(*axes, indexing="ij"), axis=-1)


def _gauss_legendre(n: int, dtype: Any) -> tuple[Float[Array, " n"], Float[Array, " n"]]:
    """Gauss-Legendre nodes and weights on ``[-1, 1]`` (Golub-Welsch: eigen-decomposition of the Jacobi matrix)."""
    k = jnp.arange(1, n, dtype=dtype)
    off = k / jnp.sqrt(4.0 * k * k - 1.0)
    jac = jnp.diag(off, 1) + jnp.diag(off, -1)
    nodes, vecs = jnp.linalg.eigh(jac)
    return nodes, 2.0 * vecs[0] ** 2


def isentropic_vortex(
    eos: IdealGas,
    x: Float[Array, "*pts 2"],
    t: ScalarLike,
    *,
    beta: float,
    center: tuple[ScalarLike, ScalarLike],
    velocity: tuple[ScalarLike, ScalarLike],
    period: tuple[ScalarLike, ScalarLike],
) -> Float[Array, "*pts 4"]:
    """Return the primitive point values ``(rho, u, v, p)`` of the translating isentropic vortex.

    Parameters
    ----------
    eos : IdealGas
        Supplies ``gamma``.
    x : array of shape ``(*pts, 2)``
        Points.
    t : scalar
        Time.
    beta : float
        Vortex strength.
    center, velocity, period : tuple of two scalars
        Centre at ``t = 0``, mean flow and periods of the two axes (minimum-image distance).

    Returns
    -------
    array of shape ``(*pts, 4)``
        Primitive values, the dtype of ``x``.

    Notes
    -----
    With ``(dx, dy)`` the minimum-image offset from ``center + t velocity`` and ``r^2 = dx^2 + dy^2``:
    ``T = 1 - (gamma - 1) beta^2/(8 gamma pi^2) exp(1 - r^2)``, ``rho = T^(1/(gamma - 1))``, ``p = rho^gamma``,
    ``(u, v) = velocity + beta/(2 pi) exp((1 - r^2)/2) (-dy, dx)``. In the co-moving frame the flow is steady with
    ``dp/dr = rho v_theta^2/r`` and isentropic (Shu 1998; Yee, Sandham and Djomehri 1999).

    References
    ----------
    - Shu (1998). doi:10.1007/BFb0096355
    - Yee, Sandham and Djomehri (1999). doi:10.1006/jcph.1998.6177
    """
    g = eos.gamma
    off = []
    for d in range(2):
        s = x[..., d] - (center[d] + t * velocity[d])
        off.append(s - period[d] * jnp.round(s / period[d]))
    dx, dy = off
    r2 = dx * dx + dy * dy
    temp = 1.0 - (g - 1.0) * beta**2 / (8.0 * g * math.pi**2) * jnp.exp(1.0 - r2)
    rho = temp ** (1.0 / (g - 1.0))
    p = rho**g
    amp = beta / (2.0 * math.pi) * jnp.exp(0.5 * (1.0 - r2))
    return jnp.stack([rho, velocity[0] - amp * dy, velocity[1] + amp * dx, p], axis=-1)


def vortex_cell_averages(eos: IdealGas, grid: AbstractGrid, t: ScalarLike, *, n_gauss: int) -> Float[Array, "*n nc"]:
    """Return conservative cell averages of the P04-C02 vortex by tensor Gauss-Legendre quadrature.

    Parameters
    ----------
    eos : IdealGas
        Supplies ``gamma``.
    grid : AbstractGrid
        2D grid, or 3D grid (planar vortex in ``(x_0, x_1)``, uniform along ``x_2``, ``m_3 = 0``).
    t : scalar
        Time.
    n_gauss : int
        Gauss-Legendre points per axis and cell, ``>= 1`` (1 is the midpoint rule).

    Returns
    -------
    array of shape ``(*grid.shape, ndim + 2)``
        Conservative cell averages.

    Raises
    ------
    ValueError
        If ``grid.ndim`` is not 2 or 3, ``n_gauss < 1`` or any ``n_d < 2 g``.

    Notes
    -----
    ``u_bar = sum_ab (w_a w_b/4) u(x_c + (h/2)(xi_a, xi_b))`` per cell, ``u`` the conservative image of
    ``isentropic_vortex`` with ``beta = 5``, mean flow ``(1, 1)``, centre at the midpoint and periods the extents of
    axes 0 and 1.

    References
    ----------
    - Shu (1998). doi:10.1007/BFb0096355
    """
    if grid.ndim not in (2, 3):
        raise ValueError(f"problems.vortex_cell_averages: grid.ndim must be 2 or 3, got {grid.ndim}")
    if n_gauss < 1:
        raise ValueError(f"problems.vortex_cell_averages: n_gauss must be >= 1, got {n_gauss}")
    _check_grid(grid, "vortex_cell_averages")
    nodes = _axis_nodes(grid)
    centres, widths = _centres_widths(grid)
    xi, wq = _gauss_legendre(n_gauss, centres[0].dtype)
    pts = [c[:, None] + 0.5 * h[:, None] * xi[None, :] for c, h in zip(centres[:2], widths[:2], strict=True)]
    x0 = pts[0][:, None, :, None]
    x1 = pts[1][None, :, None, :]
    x = jnp.stack(jnp.broadcast_arrays(x0, x1), axis=-1)  # (n0, n1, q, q, 2)
    lo = [nodes[d][0] for d in range(2)]
    hi = [nodes[d][-1] for d in range(2)]
    centre = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]))
    period = (hi[0] - lo[0], hi[1] - lo[1])
    w = isentropic_vortex(eos, x, t, beta=VORTEX_BETA, center=centre, velocity=VORTEX_VELOCITY, period=period)
    u = primitive_to_conserved(eos, w)
    wts = 0.25 * wq[:, None] * wq[None, :]
    avg = jnp.einsum("ijabc,ab->ijc", u, wts)
    if grid.ndim == 2:
        return avg
    avg3 = jnp.concatenate([avg[..., :3], jnp.zeros_like(avg[..., :1]), avg[..., 3:]], axis=-1)
    return jnp.broadcast_to(avg3[:, :, None, :], (*grid.shape, 5))


def acoustic_plane_wave(
    eos: IdealGas, grid: AbstractGrid, *, k: tuple[float, ...], amplitude: float, rho0: float, c0: float
) -> Float[Array, "*n nc"]:
    """Return conservative cell averages of a right-going linear acoustic plane wave.

    Parameters
    ----------
    eos : IdealGas
        Supplies ``gamma`` (``p0 = rho0 c0^2/gamma``).
    grid : AbstractGrid
        Tensor-product grid of dimension ``len(k)``.
    k : tuple of float
        Wave vector (cycles per unit length), nonzero.
    amplitude : float
        Pressure amplitude ``eps``.
    rho0, c0 : float
        Background density and sound speed.

    Returns
    -------
    array of shape ``(*grid.shape, ndim + 2)``
        ``primitive_to_conserved`` of the cell-averaged primitive state.

    Raises
    ------
    ValueError
        If ``len(k) != grid.ndim``, ``k = 0``, ``rho0 <= 0``, ``c0 <= 0`` or any ``n_d < 2 g``.

    Notes
    -----
    ``p' = eps sin(2 pi k . x)``, ``rho' = p'/c0^2``, ``v' = p'/(rho0 c0) k/|k|``: a simple wave of the linearized
    Euler equations travelling along ``k`` at ``c0``. The cell average of the sinusoid over a box of widths ``h_d``
    is ``sin(2 pi k . x_c) prod_d sinc(k_d h_d)`` (``sinc(z) = sin(pi z)/(pi z)``); it is applied to the primitive
    perturbations, then mapped to conservative variables (an ``O(eps^2)`` difference from averaging ``rho v``).

    References
    ----------
    - Tam and Webb (1993). doi:10.1006/jcph.1993.1142
    """
    if len(k) != grid.ndim:
        raise ValueError(f"problems.acoustic_plane_wave: len(k) = {len(k)} differs from grid.ndim = {grid.ndim}")
    kn = math.sqrt(sum(float(kd) ** 2 for kd in k))
    if kn == 0.0 or not rho0 > 0.0 or not c0 > 0.0:
        raise ValueError(f"problems.acoustic_plane_wave: needs k != 0, rho0 > 0, c0 > 0, got {k}, {rho0}, {c0}")
    _check_grid(grid, "acoustic_plane_wave")
    centres, widths = _centres_widths(grid)
    phase = _mesh([2.0 * math.pi * float(kd) * c for kd, c in zip(k, centres, strict=True)]).sum(-1)
    factor = _mesh([jnp.sinc(float(kd) * h) for kd, h in zip(k, widths, strict=True)]).prod(-1)
    pp = amplitude * jnp.sin(phase) * factor
    p0 = rho0 * c0**2 / eos.gamma
    vel = [pp * (float(kd) / (rho0 * c0 * kn)) for kd in k]
    w = jnp.stack([rho0 + pp / c0**2, *vel, p0 + pp], axis=-1)
    return primitive_to_conserved(eos, w)


def couette_temperature(
    y: Float[Array, "*pts"], *, t_low: float, t_high: float, mu: float, k: float, u_wall: float, height: float
) -> Float[Array, "*pts"]:
    """Return the steady plane-Couette temperature with viscous heating.

    Parameters
    ----------
    y : array
        Wall-normal coordinate, ``0 <= y <= height``.
    t_low, t_high : float
        Temperatures of the wall at rest (``y = 0``) and of the moving wall (``y = height``).
    mu, k : float
        Constant viscosity and conductivity, ``k > 0``.
    u_wall : float
        Speed of the moving wall.
    height : float
        Channel height, ``> 0``.

    Returns
    -------
    array
        ``T(y)``, the dtype of ``y``.

    Raises
    ------
    ValueError
        If ``height <= 0`` or ``k <= 0``.

    Notes
    -----
    With ``u = U y/H`` and uniform ``p``, the energy equation reduces to ``(k T' + mu u u')' = 0``; its solution
    with the two wall values is ``T = T_0 + (T_1 - T_0) y/H + (mu U^2/(2 k)) (y/H)(1 - y/H)`` (Schlichting and
    Gersten 2017, chapter 3).

    References
    ----------
    - Schlichting and Gersten (2017), chapter 3. doi:10.1007/978-3-662-52919-5
    """
    if not height > 0.0 or not k > 0.0:
        raise ValueError(f"problems.couette_temperature: needs height > 0 and k > 0, got {height}, {k}")
    eta = y / height
    return t_low + (t_high - t_low) * eta + (mu * u_wall**2 / (2.0 * k)) * eta * (1.0 - eta)


def normal_shock_state(
    eos: IdealGas, mach: ScalarLike, rho1: ScalarLike, p1: ScalarLike
) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""]]:
    """Return ``(rho_2, p_2, u_2)`` behind a normal shock moving at Mach ``mach`` into gas at rest.

    Parameters
    ----------
    eos : IdealGas
        Supplies ``gamma``.
    mach : scalar
        Shock Mach number relative to the gas ahead, ``> 1`` (checked when given as a Python number).
    rho1, p1 : scalar
        Density and pressure ahead of the shock.

    Returns
    -------
    tuple of three scalars
        Post-shock density, pressure and gas speed ``u_2`` in the frame where the gas ahead is at rest.

    Raises
    ------
    ValueError
        If ``mach <= 1`` (Python number).

    Notes
    -----
    ``rho_2 = rho_1 (gamma + 1) M^2/((gamma - 1) M^2 + 2)``, ``p_2 = p_1 (2 gamma M^2 - (gamma - 1))/(gamma + 1)``,
    ``u_2 = M c_1 (1 - rho_1/rho_2)``, ``c_1 = sqrt(gamma p_1/rho_1)``: the Rankine-Hugoniot relations in the shock
    frame (Toro 2009, chapter 3).

    References
    ----------
    - Toro (2009), chapter 3. doi:10.1007/b79761
    """
    if isinstance(mach, (int, float)) and not mach > 1.0:
        raise ValueError(f"problems.normal_shock_state: mach must exceed 1, got {mach}")
    g = eos.gamma
    m2 = jnp.asarray(mach) ** 2
    rho1, p1 = jnp.asarray(rho1), jnp.asarray(p1)
    rho2 = rho1 * ((g + 1.0) * m2 / ((g - 1.0) * m2 + 2.0))
    p2 = p1 * ((2.0 * g * m2 - (g - 1.0)) / (g + 1.0))
    u2 = jnp.sqrt(m2 * g * p1 / rho1) * (1.0 - rho1 / rho2)
    return rho2, p2, u2


def double_mach_data(eos: IdealGas) -> tuple[PointFn, StateFn, StateFn, StateFn]:
    """Return the double Mach reflection data: initial state and the left, bottom and top ghost functions.

    Parameters
    ----------
    eos : IdealGas
        Supplies ``gamma`` (the configuration assumes 1.4, sound speed 1 ahead of the shock).

    Returns
    -------
    tuple
        ``initial(x)`` and ``left, bottom, top`` of the ``StateGhost`` signature ``(x, t, params)``, each returning
        primitive values ``(rho, u, v, p)`` in the dtype of ``x``. ``left`` and ``bottom`` (the ``x < 1/6`` part
        of the bottom ``Split``) are the post-shock state; ``top`` and ``initial`` are the exact moving-shock data.

    Notes
    -----
    Mach 10 shock at 60 degrees to the ``x`` axis meeting the bottom wall at ``x_0 = 1/6``; ahead ``(1.4, 0, 0,
    1)``; behind ``normal_shock_state`` with speed ``u_2`` along ``(cos 30, -sin 30)``; shock position ``x_s(y, t)
    = x_0 + y/sqrt(3) + 20 t/sqrt(3)`` (normal speed 10, horizontal speed 10/sin 60); post-shock where ``x <
    x_s`` (Woodward and Colella 1984).

    References
    ----------
    - Woodward and Colella (1984). doi:10.1016/0021-9991(84)90142-6
    """
    rho1, p1 = DMR_PRE
    rho2, p2, u2 = (float(a) for a in normal_shock_state(eos, DMR_MACH, rho1, p1))
    post = (rho2, u2 * math.cos(math.pi / 6.0), -u2 * math.sin(math.pi / 6.0), p2)
    pre = (rho1, 0.0, 0.0, p1)
    shock_speed = DMR_MACH * math.sqrt(eos.gamma * p1 / rho1) / math.sin(math.pi / 3.0)
    sqrt3 = math.sqrt(3.0)

    def _const(x: Float[Array, "*pts 2"], w: tuple[float, ...]) -> Float[Array, "*pts 4"]:
        return jnp.broadcast_to(jnp.asarray(w, dtype=x.dtype), (*x.shape[:-1], 4))

    def exact(x: Float[Array, "*pts 2"], t: ScalarLike, params: Any) -> Float[Array, "*pts 4"]:
        xs = DMR_X0 + x[..., 1] / sqrt3 + shock_speed * t
        return jnp.where((x[..., 0] < xs)[..., None], _const(x, post), _const(x, pre))

    def initial(x: Float[Array, "*pts 2"]) -> Float[Array, "*pts 4"]:
        return exact(x, 0.0, None)

    def post_state(x: Float[Array, "*pts 2"], t: ScalarLike, params: Any) -> Float[Array, "*pts 4"]:
        return _const(x, post)

    return initial, post_state, post_state, exact


def sedov_state(eos: IdealGas, grid: AbstractGrid, *, energy: float, ambient_pressure: float) -> Float[Array, "*n nc"]:
    """Return the conservative initial state of the Sedov-Taylor point blast.

    Parameters
    ----------
    eos : IdealGas
        Equation of state of the ambient gas.
    grid : AbstractGrid
        Tensor-product grid with an even number of cells per axis.
    energy : float
        Blast energy ``E_0 > 0`` deposited in the ``2^D`` centre cells.
    ambient_pressure : float
        Pressure of the gas at rest, ``> 0``.

    Returns
    -------
    array of shape ``(*grid.shape, ndim + 2)``
        ``rho = 1``, ``m = 0``; ``E = E_0/(2^D vol_c)`` in each centre cell (volume ``vol_c``), ``E = rho e(rho,
        p_amb)`` elsewhere, so ``sum vol E = E_0`` plus the ambient energy of the other cells.

    Raises
    ------
    ValueError
        If any ``n_d`` is odd or ``< 2 g``, ``energy <= 0`` or ``ambient_pressure <= 0``.

    Notes
    -----
    Point-blast initial data (Taylor 1950; Sedov 1959): the energy replaces the ambient internal energy in the
    centre cells, which share the deposit equally (``E = E_0/(4 h^2)`` on a uniform 2D grid).

    References
    ----------
    - Taylor (1950). doi:10.1098/rspa.1950.0049
    """
    if any(n % 2 for n in grid.shape):
        raise ValueError(f"problems.sedov_state: every axis needs an even number of cells, got {grid.shape}")
    if not energy > 0.0 or not ambient_pressure > 0.0:
        raise ValueError(
            f"problems.sedov_state: needs energy > 0 and ambient_pressure > 0, got {energy}, {ambient_pressure}"
        )
    _check_grid(grid, "sedov_state")
    _, widths = _centres_widths(grid)
    vol = _mesh(widths).prod(-1)
    rho = jnp.ones_like(vol)
    e_amb = rho * eos.internal_energy(rho, jnp.full_like(vol, ambient_pressure))
    centre = jnp.ones(grid.shape, dtype=bool)
    for d, n in enumerate(grid.shape):
        idx = jnp.arange(n)
        sel = (idx == n // 2 - 1) | (idx == n // 2)
        centre = centre & sel.reshape(tuple(-1 if k == d else 1 for k in range(grid.ndim)))
    n_c = 2**grid.ndim
    e_tot = jnp.where(centre, energy / (n_c * vol), e_amb)
    mom = [jnp.zeros_like(vol)] * grid.ndim
    return jnp.stack([rho, *mom, e_tot], axis=-1)


def double_rarefaction_state(
    eos: IdealGas, grid: AbstractGrid, *, axis: int, speed: float, rho: float, p: float
) -> Float[Array, "*n nc"]:
    """Return the conservative initial state of a symmetric double rarefaction along ``axis``.

    Parameters
    ----------
    eos : IdealGas
        Equation of state.
    grid : AbstractGrid
        Tensor-product grid.
    axis : int
        Axis of the jump, ``0 <= axis < ndim``.
    speed : float
        ``v_axis = -speed`` below the midpoint of the axis extent, ``+speed`` above it.
    rho, p : float
        Uniform density and pressure, ``> 0``.

    Returns
    -------
    array of shape ``(*grid.shape, ndim + 2)``
        Conservative cell averages (piecewise constant; transverse velocities 0).

    Raises
    ------
    ValueError
        If ``axis`` is outside the grid, ``rho <= 0``, ``p <= 0`` or any ``n_d < 2 g``.

    Notes
    -----
    The exact solution has no vacuum when ``2 speed < 2 (c_L + c_R)/(gamma - 1)``, the pressure positivity
    condition of Toro (2009), chapter 4; the star state is then positive but small.

    References
    ----------
    - Toro (2009), chapter 4. doi:10.1007/b79761
    """
    if not 0 <= axis < grid.ndim:
        raise ValueError(f"problems.double_rarefaction_state: axis must be in [0, {grid.ndim}), got {axis}")
    if not rho > 0.0 or not p > 0.0:
        raise ValueError(f"problems.double_rarefaction_state: needs rho > 0 and p > 0, got {rho}, {p}")
    _check_grid(grid, "double_rarefaction_state")
    nodes = _axis_nodes(grid)
    centres, _ = _centres_widths(grid)
    x = _mesh(centres)
    mid = 0.5 * (nodes[axis][0] + nodes[axis][-1])
    va = jnp.where(x[..., axis] < mid, -speed, speed)
    zero = jnp.zeros_like(va)
    vel = [va if d == axis else zero for d in range(grid.ndim)]
    w = jnp.stack([jnp.full_like(va, rho), *vel, jnp.full_like(va, p)], axis=-1)
    return primitive_to_conserved(eos, w)
