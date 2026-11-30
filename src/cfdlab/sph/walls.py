"""SPH particle state and solid-wall boundary conditions: Adami dummy particles and axis-aligned mirror ghosts.

Discretization: walls are particles of the same container, flagged by ``SPHState.is_wall``. A wall supplies, at
every force evaluation, the pressure, density and velocity its slots carry into the fluid pair sums:

- ``DummyWall`` (Adami, Hu and Adams 2012, eq. 27): fixed layers of wall particles with the pressure extrapolated
  from the fluid neighbours ``f``,
  ``p_w = (sum_f p_f W_wf + g . sum_f rho_f x_wf W_wf) / sum_f W_wf`` (0 where the sum is empty),
  ``rho_w = eos.density(p_w)`` and ``v_w = 0``; no slip by default, and with ``free_slip=True`` the wall is left
  out of the viscous pair sums (artificial and Morris viscosity), so it exerts pressure only and no tangential
  force (``viscous_pair_mask``; Adami, Hu and Adams 2012, the free-slip case of the wall velocity: the viscous
  interaction with the wall particles is omitted);
- ``MirrorWall`` (Libersky et al. 1993): for one plane ``x_d = c`` every fluid particle with ``0 < n . (x - c e_d) <
  2h`` gets a ghost at its mirror image ``2c - x_d`` with equal volume, density and pressure and the normal velocity
  component reversed; the ghosts occupy the first ``n_ghost`` wall slots and are rebuilt by ``refresh``.

``wall_layers`` builds the dummy-particle lattice outside a box. Design order: not applicable (a boundary closure;
the hydrostatic tank of contract section 8, P09-C03, measures the wall's pressure order, expected 1).

AD modes: ``DummyWall.wall_values`` is pure ``jnp`` (masked sums and one guarded division) and differentiable in
forward and reverse mode in the fluid densities, the gravity vector and, through ``PairGeometry``, the positions.
``MirrorWall.refresh`` is a selection (integer ``nonzero`` and scatters): positions and values are copied, so it is
differentiable in the copied leaves for a fixed ghost set, and the set changes discontinuously as particles cross
the ``2h`` band (no AD claim). ``wall_layers`` is NumPy setup. ``viscous_pair_mask`` is a boolean selection (no
tangent); the viscous sums it masks stay differentiable in the unmasked pairs.

Invariants: fluid slots are returned unchanged (``rho``, ``v``; ``p = eos.pressure(rho)``); wall slots never move
(dummy) or sit exactly at mirror positions (mirror); ``DummyWall`` uses fluid neighbours only (wall-wall pairs never
enter); mirror ghosts are bitwise copies of their sources except the reflected normal components. Both walls exert
pressure along ``x_ij``, so momentum is exchanged with the wall (not conserved). A free-slip wall exerts no viscous
force: a uniform tangential stream over it has the inviscid right-hand side.

Limitations: free slip omits the wall from the viscous sums only; the continuity sum still uses ``v_w = 0`` (no
mirrored tangential velocity). Moving walls are ``# PHASE2:`` (the ``- a_w`` term of eq. 27); one
mirror plane per ``MirrorWall`` (``# PHASE2:`` several planes and corner ghosts); the mirror ghosts carry the source
pressure without a hydrostatic correction; ``n_ghost`` is static and overflow is flagged in the sticky
``ParticleContainer.overflow`` (ghosts beyond ``n_ghost`` are dropped). Cost ``O(cap k)``; ``c_pair`` of the dummy
wall is about 12 flops per pair.

References
----------
- Adami, S., Hu, X. Y. and Adams, N. A. (2012). A generalized wall boundary condition for smoothed particle
  hydrodynamics. J. Comput. Phys. 231, 7057-7075. doi:10.1016/j.jcp.2012.05.005
- Libersky, L. D., Petschek, A. G., Carney, T. C., Hipp, J. R. and Allahdadi, F. A. (1993). High strain Lagrangian
  hydrodynamics. J. Comput. Phys. 109, 67-75. doi:10.1006/jcph.1993.1199
"""

import abc
import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int

from cfdlab.particles.container import ParticleContainer
from cfdlab.sph.eos import TaitEOS
from cfdlab.sph.operators import PairGeometry

__all__ = ["AbstractSPHWall", "DummyWall", "MirrorWall", "SPHState", "viscous_pair_mask", "wall_layers"]

_SIDES = {"left": (0, -1), "right": (0, 1), "bottom": (1, -1), "top": (1, 1), "back": (2, -1), "front": (2, 1)}

WallValues = tuple[Float[Array, " cap"], Float[Array, " cap"], Float[Array, "cap ndim"]]


class SPHState(eqx.Module):
    """Plain, final. State of every WCSPH and TVF model.

    Parameters
    ----------
    particles : ParticleContainer
        Positions, velocities, reference volumes ``m_i / rho0``, active mask and the sticky overflow flag.
    rho : Array of shape ``(cap,)``
        Densities.
    is_wall : Array of shape ``(cap,)``, bool
        Role mask (wall particles never move); stored as an array leaf.
    nl_overflow : Array of shape ``()``, bool
        Sticky neighbour-list overflow, OR-ed at every force evaluation.
    """

    particles: ParticleContainer
    rho: Float[Array, " cap"]
    is_wall: Bool[Array, " cap"]
    nl_overflow: Bool[Array, ""]


class AbstractSPHWall(eqx.Module):
    """Abstract solid wall: places its wall slots (``refresh``) and supplies their values (``wall_values``)."""

    @abc.abstractmethod
    def refresh(self, s: SPHState) -> SPHState:
        """Place the wall slots for the current fluid positions (called before the neighbour list is built).

        Parameters
        ----------
        s : SPHState
            Current state.

        Returns
        -------
        SPHState
            State with the wall slots updated; fluid slots unchanged.
        """

    @abc.abstractmethod
    def wall_values(self, s: SPHState, pg: PairGeometry, eos: TaitEOS, g: Float[Array, " ndim"]) -> WallValues:
        """Pressure, density and velocity of every slot, with the wall closure applied on wall slots.

        Parameters
        ----------
        s : SPHState
            State after ``refresh``.
        pg : PairGeometry
            Pair geometry of the neighbour list of ``s``.
        eos : TaitEOS
            Equation of state.
        g : Array of shape ``(ndim,)``
            Body acceleration (gravity).

        Returns
        -------
        tuple of Array
            ``(p, rho, v)`` of shapes ``(cap,)``, ``(cap,)``, ``(cap, ndim)``; fluid slots carry ``eos.pressure(rho)``,
            ``rho`` and ``v`` unchanged.
        """


def _pad(a: Array, fill: float | bool = 0) -> Array:
    """Append one row equal to ``fill`` so the sentinel index ``cap`` gathers it."""
    return jnp.concatenate([a, jnp.full((1, *a.shape[1:]), fill, a.dtype)], axis=0)


class DummyWall(AbstractSPHWall):
    r"""Final. Fixed dummy wall particles with the Adami, Hu and Adams (2012) pressure extrapolation.

    Parameters
    ----------
    n_layers : int, default 3
        Number of wall-particle layers the lattice was built with (``wall_layers``); ``n_layers dx >= 2h`` is the
        caller's responsibility (full kernel support behind the wall).
    free_slip : bool, default False
        False: no slip (the wall, at ``v_w = 0``, enters the viscous sums). True: free slip, the wall is left out of
        the artificial and Morris viscous sums (``viscous_pair_mask``) and exerts pressure only.

    Raises
    ------
    ValueError
        If ``n_layers < 1``.

    Notes
    -----
    .. math:: p_w = \frac{\sum_f p_f W_{wf} + \mathbf g \cdot \sum_f \rho_f \mathbf x_{wf} W_{wf}}{\sum_f W_{wf}},
        \qquad \rho_w = \rho(p_w), \qquad \mathbf v_w = 0

    with ``x_wf = x_w - x_f`` (``PairGeometry.xij`` on the wall row) over fluid neighbours only. The models give
    wall particles mass ``rho_w V_w0`` and zero tendencies. Free slip removes every pair with a wall end from the
    viscous terms, ``Pi_iw = 0`` and ``nu``-term ``= 0`` (the free-slip case of Adami, Hu and Adams 2012).

    References
    ----------
    - Adami, Hu and Adams (2012), eq. 27 and the free-slip case. doi:10.1016/j.jcp.2012.05.005
    """

    n_layers: int = eqx.field(static=True, default=3)
    free_slip: bool = eqx.field(static=True, default=False)

    def __check_init__(self) -> None:
        """Validate the section 2.2 rule."""
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")

    def refresh(self, s: SPHState) -> SPHState:
        """Return ``s`` unchanged (dummy particles never move).

        Parameters
        ----------
        s : SPHState
            Current state.

        Returns
        -------
        SPHState
            The same state.
        """
        return s

    def wall_values(self, s: SPHState, pg: PairGeometry, eos: TaitEOS, g: Float[Array, " ndim"]) -> WallValues:
        """Extrapolated wall pressure, its EOS density and zero velocity on active wall slots.

        Parameters
        ----------
        s : SPHState
            Current state.
        pg : PairGeometry
            Pair geometry of the neighbour list of ``s``.
        eos : TaitEOS
            Equation of state (``p_f = eos.pressure(rho_f)``, ``rho_w = eos.density(p_w)``).
        g : Array of shape ``(ndim,)``
            Gravity.

        Returns
        -------
        tuple of Array
            ``(p, rho, v)``; on wall slots ``p_w``, ``rho_w`` and 0, elsewhere the fluid values.
        """
        p = eos.pressure(s.rho)
        fluid_j = jnp.logical_and(pg.mask, jnp.logical_not(_pad(s.is_wall, True)[pg.j]))
        w = jnp.where(fluid_j, pg.W, jnp.zeros_like(pg.W))
        term = _pad(p)[pg.j] + _pad(s.rho)[pg.j] * jnp.sum(pg.xij * g, axis=-1)
        num = jnp.sum(w * term, axis=1)
        den = jnp.sum(w, axis=1)
        has = den > 0
        pw = jnp.where(has, num / jnp.where(has, den, jnp.ones_like(den)), jnp.zeros_like(den))
        on = jnp.logical_and(s.is_wall, s.particles.active)
        v = s.particles.velocities
        return (
            jnp.where(on, pw, p),
            jnp.where(on, eos.density(pw), s.rho),
            jnp.where(on[:, None], jnp.zeros_like(v), v),
        )


def _floats(t: tuple[float | int, ...]) -> tuple[float, ...]:
    return tuple(float(a) for a in t)


class MirrorWall(AbstractSPHWall):
    r"""Final. Mirror ghosts of one axis-aligned plane ``x_d = c`` (Libersky et al. 1993).

    Parameters
    ----------
    normal : tuple of float
        Unit coordinate vector ``+-e_d`` pointing from the wall into the fluid.
    position : float
        Plane coordinate ``c``.
    h : float
        Smoothing length; fluid particles with ``0 < n . (x - c e_d) < 2h`` are mirrored.
    n_ghost : int
        Number of ghost slots (static), the first ``n_ghost`` wall slots of the container.

    Raises
    ------
    ValueError
        If ``normal`` is not a unit coordinate vector, ``h <= 0`` or ``n_ghost < 1``.

    Notes
    -----
    .. math:: x_{g,d} = 2c - x_{f,d}, \quad x_{g,e} = x_{f,e}\ (e \ne d), \quad
        v_{g,d} = -v_{f,d}, \quad (p, \rho, V)_g = (p, \rho, V)_f

    Sources fill the ghost slots in ascending slot order; unused ghost slots are inactive. More sources than
    ``n_ghost`` (or than wall slots) set the sticky ``particles.overflow``.

    References
    ----------
    - Libersky, Petschek, Carney, Hipp and Allahdadi (1993). doi:10.1006/jcph.1993.1199
    """

    normal: tuple[float | int, ...] = eqx.field(static=True, converter=_floats)
    position: float | int = eqx.field(static=True, converter=float)
    h: float | int = eqx.field(static=True, converter=float)
    n_ghost: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the section 2.2 rule (unit coordinate normal) and the ghost band."""
        n = np.asarray(self.normal)
        if not (n.ndim == 1 and np.count_nonzero(n) == 1 and np.max(np.abs(n)) == 1.0):
            raise ValueError(f"normal must be a unit coordinate vector, got {self.normal}")
        if not self.h > 0:
            raise ValueError(f"h must be > 0, got {self.h}")
        if self.n_ghost < 1:
            raise ValueError(f"n_ghost must be >= 1, got {self.n_ghost}")

    @property
    def axis(self) -> int:
        """Index ``d`` of the plane normal."""
        return int(np.argmax(np.abs(np.asarray(self.normal))))

    def _map(self, s: SPHState) -> tuple[Int[Array, " g"], Int[Array, " g"], Bool[Array, " g"], Bool[Array, ""]]:
        """Ghost slots, their source slots (sentinel ``cap``), validity and the overflow of this refresh."""
        x = s.particles.positions
        cap = x.shape[0]
        d = self.normal[self.axis] * (x[:, self.axis] - self.position)
        fluid = jnp.logical_and(s.particles.active, jnp.logical_not(s.is_wall))
        band = fluid & (d > 0) & (d < 2.0 * self.h)
        src = jnp.nonzero(band, size=self.n_ghost, fill_value=cap)[0]
        slots = jnp.nonzero(s.is_wall, size=self.n_ghost, fill_value=cap)[0]
        valid = src < cap
        over = jnp.logical_or(jnp.sum(band) > self.n_ghost, jnp.any(valid & (slots >= cap)))
        return slots, src, valid, over

    def refresh(self, s: SPHState) -> SPHState:
        """Rebuild the ghosts at the mirror images of the fluid particles in the ``2h`` band.

        Parameters
        ----------
        s : SPHState
            Current state.

        Returns
        -------
        SPHState
            State with ghost positions, velocities, volumes, densities and activity set; ``particles.overflow``
            OR-ed with this refresh's overflow.
        """
        slots, src, valid, over = self._map(s)
        c, ax = s.particles, self.axis

        def put(a: Array, new: Array) -> Array:
            keep = _pad(a)[slots]
            sel = valid.reshape(valid.shape + (1,) * (a.ndim - 1))
            return a.at[slots].set(jnp.where(sel, new, keep), mode="drop")

        xs, vs = _pad(c.positions)[src], _pad(c.velocities)[src]
        xs = xs.at[:, ax].set(2.0 * self.position - xs[:, ax])
        vs = vs.at[:, ax].set(-vs[:, ax])
        part = eqx.tree_at(
            lambda t: (t.positions, t.velocities, t.volumes, t.active, t.overflow),
            c,
            (
                put(c.positions, xs),
                put(c.velocities, vs),
                put(c.volumes, _pad(c.volumes)[src]),
                c.active.at[slots].set(valid, mode="drop"),
                jnp.logical_or(c.overflow, over),
            ),
        )
        return eqx.tree_at(lambda t: (t.particles, t.rho), s, (part, put(s.rho, _pad(s.rho)[src])))

    def wall_values(self, s: SPHState, pg: PairGeometry, eos: TaitEOS, g: Float[Array, " ndim"]) -> WallValues:
        """Ghost values copied from the sources (normal velocity reversed); ``pg`` and ``g`` do not enter.

        Parameters
        ----------
        s : SPHState
            State after ``refresh`` (fluid positions unchanged since).
        pg : PairGeometry
            Unused (the ghost values are pointwise copies).
        eos : TaitEOS
            Equation of state.
        g : Array of shape ``(ndim,)``
            Unused (no hydrostatic correction of the ghost pressure).

        Returns
        -------
        tuple of Array
            ``(p, rho, v)``; on ghost slots the source's ``eos.pressure(rho)``, ``rho`` and mirrored ``v``.
        """
        del pg, g
        slots, src, valid, _ = self._map(s)
        v = s.particles.velocities
        vs = _pad(v)[src]
        vs = vs.at[:, self.axis].set(-vs[:, self.axis])
        rho = s.rho.at[slots].set(jnp.where(valid, _pad(s.rho)[src], _pad(s.rho)[slots]), mode="drop")
        vsel = jnp.where(valid[:, None], vs, _pad(v)[slots])
        return eos.pressure(rho), rho, v.at[slots].set(vsel, mode="drop")


def viscous_pair_mask(wall: AbstractSPHWall | None, s: SPHState, pg: PairGeometry) -> Bool[Array, "cap k"]:
    """Pairs that enter the viscous sums (artificial and Morris viscosity) under the wall's slip condition.

    Parameters
    ----------
    wall : AbstractSPHWall or None
        Wall closure; only ``DummyWall(free_slip=True)`` changes the mask.
    s : SPHState
        State after ``refresh`` (supplies ``is_wall``).
    pg : PairGeometry
        Pair geometry of the neighbour list of ``s``.

    Returns
    -------
    Array of shape ``(cap, k)``, bool
        ``pg.mask`` for no wall, a mirror wall or a no-slip dummy wall; for a free-slip dummy wall ``pg.mask`` with
        every pair that has a wall end (``is_wall_i or is_wall_j``) removed.

    Notes
    -----
    Free slip (Adami, Hu and Adams 2012): the viscous interaction between fluid and wall particles is omitted, so
    the wall exerts its pressure force only. Wall-wall pairs are removed too; wall slots get zero tendencies anyway.
    """
    if not (isinstance(wall, DummyWall) and wall.free_slip):
        return pg.mask
    wall_j = _pad(s.is_wall, True)[pg.j]
    return jnp.logical_and(pg.mask, jnp.logical_not(jnp.logical_or(s.is_wall[:, None], wall_j)))


def wall_layers(
    lower: tuple[float | int, ...],
    upper: tuple[float | int, ...],
    dx: float | int,
    n_layers: int,
    sides: tuple[str, ...],
) -> Float[Array, "n ndim"]:
    """Lattice of dummy wall particles of spacing ``dx`` outside the box ``[lower, upper]`` on the named sides.

    Parameters
    ----------
    lower, upper : tuple of float
        Box corners (the fluid region; fluid particles sit at ``lower + (n + 1/2) dx``).
    dx : float
        Lattice spacing, ``> 0``.
    n_layers : int
        Number of layers per side, ``>= 1``.
    sides : tuple of str
        Subset of ``"left", "right"`` (axis 0), ``"bottom", "top"`` (axis 1), ``"back", "front"`` (axis 2).

    Returns
    -------
    Array of shape ``(n, ndim)``
        Wall positions in lexicographic order of the lattice indices (default float dtype).

    Raises
    ------
    ValueError
        If ``n_layers < 1``, ``dx <= 0``, ``lower`` and ``upper`` differ in length or ``ndim`` is outside 1..3,
        ``upper <= lower`` on an axis, or a side is unknown or names an axis ``>= ndim``.

    Notes
    -----
    Along axis ``a`` the coordinates are ``lower_a + (n + 1/2) dx`` for the ``n >= 0`` with ``(n + 1/2) dx <
    upper_a - lower_a``, plus ``lower_a - (l + 1/2) dx`` and ``upper_a + (l + 1/2) dx``, ``l < n_layers``, on the
    named sides. A lattice point is a wall particle when at least one coordinate is a wall coordinate, so the
    corners between two named sides are filled. NumPy setup, not traced.
    """
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    if not dx > 0:
        raise ValueError(f"dx must be > 0, got {dx}")
    ndim = len(lower)
    if len(upper) != ndim or not 1 <= ndim <= 3:
        raise ValueError(f"lower and upper must have equal length 1..3, got {len(lower)} and {len(upper)}")
    if any(not u > lo for lo, u in zip(lower, upper, strict=True)):
        raise ValueError(f"upper must exceed lower on every axis, got lower={lower}, upper={upper}")
    bad = [sd for sd in sides if sd not in _SIDES or _SIDES[sd][0] >= ndim]
    if bad:
        raise ValueError(f"sides {bad} unknown or beyond ndim={ndim}; allowed: {list(_SIDES)[: 2 * ndim]}")
    coords, walls = [], []
    for a in range(ndim):
        lo, hi = float(lower[a]), float(upper[a])
        n = math.ceil(round((hi - lo) / dx, 9) - 0.5)
        c = [lo + (i + 0.5) * dx for i in range(n)]
        isw = [False] * n
        layers = [(l_ + 0.5) * dx for l_ in range(n_layers)]
        if any(_SIDES[sd] == (a, -1) for sd in sides):
            c = [lo - e for e in reversed(layers)] + c
            isw = [True] * n_layers + isw
        if any(_SIDES[sd] == (a, 1) for sd in sides):
            c = c + [hi + e for e in layers]
            isw = isw + [True] * n_layers
        coords.append(np.asarray(c))
        walls.append(np.asarray(isw))
    grid = np.stack(np.meshgrid(*coords, indexing="ij"), axis=-1).reshape(-1, ndim)
    keep = np.stack(np.meshgrid(*walls, indexing="ij"), axis=-1).reshape(-1, ndim).any(axis=1)
    return jnp.asarray(grid[keep])
