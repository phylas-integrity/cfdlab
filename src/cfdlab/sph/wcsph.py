"""Weakly compressible SPH (WCSPH): the abstract SPH model and the artificial-viscosity WCSPH model.

Discretization: Lagrangian particles with positions ``x_i``, velocities ``v_i``, densities ``rho_i`` and masses
``m_i = rho0 V_i0`` (fluid; ``V_i0 = ParticleContainer.volumes``). At every right-hand-side evaluation the wall (if
any) refreshes its slots, the neighbour list is built at the given positions, and with ``p_i = TaitEOS(rho_i)``
(wall slots: the wall closure values ``p_w, rho_w, v_w``, mass ``rho_w V_w0``)

``dx_i/dt = v_i``,
``dv_i/dt = -sum_j m_j (p_i / rho_i^2 + p_j / rho_j^2) grad_i W_ij - sum_j m_j Pi_ij grad_i W_ij
+ sum_j m_j nu (rho_i + rho_j) / (rho_i rho_j) (x_ij . grad_i W_ij) / (r_ij^2 + eta^2 h^2) v_ij + g``,
``drho_i/dt = sum_j m_j v_ij . grad_i W_ij``

(Monaghan 1992 continuity, pressure and artificial viscosity ``Pi_ij``; Morris, Fox and Zhu 1997 viscosity), the
pair sums of ``cfdlab.sph.operators``. The viscous sums run over ``cfdlab.sph.walls.viscous_pair_mask`` (all pairs,
or without the wall pairs for a free-slip ``DummyWall``). Wall slots and inactive slots get zero tendencies.
``g = params["g"]`` (default 0). The delta-SPH variant is ``cfdlab.sph.delta_sph.DeltaWCSPH``.

Design order: no spatial order is claimed (meshless, ``space_order = None``); the time integrator
(``PredictorKDK``) is order 2 in ``x`` and ``v``. ``c_pair`` of one pair interaction of the full right-hand side is
about 120 flops (the ``ops_pair`` field), so ``ops_per_step = ops_pair cap max_neighbours``.

AD modes: pure ``jnp``; neighbour indices are integer gathers without tangents. With ``alpha = 0`` the right-hand
side is differentiable in forward and reverse mode away from the kernel support boundary; the artificial viscosity
switch ``v_ij . x_ij < 0`` makes ``alpha > 0`` models non-smooth (the ``sph.wcsph.av`` row declares no AD mode).

Invariants: every pair term is antisymmetric, so on a periodic box without walls ``sum_i m_i v_i`` is conserved to
round-off by ``PredictorKDK`` (``conserved_totals``); pressure and artificial viscosity are central, so without the
Morris term and walls the angular momentum ``sum_i m_i x_i x v_i`` is conserved too. Total mass is constant.
Dtype-generic: float32 states stay float32.

Limitations: one kernel and one smoothing length; the Tait equation of state only; walls exchange momentum with the
fluid; the neighbour list overflow is recorded in the sticky ``SPHState.nl_overflow`` flag of the tendency and
merged into the state by ``merge_flags`` (contract revision 5); ``angular_momentum`` is the ``z`` component
``sum m (x v_y - y v_x)`` (2D use).

References
----------
- Monaghan, J. J. (1992). Smoothed particle hydrodynamics. Annu. Rev. Astron. Astrophys. 30, 543-574.
  doi:10.1146/annurev.aa.30.090192.002551
- Monaghan, J. J. (1994). Simulating free surface flows with SPH. J. Comput. Phys. 110, 399-406.
  doi:10.1006/jcph.1994.1034
- Morris, J. P., Fox, P. J. and Zhu, Y. (1997). Modeling low Reynolds number incompressible flows using SPH.
  J. Comput. Phys. 136, 214-226. doi:10.1006/jcph.1997.5776
- Adami, S., Hu, X. Y. and Adams, N. A. (2012). A generalized wall boundary condition for smoothed particle
  hydrodynamics. J. Comput. Phys. 231, 7057-7075. doi:10.1016/j.jcp.2012.05.005
"""

from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox import AbstractVar
from jaxtyping import Array, Bool, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractModel, Params, SolverMetadata
from cfdlab.particles.cell_list import CellListSpec, neighbour_list
from cfdlab.particles.container import ParticleContainer
from cfdlab.sph.eos import TaitEOS
from cfdlab.sph.kernels import AbstractSPHKernel
from cfdlab.sph.operators import (
    artificial_viscosity,
    continuity_rate,
    morris_viscosity,
    pair_geometry,
    pressure_acceleration,
)
from cfdlab.sph.walls import AbstractSPHWall, SPHState, viscous_pair_mask

# No `from __future__ import annotations`: Equinox reads AbstractVar from evaluated annotations.

__all__ = ["WCSPH", "AbstractSPHModel", "wcsph_metadata"]

_REFERENCES = (
    "10.1146/annurev.aa.30.090192.002551",
    "10.1006/jcph.1994.1034",
    "10.1006/jcph.1997.5776",
    "10.1016/j.jcp.2012.05.005",
)


def wcsph_metadata(key: str, ad_modes: frozenset[Any], references: tuple[str, ...]) -> SolverMetadata:
    """Registry metadata shared by the WCSPH-family rows (contract section 4).

    Parameters
    ----------
    key : str
        Registry key.
    ad_modes : frozenset of str
        Declared AD modes.
    references : tuple of str
        DOIs of the algorithm sources.

    Returns
    -------
    SolverMetadata
        Family ``sph``, equations ``wcsph2d``, ``time_order = 2``, ``space_order = None``, the ``conservation``
        claim, ``dtypes_verified = {"float64"}`` and no GPL oracle.
    """
    return SolverMetadata(
        key=key,
        family="sph",
        equations="wcsph2d",
        ad_modes=ad_modes,
        space_order=None,
        time_order=2,
        invariants=frozenset({"conservation"}),
        dtypes_verified=frozenset({"float64"}),
        references=references,
        gpl_oracles=(),
    )


def _fluid(s: SPHState) -> Bool[Array, " cap"]:
    """Active, non-wall slots."""
    return jnp.logical_and(s.particles.active, jnp.logical_not(s.is_wall))


def _floats(t: tuple[float | int, ...]) -> tuple[float, ...]:
    return tuple(float(c) for c in t)


class AbstractSPHModel(AbstractModel[SPHState]):
    """Abstract SPH model on an ``SPHState``: the ``KDKModel`` protocol and the fluid totals.

    Concrete members: ``split_state`` / ``merge_state`` (positions, velocities, densities), ``merge_flags`` (sticky
    flags, contract revision 5), ``masses``, ``total_momentum``, ``angular_momentum``, ``kinetic_energy``,
    ``conserved_totals`` (linear momentum of the fluid slots) and ``implicit_rhs = 0``.
    """

    kernel: AbstractVar[AbstractSPHKernel]
    eos: AbstractVar[TaitEOS]
    spec: AbstractVar[CellListSpec]
    h: AbstractVar[float]

    def split_state(self, s: SPHState) -> tuple[Array, Array, Array]:
        """Return ``(positions, velocities, rho)`` of a state or tendency.

        Parameters
        ----------
        s : SPHState
            State or tendency.

        Returns
        -------
        tuple of Array
            The position, velocity and density leaves (the same objects).
        """
        return s.particles.positions, s.particles.velocities, s.rho

    def merge_state(self, x: Array, v: Array, aux: Array, like: SPHState) -> SPHState:
        """Return ``like`` with positions, velocities and densities replaced.

        Parameters
        ----------
        x, v : Array of shape ``(cap, ndim)``
            Positions and velocities.
        aux : Array of shape ``(cap,)``
            Densities.
        like : SPHState
            Supplies every other leaf (volumes, masks, flags).

        Returns
        -------
        SPHState
            The merged state.
        """
        p = eqx.tree_at(lambda c: (c.positions, c.velocities), like.particles, (x, v))
        return eqx.tree_at(lambda q: (q.particles, q.rho), like, (p, aux))

    def merge_flags(self, s: SPHState, tendency: SPHState) -> SPHState:
        """OR the bool flag leaves of a tendency into a state (contract section 3.2, revision 5).

        Parameters
        ----------
        s : SPHState
            State.
        tendency : SPHState
            Tendency returned by ``explicit_rhs`` (its ``nl_overflow`` is the overflow of the list it built).

        Returns
        -------
        SPHState
            ``s`` with ``nl_overflow = s.nl_overflow | tendency.nl_overflow`` and the container ``overflow`` OR-ed
            likewise; no other leaf changes.
        """
        nl = jnp.logical_or(s.nl_overflow, tendency.nl_overflow)
        ov = jnp.logical_or(s.particles.overflow, tendency.particles.overflow)
        return eqx.tree_at(lambda q: (q.nl_overflow, q.particles.overflow), s, (nl, ov))

    def masses(self, s: SPHState) -> Float[Array, " cap"]:
        """Fluid masses ``m_i = rho0 V_i0`` (wall slots get ``rho_w V_w0`` inside the right-hand side only).

        Parameters
        ----------
        s : SPHState
            State.

        Returns
        -------
        Array of shape ``(cap,)``
            ``rho0`` times the reference volumes, zero on inactive and wall slots.
        """
        m = self.eos.rho0 * s.particles.volumes
        return jnp.where(_fluid(s), m, jnp.zeros_like(m))

    def total_momentum(self, s: SPHState) -> Float[Array, " ndim"]:
        """Linear momentum ``sum_i m_i v_i`` over fluid slots.

        Parameters
        ----------
        s : SPHState
            State.

        Returns
        -------
        Array of shape ``(ndim,)``
            Total momentum.
        """
        return jnp.sum(self.masses(s)[:, None] * s.particles.velocities, axis=0)

    def angular_momentum(self, s: SPHState) -> Float[Array, ""]:
        """Angular momentum about the origin, ``sum_i m_i (x_i v_y,i - y_i v_x,i)`` over fluid slots (2D).

        Parameters
        ----------
        s : SPHState
            State (positions as stored, not wrapped).

        Returns
        -------
        Array of shape ``()``
            The ``z`` component of ``sum m x x v``.
        """
        x, v = s.particles.positions, s.particles.velocities
        return jnp.sum(self.masses(s) * (x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0]))

    def kinetic_energy(self, s: SPHState) -> Float[Array, ""]:
        """Kinetic energy ``sum_i m_i |v_i|^2 / 2`` over fluid slots.

        Parameters
        ----------
        s : SPHState
            State.

        Returns
        -------
        Array of shape ``()``
            Kinetic energy.
        """
        return 0.5 * jnp.sum(self.masses(s) * jnp.sum(s.particles.velocities**2, axis=-1))

    def conserved_totals(self, s: SPHState) -> Float[Array, " n_cons"]:
        """Linear momentum ``(sum m v_x, sum m v_y)`` of the fluid slots (empty-wall periodic cases).

        Parameters
        ----------
        s : SPHState
            State.

        Returns
        -------
        Array of shape ``(ndim,)``
            ``total_momentum(s)``.
        """
        return self.total_momentum(s)

    def implicit_rhs(self, s: SPHState, t: ScalarLike, params: Params) -> SPHState:
        """Zero tendency (fully explicit model).

        Parameters
        ----------
        s : SPHState
            State.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Parameters (unused).

        Returns
        -------
        SPHState
            Zeros on every inexact leaf; bool leaves copied.
        """
        return jax.tree.map(lambda a: a if a.dtype == jnp.bool_ else jnp.zeros_like(a), s)


def check_wcsph_config(
    model: AbstractSPHModel, *, alpha: float, nu: float, eta: float, ops_pair: int, cap: int
) -> None:
    """Validate the section 2.2 rules shared by ``WCSPH`` and ``DeltaWCSPH`` (plus stricter checks).

    Parameters
    ----------
    model : AbstractSPHModel
        Model being initialised.
    alpha, nu, eta : float
        Artificial viscosity, kinematic viscosity and Morris regularisation.
    ops_pair : int
        Flops of one pair interaction.
    cap : int
        Particle slots.

    Raises
    ------
    ValueError
        If ``h <= 0``, ``alpha < 0``, ``nu < 0``, ``eta < 0``, ``ops_pair < 1``, ``cap < 1``, the kernel and the cell
        list differ in ``ndim`` or ``ndim`` is not 2 or 3, or ``spec.cutoff < 2 h`` (the kernel support).
    """
    if not model.h > 0:
        raise ValueError(f"h must be > 0, got {model.h}")
    for name, val in (("alpha", alpha), ("nu", nu), ("eta", eta)):
        if not val >= 0:
            raise ValueError(f"{name} must be >= 0, got {val}")
    if ops_pair < 1:
        raise ValueError(f"ops_pair must be >= 1, got {ops_pair}")
    if cap < 1:
        raise ValueError(f"cap must be >= 1, got {cap}")
    if model.kernel.ndim != model.spec.ndim or model.spec.ndim not in (2, 3):
        raise ValueError(f"kernel ndim={model.kernel.ndim} and spec ndim={model.spec.ndim} must be equal and 2 or 3")
    if model.spec.cutoff < model.kernel.support * model.h:
        raise ValueError(f"spec.cutoff={model.spec.cutoff} below the kernel support {model.kernel.support} h")


def _gravity(params: Params, like: Array) -> Float[Array, " ndim"]:
    """``params["g"]`` as an ``(ndim,)`` array of the state dtype, zero if absent."""
    g = params.get("g") if isinstance(params, dict) else None
    ndim = like.shape[-1]
    return jnp.zeros(ndim, like.dtype) if g is None else jnp.broadcast_to(jnp.asarray(g, like.dtype), (ndim,))


def wcsph_rhs(
    model: AbstractSPHModel,
    s: SPHState,
    params: Params,
    *,
    alpha: float,
    nu: float,
    eta: float,
    wall: AbstractSPHWall | None,
    density_diffusion: Any = None,
) -> SPHState:
    """Weakly compressible SPH tendency shared by ``WCSPH`` and ``DeltaWCSPH`` (see the module docstring).

    Parameters
    ----------
    model : AbstractSPHModel
        Supplies the kernel, equation of state, cell-list spec and ``h``.
    s : SPHState
        State.
    params : PyTree
        ``{"g": (ndim,)}`` optional body acceleration.
    alpha, nu, eta : float
        Artificial viscosity, kinematic viscosity and Morris regularisation (zero terms are skipped).
    wall : AbstractSPHWall or None
        Wall closure.
    density_diffusion : callable or None
        ``f(pg, m, rho) -> (cap,)`` added to the density rate (delta-SPH).

    Returns
    -------
    SPHState
        Tendency ``(v, a, drho/dt)``: zero on wall and inactive slots, zero volume rate, ``nl_overflow`` the overflow of
        the neighbour list built here, other bool leaves copied from the (refreshed) state.
    """
    sw = s if wall is None else wall.refresh(s)
    part = sw.particles
    nl = neighbour_list(part, model.spec)
    pg = pair_geometry(part.positions, part.active, nl, model.spec, model.kernel, model.h)
    g = _gravity(params, part.velocities)
    if wall is None:
        p, rho, v = model.eos.pressure(sw.rho), sw.rho, part.velocities
    else:
        p, rho, v = wall.wall_values(sw, pg, model.eos, g)
    vol = part.volumes
    m = jnp.where(sw.is_wall, rho * vol, model.eos.rho0 * vol)
    a = pressure_acceleration(pg, m, rho, p)
    pgv = pg if wall is None else eqx.tree_at(lambda q: q.mask, pg, viscous_pair_mask(wall, sw, pg))
    if alpha > 0:
        a = a + artificial_viscosity(pgv, m, rho, v, alpha=alpha, c0=model.eos.c0, h=model.h)
    if nu > 0:
        a = a + morris_viscosity(pgv, m, rho, v, nu=nu, eta=eta, h=model.h)
    a = a + g
    drho = continuity_rate(pg, m, v)
    if density_diffusion is not None:
        drho = drho + density_diffusion(pg, m, rho)
    fl = _fluid(sw)
    tp = ParticleContainer(
        positions=jnp.where(fl[:, None], part.velocities, jnp.zeros_like(a)),
        velocities=jnp.where(fl[:, None], a, jnp.zeros_like(a)),
        volumes=jnp.zeros_like(vol),
        active=part.active,
        overflow=part.overflow,
        ndim=part.ndim,
    )
    return SPHState(
        particles=tp,
        rho=jnp.where(fl, drho, jnp.zeros_like(drho)),
        is_wall=sw.is_wall,
        nl_overflow=nl.overflow,
    )


def wcsph_max_stable_dt(model: AbstractSPHModel, s: SPHState, params: Params, nu: float) -> Scalar:
    """``min(0.25 h / (c0 + max|v|), 0.125 h^2 / nu, 0.25 sqrt(h / |g|))`` (Morris, Fox and Zhu 1997, eq. 26-28).

    Parameters
    ----------
    model : AbstractSPHModel
        Supplies ``h`` and ``eos.c0``.
    s : SPHState
        State (``max|v|`` over fluid slots).
    params : PyTree
        Optional ``"g"``.
    nu : float
        Kinematic viscosity; the viscous term drops for ``nu = 0`` and the body-force term for ``g = 0``.

    Returns
    -------
    Scalar
        Time-step bound in the state dtype.
    """
    v = s.particles.velocities
    v2 = jnp.max(jnp.where(_fluid(s), jnp.sum(v * v, axis=-1), jnp.zeros(v.shape[:1], v.dtype)))
    vmax = jnp.where(v2 > 0, jnp.sqrt(jnp.where(v2 > 0, v2, jnp.ones_like(v2))), jnp.zeros_like(v2))
    dt = 0.25 * model.h / (model.eos.c0 + vmax)
    if nu > 0:
        dt = jnp.minimum(dt, 0.125 * model.h**2 / nu)
    g = _gravity(params, v)
    gn = jnp.sqrt(jnp.sum(g * g))
    has = gn > 0
    dg = 0.25 * jnp.sqrt(model.h / jnp.where(has, gn, jnp.ones_like(gn)))
    return jnp.where(has, jnp.minimum(dt, dg), dt)


class WCSPH(AbstractSPHModel):
    r"""Final. Weakly compressible SPH with artificial and Morris viscosity, gravity and an optional wall.

    Parameters
    ----------
    kernel : AbstractSPHKernel
        Smoothing kernel (``ndim`` 2 or 3, equal to ``spec.ndim``).
    eos : TaitEOS
        Equation of state (``rho0`` gives the fluid masses ``rho0 V_i0``; ``c0`` the sound speed).
    spec : CellListSpec
        Neighbour search; ``spec.cutoff >= 2 h``.
    h : float
        Smoothing length.
    cap : int
        Particle slots of the states the model is used with (for ``ops_per_step``).
    alpha : float, default 0
        Monaghan artificial viscosity coefficient.
    nu : float, default 0
        Kinematic viscosity of the Morris term.
    eta : float, default 0.01
        Morris regularisation, ``r^2 + eta^2 h^2`` in the denominator.
    wall : AbstractSPHWall or None, default None
        Wall closure (``None``: no walls).
    ops_pair : int, default 120
        Flops of one pair interaction (``c_pair``).

    Raises
    ------
    ValueError
        If ``h <= 0``, ``alpha < 0``, ``nu < 0``, ``eta < 0`` (section 2.2), or ``cap < 1``, ``ops_pair < 1``, the
        kernel and spec dimensions differ or are not 2 or 3, or ``spec.cutoff < 2 h`` (stricter).

    Notes
    -----
    .. math:: \frac{d\mathbf v_i}{dt} = -\sum_j m_j \Big(\frac{p_i}{\rho_i^2} + \frac{p_j}{\rho_j^2} + \Pi_{ij}\Big)
        \nabla_i W_{ij} + \sum_j m_j \frac{\nu (\rho_i + \rho_j)}{\rho_i \rho_j}
        \frac{\mathbf x_{ij} \cdot \nabla_i W_{ij}}{r_{ij}^2 + \eta^2 h^2} \mathbf v_{ij} + \mathbf g,
        \qquad \frac{d\rho_i}{dt} = \sum_j m_j \mathbf v_{ij} \cdot \nabla_i W_{ij}

    ``max_stable_dt = min(0.25 h / (c0 + max|v|), 0.125 h^2 / nu, 0.25 sqrt(h / |g|))``.

    References
    ----------
    - Monaghan (1992), doi:10.1146/annurev.aa.30.090192.002551
    - Morris, Fox and Zhu (1997), doi:10.1006/jcph.1997.5776
    """

    metadata: ClassVar[SolverMetadata] = wcsph_metadata("sph.wcsph.av.wendland2.kdk", frozenset({"none"}), _REFERENCES)

    kernel: AbstractSPHKernel
    eos: TaitEOS
    spec: CellListSpec
    h: float = eqx.field(static=True, converter=float)
    cap: int = eqx.field(static=True)
    alpha: float | int = eqx.field(static=True, converter=float, default=0.0)
    nu: float | int = eqx.field(static=True, converter=float, default=0.0)
    eta: float | int = eqx.field(static=True, converter=float, default=0.01)
    wall: AbstractSPHWall | None = None
    ops_pair: int = eqx.field(static=True, default=120)

    def __check_init__(self) -> None:
        """Validate the section 2.2 rules."""
        check_wcsph_config(self, alpha=self.alpha, nu=self.nu, eta=self.eta, ops_pair=self.ops_pair, cap=self.cap)

    def explicit_rhs(self, s: SPHState, t: ScalarLike, params: Params) -> SPHState:
        """Tendency ``(v, a, drho/dt)`` of the module docstring (zero on wall and inactive slots).

        Parameters
        ----------
        s : SPHState
            State.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Optional ``{"g": (ndim,)}``.

        Returns
        -------
        SPHState
            Tendency; ``nl_overflow`` is the overflow of the neighbour list built at ``s``.
        """
        return wcsph_rhs(self, s, params, alpha=self.alpha, nu=self.nu, eta=self.eta, wall=self.wall)

    def max_stable_dt(self, s: SPHState, params: Params) -> Scalar:
        """Acoustic, viscous and body-force time-step limits (Morris, Fox and Zhu 1997).

        Parameters
        ----------
        s : SPHState
            State.
        params : PyTree
            Optional ``"g"``.

        Returns
        -------
        Scalar
            ``min(0.25 h / (c0 + max|v|), 0.125 h^2 / nu, 0.25 sqrt(h / |g|))``, zero terms dropped.
        """
        return wcsph_max_stable_dt(self, s, params, self.nu)

    def ops_per_step(self) -> int:
        """Flop count per step, ``ops_pair cap max_neighbours`` (one right-hand side per KDK step).

        Returns
        -------
        int
            ``c_pair x n_pairs``.
        """
        return self.ops_pair * self.cap * self.spec.max_neighbours
