"""Method-of-lines incompressible Navier-Stokes on a 2D marker-and-cell (MAC) grid with projection.

Discretization: face velocities ``u = (u_0, u_1)`` on a 2D ``StaggeredGrid`` (Harlow and Welch 1965).
The semi-discrete model is ``du/dt = P(-C(u) + nu L u + f(u, t))`` with ``C`` the second-order
Morinishi et al. (1998) convection term in the chosen form (divergence, advective or skew), ``L`` the
three-point Laplacian of every component, ``f`` the injected body forces, and ``P = I - G A^{-1} D``
the injected discrete Helmholtz-Hodge projection (``cfdlab.incompressible.projection``; Chorin 1968).
Boundary values and ghosts come from ``StaggeredVelocityBC``: the boundary-face slabs of the normal
component on a wall axis are boundary data with zero tendency (Orlanski tendency on a
``ConvectiveOutflow`` side). The viscous term is split into the homogeneous linear part ``nu L_0 u``
(``implicit_linear``) and the boundary lift ``nu L(pad(0, t))`` (``implicit_affine``), exactly, because
the ghost fill is affine in ``u``. The pressure is a diagnostic: ``pressure`` returns the potential
``phi`` with ``P r = r - G phi`` for the unprojected tendency ``r``.

Design order: 2 in space (all three forms, the viscous operator and the order-2 closures); the time
order is set by the injected stepper (``time_order = None``).

AD modes: ``explicit_rhs`` is a polynomial in ``u`` followed by the linear projection; forward and
reverse mode are exact through the injected solver (FFT, multigrid ``custom_linear_solve``, lineax).
The registry row declares ``ad_modes = {"jvp", "vjp_unrolled", "vjp_checkpointed"}`` (step 29a, measured in
tests/ad/test_incompressible_ad.py).

Invariants (periodic axes, ``<a, b>_W`` the face inner product of weight ``prod h``): the W-weighted
momentum per periodic axis is conserved for discretely solenoidal ``u`` (registry claim
``conservation``); periodic shift equivariance (``translation``); the energy budget
``dE/dt = -nu mac_enstrophy(u) + <u, f>_W`` with ``E = <u, u>_W / 2`` holds exactly for the skew form
and for solenoidal ``u`` with the other forms; Galilean boost by a uniform velocity on periodic axes.

Limitations: 2D only; uniform spacing (the ``StaggeredGrid`` limitation); ``energy_budget`` raises on a
grid with a wall axis (no boundary-work term in Phase 05); compatibility of nonzero boundary data
(zero net boundary flux) is the caller's responsibility.

References
----------
- Harlow, F. H. and Welch, J. E. (1965). Numerical calculation of time-dependent viscous
  incompressible flow of fluid with free surface. Physics of Fluids 8, 2182-2189. doi:10.1063/1.1761178
- Chorin, A. J. (1968). Numerical solution of the Navier-Stokes equations. Math. Comp. 22, 745-762.
  doi:10.1090/S0025-5718-1968-0242392-2
- Morinishi, Y., Lund, T. S., Vasilyev, O. V. and Moin, P. (1998). Fully conservative higher order
  finite difference schemes for incompressible flow. J. Comput. Phys. 143, 90-124.
  doi:10.1006/jcph.1998.5962
- Taylor, G. I. and Green, A. E. (1937). Mechanism of the production of small eddies from large ones.
  Proc. R. Soc. Lond. A 158, 499-521. doi:10.1098/rspa.1937.0036 (smoke case)
"""

import math
from typing import ClassVar, cast

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, Scalar, ScalarLike

from cfdlab.bc.ghost import ConvectiveOutflow, Periodic
from cfdlab.bc.staggered import StaggeredVelocityBC
from cfdlab.core.field import point_shape
from cfdlab.core.interfaces import (
    AbstractEnergyBudget,
    AbstractGalilean,
    Case,
    EnergyBudget,
    Params,
    SolverEntry,
    SolverMetadata,
)
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.incompressible.base import AbstractForcing, AbstractProjectionModel
from cfdlab.incompressible.convection import ConvectionForm, mac_convection, mac_enstrophy, mac_viscous
from cfdlab.incompressible.projection import MACProjection, MACState, poisson_problem_for
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.time.cfl import advective_dt, diffusive_dt
from cfdlab.time.explicit import RK4
from cfdlab.verification.exact.incompressible import on_faces, taylor_green

__all__ = ["MAC_ROW", "MACNavierStokes", "make_mac"]

_OPS_PER_RHS = 40  # dependent chain of one tendency before the projection: pads, averages, products, sums
_OPS_SOLVE = 8  # contract section 2.2: a transform-based solve counts 4 ceil(log2 N_cells) + 8


def _ops_per_rhs(grid: StaggeredGrid) -> int:
    """Return ``40 + 4 ceil(log2 N_cells) + 8``, the dependent chain of one projected tendency."""
    return _OPS_PER_RHS + 4 * math.ceil(math.log2(math.prod(grid.shape))) + _OPS_SOLVE


def _face_shape(grid: StaggeredGrid, d: int) -> tuple[int, ...]:
    """Point shape of ``"face{d}"`` on ``grid``."""
    return point_shape(grid, ("face0", "face1")[d])


def _zero_boundary(u: MACState, grid: StaggeredGrid) -> MACState:
    """Zero the two boundary-face slabs of the normal component on every wall axis."""
    out: list[Float[Array, ...]] = []
    for d, ud in enumerate(u):
        if grid.periodic[d]:
            out.append(ud)
        else:
            out.append(ud.at[(slice(None),) * d + (0,)].set(0.0).at[(slice(None),) * d + (-1,)].set(0.0))
    return tuple(out)


def _add(*terms: MACState) -> MACState:
    """Component-wise sum of face fields (0-d components broadcast)."""
    return tuple(cast(Float[Array, "..."], sum(parts[1:], parts[0])) for parts in zip(*terms, strict=True))


def _scaled(c: Float[Array, ""], u: MACState) -> MACState:
    return tuple(c * ud for ud in u)


def _nu(params: Params, like: Float[Array, "..."]) -> Float[Array, ""]:
    """``params["nu"]`` as a 0-d array in the dtype of ``like``."""
    return jnp.asarray(params["nu"]).astype(like.dtype)


def _check_model_grid(grid: StaggeredGrid, bc: StaggeredVelocityBC, projection: MACProjection) -> None:
    """Section 2.2 rules shared by the MAC models: 2D, BC rules consistent with the grid, same projection grid."""
    if grid.ndim != 2:
        raise ValueError(f"the MAC model is 2D only, got a grid with ndim={grid.ndim}")
    if len(bc.rules) != grid.ndim:
        raise ValueError(f"bc has {len(bc.rules)} rule pairs but the grid has {grid.ndim} axes")
    for d, pair in enumerate(bc.rules):
        if isinstance(pair[0], Periodic) != grid.periodic[d]:
            raise ValueError(f"axis {d}: BC rules {pair!r} are inconsistent with grid.periodic[{d}]={grid.periodic[d]}")
    if projection.grid != grid:
        raise ValueError("projection.grid must be the model grid")


_METADATA = SolverMetadata(
    key="fd2d.ins.mac.projection",
    family="fd",
    equations="ins2d",
    ad_modes=frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
    space_order=2,
    time_order=None,
    invariants=frozenset({"conservation", "translation", "energy_budget", "galilean"}),
    dtypes_verified=frozenset({"float64"}),
    references=("10.1063/1.1761178", "10.1090/S0025-5718-1968-0242392-2", "10.1006/jcph.1998.5962"),
)


class MACNavierStokes(AbstractProjectionModel[MACState], AbstractEnergyBudget, AbstractGalilean):
    r"""Final. Projected method-of-lines incompressible Navier-Stokes model on a 2D MAC grid.

    Parameters
    ----------
    grid : StaggeredGrid
        2D grid of the face velocities.
    bc : StaggeredVelocityBC
        Velocity boundary condition, ``Periodic`` exactly on the periodic grid axes.
    projection : MACProjection
        Injected projection on ``grid`` (it holds the pressure solver).
    forcing : tuple of AbstractForcing
        Body forces; terms with ``implicit = True`` go to the implicit hooks.
    form : {"divergence", "advective", "skew"}
        Discrete form of the convection term (static).

    Raises
    ------
    ValueError
        At construction if ``grid.ndim != 2``, ``bc`` does not have one rule pair per axis, the BC rules
        are inconsistent with ``grid.periodic`` or ``projection.grid != grid``. From ``energy_budget`` on a
        grid with a wall axis; from ``boost`` for a velocity of the wrong length or a nonzero component
        along a wall axis.

    Notes
    -----
    With ``r(u, t) = -C(u) + nu L u + f(u, t)`` (boundary-data faces zeroed),

    .. math::

        \frac{du}{dt} = P\, r(u, t), \qquad p = \phi, \quad P r = r - G \phi,

    ``nu = params["nu"]``. ``E = <u, u>_W / 2`` and ``dE/dt = <u, P r>_W = -nu\, mac\_enstrophy(u) +
    <u, f>_W`` for solenoidal ``u`` on periodic axes (skew form: for every ``u`` in the convection term).

    References
    ----------
    - Harlow, F. H. and Welch, J. E. (1965). doi:10.1063/1.1761178
    - Chorin, A. J. (1968). doi:10.1090/S0025-5718-1968-0242392-2
    - Morinishi, Y., Lund, T. S., Vasilyev, O. V. and Moin, P. (1998). doi:10.1006/jcph.1998.5962

    Examples
    --------
    >>> m = make_mac(shape=(8, 8))
    >>> m.metadata.key, m.galilean_lengths()[0] > 6.28
    ('fd2d.ins.mac.projection', True)
    """

    metadata: ClassVar[SolverMetadata] = _METADATA
    grid: StaggeredGrid
    bc: StaggeredVelocityBC
    projection: MACProjection
    forcing: tuple[AbstractForcing, ...]
    form: ConvectionForm = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration (section 2.2)."""
        _check_model_grid(self.grid, self.bc, self.projection)

    # ---------------------------------------------------------------- internal pieces

    def _pad(self, u: MACState, t: ScalarLike, params: Params) -> tuple[Float[Array, "..."], ...]:
        return self.bc.pad_velocity(u, self.grid, t, params)

    def _viscous(self, u: MACState, t: ScalarLike, params: Params) -> MACState:
        """``L u`` with the boundary data of ``bc`` (boundary-data faces zero)."""
        return mac_viscous(self._pad(u, t, params), self.grid)

    def _zeros(self, like: MACState) -> MACState:
        return tuple(jnp.zeros_like(ud) for ud in like)

    def _broadcast(self, f: MACState, like: MACState) -> MACState:
        return tuple(jnp.broadcast_to(fd, ud.shape).astype(ud.dtype) for fd, ud in zip(f, like, strict=True))

    def _force(self, u: MACState, t: ScalarLike, params: Params) -> MACState:
        """Sum of every forcing term ``f(u, t)`` (zeros if none)."""
        total = self._zeros(u)
        for f in self.forcing:
            total = _add(total, self._broadcast(f(u, t, params), u))
        return total

    def _tendency(self, s: MACState, t: ScalarLike, params: Params) -> MACState:
        """Unprojected tendency ``r = explicit_part + implicit_linear + implicit_affine``."""
        affine = self._affine(self._zeros(s), t, params)
        return _add(self.explicit_part(s, t, params), self.implicit_linear(s, params), affine)

    def _face_zeros(self) -> MACState:
        """Zero face fields of the grid in the default float dtype."""
        return tuple(jnp.zeros(_face_shape(self.grid, d)) for d in range(self.grid.ndim))

    def _affine(self, zeros: MACState, t: ScalarLike, params: Params) -> MACState:
        nu = _nu(params, zeros[0])
        lift = _scaled(nu, self._viscous(zeros, t, params))
        for f in self.forcing:
            if f.implicit:
                lift = _add(lift, self._broadcast(f.affine_part(t, params), zeros))
        return _zero_boundary(lift, self.grid)

    # ---------------------------------------------------------------- AbstractProjectionModel hooks

    def velocity(self, s: MACState) -> MACState:
        """Return the velocity of a state (the state itself).

        Parameters
        ----------
        s : tuple of Array
            MAC velocity.

        Returns
        -------
        tuple of Array
            ``s``.
        """
        return s

    def with_velocity(self, s: MACState, u: MACState) -> MACState:
        """Return ``u`` (the state is the velocity).

        Parameters
        ----------
        s : tuple of Array
            Current state (unused).
        u : tuple of Array
            New face velocity.

        Returns
        -------
        tuple of Array
            ``u``.
        """
        return u

    def explicit_part(self, s: MACState, t: ScalarLike, params: Params) -> MACState:
        """Return ``-C(u)`` plus the explicit forcing, zero on boundary-data faces (unprojected).

        Parameters
        ----------
        s : tuple of Array
            MAC velocity; boundary faces are overwritten from ``bc`` before use.
        t : ScalarLike
            Time.
        params : PyTree
            Physical parameters (``"force"`` if a ``ConstantBodyForce`` is injected).

        Returns
        -------
        tuple of Array
            Face tendency, dtype of ``s``.

        Raises
        ------
        ValueError
            If the components do not match the grid (from ``bc``).
        """
        u = self.bc.apply_normal(s, self.grid, t, params)
        conv = mac_convection(self._pad(u, t, params), self.grid, self.form)
        total = tuple(-c for c in conv)
        for f in self.forcing:
            if not f.implicit:
                total = _add(total, self._broadcast(f(u, t, params), u))
        return _zero_boundary(total, self.grid)

    def implicit_linear(self, s: MACState, params: Params) -> MACState:
        """Return ``nu L_0 u`` plus the implicit linear forcing, homogeneous boundary data.

        Parameters
        ----------
        s : tuple of Array
            MAC velocity (boundary-data faces are ignored).
        params : PyTree
            ``params["nu"]``.

        Returns
        -------
        tuple of Array
            Linear tendency, dtype of ``s``, zero on boundary-data faces.

        Notes
        -----
        ``L_0 u = L(pad(u)) - L(pad(0))``: the ghost fill is affine in ``u``, so this is the homogeneous part
        exactly (the boundary data cancel; time ``0`` is used because the data do not enter).
        """
        nu = _nu(params, s[0])
        lin = _add(
            self._viscous(s, 0.0, params),
            _scaled(jnp.asarray(-1.0, s[0].dtype), self._viscous(self._zeros(s), 0.0, params)),
        )
        lin = _scaled(nu, lin)
        for f in self.forcing:
            if f.implicit:
                lin = _add(lin, self._broadcast(f.linear_part(s, params), s))
        return _zero_boundary(lin, self.grid)

    def implicit_affine(self, t: ScalarLike, params: Params) -> MACState:
        """Return the boundary lift ``nu L(pad(0, t))`` plus the implicit affine forcing.

        Parameters
        ----------
        t : ScalarLike
            Time of the boundary data.
        params : PyTree
            ``params["nu"]`` and the boundary-data parameters.

        Returns
        -------
        tuple of Array
            Affine tendency in the default float dtype, zero on boundary-data faces.
        """
        return self._affine(self._face_zeros(), t, params)

    def implicit_is_symmetric(self) -> bool:
        """Return True iff ``implicit_linear`` is W-symmetric: order-2 closure and no convective outflow side.

        Returns
        -------
        bool
            Whether CG applies to implicit viscous solves (the implicit forcing is assumed symmetric).
        """
        outflow = any(isinstance(r, ConvectiveOutflow) for pair in self.bc.rules for r in pair)
        return self.bc.order == 2 and not outflow

    # ---------------------------------------------------------------- AbstractModel

    def explicit_rhs(self, s: MACState, t: ScalarLike, params: Params) -> MACState:
        """Return ``P r(u, t)``: the projected tendency, zero on boundary-data faces (Orlanski on outflow faces).

        Parameters
        ----------
        s : tuple of Array
            MAC velocity, component ``d`` of shape ``point_shape(grid, "face{d}")``.
        t : ScalarLike
            Time.
        params : PyTree
            ``params["nu"]`` and forcing parameters.

        Returns
        -------
        tuple of Array
            Tendency, dtype of ``s``.

        Raises
        ------
        ValueError
            If the components do not match the grid.
        """
        r = self._tendency(s, t, params)
        r = _add(r, self.bc.outflow_tendency(s, self.grid, t, params))
        return self.projection(r).velocity

    def implicit_rhs(self, s: MACState, t: ScalarLike, params: Params) -> MACState:
        """Return zeros: the method-of-lines model is explicit (fractional-step steppers use the hooks).

        Parameters
        ----------
        s : tuple of Array
            MAC velocity.
        t : ScalarLike
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of Array
            Zeros shaped like ``s``.
        """
        return self._zeros(s)

    def max_stable_dt(self, s: MACState, params: Params) -> Scalar:
        """Return ``min(advective_dt(cfl=1), diffusive_dt(nu, number=1))``.

        Parameters
        ----------
        s : tuple of Array
            MAC velocity; the advective bound uses ``max |u_d|`` per component.
        params : PyTree
            ``params["nu"]``.

        Returns
        -------
        Scalar
            Time-step bound in the dtype of ``s``.
        """
        speed = jnp.stack([jnp.max(jnp.abs(ud)) for ud in s])[None, :]
        adv = advective_dt(speed, self.grid.spacing, cfl=1.0)
        diff = diffusive_dt(jnp.full(self.grid.shape, _nu(params, s[0])), self.grid.spacing, number=1.0)
        return jnp.minimum(adv, diff)

    def conserved_totals(self, s: MACState) -> Float[Array, " n_cons"]:
        """Return the W-weighted momentum ``sum_W u_d`` of every periodic axis ``d`` (empty if none).

        Parameters
        ----------
        s : tuple of Array
            MAC velocity.

        Returns
        -------
        Array of shape (n_periodic,)
            Momentum totals in the dtype of ``s``.
        """
        w = math.prod(self.grid.spacing)
        tot = [w * jnp.sum(ud) for d, ud in enumerate(s) if self.grid.periodic[d]]
        return jnp.stack(tot) if tot else jnp.zeros((0,), s[0].dtype)

    def ops_per_step(self) -> int:
        """Return ``4 x (40 + 4 ceil(log2 N_cells) + 8)``: a four-stage step of the dependent chain.

        Returns
        -------
        int
            Operation count used for round-off tolerances (352 on 32 x 32).
        """
        return 4 * _ops_per_rhs(self.grid)

    # ---------------------------------------------------------------- AbstractEnergyBudget

    def kinetic_energy(self, s: MACState) -> Scalar:
        """Return ``E = <u, u>_W / 2``.

        Parameters
        ----------
        s : tuple of Array
            MAC velocity.

        Returns
        -------
        Scalar
            Discrete kinetic energy (boundary-data faces have weight zero).
        """
        return 0.5 * self.projection.inner(s, s)

    def energy_budget(self, s: MACState, t: ScalarLike, params: Params) -> EnergyBudget:
        """Return the terms of ``dE/dt``: ``"dissipation" = -nu mac_enstrophy(u)``, ``"forcing" = <u, f>_W``.

        Parameters
        ----------
        s : tuple of Array
            MAC velocity.
        t : ScalarLike
            Time.
        params : PyTree
            ``params["nu"]`` and forcing parameters.

        Returns
        -------
        EnergyBudget
            The two terms and ``scale = inner_abs(u, explicit_rhs(u))``.

        Raises
        ------
        ValueError
            If any grid axis is a wall axis (no boundary-work term in Phase 05).
        """
        if not all(self.grid.periodic):
            raise ValueError(
                f"energy_budget needs a fully periodic grid in Phase 05, got periodic={self.grid.periodic}"
            )
        u = self.bc.apply_normal(s, self.grid, t, params)
        nu = _nu(params, u[0])
        dissipation = -nu * mac_enstrophy(self._pad(u, t, params), self.grid)
        forcing = self.projection.inner(u, self._force(u, t, params))
        scale = self.projection.inner_abs(u, self.explicit_rhs(s, t, params))
        return EnergyBudget(terms={"dissipation": dissipation, "forcing": forcing}, scale=scale)

    # ---------------------------------------------------------------- AbstractGalilean

    def boost(self, s: MACState, velocity: tuple[float, ...]) -> MACState:
        """Return ``s`` plus the uniform velocity ``velocity`` (periodic axes only).

        Parameters
        ----------
        s : tuple of Array
            MAC velocity.
        velocity : tuple of float
            One entry per axis; entries along wall axes must be zero.

        Returns
        -------
        tuple of Array
            Boosted velocity, dtype of ``s``.

        Raises
        ------
        ValueError
            If ``len(velocity) != 2`` or a nonzero entry lies along a wall axis.
        """
        if len(velocity) != self.grid.ndim:
            raise ValueError(f"boost velocity must have {self.grid.ndim} entries, got {len(velocity)}")
        for d, c in enumerate(velocity):
            if c != 0.0 and not self.grid.periodic[d]:
                raise ValueError(f"boost along wall axis {d} is not a symmetry (velocity {velocity})")
        return tuple(ud + jnp.asarray(c, ud.dtype) for ud, c in zip(s, velocity, strict=True))

    def galilean_lengths(self) -> tuple[float | None, ...]:
        """Return the period ``upper - lower`` of each periodic axis and ``None`` on wall axes.

        Returns
        -------
        tuple of float or None
            One entry per axis.
        """
        g = self.grid
        return tuple((hi - lo) if p else None for lo, hi, p in zip(g.lower, g.upper, g.periodic, strict=True))

    # ---------------------------------------------------------------- diagnostics

    def pressure(self, s: MACState, t: ScalarLike, params: Params) -> Float[Array, "*cells"]:
        """Return the pressure ``phi`` with ``P r = r - G phi`` for the unprojected tendency ``r``.

        Parameters
        ----------
        s : tuple of Array
            MAC velocity.
        t : ScalarLike
            Time.
        params : PyTree
            Physical parameters.

        Returns
        -------
        Array of shape ``grid.shape``
            Cell-centred pressure with zero mean (singular solve), dtype of ``s``.
        """
        r = _add(self._tendency(s, t, params), self.bc.outflow_tendency(s, self.grid, t, params))
        return self.projection(r).phi


def make_mac(
    *,
    shape: tuple[int, int] = (32, 32),
    lower: tuple[float, float] = (0.0, 0.0),
    upper: tuple[float, float] = (2.0 * math.pi, 2.0 * math.pi),
    form: ConvectionForm = "skew",
    forcing: tuple[AbstractForcing, ...] = (),
) -> MACNavierStokes:
    """Return the doubly periodic MAC model with an FFT pressure solve (registry factory).

    Parameters
    ----------
    shape : tuple of int, optional
        Cells per axis (default 32 x 32).
    lower, upper : tuple of float, optional
        Domain bounds (default ``[0, 2 pi]^2``).
    form : {"divergence", "advective", "skew"}, optional
        Convection form (default ``"skew"``).
    forcing : tuple of AbstractForcing, optional
        Body forces (default none).

    Returns
    -------
    MACNavierStokes
        Model on a halo-1 periodic ``StaggeredGrid`` with order-2 periodic ``StaggeredVelocityBC`` and
        ``FFTPoissonSolver``.

    Examples
    --------
    >>> make_mac(shape=(4, 6)).grid.shape
    (4, 6)
    """
    grid = StaggeredGrid(shape=shape, lower=lower, upper=upper, periodic=(True, True), halo=1)
    bc = StaggeredVelocityBC(rules=((Periodic(), Periodic()), (Periodic(), Periodic())), order=2)
    problem = poisson_problem_for(grid)
    projection = MACProjection(grid=grid, problem=problem, solver=FFTPoissonSolver(problem))
    return MACNavierStokes(grid=grid, bc=bc, projection=projection, forcing=forcing, form=form)


def _energy_objective(s: MACState) -> Scalar:
    """Objective ``sum_d sum u_d^2`` of a state (used by AD tests)."""
    return cast(Scalar, sum(jnp.sum(ud * ud) for ud in s))


def _smoke_state(model: MACNavierStokes) -> MACState:
    """``P(u_TG + 0.3 cos(2y + 0.4) + 0.2 sin(x + 3y), v_TG + 0.1 sin 2x) + (1, 0.5)`` at the MAC points."""
    x0 = model.grid.coordinates("face0").astype(jnp.float64)
    x1 = model.grid.coordinates("face1").astype(jnp.float64)
    u_tg, v_tg = on_faces(taylor_green, model.grid, 0.0, {"nu": 0.05})
    x, y = x0[..., 0], x0[..., 1]
    u = u_tg + 0.3 * jnp.cos(2.0 * y + 0.4) + 0.2 * jnp.sin(x + 3.0 * y)
    v = v_tg + 0.1 * jnp.sin(2.0 * x1[..., 0])
    pu = model.projection((u, v)).velocity
    return model.boost(pu, (1.0, 0.5))


def _smoke_case() -> Case:
    """Periodic 32 x 32, skew, FFT, RK4, ``nu = 0.05``, ``dt = 0.0625``, 8 steps (contract section 9)."""
    model = make_mac()
    return Case(model, RK4(), _smoke_state(model), {"nu": 0.05}, 0.0625, 8, _energy_objective)


def _refine(k: int) -> Case:
    """Level ``k`` of the Galilean family: ``n = 8 x 2^k``, Taylor-Green, ``nu = 0.1``, ``T = 1`` (section 6.1)."""
    n = 8 * 2**k
    model = make_mac(shape=(n, n))
    h = 2.0 * math.pi / n
    nu, t_final, boost = 0.1, 1.0, 2.0 * math.pi
    steps = math.ceil(t_final / min(0.25 * h / (boost + 1.0), 0.3 * h * h / nu))
    state0 = on_faces(taylor_green, model.grid, 0.0, {"nu": nu})
    return Case(model, RK4(), state0, {"nu": nu}, t_final / steps, steps, _energy_objective)


MAC_ROW = SolverEntry(metadata=MACNavierStokes.metadata, factory=make_mac, smoke_case=_smoke_case, refine=_refine)
"""Registry row ``fd2d.ins.mac.projection`` (metadata is the class ``ClassVar`` itself, section 9)."""
