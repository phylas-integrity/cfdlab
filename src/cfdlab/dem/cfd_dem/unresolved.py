r"""Unresolved CFD-DEM: volume-averaged Stokes flow on a periodic MAC grid coupled to DEM spheres (model A).

Discretization: the fluid lives on a 3D fully periodic ``StaggeredGrid`` (MAC face velocities ``u``), the particles
are ``DEMSpheres`` (``cfdlab.dem.contact``) advanced with the forces of an ``AbstractDEMModel``, the void fraction
``eps = 1 - S(V_p)`` at cells and faces comes from ``VoidFraction``, interpolation ``J`` and spreading ``S`` are the
Phase 05 transfer operators with the same kernel and unit marker weights. One step from ``(u^n, x^n, v^n, eps^n)``
(Anderson and Jackson 1967 "model A" force partition, Zhou, Kuang, Chu and Yu 2010; fluid convection omitted):

1. Drag ``F_p = beta (J u^n - v^n)`` with ``beta = drag.beta(J u^n - v^n, J eps^n_c, d)``; fluid source
   ``f = -S F_p`` per face set (two-way only).
2. Fluid momentum ``rho_f eps^n_f u~ = rho_f eps^n_f u^n + dt (f + mu L u^n + rho_f eps^n_f g + eps^n_f f_mean)``
   with ``L`` the MAC Laplacian (``mac_viscous``), ``g = params["g"]`` and ``f_mean = params["f_mean"]`` (both
   optional 3-vectors, default 0).
3. Particles (symplectic Euler, contacts and gravity from ``dem.forces`` at ``x^n, v^n``):
   ``v* = v^n + dt (F_p + F_contact + m g + V_p f_mean) / m``, ``omega* = omega^n + dt T / I``,
   ``x^{n+1} = x^n + dt v*``, then ``eps^{n+1}`` from ``x^{n+1}`` (skipped when ``frozen_particles``).
4. Projection: ``A phi = D(eps^{n+1}_f G phi) = b``, ``b = (rho_f / dt) [D(eps^n_f u~) + (eps^{n+1}_c - eps^n_c) /
   dt]``, solved as the deflated symmetric positive definite system ``-A phi + c mean(phi) = -b`` (``c`` the mean
   diagonal of ``-A``; Phase 05 amendment 12) by the injected solver; then ``u^{n+1} = eps^n_f u~ / eps^{n+1}_f -
   dt G phi / rho_f`` and (two-way) ``v^{n+1} = v* - dt V_p J(G phi) / m`` with ``J`` at ``x^{n+1}``.

Modes (static): ``two_way = False`` drops the fluid source ``-S F_p`` and the particle pressure impulse;
``frozen_particles = True`` skips step 3 (fixed beds, ``eps`` constant) and requires ``two_way``.

Design order: time order 1 (explicit Euler for the fluid, symplectic Euler for the particles); space order 2 for the
fluid operators on smooth fields (no order is claimed for the coupled model, ``space_order = None``).
``ops_per_step = 120 n_cells + 56 support^3 cap + dem.ops_per_step()`` (grid operators and updates per cell;
fourteen kernel transfers of four flops per stencil point per particle; one contact evaluation); CG iterations are
not counted because no conservation identity depends on the pressure accuracy.

AD modes: none declared (contact switches, the Coulomb cap and the iterative pressure solve; contract section 6).
The drag exchange ``coupling_forces`` is pure ``jnp`` and smooth for smooth drag laws.

Invariants: every exchange is an equal and opposite pair: drag through ``sum S F h^3 = sum F``, the pressure impulse
through ``sum_f eps^{n+1}_f G phi h^3 + sum_p V_p J(G phi) = sum_f G phi h^3 = 0`` (adjointness of ``J`` and ``S``
at ``x^{n+1}`` and periodic telescoping), viscosity through ``sum L u h^3 = 0`` and contacts by antisymmetry. Hence
``momentum(s^{n+1}) - momentum(s^n) = dt (g (rho_f sum eps^n_f h^3 + sum m_p) + f_mean (sum eps^n_f h^3 + sum V_p))``
to round-off for any pressure (``conserved_totals = momentum`` with ``g = f_mean = 0``). The continuity residual
``D(eps^{n+1} u^{n+1}) + (eps^{n+1}_c - eps^n_c) / dt`` equals ``-(dt / rho_f) (r + c mean(phi))`` with ``r`` the
residual of the deflated system (``StepDiagnostics.residual``). ``sum_c (eps^{n+1}_c - eps^n_c) = 0`` by the
partition of unity, so the singular system is consistent.

Step-size bound: ``max_stable_dt = min(0.25 h^2 rho_f / mu, min_p 0.5 m_p / beta_p, dem.max_stable_dt)`` (explicit
viscous term, explicit drag relaxation, contacts).

Limitations: 3D fully periodic grids only; Stokes regime (no convection, ``# PHASE2:`` open question 7); contacts are
not periodic and positions are not wrapped (the transfer operators wrap their stencils, so the coupling is
periodic; ``# PHASE2:`` periodic contact detection); flags are sticky and checked outside ``jit`` by
``check_cfd_dem``.

References
----------
- Anderson, T. B. and Jackson, R. (1967). A fluid mechanical description of fluidized beds. Ind. Eng. Chem.
  Fundam. 6, 527-539. doi:10.1021/i160024a007
- Zhou, Z. Y., Kuang, S. B., Chu, K. W. and Yu, A. B. (2010). Discrete particle simulation of particle-fluid flow:
  model formulations and their applicability. J. Fluid Mech. 661, 482-510. doi:10.1017/S002211201000306X
- Peskin, C. S. (2002). The immersed boundary method. Acta Numerica 11, 479-517. doi:10.1017/S0962492902000077
- Harlow, F. H. and Welch, J. E. (1965). Numerical calculation of time-dependent viscous incompressible flow of fluid
  with free surface. Phys. Fluids 8, 2182-2189. doi:10.1063/1.1761178
- Cundall, P. A. and Strack, O. D. L. (1979). A discrete numerical model for granular assemblies.
  Geotechnique 29, 47-65. doi:10.1680/geot.1979.29.1.47
"""

import math
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Bool, Float, Int, Scalar, ScalarLike

from cfdlab.core.field import make_field
from cfdlab.core.interfaces import (
    AbstractLinearSolver,
    AbstractModel,
    AbstractTimeStepper,
    Location,
    Params,
    SolverMetadata,
)
from cfdlab.dem.cfd_dem.drag import AbstractDragLaw
from cfdlab.dem.cfd_dem.voidage import VoidFraction
from cfdlab.dem.contact import DEMSpheres
from cfdlab.dem.models import AbstractDEMModel, accelerations
from cfdlab.fd.mac import mac_divergence, mac_gradient
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.transfer import LagrangianBody, interpolate, spread
from cfdlab.incompressible.convection import mac_viscous
from cfdlab.particles.container import ParticleContainer

__all__ = [
    "CFDDEMState",
    "CFDDEMStepper",
    "StepDiagnostics",
    "UnresolvedCFDDEM",
    "check_cfd_dem",
    "coupled_step",
    "make_cfd_dem_state",
]

_FACES: tuple[Location, ...] = ("face0", "face1", "face2")
_FLAG_NAMES = ("particle container overflow", "void fraction underflow (eps < eps_min)", "pressure solver failure")
C_CELL = 120  # flops per cell per step: viscous term, divergence, gradient, updates and deflation
C_TRANSFER = 56  # 14 kernel transfers x 4 flops per stencil point per particle
_Faces = tuple[Float[Array, "nx ny nz"], Float[Array, "nx ny nz"], Float[Array, "nx ny nz"]]


class CFDDEMState(eqx.Module):
    """Final. State of ``UnresolvedCFDDEM``: MAC velocities, void fractions, spheres and sticky flags.

    Parameters
    ----------
    u : tuple of three Arrays of shape ``(nx, ny, nz)``
        Interstitial MAC face velocities, component ``d`` at ``"face{d}"`` (periodic: cell-shaped).
    eps_faces : tuple of three Arrays of shape ``(nx, ny, nz)``
        Void fraction of the current positions on each face set.
    eps_cells : Array of shape ``(nx, ny, nz)``
        Void fraction of the current positions at the cell centres.
    spheres : DEMSpheres
        Particle state (positions, velocities, spins, radii, masses, contact history).
    flags : Bool array of shape ``(3,)``
        Sticky flags: particle container overflow, void underflow, pressure solver failure.
    """

    u: _Faces
    eps_faces: _Faces
    eps_cells: Float[Array, "nx ny nz"]
    spheres: DEMSpheres
    flags: Bool[Array, " 3"]


class StepDiagnostics(eqx.Module):
    """Final. Intermediate quantities of one coupled step (``coupled_step``), for exchange and continuity checks.

    Parameters
    ----------
    drag : Array of shape ``(cap, 3)``
        Drag on the particles ``F_p`` (step 1; 0 on inactive slots).
    grad_phi : tuple of three Arrays
        ``G phi`` on each face set.
    particle_pressure : Array of shape ``(cap, 3)``
        Pressure impulse rate ``V_p J(G phi)`` at ``x^{n+1}`` applied to the particles (0 one-way or frozen).
    phi : Array of shape ``(nx, ny, nz)``
        Pressure-like potential of the projection.
    rhs : Array of shape ``(nx, ny, nz)``
        ``b = (rho_f / dt) [D(eps^n_f u~) + (eps^{n+1}_c - eps^n_c) / dt]``.
    residual : Array of shape ``(nx, ny, nz)``
        Residual ``-b - (-A phi + c mean(phi))`` of the deflated system.
    deflation : Array of shape ``()``
        The deflation constant ``c``.
    converged : Bool array of shape ``()``
        Solver success.
    num_steps : Int array of shape ``()``
        Solver iterations.
    """

    drag: Float[Array, "cap 3"]
    grad_phi: _Faces
    particle_pressure: Float[Array, "cap 3"]
    phi: Float[Array, "nx ny nz"]
    rhs: Float[Array, "nx ny nz"]
    residual: Float[Array, "nx ny nz"]
    deflation: Float[Array, ""]
    converged: Bool[Array, ""]
    num_steps: Int[Array, ""]


def _body(particles: ParticleContainer) -> LagrangianBody:
    """Particle slots as markers with unit weights on active slots (the ``VoidFraction`` convention)."""
    weights = jnp.where(particles.active, 1.0, 0.0).astype(particles.positions.dtype)
    return LagrangianBody(markers=particles, weights=weights, velocity=jnp.asarray(particles.velocities))


def _vector(params: Params, name: str) -> Any:
    """``params[name]`` when ``params`` is a dict holding it, else ``None`` (a static check on the keys)."""
    if isinstance(params, dict) and name in params:
        return params[name]
    return None


def _interp(model: "UnresolvedCFDDEM", a: Float[Array, "..."], loc: Location, body: LagrangianBody) -> Any:
    return interpolate(make_field(a[..., None], model.grid, loc, ("q",)), body, model.voidage.kernel)


def _spread(model: "UnresolvedCFDDEM", values: Float[Array, " cap"], loc: Location, body: LagrangianBody) -> Any:
    return spread(values, body, model.voidage.kernel, model.grid, loc).data[..., 0]


def _faces3(t: tuple[Float[Array, "..."], ...]) -> _Faces:
    return (t[0], t[1], t[2])


def _laplacian(model: "UnresolvedCFDDEM", u: _Faces) -> _Faces:
    h = model.grid.halo
    return _faces3(mac_viscous(tuple(jnp.pad(c, h, mode="wrap") for c in u), model.grid))


def _gradient(model: "UnresolvedCFDDEM", phi: Float[Array, "nx ny nz"]) -> _Faces:
    return _faces3(tuple(f.data[..., 0] for f in mac_gradient(make_field(phi[..., None], model.grid, "cell", ("p",)))))


def _divergence(model: "UnresolvedCFDDEM", u: _Faces) -> Float[Array, "nx ny nz"]:
    fields = tuple(make_field(c[..., None], model.grid, loc, ("u",)) for c, loc in zip(u, _FACES, strict=True))
    return mac_divergence(fields).data[..., 0]


def _masked(active: Bool[Array, " cap"], a: Float[Array, "cap 3"]) -> Float[Array, "cap 3"]:
    return jnp.where(active[:, None], a, jnp.zeros_like(a))


def _safe(active: Bool[Array, " cap"], a: Float[Array, " cap"]) -> Float[Array, " cap"]:
    return jnp.where(active, a, jnp.ones_like(a))


def _void(model: "UnresolvedCFDDEM", particles: ParticleContainer) -> tuple[_Faces, Float[Array, "nx ny nz"]]:
    return _faces3(model.voidage.faces(particles, model.grid)), model.voidage.cells(particles, model.grid)


def make_cfd_dem_state(
    model: "UnresolvedCFDDEM", spheres: DEMSpheres, u: tuple[Float[Array, "..."], ...]
) -> CFDDEMState:
    """Build a ``CFDDEMState`` with the void fraction of the sphere positions and the flags of the start.

    Parameters
    ----------
    model : UnresolvedCFDDEM
        Model (grid and void-fraction operator).
    spheres : DEMSpheres
        Particle state.
    u : tuple of three Arrays of shape ``(nx, ny, nz)``
        MAC face velocities.

    Returns
    -------
    CFDDEMState
        ``eps`` from ``model.voidage`` at the positions; flags ``(overflow, underflow, False)`` of the start.

    Raises
    ------
    ValueError
        If ``u`` does not hold three arrays of the grid's cell shape.
    """
    shape = model.grid.shape
    if len(u) != 3 or any(tuple(c.shape) != shape for c in u):
        raise ValueError(f"u must be three face arrays of shape {shape}, got shapes {[tuple(c.shape) for c in u]}")
    eps_faces, eps_cells = _void(model, spheres.particles)
    flags = jnp.stack([spheres.particles.overflow, model.voidage.underflow(eps_cells), jnp.zeros((), bool)])
    return CFDDEMState(u=_faces3(tuple(u)), eps_faces=eps_faces, eps_cells=eps_cells, spheres=spheres, flags=flags)


def check_cfd_dem(s: CFDDEMState) -> None:
    """Raise RuntimeError naming every raised sticky flag of ``s`` (outside ``jit``).

    Parameters
    ----------
    s : CFDDEMState
        State with concrete flags.

    Raises
    ------
    RuntimeError
        If any flag is set (container overflow, void fraction underflow or pressure solver failure).
    """
    flags = np.asarray(s.flags)
    raised = [name for name, f in zip(_FLAG_NAMES, flags, strict=True) if bool(f)]
    if raised:
        raise RuntimeError(f"unresolved CFD-DEM state flags raised: {', '.join(raised)}")


def _metadata() -> SolverMetadata:
    return SolverMetadata(
        key="cfd_dem.unresolved.stokes.peskin4",
        family="cfd_dem",
        equations="vans3d",
        ad_modes=frozenset({"none"}),
        space_order=None,
        time_order=1,
        invariants=frozenset({"conservation"}),
        dtypes_verified=frozenset({"float64"}),
        references=(
            "10.1021/i160024a007",
            "10.1017/S002211201000306X",
            "10.1017/S0962492902000077",
            "10.1063/1.1761178",
            "10.1680/geot.1979.29.1.47",
        ),
        gpl_oracles=(),
    )


def _zero(tree: Any) -> Any:
    return jax.tree.map(lambda x: jnp.zeros_like(x) if jnp.issubdtype(x.dtype, jnp.inexact) else x, tree)


class UnresolvedCFDDEM(AbstractModel[CFDDEMState]):
    r"""Final. Unresolved CFD-DEM in the Stokes regime, model A partition (``cfd_dem.unresolved.stokes.peskin4``).

    Parameters
    ----------
    grid : StaggeredGrid
        3D fully periodic MAC grid (``halo >= 1``).
    dem : AbstractDEMModel
        Contact and gravity forces of the spheres.
    drag : AbstractDragLaw
        Drag closure ``beta(slip, eps, d)``.
    voidage : VoidFraction
        Void fraction operator; its kernel is also the kernel of ``J`` and ``S``.
    rho_f, mu : float
        Fluid density and dynamic viscosity, ``> 0`` (static).
    solver : AbstractLinearSolver
        Solver of the deflated pressure system (symmetric positive definite: ``CG``); ``rtol > 0`` and
        ``atol > 0`` when the solver has them.
    frozen_particles : bool
        Static; particles never move (fixed beds).
    two_way : bool
        Static; False drops the fluid drag source and the particle pressure impulse.

    Raises
    ------
    ValueError
        If the grid is not 3D and fully periodic, ``mu <= 0``, ``rho_f <= 0``, the solver's ``rtol <= 0`` or
        ``atol <= 0``, or ``frozen_particles`` without ``two_way``.

    Notes
    -----
    See the module docstring for the step. The fluid momentum is model A:

    .. math::

        \rho_f \varepsilon \partial_t u = -\varepsilon \nabla p + \mu \nabla^2 u - \sum_p F_p \delta_h(x - x_p)
        + \rho_f \varepsilon g + \varepsilon f, \qquad m_p \dot v_p = F_p - V_p \nabla p + F_c + m_p g + V_p f.

    References
    ----------
    - Anderson, T. B. and Jackson, R. (1967). doi:10.1021/i160024a007
    - Zhou, Z. Y., Kuang, S. B., Chu, K. W. and Yu, A. B. (2010). doi:10.1017/S002211201000306X
    """

    metadata: ClassVar[SolverMetadata] = _metadata()

    grid: StaggeredGrid
    dem: AbstractDEMModel
    drag: AbstractDragLaw
    voidage: VoidFraction
    rho_f: float | int = eqx.field(static=True, converter=float)
    mu: float | int = eqx.field(static=True, converter=float)
    solver: AbstractLinearSolver
    frozen_particles: bool = eqx.field(static=True)
    two_way: bool = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration (contract section 2.2)."""
        if self.grid.ndim != 3 or not all(self.grid.periodic):
            raise ValueError(f"grid must be 3D and fully periodic, got ndim={self.grid.ndim}, {self.grid.periodic}")
        for name in ("mu", "rho_f"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        for name in ("rtol", "atol"):
            val = getattr(self.solver, name, None)
            if val is not None and not val > 0:
                raise ValueError(f"solver {name} must be > 0, got {val}")
        if self.frozen_particles and not self.two_way:
            raise ValueError("frozen_particles requires two_way (nothing would be coupled)")

    def _drag(self, s: CFDDEMState, body: LagrangianBody) -> tuple[Float[Array, "cap 3"], _Faces]:
        sp = s.spheres
        act = sp.particles.active
        ju = jnp.stack([_interp(self, s.u[d], _FACES[d], body) for d in range(3)], axis=-1)
        eps_p = _interp(self, s.eps_cells, "cell", body)
        slip = ju - sp.particles.velocities
        beta = self.drag.beta(slip, jnp.where(act, eps_p, jnp.ones_like(eps_p)), 2.0 * sp.radius)
        f_p = _masked(act, beta[:, None] * slip)
        return f_p, _faces3(tuple(-_spread(self, f_p[:, d], _FACES[d], body) for d in range(3)))

    def coupling_forces(self, s: CFDDEMState, params: Params) -> tuple[Float[Array, "cap 3"], _Faces]:
        """Return the drag on the particles and the fluid source ``-S F_p`` on each face set.

        Parameters
        ----------
        s : CFDDEMState
            State.
        params : PyTree
            Parameters (unused).

        Returns
        -------
        tuple of (Array of shape ``(cap, 3)``, tuple of three Arrays)
            ``F_p = beta (J u - v)`` (0 on inactive slots) and ``-S F_p`` per face set, so
            ``sum_faces (-S F_p) h^3 = -sum_p F_p``.
        """
        return self._drag(s, _body(s.spheres.particles))

    def momentum(self, s: CFDDEMState) -> Float[Array, " 3"]:
        """Return ``rho_f sum_faces eps_f u h^3 + sum_p m_p v_p`` (active slots).

        Parameters
        ----------
        s : CFDDEMState
            State.

        Returns
        -------
        Array of shape ``(3,)``
            Total momentum of fluid and particles.
        """
        h3 = math.prod(self.grid.spacing)
        fluid = jnp.stack([jnp.sum(e * u) for e, u in zip(s.eps_faces, s.u, strict=True)]) * (self.rho_f * h3)
        sp = s.spheres
        mv = _masked(sp.particles.active, sp.mass[:, None] * sp.particles.velocities)
        return fluid + jnp.sum(mv, axis=0)

    def _fluid_source(self, s: CFDDEMState, src: _Faces, params: Params) -> _Faces:
        """``f + mu L u + eps (rho_f g + f_mean)`` per face set (``f`` dropped one-way)."""
        lap = _laplacian(self, s.u)
        g, fm = _vector(params, "g"), _vector(params, "f_mean")
        dt_ = s.u[0].dtype
        g = None if g is None else jnp.asarray(g, dtype=dt_)
        fm = None if fm is None else jnp.asarray(fm, dtype=dt_)
        out = []
        for d in range(3):
            r = self.mu * lap[d]
            if self.two_way:
                r = r + src[d]
            if g is not None:
                r = r + s.eps_faces[d] * (self.rho_f * g[d])
            if fm is not None:
                r = r + s.eps_faces[d] * fm[d]
            out.append(r)
        return _faces3(tuple(out))

    def _particle_rate(
        self, sp: DEMSpheres, f_p: Float[Array, "cap 3"], dt: ScalarLike, params: Params
    ) -> tuple[Float[Array, "cap 3"], Float[Array, "cap 3"], Any]:
        """``((F_p + F_c + m g + V_p f_mean) / m, T / I, contact result)`` on active slots."""
        act = sp.particles.active
        res = self.dem.forces(sp, sp.particles.velocities, sp.omega, dt, params)
        a, alpha = accelerations(sp, res)
        extra = f_p
        fm = _vector(params, "f_mean")
        if fm is not None:
            extra = extra + sp.particles.volumes[:, None] * jnp.asarray(fm, dtype=f_p.dtype)
        a = a + _masked(act, extra / _safe(act, sp.mass)[:, None])
        return a, alpha, res

    def explicit_rhs(self, s: CFDDEMState, t: ScalarLike, params: Params) -> CFDDEMState:
        """Return the unprojected tendency (diagnostic; the coupled step is ``CFDDEMStepper``).

        Parameters
        ----------
        s : CFDDEMState
            State.
        t : ScalarLike
            Time (unused).
        params : PyTree
            ``"g"`` and ``"f_mean"`` (optional 3-vectors).

        Returns
        -------
        CFDDEMState
            ``u``: ``(f + mu L u + eps (rho_f g + f_mean)) / (rho_f eps)``; positions ``v``, velocities
            ``(F_p + F_c + m g + V_p f_mean) / m`` and spins ``T / I`` with contacts at the current history
            (zero when ``frozen_particles``); every other inexact leaf 0; flags copied.
        """
        f_p, src = self.coupling_forces(s, params)
        rate = self._fluid_source(s, src, params)
        du = _faces3(tuple(r / (self.rho_f * e) for r, e in zip(rate, s.eps_faces, strict=True)))
        z = _zero(s)
        sp = s.spheres
        ds = z.spheres
        if not self.frozen_particles:
            act = sp.particles.active
            a, alpha, _ = self._particle_rate(sp, f_p, 0.0, params)
            pt = eqx.tree_at(
                lambda c: (c.positions, c.velocities), ds.particles, (_masked(act, sp.particles.velocities), a)
            )
            ds = eqx.tree_at(lambda q: (q.particles, q.omega), ds, (pt, alpha))
        return eqx.tree_at(lambda q: (q.u, q.spheres), z, (du, ds))

    def implicit_rhs(self, s: CFDDEMState, t: ScalarLike, params: Params) -> CFDDEMState:
        """Return zero on every inexact leaf (no implicit part); bool leaves are copied.

        Parameters
        ----------
        s : CFDDEMState
            State.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Parameters (unused).

        Returns
        -------
        CFDDEMState
            The zero tendency.
        """
        return _zero(s)

    def max_stable_dt(self, s: CFDDEMState, params: Params) -> Scalar:
        """Return ``min(0.25 h^2 rho_f / mu, min_p 0.5 m_p / beta_p, dem.max_stable_dt)``.

        Parameters
        ----------
        s : CFDDEMState
            State (drag coefficients at the current slip).
        params : PyTree
            Parameters (passed to the DEM bound).

        Returns
        -------
        Scalar
            The bound (``h`` the smallest spacing; particle terms over active slots with ``beta > 0``).
        """
        sp = s.spheres
        act = sp.particles.active
        body = _body(sp.particles)
        ju = jnp.stack([_interp(self, s.u[d], _FACES[d], body) for d in range(3)], axis=-1)
        eps_p = _interp(self, s.eps_cells, "cell", body)
        beta = self.drag.beta(
            ju - sp.particles.velocities, jnp.where(act, eps_p, jnp.ones_like(eps_p)), 2.0 * sp.radius
        )
        ok = act & (beta > 0)
        t_drag = jnp.min(jnp.where(ok, 0.5 * sp.mass / jnp.where(ok, beta, jnp.ones_like(beta)), jnp.inf))
        t_visc = 0.25 * min(self.grid.spacing) ** 2 * self.rho_f / self.mu
        t_dem = self.dem.max_stable_dt(sp, params)
        return jnp.minimum(jnp.minimum(t_drag, t_visc), t_dem)

    def conserved_totals(self, s: CFDDEMState) -> Float[Array, " n_cons"]:
        """Return ``momentum(s)`` (3 entries; conserved with ``g = f_mean = 0``).

        Parameters
        ----------
        s : CFDDEMState
            State.

        Returns
        -------
        Array of shape ``(3,)``
            Total momentum.
        """
        return self.momentum(s)

    def ops_per_step(self) -> int:
        """Return ``120 n_cells + 56 support^3 cap + dem.ops_per_step()`` (CG iterations not counted).

        Returns
        -------
        int
            Flop count per step.
        """
        support = self.voidage.kernel.support
        return C_CELL * math.prod(self.grid.shape) + C_TRANSFER * support**3 * self.dem.cap + self.dem.ops_per_step()


def coupled_step(
    model: UnresolvedCFDDEM, s: CFDDEMState, dt: ScalarLike, params: Params
) -> tuple[CFDDEMState, StepDiagnostics]:
    r"""Advance one coupled step (module docstring, steps 1 to 4) and return the intermediate quantities.

    Parameters
    ----------
    model : UnresolvedCFDDEM
        Model.
    s : CFDDEMState
        State at ``t``.
    dt : ScalarLike
        Time step (may be traced).
    params : PyTree
        ``{"g": (3,), "f_mean": (3,)}``, each optional (default 0); ``"g"`` also reaches ``dem.forces``.

    Returns
    -------
    tuple of (CFDDEMState, StepDiagnostics)
        The state at ``t + dt`` (flags OR-ed: container overflow, ``eps < eps_min``, solver failure) and the
        diagnostics of the step.

    Notes
    -----
    Projection: with ``E = diag(eps^{n+1}_f)``, ``A = D E G`` is symmetric negative semi-definite with the
    constants as null space, and

    .. math::

        (-A + c\,\mathrm{mean})\,\phi = -\frac{\rho_f}{\Delta t}\Big[D(\varepsilon^n_f \tilde u)
        + \frac{\varepsilon^{n+1}_c - \varepsilon^n_c}{\Delta t}\Big],\qquad
        c = \mathrm{mean}_i \sum_d \frac{\varepsilon_{f,d,i} + \varepsilon_{f,d,i+1}}{h_d^2}.

    References
    ----------
    - Anderson, T. B. and Jackson, R. (1967). doi:10.1021/i160024a007
    """
    grid = model.grid
    sp = s.spheres
    pc = sp.particles
    act = pc.active
    rho = model.rho_f
    # 1-2: drag and the unprojected fluid momentum w = eps^n u~
    f_p, src = model._drag(s, _body(pc))
    rate = model._fluid_source(s, src, params)
    w = _faces3(tuple(e * u + (dt / rho) * r for e, u, r in zip(s.eps_faces, s.u, rate, strict=True)))
    # 3: particles (symplectic Euler) and the new void fraction
    if model.frozen_particles:
        sp1 = sp
        eps_f1, eps_c1 = s.eps_faces, s.eps_cells
    else:
        a, alpha, res = model._particle_rate(sp, f_p, dt, params)
        v_star = pc.velocities + dt * a
        x1 = pc.positions + dt * _masked(act, v_star)
        sp1 = eqx.tree_at(
            lambda q: (
                q.particles.positions,
                q.particles.velocities,
                q.omega,
                q.xi,
                q.xi_wall,
                q.theta_r,
                q.theta_r_wall,
            ),
            sp,
            (x1, v_star, sp.omega + dt * alpha, res.xi, res.xi_wall, res.theta_r, res.theta_r_wall),
        )
        eps_f1, eps_c1 = _void(model, sp1.particles)
    # 4: projection with the deflated operator
    b = jnp.asarray((rho / dt) * (_divergence(model, w) + (eps_c1 - s.eps_cells) / dt))
    sp_h = grid.spacing
    c = jnp.mean(sum((e + jnp.roll(e, -1, axis=d)) / sp_h[d] ** 2 for d, e in enumerate(eps_f1)))

    def apply(phi: Float[Array, "nx ny nz"]) -> Float[Array, "nx ny nz"]:
        gp = _gradient(model, phi)
        return -_divergence(model, _faces3(tuple(e * q for e, q in zip(eps_f1, gp, strict=True)))) + c * jnp.mean(phi)

    tags = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
    op = lx.FunctionLinearOperator(apply, jax.ShapeDtypeStruct(b.shape, b.dtype), tags=tags)
    sol = model.solver.solve(op, -b)
    phi = sol.value
    gphi = _gradient(model, phi)
    u1 = _faces3(tuple(q / e - (dt / rho) * gp for q, e, gp in zip(w, eps_f1, gphi, strict=True)))
    pressure = jnp.zeros_like(f_p)
    if model.two_way and not model.frozen_particles:
        body1 = _body(sp1.particles)
        jg = jnp.stack([_interp(model, gphi[d], _FACES[d], body1) for d in range(3)], axis=-1)
        pressure = _masked(act, sp1.particles.volumes[:, None] * jg)
        v1 = sp1.particles.velocities - dt * pressure / _safe(act, sp1.mass)[:, None]
        sp1 = eqx.tree_at(lambda q: q.particles.velocities, sp1, v1)
    new = jnp.stack([sp1.particles.overflow, model.voidage.underflow(eps_c1), ~sol.converged])
    s1 = CFDDEMState(u=u1, eps_faces=eps_f1, eps_cells=eps_c1, spheres=sp1, flags=s.flags | new)
    diag = StepDiagnostics(
        drag=f_p,
        grad_phi=gphi,
        particle_pressure=pressure,
        phi=phi,
        rhs=b,
        residual=-b - apply(phi),
        deflation=jnp.asarray(c),
        converged=sol.converged,
        num_steps=sol.num_steps,
    )
    return s1, diag


def _cfd_dem_model(model: object) -> UnresolvedCFDDEM:
    if not isinstance(model, UnresolvedCFDDEM):
        raise TypeError(f"CFDDEMStepper needs an UnresolvedCFDDEM; got {type(model).__name__}")
    return model


class CFDDEMStepper(AbstractTimeStepper[CFDDEMState, None]):
    """Final. The coupled first-order step of ``UnresolvedCFDDEM`` (``coupled_step`` without diagnostics).

    Notes
    -----
    No fields and no stepper state (``init`` returns ``None``); a model that is not an ``UnresolvedCFDDEM`` raises
    ``TypeError``.

    References
    ----------
    - Zhou, Z. Y., Kuang, S. B., Chu, K. W. and Yu, A. B. (2010). doi:10.1017/S002211201000306X

    Examples
    --------
    >>> CFDDEMStepper.order
    1
    """

    order: ClassVar[int] = 1

    def init(
        self, model: AbstractModel[CFDDEMState], s: CFDDEMState, t0: ScalarLike, dt: ScalarLike, params: Params
    ) -> None:
        """Return ``None`` (the step needs no stepper state).

        Parameters
        ----------
        model : AbstractModel
            An ``UnresolvedCFDDEM``.
        s : CFDDEMState
            Initial state.
        t0, dt : ScalarLike
            Initial time and time step (unused).
        params : PyTree
            Parameters (unused).

        Raises
        ------
        TypeError
            If ``model`` is not an ``UnresolvedCFDDEM``.
        """
        _cfd_dem_model(model)

    def step(
        self,
        model: AbstractModel[CFDDEMState],
        s: CFDDEMState,
        ss: None,
        t: ScalarLike,
        dt: ScalarLike,
        params: Params,
    ) -> tuple[CFDDEMState, None]:
        """Advance one coupled step from ``t`` to ``t + dt``.

        Parameters
        ----------
        model : AbstractModel
            An ``UnresolvedCFDDEM``.
        s : CFDDEMState
            State at ``t``.
        ss : None
            Stepper state (none).
        t, dt : ScalarLike
            Current time (unused: the model is autonomous) and time step.
        params : PyTree
            ``"g"`` and ``"f_mean"`` (optional).

        Returns
        -------
        tuple of (CFDDEMState, None)
            The state at ``t + dt``.

        Raises
        ------
        TypeError
            If ``model`` is not an ``UnresolvedCFDDEM``.
        """
        return coupled_step(_cfd_dem_model(model), s, dt, params)[0], None
