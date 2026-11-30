"""Incompressible SPH by exact discrete projection (ISPH), its first-order stepper and its registry row.

Discretization: with reference volumes ``V_i = m_i / rho0`` and pair sums over the neighbour list (``r_ij < 2h``,
minimum image on periodic axes), the sum-form gradient ``(G p)_i = sum_j V_j (p_i + p_j) grad_i W_ij`` and the
difference divergence ``(D u)_i = sum_j V_j (u_j - u_i) . grad_i W_ij`` satisfy ``G^T V = -V D`` exactly. A step
(Cummins and Rudman 1999 structure, exact discrete form) is

``v* = v + dt (Morris(v) + g)``, solve ``A phi = b`` with ``A = G^T V G = -V D G`` and ``b = G^T V v* / dt =
-V D v* / dt`` by the injected solver (matrix-free, tagged symmetric positive semi-definite; ``b`` is in the range of
``G^T``, so CG converges on the singular periodic system), ``v_{n+1} = v* - dt G phi``, ``x_{n+1} = x_n + dt
v_{n+1}``. Then ``D v_{n+1} = -dt (b - A phi) / V``: the divergence after projection is ``dt`` times the solver
residual over ``V`` (the P09-C04 identity). The Morris term uses ``m = rho0 V`` and ``rho = rho0``.

Design order: no spatial order is claimed (meshless, ``space_order = None``); ``ISPHStepper`` is first order in
time. ``c_pair`` of one pair interaction is about 60 flops (``ops_pair``); ``ops_per_step = ops_pair cap
max_neighbours`` (one viscous evaluation and the gradient of the projection; the CG iterations do not enter the
momentum round-off, because every ``G phi`` sums to zero on its own).

AD modes: pure ``jnp`` with integer neighbour gathers and ``lineax.linear_solve`` (``vjp_implicit`` is the intended
reverse mechanism), but no ISPH Taylor test was prototyped, so the row declares ``none`` (contract section 6, open
question 5); ``check_grads`` covers the viscous tendency only.

Invariants: ``sum_i V_i (G phi)_i = 0`` (antisymmetric sum form) and the symmetric Morris coefficient conserve
``sum_i m_i v_i`` to round-off (``conserved_totals``); total volume is constant; angular momentum is not conserved
(the Morris term is not central). Dtype-generic: float32 stays float32 (with a solver tolerance float32 can reach).

Limitations: no walls and no free surface (every active slot is fluid; ``isph_state`` rejects wall slots); constant
density ``rho0``; first order in time; the time-integrated Taylor-Green decay is not claimed (contract section 8,
P09-C04); one kernel and one smoothing length. ``# PHASE2:`` wall boundary conditions and second-order projection.

References
----------
- Cummins, S. J. and Rudman, M. (1999). An SPH projection method. J. Comput. Phys. 152, 584-607.
  doi:10.1006/jcph.1999.6246
- Shao, S. and Lo, E. Y. M. (2003). Incompressible SPH method for simulating Newtonian and non-Newtonian flows with a
  free surface. Adv. Water Resour. 26, 787-800. doi:10.1016/S0309-1708(03)00030-7
- Morris, J. P., Fox, P. J. and Zhu, Y. (1997). Modeling low Reynolds number incompressible flows using SPH.
  J. Comput. Phys. 136, 214-226. doi:10.1006/jcph.1997.5776
- Hestenes, M. R. and Stiefel, E. (1952). Methods of conjugate gradients for solving linear systems. J. Res. Natl.
  Bur. Stand. 49, 409-436. doi:10.6028/jres.049.044
"""

import math
from collections.abc import Callable
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Bool, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import (
    AbstractLinearSolver,
    AbstractModel,
    AbstractTimeStepper,
    Case,
    LinearSolution,
    Params,
    SnapshotRecorder,
    SolverEntry,
    SolverMetadata,
)
from cfdlab.linalg.krylov import CG
from cfdlab.particles.cell_list import CellListSpec, neighbour_list
from cfdlab.particles.container import ParticleContainer
from cfdlab.sph.cases import perturbed_lattice
from cfdlab.sph.kernels import AbstractSPHKernel, WendlandC2
from cfdlab.sph.operators import PairGeometry, divergence_difference, gradient_sum, morris_viscosity, pair_geometry
from cfdlab.sph.walls import SPHState
from cfdlab.time.integrate import integrate

# No `from __future__ import annotations`: Equinox reads AbstractVar from evaluated annotations.

__all__ = [
    "ISPH",
    "ISPH_ROW",
    "ISPHState",
    "ISPHStepper",
    "ProjectionResult",
    "isph_smoke_case",
    "isph_smoke_objective",
    "isph_state",
    "make_isph",
]

_REFERENCES = (
    "10.1006/jcph.1999.6246",
    "10.1016/S0309-1708(03)00030-7",
    "10.1006/jcph.1997.5776",
    "10.6028/jres.049.044",
)


class ISPHState(eqx.Module):
    """Plain, final. State of ``ISPH``.

    Parameters
    ----------
    particles : ParticleContainer
        Positions, velocities, reference volumes ``V_i = m_i / rho0``, active mask and the container overflow flag.
    nl_overflow : Array of shape ``()``, bool
        Sticky neighbour-list overflow, OR-ed at every step (contract section 3.2).
    """

    particles: ParticleContainer
    nl_overflow: Bool[Array, ""]


class ProjectionResult(eqx.Module):
    """Plain, final. Result of ``ISPH.project``.

    Parameters
    ----------
    v : Array of shape ``(cap, ndim)``
        Projected velocity ``v* - dt G phi``.
    phi : Array of shape ``(cap,)``
        Pressure-like potential (defined up to a constant on a periodic box).
    solve : LinearSolution
        Solver statistics of ``A phi = b``.
    """

    v: Float[Array, "cap ndim"]
    phi: Float[Array, " cap"]
    solve: LinearSolution


def isph_state(s: SPHState) -> ISPHState:
    """Convert a wall-free ``SPHState`` (for example from ``cfdlab.sph.cases``) to an ``ISPHState``; setup only.

    Parameters
    ----------
    s : SPHState
        State with concrete leaves; its densities are dropped (ISPH has constant density ``rho0``).

    Returns
    -------
    ISPHState
        The same container and neighbour-list flag.

    Raises
    ------
    ValueError
        If an active slot is a wall slot (ISPH has no wall model).
    """
    if bool(jnp.any(jnp.logical_and(s.is_wall, s.particles.active))):
        raise ValueError("ISPH has no wall model: the SPHState has active wall slots")
    return ISPHState(particles=s.particles, nl_overflow=s.nl_overflow)


def _gravity(params: Params, like: Array) -> Float[Array, " ndim"]:
    """``params["g"]`` as an ``(ndim,)`` array of the state dtype, zero if absent."""
    g = params.get("g") if isinstance(params, dict) else None
    ndim = like.shape[-1]
    return jnp.zeros(ndim, like.dtype) if g is None else jnp.broadcast_to(jnp.asarray(g, like.dtype), (ndim,))


class ISPH(AbstractModel[ISPHState]):
    r"""Final. Incompressible SPH with an exact discrete projection (Cummins and Rudman 1999 structure).

    Parameters
    ----------
    kernel : AbstractSPHKernel
        Smoothing kernel (``ndim`` 2 or 3, equal to ``spec.ndim``).
    spec : CellListSpec
        Neighbour search with ``cutoff >= 2h``.
    h : float
        Smoothing length.
    nu : float
        Kinematic viscosity of the Morris term.
    eta : float
        Morris regularization, ``r^2 + eta^2 h^2`` (contract revision 5; the row uses 0).
    rho0 : float
        Constant density (masses ``rho0 V_i``).
    solver : AbstractLinearSolver
        Injected solver of ``A phi = b`` with fields ``rtol > 0`` and ``atol > 0`` (Phase 02 ``CG``; section 10
        item 9: the pointwise criterion never converges with ``atol = 0``).
    cap : int
        Particle slots of the states the model is used with (for ``ops_per_step``).
    ops_pair : int, default 60
        Flops of one pair interaction (``c_pair``).

    Raises
    ------
    ValueError
        If ``h <= 0``, ``nu < 0``, ``eta < 0``, ``solver.rtol <= 0`` or ``solver.atol <= 0`` (section 2.2; a solver
        without these fields counts as invalid), or (stricter) ``rho0 <= 0``, ``cap < 1``, ``ops_pair < 1``,
        ``kernel.ndim`` not 2 or 3 or not ``spec.ndim``, or ``spec.cutoff < 2h``.

    Notes
    -----
    .. math:: (G p)_i = \sum_j V_j (p_i + p_j) \nabla_i W_{ij}, \quad
        (D u)_i = \sum_j V_j (u_j - u_i) \cdot \nabla_i W_{ij}, \quad
        (G^T V G)\,\phi = G^T V \mathbf v^* / \Delta t, \quad \mathbf v = \mathbf v^* - \Delta t\, G \phi

    ``max_stable_dt = min(0.25 h / max|v|, 0.125 h^2 / nu, 0.25 sqrt(h / |g|))`` (advective, viscous and body-force
    limits of Morris, Fox and Zhu 1997 and Cummins and Rudman 1999; each term drops when its rate is zero, and the
    bound is ``inf`` when all do).

    References
    ----------
    - Cummins and Rudman (1999), doi:10.1006/jcph.1999.6246
    - Morris, Fox and Zhu (1997), doi:10.1006/jcph.1997.5776
    """

    metadata: ClassVar[SolverMetadata] = SolverMetadata(
        key="sph.isph.wendland2.projection",
        family="sph",
        equations="ins2d",
        ad_modes=frozenset({"none"}),
        space_order=None,
        time_order=1,
        invariants=frozenset({"conservation"}),
        dtypes_verified=frozenset({"float64"}),
        references=_REFERENCES,
        gpl_oracles=(),
    )

    kernel: AbstractSPHKernel
    spec: CellListSpec
    h: float | int = eqx.field(static=True, converter=float)
    nu: float | int = eqx.field(static=True, converter=float)
    eta: float | int = eqx.field(static=True, converter=float)
    rho0: float | int = eqx.field(static=True, converter=float)
    solver: AbstractLinearSolver
    cap: int = eqx.field(static=True)
    ops_pair: int = eqx.field(static=True, default=60)

    def __check_init__(self) -> None:
        """Validate the section 2.2 rules (plus stricter checks)."""
        if not self.h > 0:
            raise ValueError(f"h must be > 0, got {self.h}")
        for name, val in (("nu", self.nu), ("eta", self.eta)):
            if not val >= 0:
                raise ValueError(f"{name} must be >= 0, got {val}")
        for name in ("rtol", "atol"):
            val = getattr(self.solver, name, None)
            if not (isinstance(val, (int, float)) and val > 0):
                raise ValueError(f"solver {name} must be > 0, got {val}")
        if not self.rho0 > 0:
            raise ValueError(f"rho0 must be > 0, got {self.rho0}")
        if self.cap < 1:
            raise ValueError(f"cap must be >= 1, got {self.cap}")
        if self.ops_pair < 1:
            raise ValueError(f"ops_pair must be >= 1, got {self.ops_pair}")
        nd = self.kernel.ndim
        if nd not in (2, 3):
            raise ValueError(f"kernel ndim must be 2 or 3, got {nd}")
        if self.spec.ndim != nd:
            raise ValueError(f"kernel ndim={nd} differs from spec ndim={self.spec.ndim}")
        if self.spec.cutoff < self.kernel.support * self.h:
            raise ValueError(f"spec.cutoff={self.spec.cutoff} below the kernel support {self.kernel.support} h")

    # ---------------------------------------------------------------- internals

    def _pairs(self, s: ISPHState) -> tuple[PairGeometry, Bool[Array, ""]]:
        """Pair geometry at the positions of ``s`` and the overflow of the neighbour list built for it."""
        p = s.particles
        nl = neighbour_list(p, self.spec)
        return pair_geometry(p.positions, p.active, nl, self.spec, self.kernel, self.h), nl.overflow

    def _volumes(self, s: ISPHState) -> Float[Array, " cap"]:
        vol = s.particles.volumes
        return jnp.where(s.particles.active, vol, jnp.zeros_like(vol))

    def _viscous(self, s: ISPHState, pg: PairGeometry) -> Float[Array, "cap ndim"]:
        """Morris acceleration with ``m = rho0 V`` and ``rho = rho0``."""
        m = self.rho0 * self._volumes(s)
        rho = jnp.full_like(m, self.rho0)
        return morris_viscosity(pg, m, rho, s.particles.velocities, nu=self.nu, eta=self.eta, h=self.h)

    def _project(
        self, s: ISPHState, v_star: Float[Array, "cap ndim"], dt: ScalarLike, pg: PairGeometry
    ) -> ProjectionResult:
        vol = self._volumes(s)
        dt = jnp.asarray(dt, v_star.dtype)

        def apply_a(phi: Float[Array, " cap"]) -> Float[Array, " cap"]:
            return -vol * divergence_difference(pg, vol, gradient_sum(pg, vol, phi))

        b = -vol * divergence_difference(pg, vol, v_star) / dt
        op = lx.FunctionLinearOperator(
            apply_a,
            jax.ShapeDtypeStruct(b.shape, b.dtype),
            tags=(lx.symmetric_tag, lx.positive_semidefinite_tag),
        )
        sol = self.solver.solve(op, b)
        phi = sol.value
        v = v_star - dt * gradient_sum(pg, vol, phi)
        live = s.particles.active[:, None]
        return ProjectionResult(v=jnp.where(live, v, v_star), phi=phi, solve=sol)

    # ---------------------------------------------------------------- public API

    def project(self, s: ISPHState, v_star: Float[Array, "cap ndim"], dt: ScalarLike) -> ProjectionResult:
        """Project ``v_star`` onto the discretely divergence-free fields (class Notes).

        Parameters
        ----------
        s : ISPHState
            Supplies the positions, reference volumes and the active mask (its velocities are not used).
        v_star : Array of shape ``(cap, ndim)``
            Intermediate velocity.
        dt : ScalarLike
            Time step (``> 0``; may be traced).

        Returns
        -------
        ProjectionResult
            ``v = v* - dt G phi``, ``phi`` and the solver statistics; ``D v = -dt (b - A phi) / V``.
        """
        pg, _ = self._pairs(s)
        return self._project(s, v_star, dt, pg)

    def rhs_scale(self, s: ISPHState, v: Float[Array, "cap ndim"], dt: ScalarLike) -> Scalar:
        """Summed-magnitude scale ``s_b = ||V_i sum_j V_j (|v_j| + |v_i|) . |grad_i W_ij|||_2 / dt`` of ``b``.

        Parameters
        ----------
        s : ISPHState
            Positions, volumes and mask.
        v : Array of shape ``(cap, ndim)``
            Velocity field (the row evaluates it on the initial state).
        dt : ScalarLike
            Time step (``> 0``).

        Returns
        -------
        Scalar
            ``s_b``; the section 3.7 solver setting is ``CG(rtol = 1e-10, atol = 1e-10 s_b)``.
        """
        pg, _ = self._pairs(s)
        vol = self._volumes(s)
        va = jnp.abs(v)
        vj = jnp.where(pg.mask[..., None], va[pg.j], jnp.zeros_like(pg.gW))
        terms = vol[pg.j] * jnp.sum((vj + va[:, None, :]) * jnp.abs(pg.gW), axis=-1)
        mag = vol * jnp.sum(jnp.where(pg.mask, terms, jnp.zeros_like(terms)), axis=1)
        return jnp.sqrt(jnp.sum(mag * mag)) / jnp.asarray(dt, v.dtype)

    def explicit_rhs(self, s: ISPHState, t: ScalarLike, params: Params) -> ISPHState:
        """Viscous tendency ``(v, Morris(v) + g)`` (the projection belongs to ``ISPHStepper``).

        Parameters
        ----------
        s : ISPHState
            State.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Optional ``"g"`` (body acceleration, default 0).

        Returns
        -------
        ISPHState
            Tendency with zero volume rate; ``nl_overflow`` is the overflow of the list built at ``s``.
        """
        pg, overflow = self._pairs(s)
        p = s.particles
        live = p.active[:, None]
        a = self._viscous(s, pg) + _gravity(params, p.velocities)
        tp = ParticleContainer(
            positions=jnp.where(live, p.velocities, jnp.zeros_like(p.velocities)),
            velocities=jnp.where(live, a, jnp.zeros_like(a)),
            volumes=jnp.zeros_like(p.volumes),
            active=p.active,
            overflow=p.overflow,
            ndim=p.ndim,
        )
        return ISPHState(particles=tp, nl_overflow=overflow)

    def implicit_rhs(self, s: ISPHState, t: ScalarLike, params: Params) -> ISPHState:
        """Zero (the projection is not a tendency).

        Parameters
        ----------
        s : ISPHState
            State.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Parameters (unused).

        Returns
        -------
        ISPHState
            Zeros in every float leaf; bool leaves (mask and flags) as in ``s``.
        """
        return jax.tree.map(lambda x: x if x.dtype == jnp.bool_ else jnp.zeros_like(x), s)

    def conserved_totals(self, s: ISPHState) -> Float[Array, " n_cons"]:
        """Linear momentum ``sum_i m_i v_i`` over active slots (``m_i = rho0 V_i``).

        Parameters
        ----------
        s : ISPHState
            State.

        Returns
        -------
        Array of shape ``(ndim,)``
            One total per component.
        """
        m = self.rho0 * self._volumes(s)
        return jnp.sum(m[:, None] * s.particles.velocities, axis=0)

    def max_stable_dt(self, s: ISPHState, params: Params) -> Scalar:
        """``min(0.25 h / max|v|, 0.125 h^2 / nu, 0.25 sqrt(h / |g|))``, each term dropping when its rate is zero.

        Parameters
        ----------
        s : ISPHState
            State (``max|v|`` over active slots).
        params : PyTree
            Optional ``"g"``.

        Returns
        -------
        Scalar
            Time-step bound in the state dtype (``inf`` when every rate is zero).
        """
        v = s.particles.velocities
        v2 = jnp.max(jnp.where(s.particles.active, jnp.sum(v * v, axis=-1), jnp.zeros(v.shape[:1], v.dtype)))
        moving = v2 > 0
        vmax = jnp.sqrt(jnp.where(moving, v2, jnp.ones_like(v2)))
        inf = jnp.full((), jnp.inf, v.dtype)
        dt = jnp.where(moving, 0.25 * self.h / vmax, inf)
        if self.nu > 0:
            dt = jnp.minimum(dt, 0.125 * self.h**2 / self.nu)
        g = _gravity(params, v)
        gn2 = jnp.sum(g * g)
        has = gn2 > 0
        dg = 0.25 * jnp.sqrt(self.h / jnp.sqrt(jnp.where(has, gn2, jnp.ones_like(gn2))))
        return jnp.where(has, jnp.minimum(dt, dg), dt)

    def ops_per_step(self) -> int:
        """Flop count per step, ``ops_pair cap max_neighbours``.

        Returns
        -------
        int
            ``c_pair x n_pairs`` with ``n_pairs = cap x spec.max_neighbours``.
        """
        return self.ops_pair * self.cap * self.spec.max_neighbours


def _check_isph(model: object) -> ISPH:
    if not isinstance(model, ISPH):
        raise TypeError(f"ISPHStepper needs an ISPH model, got {type(model).__name__}")
    return model


class ISPHStepper(AbstractTimeStepper[ISPHState, None]):
    """Final. First-order projection step of ``ISPH`` (contract section 3.7).

    Notes
    -----
    ``v* = v_n + dt (Morris(v_n) + g)``, ``v_{n+1} = project(v*)``, ``x_{n+1} = x_n + dt v_{n+1}``, with one
    neighbour list built at ``x_n`` for both the viscous term and the projection; its overflow is OR-ed into
    ``nl_overflow`` (section 3.2 rule). ``ISPHStepper`` has no fields and no ValueError rule; a model that is not an
    ``ISPH`` raises ``TypeError``.

    References
    ----------
    - Cummins and Rudman (1999), doi:10.1006/jcph.1999.6246

    Examples
    --------
    >>> ISPHStepper.order
    1
    """

    order: ClassVar[int] = 1

    def init(
        self, model: AbstractModel[ISPHState], s: ISPHState, t0: ScalarLike, dt: ScalarLike, params: Params
    ) -> None:
        """No stepper state.

        Parameters
        ----------
        model : AbstractModel
            An ``ISPH``.
        s : ISPHState
            Initial state.
        t0, dt : ScalarLike
            Initial time and time step (unused).
        params : PyTree
            Parameters (unused).

        Returns
        -------
        None

        Raises
        ------
        TypeError
            If ``model`` is not an ``ISPH``.
        """
        _check_isph(model)
        return None

    def step(
        self, model: AbstractModel[ISPHState], s: ISPHState, ss: None, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[ISPHState, None]:
        """Advance one projection step from ``t`` to ``t + dt``.

        Parameters
        ----------
        model : AbstractModel
            An ``ISPH``.
        s : ISPHState
            State at ``t``.
        ss : None
            Stepper state (unused).
        t, dt : ScalarLike
            Current time (unused) and time step (may be traced).
        params : PyTree
            Optional ``"g"``.

        Returns
        -------
        tuple of (ISPHState, None)
            The state at ``t + dt``.

        Raises
        ------
        TypeError
            If ``model`` is not an ``ISPH``.
        """
        isph = _check_isph(model)
        p = s.particles
        pg, overflow = isph._pairs(s)
        v_star = p.velocities + dt * (isph._viscous(s, pg) + _gravity(params, p.velocities))
        res = isph._project(s, v_star, dt, pg)
        x_new = p.positions + dt * res.v
        p1 = eqx.tree_at(lambda c: (c.positions, c.velocities), p, (x_new, res.v))
        return ISPHState(particles=p1, nl_overflow=jnp.logical_or(s.nl_overflow, overflow)), None


# --------------------------------------------------------------------------------------------
# registry row (contract section 4)
# --------------------------------------------------------------------------------------------

_ROW_N = 16
_ROW_STEPS = 10
_ROW_DT = 0.01
_ROW_MEAN = (0.5, 0.2)
_TAU = 2.0 * math.pi


def _row_spec(h: float) -> CellListSpec:
    return CellListSpec(
        lower=(0.0, 0.0),
        upper=(1.0, 1.0),
        periodic=(True, True),
        cutoff=2.0 * h,
        max_per_cell=32,
        max_neighbours=64,
        ndim=2,
    )


def make_isph(**kw: Any) -> ISPH:
    """Build the ``sph.isph.wendland2.projection`` row model (section 4); keywords override the row values.

    Parameters
    ----------
    **kw
        ``ISPH`` fields. Defaults: Wendland C2 (2D), ``h = 2 / 16``, the periodic unit-box ``CellListSpec(cutoff =
        2h, max_per_cell = 32, max_neighbours = 64)``, ``nu = 0.01``, ``eta = 0``, ``rho0 = 1``,
        ``CG(rtol = 1e-10, atol = 1e-10)`` (the smoke case rescales ``atol`` by ``s_b``), ``cap = 256``,
        ``ops_pair = 60``.

    Returns
    -------
    ISPH
        The model.

    Raises
    ------
    ValueError
        From ``ISPH``.
    """
    h = 2.0 / _ROW_N
    base: dict[str, Any] = {
        "kernel": WendlandC2(ndim=2),
        "spec": _row_spec(h),
        "h": h,
        "nu": 0.01,
        "eta": 0.0,
        "rho0": 1.0,
        "solver": CG(rtol=1e-10, atol=1e-10),
        "cap": _ROW_N * _ROW_N,
        "ops_pair": 60,
    }
    return ISPH(**{**base, **kw})


def _smoke_state() -> ISPHState:
    """Perturbed 16 x 16 lattice (``0.1 dx`` normal noise from ``default_rng(0)``), Taylor-Green plus the mean flow."""
    n = _ROW_N
    dx = 1.0 / n
    lattice = np.asarray(perturbed_lattice(n, 2, amplitude=0.0, key=jax.random.key(0)))
    x = jnp.asarray(lattice + 0.1 * dx * np.random.default_rng(0).standard_normal((n * n, 2)))
    cx, sx = jnp.cos(_TAU * x[:, 0]), jnp.sin(_TAU * x[:, 0])
    cy, sy = jnp.cos(_TAU * x[:, 1]), jnp.sin(_TAU * x[:, 1])
    v = jnp.stack([-cx * sy, sx * cy], axis=-1) + jnp.asarray(_ROW_MEAN, x.dtype)
    c = ParticleContainer(
        positions=x,
        velocities=v,
        volumes=jnp.full(n * n, dx * dx, x.dtype),
        active=jnp.ones(n * n, bool),
        overflow=jnp.zeros((), bool),
        ndim=2,
    )
    return ISPHState(particles=c, nl_overflow=jnp.zeros((), bool))


def isph_smoke_objective(
    model: ISPH, dt: float, n_steps: int, *, checkpoint_inner: bool = True
) -> Callable[[ISPHState], Scalar]:
    """Return ``J(s0) = mean |v(T)|^2`` over active slots through ``integrate`` with ``ISPHStepper``.

    Parameters
    ----------
    model : ISPH
        Model.
    dt : float
        Time step (``> 0``).
    n_steps : int
        Number of steps (``>= 1``); ``gcd(n_steps, 4)`` snapshots.
    checkpoint_inner : bool, default True
        Rematerialise the inner steps in reverse mode.

    Returns
    -------
    callable
        ``J``.

    Raises
    ------
    ValueError
        If ``n_steps < 1`` or ``dt <= 0``.
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    if not dt > 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    n_snapshots = math.gcd(int(n_steps), 4)
    recorder = SnapshotRecorder((), int(n_steps) // n_snapshots)

    def objective(s0: ISPHState) -> Scalar:
        s, _ = integrate(
            model,
            ISPHStepper(),
            s0,
            t0=0.0,
            dt=dt,
            n_snapshots=n_snapshots,
            recorder=recorder,
            params={},
            checkpoint_inner=checkpoint_inner,
        )
        act = s.particles.active
        v2 = jnp.sum(s.particles.velocities**2, axis=-1)
        return jnp.sum(jnp.where(act, v2, jnp.zeros_like(v2))) / jnp.sum(act)

    return objective


def isph_smoke_case() -> Case:
    """Smoke case of ``sph.isph.wendland2.projection`` (section 4).

    Returns
    -------
    Case
        ``make_isph`` with ``CG(rtol = 1e-10, atol = 1e-10 s_b)``, ``s_b = rhs_scale(s0, v0, dt)`` on the initial
        state, the perturbed 16 x 16 Taylor-Green lattice plus the mean flow ``(0.5, 0.2)`` (``P(0)`` about
        ``(0.501, 0.200)``, so the conservation claim is not vacuous), ``ISPHStepper``, ``dt = 0.01``, 10 steps,
        ``params = {}``, the checkpointed objective.
    """
    s0 = _smoke_state()
    s_b = float(eqx.filter_jit(make_isph().rhs_scale)(s0, s0.particles.velocities, _ROW_DT))
    model = make_isph(solver=CG(rtol=1e-10, atol=1e-10 * s_b))
    obj = isph_smoke_objective(model, _ROW_DT, _ROW_STEPS)
    return Case(model, ISPHStepper(), s0, {}, _ROW_DT, _ROW_STEPS, obj)


ISPH_ROW: SolverEntry = SolverEntry(metadata=ISPH.metadata, factory=make_isph, smoke_case=isph_smoke_case)
