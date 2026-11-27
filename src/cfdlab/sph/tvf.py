"""Transport-velocity SPH (TVF, Adami, Hu and Adams 2013), its kick-drift-kick stepper and its registry row.

Discretization: periodic weakly compressible SPH with summation density. With masses ``m_i = rho0 V_i0`` and the pair
sums over ``r_ij < 2h`` (minimum image),

``rho_i = sum_j m_j W_ij`` (including ``j = i``), ``V_i = m_i / rho_i``, ``p_i = TaitEOS(rho_i)``,
``a_i = -sum_j m_j (p_i / rho_i^2 + p_j / rho_j^2) grad_i W_ij + Morris(v) + (1 / m_i) sum_j (V_i^2 + V_j^2)
(A_i + A_j) / 2 . grad_i W_ij`` with ``A_i = rho_i v_i (v~_i - v_i)^T``, and the background-pressure acceleration
``a_bg,i = -(p_b / m_i) sum_j (V_i^2 + V_j^2) grad_i W_ij``. Particles are advected with the transport velocity
``v~ = v + (dt / 2) a_bg`` (``TVFKDK``). Pairs come from the cell list (``spec``) or, with ``spec = None``, from
``dense_pair_geometry`` (all pairs, required when a periodic axis is shorter than ``3 x 2h``, contract revision 5).

Design order: no spatial order is claimed (meshless, ``space_order = None``); ``TVFKDK`` is a kick-drift-kick of
order 2 in the sense of section 3.6 (the time-integrated Taylor-Green decay is the subject of spike S-TVF).
``c_pair`` of one pair interaction is about 160 flops (``ops_pair``); ``ops_per_step = ops_pair cap k`` with
``k = cap`` (dense) or ``spec.max_neighbours``.

AD modes: pure ``jnp`` with integer neighbour gathers; ``forces`` is differentiable away from the kernel support
boundary (``check_grads`` in the unit tests), but the registry row declares no AD mode (contract section 6).

Invariants: every pair term is antisymmetric in ``(i, j)`` (``grad_j W_ji = -grad_i W_ij`` and symmetric
coefficients), so ``sum_i m_i v_i`` is conserved to round-off (``conserved_totals``); the ``A`` and Morris terms are
not central, so angular momentum is not conserved. Total mass is constant; a regular periodic lattice in uniform
motion is an exact solution (``sum_j grad_i W_ij = 0`` by lattice symmetry). Dtype-generic: float32 stays float32.

Limitations: periodic boxes only, no walls (``is_wall`` slots are treated as inactive), no body force (``params``
unused); one kernel and one smoothing length; the dense pair search is limited to ``cap <= 1024``; the transport
increment uses the background pressure only (Adami et al. 2013 eq. 14, no particle shifting, ``# PHASE2:``).

References
----------
- Adami, S., Hu, X. Y. and Adams, N. A. (2013). A transport-velocity formulation for smoothed particle
  hydrodynamics. J. Comput. Phys. 241, 292-307. doi:10.1016/j.jcp.2013.01.043
- Morris, J. P., Fox, P. J. and Zhu, Y. (1997). Modeling low Reynolds number incompressible flows using SPH.
  J. Comput. Phys. 136, 214-226. doi:10.1006/jcph.1997.5776
- Monaghan, J. J. (1992). Smoothed particle hydrodynamics. Annu. Rev. Astron. Astrophys. 30, 543-574.
  doi:10.1146/annurev.aa.30.090192.002551
"""

import math
from collections.abc import Callable
from typing import Any, ClassVar

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import (
    AbstractModel,
    AbstractTimeStepper,
    Case,
    Params,
    SnapshotRecorder,
    SolverEntry,
    SolverMetadata,
)
from cfdlab.particles.cell_list import CellListSpec, neighbour_list
from cfdlab.particles.container import ParticleContainer
from cfdlab.sph.cases import sph_objective, taylor_green_state
from cfdlab.sph.eos import TaitEOS
from cfdlab.sph.kernels import AbstractSPHKernel, WendlandC2
from cfdlab.sph.operators import PairGeometry, morris_viscosity, pair_geometry, pressure_acceleration
from cfdlab.sph.walls import SPHState
from cfdlab.sph.wcsph import AbstractSPHModel, wcsph_max_stable_dt, wcsph_metadata
from cfdlab.time.integrate import integrate

# No `from __future__ import annotations`: Equinox reads AbstractVar from evaluated annotations.

__all__ = [
    "TVFKDK",
    "TVF_ROW",
    "TVFState",
    "TransportVelocitySPH",
    "dense_pair_geometry",
    "make_tvf",
    "tvf_smoke_case",
    "tvf_smoke_objective",
]

_REFERENCES = (
    "10.1016/j.jcp.2013.01.043",
    "10.1006/jcph.1997.5776",
    "10.1146/annurev.aa.30.090192.002551",
)
_DENSE_CAP = 1024
"""Largest ``cap`` of the dense pair search (contract revision 5)."""


def dense_pair_geometry(
    x: Float[Array, "cap ndim"],
    active: Bool[Array, " cap"],
    kernel: AbstractSPHKernel,
    h: ScalarLike,
    box: tuple[float, ...],
) -> PairGeometry:
    r"""All-pairs ``PairGeometry`` on a periodic box (``k = cap``, minimum image on every axis).

    Parameters
    ----------
    x : Array of shape ``(cap, ndim)``
        Positions (unwrapped positions are valid).
    active : Array of shape ``(cap,)``, bool
        Slot occupancy; pairs involving an inactive slot are masked.
    kernel : AbstractSPHKernel
        Smoothing kernel (support ``2h``).
    h : scalar
        Smoothing length.
    box : tuple of float
        Periodic box lengths ``L_d``, one per axis.

    Returns
    -------
    PairGeometry
        ``j[i, k] = k``; ``mask`` is ``i != k``, both slots active and ``r^2 < (2h)^2``, the test of the neighbour
        list, so every masked sum equals the neighbour-list sum term by term (in a different summation order).

    Notes
    -----
    .. math:: x_{ij} = x_i - x_j - L\,\mathrm{round}((x_i - x_j)/L), \quad
        \nabla_i W_{ij} = W'(r_{ij}) \frac{x_{ij}}{r_{ij}}

    Cost ``O(cap^2)``; ``TransportVelocitySPH`` uses it with ``spec = None`` for ``cap <= 1024``.
    """
    cap = x.shape[0]
    idx = jnp.arange(cap)
    j = jnp.broadcast_to(idx[None, :], (cap, cap))
    length = jnp.asarray(box, x.dtype)
    d = x[:, None, :] - x[None, :, :]
    xij = d - length * jnp.round(d / length)
    r2 = jnp.sum(xij * xij, axis=-1)
    cutoff = kernel.support * h
    mask = (j != idx[:, None]) & active[:, None] & active[None, :] & (r2 < cutoff * cutoff)
    xij = jnp.where(mask[..., None], xij, jnp.zeros_like(xij))
    r2 = jnp.where(mask, r2, jnp.zeros_like(r2))
    pos = jnp.logical_and(mask, r2 > 0)
    r = jnp.where(pos, jnp.sqrt(jnp.where(pos, r2, jnp.ones_like(r2))), jnp.zeros_like(r2))
    w = jnp.where(mask, kernel.W(r, h), jnp.zeros_like(r))
    gw = jnp.where(mask[..., None], kernel.grad(xij, h), jnp.zeros_like(xij))
    return PairGeometry(xij=xij, r=r, gW=gw, W=w, j=j, mask=mask)


def _live(s: SPHState) -> Bool[Array, " cap"]:
    """Active, non-wall slots (TVF has no walls)."""
    return jnp.logical_and(s.particles.active, jnp.logical_not(s.is_wall))


class TransportVelocitySPH(AbstractSPHModel):
    r"""Final. Transport-velocity SPH (Adami, Hu and Adams 2013): background pressure, summation density, periodic.

    Parameters
    ----------
    kernel : AbstractSPHKernel
        Smoothing kernel (``ndim`` 2 or 3).
    eos : TaitEOS
        Equation of state (``rho0`` gives the masses ``rho0 V_i0``).
    spec : CellListSpec or None
        Fully periodic neighbour search with ``cutoff >= 2h``, or ``None`` for ``dense_pair_geometry``.
    h : float
        Smoothing length.
    cap : int
        Particle slots of the states the model is used with.
    background_pressure : float
        ``p_b`` of the transport velocity (the row uses ``rho0 c0^2``).
    nu : float, default 0
        Kinematic viscosity of the Morris term.
    eta : float, default 0
        Morris regularisation, ``r^2 + eta^2 h^2``.
    box : tuple of float, default ``(1, 1)``
        Periodic box lengths (equal to ``spec.upper - spec.lower`` when a spec is given).
    ops_pair : int, default 160
        Flops of one pair interaction (``c_pair``).

    Raises
    ------
    ValueError
        If ``h <= 0``, ``nu < 0``, ``eta < 0``, ``background_pressure < 0`` (section 2.2), ``cap > 1024`` with
        ``spec = None`` (revision 5), or (stricter) ``cap < 1``, ``ops_pair < 1``, ``kernel.ndim`` not 2 or 3 or not
        ``len(box)`` or ``spec.ndim``, a box length ``<= 0``, a spec that is not periodic on every axis, a spec whose
        extents differ from ``box``, or ``spec.cutoff < 2h``.

    Notes
    -----
    .. math:: \rho_i = \sum_j m_j W_{ij}, \quad
        \mathbf a_i = -\sum_j m_j \Big(\frac{p_i}{\rho_i^2} + \frac{p_j}{\rho_j^2}\Big) \nabla_i W_{ij}
        + \mathbf a^{\nu}_i + \frac{1}{m_i} \sum_j (V_i^2 + V_j^2) \frac{A_i + A_j}{2} \cdot \nabla_i W_{ij},
        \quad \mathbf a^{bg}_i = -\frac{p_b}{m_i} \sum_j (V_i^2 + V_j^2) \nabla_i W_{ij}

    with ``A_i = rho_i v_i (v~_i - v_i)^T`` (Adami et al. 2013 eqs. 7, 13 and 14) and the Morris term of
    ``cfdlab.sph.operators.morris_viscosity``. ``max_stable_dt = min(0.25 h / (c0 + max|v|), 0.125 h^2 / nu)``.

    References
    ----------
    - Adami, Hu and Adams (2013), doi:10.1016/j.jcp.2013.01.043
    - Morris, Fox and Zhu (1997), doi:10.1006/jcph.1997.5776
    """

    metadata: ClassVar[SolverMetadata] = wcsph_metadata("sph.tvf.wendland2.kdk", frozenset({"none"}), _REFERENCES)

    kernel: AbstractSPHKernel
    eos: TaitEOS
    spec: CellListSpec | None  # pyright: ignore[reportIncompatibleVariableOverride]  # why: revision 5 widens to None (dense pairs)
    h: float = eqx.field(static=True, converter=float)
    cap: int = eqx.field(static=True)
    background_pressure: float | int = eqx.field(static=True, converter=float)
    nu: float | int = eqx.field(static=True, converter=float, default=0.0)
    eta: float | int = eqx.field(static=True, converter=float, default=0.0)
    box: tuple[float | int, ...] = eqx.field(
        static=True, converter=lambda b: tuple(float(c) for c in b), default=(1.0, 1.0)
    )
    ops_pair: int = eqx.field(static=True, default=160)

    def __check_init__(self) -> None:
        """Validate the section 2.2 and revision 5 rules (plus stricter checks)."""
        if not self.h > 0:
            raise ValueError(f"h must be > 0, got {self.h}")
        for name, val in (("nu", self.nu), ("eta", self.eta), ("background_pressure", self.background_pressure)):
            if not val >= 0:
                raise ValueError(f"{name} must be >= 0, got {val}")
        if self.cap < 1:
            raise ValueError(f"cap must be >= 1, got {self.cap}")
        if self.ops_pair < 1:
            raise ValueError(f"ops_pair must be >= 1, got {self.ops_pair}")
        nd = self.kernel.ndim
        if nd not in (2, 3):
            raise ValueError(f"kernel ndim must be 2 or 3, got {nd}")
        if len(self.box) != nd or not all(c > 0 for c in self.box):
            raise ValueError(f"box must have {nd} positive lengths, got {self.box}")
        spec = self.spec
        if spec is None:
            if self.cap > _DENSE_CAP:
                raise ValueError(f"cap={self.cap} above {_DENSE_CAP} with spec=None (dense pairs are O(cap^2))")
            return
        if spec.ndim != nd:
            raise ValueError(f"kernel ndim={nd} differs from spec ndim={spec.ndim}")
        if not all(spec.periodic):
            raise ValueError(f"TVF needs a fully periodic spec, got periodic={spec.periodic}")
        if any(abs((u - lo) - b) > 1e-12 * b for lo, u, b in zip(spec.lower, spec.upper, self.box, strict=True)):
            raise ValueError(f"box={self.box} differs from the spec extents {spec.lower}..{spec.upper}")
        if spec.cutoff < self.kernel.support * self.h:
            raise ValueError(f"spec.cutoff={spec.cutoff} below the kernel support {self.kernel.support} h")

    def _pairs(self, s: SPHState) -> tuple[PairGeometry, Bool[Array, ""]]:
        """Pair geometry at the positions of ``s`` and the neighbour-list overflow (``False`` for dense pairs)."""
        part = s.particles
        live = _live(s)
        if self.spec is None:
            pg = dense_pair_geometry(part.positions, live, self.kernel, self.h, tuple(float(c) for c in self.box))
            return pg, jnp.zeros((), bool)
        nl = neighbour_list(part, self.spec)
        return pair_geometry(part.positions, live, nl, self.spec, self.kernel, self.h), nl.overflow

    def _forces(
        self, s: SPHState, v: Float[Array, "cap ndim"], v_tilde: Float[Array, "cap ndim"]
    ) -> tuple[Array, Array, Array, Bool[Array, ""]]:
        """Return ``forces`` plus the neighbour-list overflow."""
        pg, overflow = self._pairs(s)
        live = _live(s)
        vol0 = s.particles.volumes
        m = jnp.where(live, self.eos.rho0 * vol0, jnp.zeros_like(vol0))
        w0 = self.kernel.W(jnp.zeros((), vol0.dtype), self.h)
        w_sum = jnp.sum(jnp.where(pg.mask, m[pg.j] * pg.W, jnp.zeros_like(pg.W)), axis=1)
        rho = jnp.where(live, w_sum + m * w0, jnp.ones_like(m))
        vol = jnp.where(live, m / rho, jnp.zeros_like(m))
        a = pressure_acceleration(pg, m, rho, self.eos.pressure(rho))
        if self.nu > 0:
            a = a + morris_viscosity(pg, m, rho, v, nu=self.nu, eta=self.eta, h=self.h)
        big_a = rho[:, None, None] * v[:, :, None] * (v_tilde - v)[:, None, :]
        vv = (vol[:, None] ** 2 + vol[pg.j] ** 2)[..., None]
        a_pair = 0.5 * (big_a[:, None] + big_a[pg.j])
        t_a = vv * jnp.einsum("ikab,ikb->ika", a_pair, pg.gW)
        mask = pg.mask[..., None]
        m_safe = jnp.where(live, m, jnp.ones_like(m))[:, None]
        a = a + jnp.sum(jnp.where(mask, t_a, jnp.zeros_like(t_a)), axis=1) / m_safe
        t_bg = vv * pg.gW
        a_bg = -self.background_pressure * jnp.sum(jnp.where(mask, t_bg, jnp.zeros_like(t_bg)), axis=1) / m_safe
        zero = jnp.zeros_like(a)
        a = jnp.where(live[:, None], a, zero)
        a_bg = jnp.where(live[:, None], a_bg, zero)
        rho = jnp.where(live, rho, s.rho)
        return rho, a, a_bg, overflow

    def forces(
        self, s: SPHState, v: Float[Array, "cap ndim"], v_tilde: Float[Array, "cap ndim"]
    ) -> tuple[Float[Array, " cap"], Float[Array, "cap ndim"], Float[Array, "cap ndim"]]:
        """Summation density, momentum acceleration and background-pressure acceleration (class Notes).

        Parameters
        ----------
        s : SPHState
            Supplies the positions, reference volumes and masks (its velocities and densities are not used).
        v : Array of shape ``(cap, ndim)``
            Momentum velocity (Morris and ``A`` terms).
        v_tilde : Array of shape ``(cap, ndim)``
            Transport velocity (``A = rho v (v~ - v)^T``).

        Returns
        -------
        tuple of (Array ``(cap,)``, Array ``(cap, ndim)``, Array ``(cap, ndim)``)
            ``(rho, a, a_bg)``; inactive slots keep ``s.rho`` and get zero accelerations.
        """
        rho, a, a_bg, _ = self._forces(s, v, v_tilde)
        return rho, a, a_bg

    def explicit_rhs(self, s: SPHState, t: ScalarLike, params: Params) -> SPHState:
        """Diagnostic tendency ``(v, a, 0)`` at ``v~ = v`` (the density is a summation, not a rate).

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
            Tendency with zero density and volume rates; ``nl_overflow`` is the overflow of the list built at ``s``.
        """
        part = s.particles
        v = part.velocities
        _, a, _, overflow = self._forces(s, v, v)
        live = _live(s)[:, None]
        tp = ParticleContainer(
            positions=jnp.where(live, v, jnp.zeros_like(v)),
            velocities=a,
            volumes=jnp.zeros_like(part.volumes),
            active=part.active,
            overflow=part.overflow,
            ndim=part.ndim,
        )
        return SPHState(particles=tp, rho=jnp.zeros_like(s.rho), is_wall=s.is_wall, nl_overflow=overflow)

    def max_stable_dt(self, s: SPHState, params: Params) -> Scalar:
        """Acoustic and viscous limits ``min(0.25 h / (c0 + max|v|), 0.125 h^2 / nu)`` (Morris et al. 1997).

        Parameters
        ----------
        s : SPHState
            State.
        params : PyTree
            Parameters (unused; TVF has no body force).

        Returns
        -------
        Scalar
            Time-step bound in the state dtype (the viscous term drops for ``nu = 0``).
        """
        return wcsph_max_stable_dt(self, s, {}, self.nu)

    def ops_per_step(self) -> int:
        """Flop count per step, ``ops_pair cap k`` with ``k = cap`` (dense) or ``spec.max_neighbours``.

        Returns
        -------
        int
            ``c_pair x n_pairs`` (one force evaluation per ``TVFKDK`` step).
        """
        k = self.cap if self.spec is None else self.spec.max_neighbours
        return self.ops_pair * self.cap * k


class TVFState(eqx.Module):
    """Final. Stepper state of ``TVFKDK``: the accelerations at the current state (first same as last).

    Parameters
    ----------
    a : Array of shape ``(cap, ndim)``
        Momentum acceleration.
    a_bg : Array of shape ``(cap, ndim)``
        Background-pressure acceleration ``-(p_b / m_i) sum_j (V_i^2 + V_j^2) grad_i W_ij``.
    """

    a: Float[Array, "cap ndim"]
    a_bg: Float[Array, "cap ndim"]


def _check_tvf(model: object) -> TransportVelocitySPH:
    if not isinstance(model, TransportVelocitySPH):
        raise TypeError(f"TVFKDK needs a TransportVelocitySPH model, got {type(model).__name__}")
    return model


class TVFKDK(AbstractTimeStepper[SPHState, TVFState]):
    """Final. Transport-velocity kick-drift-kick (Adami, Hu and Adams 2013; contract section 3.6), order 2.

    Notes
    -----
    With ``(a_n, a_bg,n)`` cached: ``v_half = v_n + (dt/2) a_n``, ``v~ = v_half + (dt/2) a_bg,n``,
    ``x_{n+1} = x_n + dt v~`` (the drift uses the transport velocity),
    ``(rho_{n+1}, a_{n+1}, a_bg,n+1) = forces(s(x_{n+1}, v_half), v_half, v~)``,
    ``v_{n+1} = v_half + (dt/2) a_{n+1}``; one force evaluation per step. The step ends with
    ``model.merge_flags`` of a tendency carrying the neighbour-list overflow (contract section 3.2, revision 5).
    ``TVFKDK`` has no fields and no ValueError rule; a model that is not a ``TransportVelocitySPH`` raises
    ``TypeError``.

    References
    ----------
    - Adami, Hu and Adams (2013), doi:10.1016/j.jcp.2013.01.043

    Examples
    --------
    >>> TVFKDK.order
    2
    """

    order: ClassVar[int] = 2

    def init(
        self, model: AbstractModel[SPHState], s: SPHState, t0: ScalarLike, dt: ScalarLike, params: Params
    ) -> TVFState:
        """Return the accelerations ``forces(s, v, v)`` at the initial state.

        Parameters
        ----------
        model : AbstractModel
            A ``TransportVelocitySPH``.
        s : SPHState
            Initial state.
        t0, dt : ScalarLike
            Initial time and time step (unused).
        params : PyTree
            Parameters (unused).

        Returns
        -------
        TVFState
            ``(a, a_bg)`` at ``s`` with ``v~ = v``.

        Raises
        ------
        TypeError
            If ``model`` is not a ``TransportVelocitySPH``.
        """
        tvf = _check_tvf(model)
        v = s.particles.velocities
        _, a, a_bg = tvf.forces(s, v, v)
        return TVFState(a=a, a_bg=a_bg)

    def step(
        self, model: AbstractModel[SPHState], s: SPHState, ss: TVFState, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[SPHState, TVFState]:
        """Advance one transport-velocity kick-drift-kick step from ``t`` to ``t + dt``.

        Parameters
        ----------
        model : AbstractModel
            A ``TransportVelocitySPH``.
        s : SPHState
            State at ``t``.
        ss : TVFState
            Accelerations at ``s``.
        t, dt : ScalarLike
            Current time (unused) and time step (may be traced).
        params : PyTree
            Parameters (unused).

        Returns
        -------
        tuple of (SPHState, TVFState)
            The state at ``t + dt`` (summation density) and its accelerations.

        Raises
        ------
        TypeError
            If ``model`` is not a ``TransportVelocitySPH``.
        """
        tvf = _check_tvf(model)
        p = s.particles
        v_half = p.velocities + 0.5 * dt * ss.a
        v_tilde = v_half + 0.5 * dt * ss.a_bg
        x_new = p.positions + dt * v_tilde
        mid = tvf.merge_state(x_new, v_half, s.rho, s)
        rho, a, a_bg, overflow = tvf._forces(mid, v_half, v_tilde)
        s_new = tvf.merge_state(x_new, v_half + 0.5 * dt * a, rho, s)
        flags = eqx.tree_at(lambda q: q.nl_overflow, s_new, overflow)
        return tvf.merge_flags(s_new, flags), TVFState(a=a, a_bg=a_bg)


# --------------------------------------------------------------------------------------------
# registry row (contract section 4)
# --------------------------------------------------------------------------------------------

_ROW_N = 16
_ROW_STEPS = 20


def make_tvf(**kw: Any) -> TransportVelocitySPH:
    """Build the ``sph.tvf.wendland2.kdk`` row model (section 4); keywords override the row values.

    Parameters
    ----------
    **kw
        ``TransportVelocitySPH`` fields. Defaults: Wendland C2 (2D), ``TaitEOS(rho0 = 1, c0 = 10)``, ``spec = None``
        (dense pairs), ``h = 3 / 16``, ``cap = 256``, ``background_pressure = rho0 c0^2 = 100``, ``nu = 0.01``,
        ``eta = 0``, unit box, ``ops_pair = 160``.

    Returns
    -------
    TransportVelocitySPH
        The model.

    Raises
    ------
    ValueError
        From ``TransportVelocitySPH``.
    """
    eos = TaitEOS(rho0=1.0, c0=10.0)
    base: dict[str, Any] = {
        "kernel": WendlandC2(ndim=2),
        "eos": eos,
        "spec": None,
        "h": 3.0 / _ROW_N,
        "cap": _ROW_N * _ROW_N,
        "background_pressure": eos.rho0 * eos.c0**2,
        "nu": 0.01,
        "eta": 0.0,
        "box": (1.0, 1.0),
        "ops_pair": 160,
    }
    return TransportVelocitySPH(**{**base, **kw})


def tvf_smoke_objective(
    model: TransportVelocitySPH, dt: float, n_steps: int, *, checkpoint_inner: bool = True
) -> Callable[[SPHState], Scalar]:
    """Return ``J(s0) = sph_objective(s(T))`` through ``integrate`` with ``TVFKDK`` (4 snapshots where possible).

    Parameters
    ----------
    model : TransportVelocitySPH
        Model.
    dt : float
        Time step (``> 0``).
    n_steps : int
        Number of steps (``>= 1``).
    checkpoint_inner : bool, default True
        Rematerialise the inner steps in reverse mode.

    Returns
    -------
    callable
        ``J``, the mean ``|v|^2`` of the fluid slots of the final state.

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

    def objective(s0: SPHState) -> Scalar:
        s, _ = integrate(
            model,
            TVFKDK(),
            s0,
            t0=0.0,
            dt=dt,
            n_snapshots=n_snapshots,
            recorder=recorder,
            params={},
            checkpoint_inner=checkpoint_inner,
        )
        return sph_objective(s)

    return objective


def tvf_smoke_case() -> Case:
    """Smoke case of ``sph.tvf.wendland2.kdk`` (section 4).

    Returns
    -------
    Case
        ``make_tvf()`` on the unperturbed 16 x 16 Taylor-Green lattice plus the mean flow ``(0.5, 0.2)``
        (``P(0) = (0.5, 0.2)``, so the conservation claim is not vacuous), ``TVFKDK``,
        ``dt = min(0.25 h / (c0 + 1), 0.125 h^2 / nu)``, 20 steps, ``params = {}``, the checkpointed objective.
    """
    model = make_tvf()
    s_tg, _ = taylor_green_state(_ROW_N, h_ratio=3.0)
    v = s_tg.particles.velocities + jnp.asarray([0.5, 0.2], s_tg.particles.velocities.dtype)
    s0 = eqx.tree_at(lambda q: q.particles.velocities, s_tg, v)
    dt = min(0.25 * model.h / (model.eos.c0 + 1.0), 0.125 * model.h**2 / model.nu)
    return Case(model, TVFKDK(), s0, {}, dt, _ROW_STEPS, tvf_smoke_objective(model, dt, _ROW_STEPS))


TVF_ROW: SolverEntry = SolverEntry(metadata=TransportVelocitySPH.metadata, factory=make_tvf, smoke_case=tvf_smoke_case)
