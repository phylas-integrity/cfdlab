"""Registry rows of the five Phase 07 DG models: factories, smoke cases, objectives and ``DG_ROWS``.

Discretization
    Factories build the row models of ``cfdlab.dg.models`` on periodic unit meshes (``DGMesh1D`` on ``[0, 1)``,
    ``DGTriangleMesh`` on ``[0, 1)^2``). Smoke cases interpolate the initial data at the DG nodes and use
    ``SSPRK3`` (advection rows) or ``LimitedSSPRK3`` (TVB rows) with the fixed steps of contract
    docs/design/phase-07.md section 4.
Design order
    Not applicable (builders); the models inherit the order of their operator and SSPRK3.
AD modes
    The smoke ``objective`` is ``u0 -> mean(u(T)^2)`` through ``cfdlab.time.integrate`` with 4 snapshots of
    ``n_steps / 4`` steps and ``checkpoint_inner=True``; ``unrolled_objective`` is the same with
    ``checkpoint_inner=False``. No mode check here: AD tests reach the case through
    ``cfdlab.registry.admodes.require_ad_mode``.
Invariants
    Claims (section 4): ``conservation`` on all five rows (exact totals of the smoke data 0.5, 0.5, 1,
    ``(1, 0.5, 2.6275)``, 0.5), ``entropy`` on the two upwind advection rows. The limited smoke data are smooth
    with ``M = 0.2 (2 pi)^2 >= sup|u''|``, so the limiter stays inactive.
Limitations
    The smoke cases test properties, not accuracy; they run on CPU in float64 in a few seconds each.

References
----------
- J. S. Hesthaven, T. Warburton, Nodal Discontinuous Galerkin Methods, Springer, 2008,
  doi:10.1007/978-0-387-72067-8.
- C.-W. Shu, S. Osher, J. Comput. Phys. 77 (1988) 439-471, doi:10.1016/0021-9991(88)90177-5.
"""

import math
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
from jaxtyping import Array, Float, Scalar

from cfdlab.core.interfaces import (
    AbstractModel,
    AbstractTimeStepper,
    Case,
    Params,
    PyTree,
    SnapshotRecorder,
    SolverEntry,
)
from cfdlab.dg.fluxes import CentralFlux
from cfdlab.dg.limiters import TVBLimiter
from cfdlab.dg.mesh1d import DGMesh1D
from cfdlab.dg.mesh2d import DGTriangleMesh
from cfdlab.dg.models import (
    DGAdvectionCentral1D,
    DGAdvectionUpwind1D,
    DGAdvectionUpwind2D,
    DGBurgersRusanovTVB1D,
    DGEulerHLLCTVB1D,
)
from cfdlab.dg.operators import DGAdvectionOperator2D, DGOperator1D
from cfdlab.dg.stepping import LimitedSSPRK3
from cfdlab.fv.laws import Burgers, Euler1D, LinearAdvection
from cfdlab.fv.riemann.fluxes import HLLC, Rusanov
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3

__all__ = [
    "DG_ROWS",
    "SMOKE_TVB_M",
    "advection_central1d_smoke_case",
    "advection_upwind1d_smoke_case",
    "advection_upwind2d_smoke_case",
    "burgers_tvb1d_smoke_case",
    "dg_objective",
    "euler_tvb1d_smoke_case",
    "make_advection_central1d",
    "make_advection_upwind1d",
    "make_advection_upwind2d",
    "make_burgers_tvb1d",
    "make_euler_tvb1d",
    "unrolled_objective",
]

TAU = 2.0 * math.pi
SMOKE_TVB_M: float = 0.2 * TAU**2
"""TVB constant of the limited rows, ``0.2 (2 pi)^2 = sup|u''|`` of their smoke data (section 3.15)."""


def make_advection_upwind1d(*, elements: int = 8, order: int = 3, a: float | int = 1.0) -> DGAdvectionUpwind1D:
    """Build ``DGAdvectionUpwind1D`` on ``elements`` periodic elements of ``[0, 1)``.

    Parameters
    ----------
    elements, order : int, optional
        ``K`` and ``p`` (defaults: the smoke configuration 8 and 3).
    a : float or int, optional
        Advection speed (stored as float).

    Returns
    -------
    DGAdvectionUpwind1D
        Model with ``LinearAdvection(a)`` and ``Rusanov`` (the upwind flux ``S = |a|``).

    Raises
    ------
    ValueError
        From the mesh or law (``elements < 2``, ``order < 1``, ``a == 0``).
    """
    return DGAdvectionUpwind1D(
        operator=DGOperator1D(DGMesh1D(elements, order, 0.0, 1.0), LinearAdvection(a), Rusanov())
    )


def make_advection_central1d(*, elements: int = 8, order: int = 3, a: float | int = 1.0) -> DGAdvectionCentral1D:
    """Build ``DGAdvectionCentral1D`` on ``elements`` periodic elements of ``[0, 1)``.

    Parameters
    ----------
    elements, order : int, optional
        ``K`` and ``p`` (defaults 8 and 3).
    a : float or int, optional
        Advection speed.

    Returns
    -------
    DGAdvectionCentral1D
        Model with ``LinearAdvection(a)`` and ``CentralFlux``.

    Raises
    ------
    ValueError
        From the mesh or law.
    """
    mesh = DGMesh1D(elements, order, 0.0, 1.0)
    return DGAdvectionCentral1D(operator=DGOperator1D(mesh, LinearAdvection(a), CentralFlux()))


def make_burgers_tvb1d(*, elements: int = 8, order: int = 2, M: float | int = SMOKE_TVB_M) -> DGBurgersRusanovTVB1D:
    """Build ``DGBurgersRusanovTVB1D`` on ``elements`` periodic elements of ``[0, 1)``.

    Parameters
    ----------
    elements, order : int, optional
        ``K`` and ``p`` (defaults 8 and 2).
    M : float or int, optional
        TVB constant (default ``0.2 (2 pi)^2``).

    Returns
    -------
    DGBurgersRusanovTVB1D
        Model with ``Burgers``, ``Rusanov`` and ``TVBLimiter(M)``.

    Raises
    ------
    ValueError
        From the mesh or limiter (``M < 0``).
    """
    mesh = DGMesh1D(elements, order, 0.0, 1.0)
    return DGBurgersRusanovTVB1D(operator=DGOperator1D(mesh, Burgers(), Rusanov()), limiter=TVBLimiter(M))


def make_euler_tvb1d(
    *, elements: int = 4, order: int = 2, gamma: float | int = 1.4, M: float | int = SMOKE_TVB_M
) -> DGEulerHLLCTVB1D:
    """Build ``DGEulerHLLCTVB1D`` on ``elements`` periodic elements of ``[0, 1)``.

    Parameters
    ----------
    elements, order : int, optional
        ``K`` and ``p`` (defaults 4 and 2).
    gamma : float or int, optional
        Ratio of specific heats (default 1.4).
    M : float or int, optional
        TVB constant (default ``0.2 (2 pi)^2``).

    Returns
    -------
    DGEulerHLLCTVB1D
        Model with ``Euler1D(gamma)``, ``HLLC`` and ``TVBLimiter(M)``.

    Raises
    ------
    ValueError
        From the mesh, law or limiter.
    """
    mesh = DGMesh1D(elements, order, 0.0, 1.0)
    return DGEulerHLLCTVB1D(operator=DGOperator1D(mesh, Euler1D(gamma), HLLC()), limiter=TVBLimiter(M))


def make_advection_upwind2d(
    *,
    shape: tuple[int, int] = (4, 4),
    order: int = 2,
    beta: tuple[float | int, float | int] = (1.0, 0.5),
) -> DGAdvectionUpwind2D:
    """Build ``DGAdvectionUpwind2D`` on the periodic Freudenthal triangulation of ``[0, 1)^2``.

    Parameters
    ----------
    shape : tuple of int, optional
        Boxes per axis (default ``(4, 4)``, 32 triangles).
    order : int, optional
        Polynomial order (default 2).
    beta : tuple of float or int, optional
        Constant velocity (default ``(1, 0.5)``).

    Returns
    -------
    DGAdvectionUpwind2D
        Model with ``DGAdvectionOperator2D(mesh, beta, theta=1)``.

    Raises
    ------
    ValueError
        From the mesh.
    """
    mesh = DGTriangleMesh(shape, order, (0.0, 0.0), (1.0, 1.0))
    return DGAdvectionUpwind2D(operator=DGAdvectionOperator2D(mesh, beta, 1.0))


def dg_objective(
    model: AbstractModel[Any],
    stepper: AbstractTimeStepper[Any, Any],
    dt: float,
    n_steps: int,
    params: Params,
    *,
    checkpoint_inner: bool,
) -> Callable[[PyTree], Scalar]:
    """Return the quantity of interest ``J(u0) = mean(u(T)^2)`` over all nodes and components.

    Parameters
    ----------
    model : AbstractModel
        DG model.
    stepper : AbstractTimeStepper
        Time integrator.
    dt : float
        Fixed time step.
    n_steps : int
        Number of steps; ``T = n_steps dt``.
    params : PyTree
        Parameters passed to the model.
    checkpoint_inner : bool
        Rematerialize the inner steps in reverse mode (``vjp_checkpointed``) if true, unrolled otherwise.

    Returns
    -------
    callable
        ``J``, a scalar function of the nodal initial state.

    Raises
    ------
    ValueError
        If ``n_steps < 1`` or ``dt <= 0``.

    Notes
    -----
    ``integrate`` with ``n_snapshots = gcd(n_steps, 4)`` outer iterations of ``n_steps / n_snapshots`` steps (4 of
    ``n_steps / 4`` for every smoke case, contract section 6).

    References
    ----------
    - Griewank, A. and Walther, A. (2000). Algorithm 799: Revolve. ACM TOMS 26, 19-45. doi:10.1145/347837.347846
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    if not dt > 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    n_snapshots = math.gcd(int(n_steps), 4)
    recorder = SnapshotRecorder((), int(n_steps) // n_snapshots)

    def objective(u0: PyTree) -> Scalar:
        s, _ = integrate(
            model,
            stepper,
            u0,
            t0=0.0,
            dt=dt,
            n_snapshots=n_snapshots,
            recorder=recorder,
            params=params,
            checkpoint_inner=checkpoint_inner,
        )
        return jnp.mean(s**2)

    return objective


def unrolled_objective(case: Case) -> Callable[[PyTree], Scalar]:
    """Return ``dg_objective`` of ``case`` without checkpointing (the ``vjp_unrolled`` objective).

    Parameters
    ----------
    case : Case
        A DG smoke case.

    Returns
    -------
    callable
        The quantity of interest of ``case.objective`` with ``checkpoint_inner=False``.
    """
    return dg_objective(case.model, case.stepper, case.dt, case.n_steps, case.params, checkpoint_inner=False)


def _nodes1d(model: DGAdvectionUpwind1D | DGAdvectionCentral1D | DGBurgersRusanovTVB1D | DGEulerHLLCTVB1D) -> Array:
    return model.operator.mesh.coordinates("dof")[..., 0]


def _case(
    model: AbstractModel[Any], stepper: AbstractTimeStepper[Any, Any], u0: Float[Array, "..."], dt: float, n: int
) -> Case:
    params: dict[str, Any] = {}
    objective = dg_objective(model, stepper, dt, n, params, checkpoint_inner=True)
    return Case(model, stepper, u0, params, dt, n, objective)


def advection_upwind1d_smoke_case() -> Case:
    """Return the smoke case of ``dg1d.advection.upwind.p3.ssprk3`` (section 4).

    Returns
    -------
    Case
        ``a = 1``, p = 3, K = 8, ``u0 = 0.5 + sin 2 pi x + 0.3 cos(4 pi x + 0.7)`` at the nodes, ``SSPRK3``,
        ``dt = 0.012``, 32 steps, ``params = {}``, the checkpointed objective.
    """
    model = make_advection_upwind1d()
    x = _nodes1d(model)
    u0 = (0.5 + jnp.sin(TAU * x) + 0.3 * jnp.cos(2 * TAU * x + 0.7))[..., None]
    return _case(model, SSPRK3(), u0, 0.012, 32)


def advection_central1d_smoke_case() -> Case:
    """Return the smoke case of ``dg1d.advection.central.p3.ssprk3`` (section 4).

    Returns
    -------
    Case
        As the upwind case with ``CentralFlux`` and ``dt = 0.006``, 32 steps.
    """
    model = make_advection_central1d()
    x = _nodes1d(model)
    u0 = (0.5 + jnp.sin(TAU * x) + 0.3 * jnp.cos(2 * TAU * x + 0.7))[..., None]
    return _case(model, SSPRK3(), u0, 0.006, 32)


def burgers_tvb1d_smoke_case() -> Case:
    """Return the smoke case of ``dg1d.burgers.rusanov.tvb.p2.ssprk3`` (section 4).

    Returns
    -------
    Case
        p = 2, K = 8, ``u0 = 1 + 0.2 sin 2 pi x``, ``M = 0.2 (2 pi)^2``, ``LimitedSSPRK3``, ``dt = 0.015``, 32 steps.
    """
    model = make_burgers_tvb1d()
    x = _nodes1d(model)
    return _case(model, LimitedSSPRK3(), (1.0 + 0.2 * jnp.sin(TAU * x))[..., None], 0.015, 32)


def euler_tvb1d_smoke_case() -> Case:
    """Return the smoke case of ``dg1d.euler.hllc.tvb.p2.ssprk3`` (section 4).

    Returns
    -------
    Case
        ``gamma = 1.4``, p = 2, K = 4, ``rho = 1 + 0.2 sin 2 pi x``, ``v = 0.5 + 0.1 cos 2 pi x``,
        ``p = 1 + 0.1 sin(2 pi x + 0.3)`` (conservative variables at the nodes), ``M = 0.2 (2 pi)^2``,
        ``LimitedSSPRK3``, ``dt = 0.016``, 8 steps.
    """
    model = make_euler_tvb1d()
    x = _nodes1d(model)
    rho = 1.0 + 0.2 * jnp.sin(TAU * x)
    v = 0.5 + 0.1 * jnp.cos(TAU * x)
    p = 1.0 + 0.1 * jnp.sin(TAU * x + 0.3)
    u0 = model.operator.law.from_primitive(jnp.stack([rho, v, p], axis=-1))
    return _case(model, LimitedSSPRK3(), u0, 0.016, 8)


def advection_upwind2d_smoke_case() -> Case:
    """Return the smoke case of ``dg2d.advection.upwind.p2.ssprk3`` (section 4).

    Returns
    -------
    Case
        ``beta = (1, 0.5)``, p = 2, 4 x 4 boxes (32 triangles),
        ``u0 = 0.5 + sin 2 pi x cos 2 pi y + 0.3 sin(2 pi (x + 2y) + 0.4)``, ``SSPRK3``, ``dt = 0.01``, 16 steps.
    """
    model = make_advection_upwind2d()
    xy = model.operator.mesh.coordinates("dof")
    x, y = xy[..., 0], xy[..., 1]
    u0 = 0.5 + jnp.sin(TAU * x) * jnp.cos(TAU * y) + 0.3 * jnp.sin(TAU * (x + 2 * y) + 0.4)
    return _case(model, SSPRK3(), u0[..., None], 0.01, 16)


DG_ROWS: tuple[SolverEntry, ...] = (
    SolverEntry(DGAdvectionUpwind1D.metadata, make_advection_upwind1d, advection_upwind1d_smoke_case),
    SolverEntry(DGAdvectionCentral1D.metadata, make_advection_central1d, advection_central1d_smoke_case),
    SolverEntry(DGBurgersRusanovTVB1D.metadata, make_burgers_tvb1d, burgers_tvb1d_smoke_case),
    SolverEntry(DGEulerHLLCTVB1D.metadata, make_euler_tvb1d, euler_tvb1d_smoke_case),
    SolverEntry(DGAdvectionUpwind2D.metadata, make_advection_upwind2d, advection_upwind2d_smoke_case),
)
"""The five Phase 07 DG registry rows in section 4 order (identity rule: ``metadata is ModelClass.metadata``)."""
