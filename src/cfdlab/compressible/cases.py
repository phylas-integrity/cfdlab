"""Case builders for the registered compressible models: factory, smoke case, fixed-step case, objectives, rows.

Discretization
    ``make_model`` assembles a ``FiniteVolumeND`` from a row's ``CompressibleComponents``: ``EulerSweep2D`` or
    ``EulerSweep3D`` of an ``IdealGas``, ``MUSCL(VanLeer())``, ``HLLC()``, a ``UniformGrid`` or ``StretchedGrid``
    with halo 2, a ``CompressibleBC``, and from the components a ``ViscousFlux`` (NS rows) and a
    ``ZhangShuLimiter(1e-13)`` (positivity row). Cases use ``SSPRK3`` with a step fixed a priori from the initial
    state (contract section 2.2): ``dt = cfl / max_cells(sum_d (|v_d| + c)/dx_d + 2 nu_eff sum_d dx_d^-2)``,
    ``n_steps = ceil(T / dt)``, ``dt = T / n_steps``.

Design order
    Not applicable (builders); the models inherit ``space_order = 2`` and SSPRK3's ``time_order = 3``.

AD modes
    ``compressible_objective`` is ``u0 -> (1/N) sum_i w_i rho_i(T)^2``, ``w_i = 1 + i/N`` over the flattened
    cell index, through ``cfdlab.time.integrate``: ``checkpoint_inner=True`` in ``smoke_case`` and
    ``fixed_dt_case``, ``False`` in ``unrolled_objective``. No mode check here: AD tests reach the case through
    ``cfdlab.registry.admodes.require_ad_mode`` (contract section 11).

Invariants
    The smoke data (section 9.3) are generic: smooth, periodic, no symmetry of the grid group maps them to
    themselves (so ``rotation_reflection`` is not vacuous), nonzero mean momenta (every total is nonzero), so the
    ``conservation``, ``translation``, ``free_stream``, ``rotation_reflection`` and ``positivity`` checks run on
    them unchanged.

Limitations
    Smoke cell averages are point values at the cell centres (the smoke case tests properties, not accuracy).
    The smoke case is exactly one step (section 14.2). The objective's rollout uses ``gcd(n_steps, 4)``
    snapshots.

References
----------
- Shu, C.-W. and Osher, S. (1988). Efficient implementation of essentially non-oscillatory shock-capturing
  schemes. J. Comput. Phys. 77, 439-471. doi:10.1016/0021-9991(88)90177-5
- Toro, E. F. (2009). Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed. doi:10.1007/b79761
- Griewank, A. and Walther, A. (2000). Algorithm 799: Revolve. ACM TOMS 26, 19-45. doi:10.1145/347837.347846
"""

import functools
import math
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
from jaxtyping import Array, Float, Scalar

from cfdlab.bc.ghost import Periodic
from cfdlab.compressible.bc import CompressibleBC, GasSideRule
from cfdlab.compressible.eos import IdealGas, primitive_to_conserved
from cfdlab.compressible.laws import EulerSweep2D, EulerSweep3D
from cfdlab.compressible.models import COMPRESSIBLE_MODELS, AbstractCompressibleModel
from cfdlab.compressible.positivity import ZhangShuLimiter
from cfdlab.compressible.semidiscrete import FiniteVolumeND
from cfdlab.compressible.viscous import ViscousFlux
from cfdlab.core.interfaces import AbstractTimeStepper, Case, Params, PyTree, SnapshotRecorder, SolverEntry
from cfdlab.fv.reconstruction.limiters import VanLeer
from cfdlab.fv.reconstruction.muscl import MUSCL
from cfdlab.fv.riemann.fluxes import HLLC
from cfdlab.grids.stretched import StretchedGrid, StretchMap
from cfdlab.grids.uniform import UniformGrid
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3

__all__ = [
    "COMPRESSIBLE_ROWS",
    "HALO",
    "SMOKE_CFL",
    "SMOKE_GAMMA",
    "SMOKE_GAS_CONSTANT",
    "SMOKE_MU",
    "SMOKE_PRANDTL",
    "ZS_EPS",
    "compressible_objective",
    "fixed_dt_case",
    "make_model",
    "smoke_case",
    "unrolled_objective",
]

HALO = 2
ZS_EPS = 1e-13
SMOKE_GAMMA = 1.4
SMOKE_GAS_CONSTANT = 1.0
SMOKE_CFL = 0.4
SMOKE_MU = 0.01
SMOKE_PRANDTL = 0.72


def make_model(
    cls: type[AbstractCompressibleModel],
    *,
    shape: tuple[int, ...],
    lower: tuple[float, ...],
    upper: tuple[float, ...],
    rules: tuple[tuple[GasSideRule, GasSideRule], ...],
    maps: tuple[StretchMap, ...] | None = None,
    betas: tuple[float, ...] | None = None,
    gamma: float,
    gas_constant: float,
    mu: float = 0.0,
    prandtl: float = 0.72,
) -> AbstractCompressibleModel:
    """Build the row ``cls`` (the registry factory is ``functools.partial(make_model, cls)``).

    Parameters
    ----------
    cls : type
        One of ``COMPRESSIBLE_MODELS``.
    shape, lower, upper : tuple
        Cell counts and domain bounds per axis.
    rules : tuple of (rule, rule)
        ``CompressibleBC`` side rules, one ``(low, high)`` pair per axis.
    maps : tuple of str or None
        ``None`` for a ``UniformGrid``; else the ``StretchedGrid`` maps per axis.
    betas : tuple of float or None
        Stretching parameters of a ``StretchedGrid`` (``None``: 0 on every axis).
    gamma, gas_constant : float
        ``IdealGas`` parameters.
    mu, prandtl : float
        Dynamic viscosity and Prandtl number (NS rows; Euler rows need ``mu == 0``).

    Returns
    -------
    AbstractCompressibleModel
        ``cls(scheme=FiniteVolumeND(...))`` with halo 2, ``MUSCL(VanLeer())`` and ``HLLC()``.

    Raises
    ------
    ValueError
        If any ``n_d < 2 g`` (``g = 2``); if ``mu > 0`` for an Euler row or ``mu <= 0`` for an NS row; and the
        component rules of ``IdealGas``, ``CompressibleBC``, ``ViscousFlux`` and ``FiniteVolumeND``.

    Notes
    -----
    The law is chosen by ``cls.components.ndim``; ``ViscousFlux(eos, mu, prandtl)`` is added if
    ``components.viscous`` and ``ZhangShuLimiter(1e-13)`` if ``components.positivity``.

    References
    ----------
    - Toro (2009), chapters 10 and 16. doi:10.1007/b79761
    """
    c = cls.components
    if any(n < 2 * HALO for n in shape):
        raise ValueError(f"every n_d must be >= 2 g = {2 * HALO}, got shape={shape}")
    if c.viscous and not mu > 0.0:
        raise ValueError(f"{cls.__name__} is a Navier-Stokes row and needs mu > 0, got mu={mu}")
    if not c.viscous and mu != 0.0:
        raise ValueError(f"{cls.__name__} is an Euler row and needs mu == 0, got mu={mu}")
    eos = IdealGas(gamma, gas_constant)
    law = EulerSweep2D(eos=eos) if c.ndim == 2 else EulerSweep3D(eos=eos)
    if maps is None:
        grid: UniformGrid | StretchedGrid = UniformGrid(shape, lower, upper, halo=HALO)
    else:
        grid = StretchedGrid(shape, lower, upper, maps, betas if betas is not None else (0.0,) * len(shape), HALO)
    scheme = FiniteVolumeND(
        law=law,
        reconstruction=MUSCL(VanLeer()),
        flux=HLLC(),
        grid=grid,
        bc=CompressibleBC(rules=rules, eos=eos),
        variables=c.variables,
        viscous=ViscousFlux(eos, mu, prandtl) if c.viscous else None,
        positivity=ZhangShuLimiter(ZS_EPS) if c.positivity else None,
    )
    return cls(scheme=scheme)


def compressible_objective(
    model: AbstractCompressibleModel,
    stepper: AbstractTimeStepper[Any, Any],
    dt: float,
    n_steps: int,
    params: Params,
    *,
    checkpoint_inner: bool,
) -> Callable[[PyTree], Scalar]:
    """Return the quantity of interest ``J(u0) = (1/N) sum_i w_i rho_i(T)^2``, ``w_i = 1 + i/N``.

    Parameters
    ----------
    model : AbstractCompressibleModel
        Compressible model.
    stepper : AbstractTimeStepper
        Time integrator.
    dt : float
        Fixed time step.
    n_steps : int
        Number of steps; ``T = n_steps dt``.
    params : PyTree
        Parameters passed to the model.
    checkpoint_inner : bool
        Two-level checkpointing in reverse mode (``vjp_checkpointed``) if true, unrolled otherwise.

    Returns
    -------
    callable
        ``J``, a scalar function of the initial cell averages.

    Raises
    ------
    ValueError
        If ``n_steps < 1`` or ``dt <= 0``.

    Notes
    -----
    ``i`` is the flattened (C-order) cell index and ``N`` the number of cells. The rollout is ``integrate`` with
    ``n_snapshots = gcd(n_steps, 4)`` outer iterations of ``n_steps / n_snapshots`` steps.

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
        rho = s[..., 0].reshape(-1)
        n = rho.shape[0]
        w = 1.0 + jnp.arange(n, dtype=rho.dtype) / n
        return jnp.sum(w * rho**2) / n

    return objective


def unrolled_objective(case: Case) -> Callable[[PyTree], Scalar]:
    """Return ``compressible_objective`` of ``case`` without checkpointing (the ``vjp_unrolled`` objective).

    Parameters
    ----------
    case : Case
        A case built by ``smoke_case`` or ``fixed_dt_case``.

    Returns
    -------
    callable
        The same quantity of interest as ``case.objective`` with ``checkpoint_inner=False``.

    Raises
    ------
    ValueError
        If ``case.model`` is not an ``AbstractCompressibleModel``.

    Notes
    -----
    ``compressible_objective(case.model, case.stepper, case.dt, case.n_steps, case.params,
    checkpoint_inner=False)``; the two objectives differ only in the checkpoint flag.

    References
    ----------
    - Griewank and Walther (2000). doi:10.1145/347837.347846
    """
    if not isinstance(case.model, AbstractCompressibleModel):
        raise ValueError(f"unrolled_objective needs an AbstractCompressibleModel case, got {type(case.model).__name__}")
    return compressible_objective(case.model, case.stepper, case.dt, case.n_steps, case.params, checkpoint_inner=False)


def fixed_dt_case(
    model: AbstractCompressibleModel, state0: Float[Array, "*n ncomp"], *, t_end: float, cfl: float
) -> Case:
    """Return an SSPRK3 case to ``t_end`` with the a-priori step rule of contract section 2.2.

    Parameters
    ----------
    model : AbstractCompressibleModel
        Compressible model.
    state0 : Array
        Initial cell averages ``(n_0, ..., n_{D-1}, D + 2)``.
    t_end : float
        Final time ``T > 0``.
    cfl : float
        Courant number in ``(0, 1]``.

    Returns
    -------
    Case
        ``Case(model, SSPRK3(), state0, {}, dt, n_steps, objective)`` with the checkpointed objective.

    Raises
    ------
    ValueError
        If ``t_end <= 0`` or ``cfl`` is outside ``(0, 1]``.

    Notes
    -----
    ``dt_0 = cfl max_stable_dt(state0)``, ``n_steps = ceil(T / dt_0)``, ``dt = T / n_steps`` (a Python float).

    References
    ----------
    - Shu and Osher (1988). doi:10.1016/0021-9991(88)90177-5
    """
    if not t_end > 0.0:
        raise ValueError(f"t_end must be > 0, got {t_end}")
    if not 0.0 < cfl <= 1.0:
        raise ValueError(f"cfl must be in (0, 1], got {cfl}")
    params: dict[str, Any] = {}
    dt0 = cfl * float(model.max_stable_dt(state0, params))
    n_steps = math.ceil(t_end / dt0)
    dt = float(t_end / n_steps)
    stepper = SSPRK3()
    objective = compressible_objective(model, stepper, dt, n_steps, params, checkpoint_inner=True)
    return Case(model, stepper, state0, params, dt, n_steps, objective)


def _smoke_state(model: AbstractCompressibleModel) -> Float[Array, "*n ncomp"]:
    """Section 9.3 generic data, point values at the cell centres, converted with ``primitive_to_conserved``."""
    grid = model.scheme.grid
    x = grid.coordinates("cell")
    dim = grid.ndim
    tau = 2.0 * jnp.pi
    x0, xl = x[..., 0], x[..., dim - 1]
    rho = 1.0 + 0.2 * jnp.sin(tau * x0 + 0.3) + 0.1 * jnp.cos(tau * (xl + 2.0 * x0) + 1.1)
    vs = [0.4 + 0.15 * jnp.sin(tau * (x[..., d] + 2.0 * x[..., (d + 1) % dim]) + 0.7 * d + 0.2) for d in range(dim)]
    p = 1.0 + 0.1 * jnp.cos(tau * (x0 - xl) + 2.0) + 0.05 * jnp.sin(2.0 * tau * x[..., dim // 2])
    return primitive_to_conserved(model.scheme.law.eos, jnp.stack([rho, *vs, p], axis=-1))


def smoke_case(cls: type[AbstractCompressibleModel]) -> Case:
    """Return the one-step smoke case of row ``cls`` (contract sections 9.3 and 14.2).

    Parameters
    ----------
    cls : type
        One of ``COMPRESSIBLE_MODELS``.

    Returns
    -------
    Case
        One SSPRK3 step on the periodic unit square ``(16, 16)`` (2D) or unit cube ``(4, 4, 4)`` (3D), ``gamma =
        1.4``, ``R = 1``, ``mu = 0.01`` and ``Pr = 0.72`` for NS rows, ``dt = 0.4 max_stable_dt(state0)``.

    Notes
    -----
    Point values at ``x_d = (i_d + 1/2)/n_d`` of ``rho = 1 + 0.2 sin(2 pi x_0 + 0.3) + 0.1 cos(2 pi (x_{D-1} +
    2 x_0) + 1.1)``, ``v_d = 0.4 + 0.15 sin(2 pi (x_d + 2 x_{(d+1) mod D}) + 0.7 d + 0.2)``, ``p = 1 + 0.1
    cos(2 pi (x_0 - x_{D-1}) + 2) + 0.05 sin(4 pi x_{D // 2})``. Objective: ``compressible_objective`` with one
    step and ``checkpoint_inner=True``.

    References
    ----------
    - Shu and Osher (1988). doi:10.1016/0021-9991(88)90177-5
    """
    dim = cls.components.ndim
    model = make_model(
        cls,
        shape=(16, 16) if dim == 2 else (4, 4, 4),
        lower=(0.0,) * dim,
        upper=(1.0,) * dim,
        rules=tuple((Periodic(), Periodic()) for _ in range(dim)),
        gamma=SMOKE_GAMMA,
        gas_constant=SMOKE_GAS_CONSTANT,
        mu=SMOKE_MU if cls.components.viscous else 0.0,
        prandtl=SMOKE_PRANDTL,
    )
    params: dict[str, Any] = {}
    state0 = _smoke_state(model)
    dt = float(SMOKE_CFL * model.max_stable_dt(state0, params))
    stepper = SSPRK3()
    objective = compressible_objective(model, stepper, dt, 1, params, checkpoint_inner=True)
    return Case(model, stepper, state0, params, dt, 1, objective)


COMPRESSIBLE_ROWS: tuple[SolverEntry, ...] = tuple(
    SolverEntry(
        metadata=C.metadata,
        factory=functools.partial(make_model, C),
        smoke_case=functools.partial(smoke_case, C),
    )
    for C in COMPRESSIBLE_MODELS
)
