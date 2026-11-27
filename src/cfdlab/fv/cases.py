"""Case builders for the registered 1D finite-volume models: factory, smoke case, Riemann case, objectives.

Discretization
    ``make_model`` assembles a ``FiniteVolume1D`` from a row's ``RowComponents`` on a uniform 1D grid with a
    ``GhostBC`` of closure order 2 (``Periodic`` or ``Extrapolate`` sides). Cases use ``SSPRK3`` with a fixed
    step chosen a priori from the initial state: ``dt = cfl h / max_i max_k |lambda_k(u_i)|``.

Design order
    Not applicable (builders); the models inherit the order of their reconstruction and SSPRK3.

AD modes
    ``fv_objective`` is ``u0 -> (1/n) sum_i w_i u_i(T)[0]^2``, ``w_i = 1 + i/n``, through
    ``cfdlab.time.integrate``: ``checkpoint_inner=True`` for ``vjp_checkpointed`` (``smoke_case``),
    ``False`` for ``vjp_unrolled`` (``unrolled_objective``). No mode check here: AD tests reach the case
    through ``cfdlab.registry.admodes.require_ad_mode`` (contract section 8).

Invariants
    The smoke data are generic (no cell on a limiter or flux switch), smooth and periodic, so the
    ``conservation``, ``translation``, ``positivity`` and ``entropy`` checks run on them unchanged.

Limitations
    Smoke cell averages are point values at the cell centers (the smoke case tests properties, not
    accuracy). Riemann cases use exact cell averages of the piecewise-constant data. The objective's
    rollout uses ``gcd(n_steps, 4)`` snapshots (4 for the smoke case).

References
----------
- Shu, C.-W. and Osher, S. (1988). J. Comput. Phys. 77, 439-471. doi:10.1016/0021-9991(88)90177-5
- Toro, E. F. (2009). Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed.
  doi:10.1007/b79761
"""

import math
from collections.abc import Callable
from typing import Any, Literal

import jax.numpy as jnp
from jaxtyping import Array, Float, Scalar

from cfdlab.bc.ghost import Extrapolate, GhostBC, Periodic
from cfdlab.core.interfaces import AbstractTimeStepper, Case, Params, PyTree, SnapshotRecorder
from cfdlab.fv.laws import AbstractConservationLaw, Burgers, Euler1D, LinearAdvection
from cfdlab.fv.models import AbstractFV1DModel
from cfdlab.fv.reconstruction.constant import AbstractReconstruction, PiecewiseConstant
from cfdlab.fv.reconstruction.eno import ENO
from cfdlab.fv.reconstruction.linear import UpwindLinear
from cfdlab.fv.reconstruction.muscl import MUSCL
from cfdlab.fv.reconstruction.weno import WENO5JS, WENO5Z
from cfdlab.fv.riemann.fluxes import AbstractNumericalFlux, Roe
from cfdlab.fv.semidiscrete import FiniteVolume1D
from cfdlab.grids.uniform import UniformGrid
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3

__all__ = [
    "HARTEN_DELTA",
    "SMOKE_CFL",
    "SMOKE_LAW_PARAMS",
    "SMOKE_N",
    "SMOKE_STEPS",
    "WENO5JS_EPS",
    "WENO5Z_EPS",
    "WENO5Z_Q",
    "fv_objective",
    "make_model",
    "riemann_case",
    "smoke_case",
    "unrolled_objective",
]

WENO5JS_EPS: float = 1e-6
"""WENO5-JS ``eps`` of the registered rows (contract section 6.3)."""
WENO5Z_EPS: float = 1e-40
"""WENO-Z ``eps`` of the registered rows."""
WENO5Z_Q: int = 1
"""WENO-Z exponent ``q`` of the registered rows."""
HARTEN_DELTA: float = 0.5
"""Constant ``delta`` of the Harten entropy fix (docs/decisions/fv.md (ii))."""
SMOKE_N: int = 64
"""Cells of the smoke case."""
SMOKE_CFL: float = 0.5
"""CFL number of the smoke case."""
SMOKE_STEPS: int = 16
"""Steps of the smoke case (4 snapshots of 4 steps for the objective)."""
SMOKE_LAW_PARAMS: dict[type[AbstractConservationLaw], dict[str, float]] = {
    LinearAdvection: {"a": 1.0},
    Burgers: {},
    Euler1D: {"gamma": 1.4},
}
"""Law parameters of the smoke and gate cases."""

_LAW_KEYS: dict[type[AbstractConservationLaw], frozenset[str]] = {k: frozenset(v) for k, v in SMOKE_LAW_PARAMS.items()}


def _law(cls: type[AbstractConservationLaw], params: dict[str, float]) -> AbstractConservationLaw:
    need = _LAW_KEYS.get(cls)
    if need is None:
        raise ValueError(f"no factory for law {cls.__name__}")
    if set(params) != need:
        raise ValueError(f"{cls.__name__} needs law parameters {sorted(need)}, got {sorted(params)}")
    if cls is LinearAdvection:
        return LinearAdvection(params["a"])
    if cls is Euler1D:
        return Euler1D(params["gamma"])
    return Burgers()


def _reconstruction(m: type[AbstractFV1DModel]) -> AbstractReconstruction:
    c = m.components
    if c.reconstruction is PiecewiseConstant:
        return PiecewiseConstant()
    if c.reconstruction is MUSCL and c.limiter is not None:
        return MUSCL(c.limiter())
    if c.reconstruction is ENO and c.reconstruction_order is not None:
        return ENO(c.reconstruction_order)
    if c.reconstruction is UpwindLinear and c.reconstruction_order is not None:
        return UpwindLinear(c.reconstruction_order)
    if c.reconstruction is WENO5JS:
        return WENO5JS(WENO5JS_EPS)
    if c.reconstruction is WENO5Z:
        return WENO5Z(WENO5Z_EPS, WENO5Z_Q)
    raise ValueError(f"{m.__name__}: no factory for reconstruction {c.reconstruction.__name__} in {c}")


def _flux(m: type[AbstractFV1DModel]) -> AbstractNumericalFlux:
    c = m.components
    if c.flux is Roe:
        if c.entropy_fix is None:
            raise ValueError(f"{m.__name__}: a Roe row needs entropy_fix 'none' or 'harten'")
        return Roe(c.entropy_fix, HARTEN_DELTA if c.entropy_fix == "harten" else None)
    return c.flux()


def make_model(
    cls: type[AbstractFV1DModel],
    *,
    n: int,
    boundary: Literal["periodic", "extrapolate"],
    lower: float = 0.0,
    upper: float = 1.0,
    **law_params: float,
) -> AbstractFV1DModel:
    """Build the registered model ``cls`` on ``n`` uniform cells of ``[lower, upper]``.

    Parameters
    ----------
    cls : type of AbstractFV1DModel
        A final row class of ``cfdlab.fv.models``.
    n : int
        Number of cells.
    boundary : {"periodic", "extrapolate"}
        Side rule on both ends (``Periodic`` or the transmissive ``Extrapolate``).
    lower, upper : float, optional
        Domain end points.
    **law_params : float
        Law parameters: ``a`` for linear advection, ``gamma`` for Euler, none for Burgers.

    Returns
    -------
    AbstractFV1DModel
        ``cls(scheme=FiniteVolume1D(...))`` with the row's fixed component parameters (WENO5-JS
        ``eps = 1e-6``, WENO-Z ``eps = 1e-40, q = 1``, Harten ``delta = 0.5``) and ``GhostBC(order=2)``.

    Raises
    ------
    ValueError
        If the law parameters are missing or unexpected, ``boundary`` is unknown, or a component check of the
        grid, scheme or model fails.

    Notes
    -----
    The grid halo equals the reconstruction halo (1 for PC, 2 for MUSCL and ENO2, 3 for ENO3 and WENO5).

    References
    ----------
    - Toro (2009), chapter 6 (transmissive boundaries). doi:10.1007/b79761

    Examples
    --------
    >>> from cfdlab.fv.models import AdvectionRusanovPC
    >>> make_model(AdvectionRusanovPC, n=8, boundary="periodic", a=1.0).scheme.grid.shape
    (8,)
    """
    if boundary not in ("periodic", "extrapolate"):
        raise ValueError(f"boundary must be 'periodic' or 'extrapolate', got {boundary!r}")
    c = cls.components
    law = _law(c.law, dict(law_params))
    recon = _reconstruction(cls)
    side = Periodic() if boundary == "periodic" else Extrapolate()
    scheme = FiniteVolume1D(
        law=law,
        reconstruction=recon,
        flux=_flux(cls),
        grid=UniformGrid(shape=(int(n),), lower=(float(lower),), upper=(float(upper),), halo=recon.halo),
        bc=GhostBC(rules=((side, side),), order=2),
        variables=c.variables,
    )
    return cls(scheme=scheme)


def _centers(model: AbstractFV1DModel) -> Float[Array, " n"]:
    return model.scheme.grid.coordinates("cell")[:, 0]


def _smoke_state(model: AbstractFV1DModel) -> Float[Array, "n ncomp"]:
    """Section 6.3 generic smooth periodic data, point values at the cell centers."""
    x = _centers(model)
    tau = 2.0 * jnp.pi
    law = model.scheme.law
    if isinstance(law, LinearAdvection):
        return (1.0 + jnp.sin(tau * x + 0.3) + 0.25 * jnp.cos(3 * tau * x + 1.1))[:, None]
    if isinstance(law, Burgers):
        return (0.5 + 0.16 * jnp.sin(tau * x + 0.3) + 0.04 * jnp.cos(3 * tau * x + 1.1))[:, None]
    rho = 1.0 + 0.2 * jnp.sin(tau * x + 0.3) + 0.05 * jnp.cos(3 * tau * x + 1.1)
    v = 0.5 + 0.1 * jnp.sin(2 * tau * x + 0.7)
    p = 1.0 + 0.1 * jnp.cos(tau * x + 2.0)
    return law.from_primitive(jnp.stack([rho, v, p], axis=-1))


def fv_objective(
    model: AbstractFV1DModel,
    stepper: AbstractTimeStepper[Any, Any],
    dt: float,
    n_steps: int,
    params: Params,
    *,
    checkpoint_inner: bool,
) -> Callable[[PyTree], Scalar]:
    """Return the quantity of interest ``J(u0) = (1/n) sum_i w_i u_i(T)[0]^2``, ``w_i = 1 + i/n``.

    Parameters
    ----------
    model : AbstractFV1DModel
        Finite-volume model.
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
    The rollout is ``integrate`` with ``n_snapshots = gcd(n_steps, 4)`` outer iterations of
    ``n_steps / n_snapshots`` steps (4 snapshots of 4 steps for the smoke case); the first component is
    density for Euler and ``u`` for the scalar laws.

    References
    ----------
    - Griewank, A. and Walther, A. (2000). Algorithm 799: Revolve. ACM TOMS 26, 19-45. doi:10.1145/347837.347846

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.fv.models import AdvectionRusanovPC
    >>> m = make_model(AdvectionRusanovPC, n=8, boundary="periodic", a=1.0)
    >>> J = fv_objective(m, SSPRK3(), 0.01, 4, {}, checkpoint_inner=False)
    >>> float(J(jnp.ones((8, 1))))
    1.4375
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
        n = s.shape[0]
        w = 1.0 + jnp.arange(n, dtype=s.dtype) / n
        return jnp.sum(w * s[:, 0] ** 2) / n

    return objective


def unrolled_objective(case: Case) -> Callable[[PyTree], Scalar]:
    """Return ``fv_objective`` of ``case`` without checkpointing (the ``vjp_unrolled`` objective).

    Parameters
    ----------
    case : Case
        A case built by ``smoke_case`` or ``riemann_case``.

    Returns
    -------
    callable
        The same quantity of interest as ``case.objective`` with ``checkpoint_inner=False``.

    Raises
    ------
    ValueError
        If ``case.model`` is not an ``AbstractFV1DModel``.

    Notes
    -----
    ``fv_objective(case.model, case.stepper, case.dt, case.n_steps, case.params, checkpoint_inner=False)``;
    the two objectives differ only in the checkpoint flag (contract section 8).

    References
    ----------
    - Griewank and Walther (2000). doi:10.1145/347837.347846
    """
    if not isinstance(case.model, AbstractFV1DModel):
        raise ValueError(f"unrolled_objective needs an AbstractFV1DModel case, got {type(case.model).__name__}")
    return fv_objective(case.model, case.stepper, case.dt, case.n_steps, case.params, checkpoint_inner=False)


def smoke_case(cls: type[AbstractFV1DModel]) -> Case:
    """Return the smoke case of a registered row (contract section 6.3).

    Parameters
    ----------
    cls : type of AbstractFV1DModel
        A final row class.

    Returns
    -------
    Case
        ``n = 64`` periodic cells on ``[0, 1]``, ``a = 1`` or ``gamma = 1.4``, SSPRK3,
        ``dt = float(0.5 max_stable_dt(state0))`` (CFL 0.5), 16 steps, ``params = {}`` and the checkpointed
        objective ``fv_objective(..., checkpoint_inner=True)``.

    Notes
    -----
    Generic smooth data (no cell on a limiter or flux switch): advection
    ``1 + sin(2 pi x + 0.3) + 0.25 cos(6 pi x + 1.1)`` (nonzero mean, amendment 12); Burgers
    ``0.5 + 0.16 sin(2 pi x + 0.3) + 0.04 cos(6 pi x + 1.1)``; Euler
    ``rho = 1 + 0.2 sin(2 pi x + 0.3) + 0.05 cos(6 pi x + 1.1)``,
    ``v = 0.5 + 0.1 sin(4 pi x + 0.7)``, ``p = 1 + 0.1 cos(2 pi x + 2)``.

    References
    ----------
    - Shu and Osher (1988). doi:10.1016/0021-9991(88)90177-5

    Examples
    --------
    >>> from cfdlab.fv.models import BurgersRusanovPC
    >>> c = smoke_case(BurgersRusanovPC)
    >>> c.state0.shape, c.n_steps
    ((64, 1), 16)
    """
    model = make_model(cls, n=SMOKE_N, boundary="periodic", **SMOKE_LAW_PARAMS[cls.components.law])
    params: dict[str, Any] = {}
    state0 = _smoke_state(model)
    dt = float(SMOKE_CFL * model.max_stable_dt(state0, params))
    stepper = SSPRK3()
    objective = fv_objective(model, stepper, dt, SMOKE_STEPS, params, checkpoint_inner=True)
    return Case(model, stepper, state0, params, dt, SMOKE_STEPS, objective)


def riemann_case(
    cls: type[AbstractFV1DModel],
    left: Float[Array, " ncomp"],
    right: Float[Array, " ncomp"],
    *,
    n: int,
    x0: float,
    t_end: float,
    cfl: float,
    **law_params: float,
) -> Case:
    """Return a Riemann problem on ``[0, 1]`` with transmissive (``Extrapolate``) sides.

    Parameters
    ----------
    cls : type of AbstractFV1DModel
        A final row class.
    left, right : array of shape (ncomp,)
        States left and right of ``x0``: primitive ``(rho, v, p)`` for Euler, conservative for the scalar laws.
    n : int
        Number of cells.
    x0 : float
        Initial discontinuity position.
    t_end : float
        Final time.
    cfl : float
        CFL number of the a-priori step.
    **law_params : float
        Law parameters (``a`` or ``gamma``).

    Returns
    -------
    Case
        SSPRK3 case with ``n_steps = ceil(t_end / dt0)``, ``dt0 = cfl h / max_i max_k |lambda_k(u0_i)|``,
        ``dt = float(t_end / n_steps)``, ``params = {}`` and the checkpointed objective.

    Raises
    ------
    ValueError
        If ``n < 8``, ``t_end <= 0``, ``cfl <= 0`` or ``cfl > 1``, or ``make_model`` rejects the input.

    Notes
    -----
    Cell averages are exact for the step: ``u_i = theta_i u_L + (1 - theta_i) u_R`` in conservative
    variables, ``theta_i = clip((x0 - x_{i-1/2}) / h, 0, 1)``; a sharp step when ``x0`` lies on a face.

    References
    ----------
    - Toro (2009), chapters 4 and 6. doi:10.1007/b79761

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.fv.models import EulerRusanovPC
    >>> c = riemann_case(EulerRusanovPC, jnp.array([1.0, 0.0, 1.0]), jnp.array([0.125, 0.0, 0.1]),
    ...                  n=8, x0=0.5, t_end=0.2, cfl=0.5, gamma=1.4)
    >>> c.state0[:, 0].tolist()
    [1.0, 1.0, 1.0, 1.0, 0.125, 0.125, 0.125, 0.125]
    """
    if n < 8:
        raise ValueError(f"n must be >= 8, got {n}")
    if not t_end > 0:
        raise ValueError(f"t_end must be > 0, got {t_end}")
    if not 0 < cfl <= 1:
        raise ValueError(f"cfl must be in (0, 1], got {cfl}")
    model = make_model(cls, n=n, boundary="extrapolate", **law_params)
    law = model.scheme.law
    u_l, u_r = jnp.asarray(left), jnp.asarray(right)
    if u_l.shape != (law.ncomp,) or u_r.shape != (law.ncomp,):
        raise ValueError(f"left and right must have shape ({law.ncomp},), got {u_l.shape} and {u_r.shape}")
    if isinstance(law, Euler1D):
        u_l, u_r = law.from_primitive(u_l), law.from_primitive(u_r)
    h = model.scheme.h
    theta = jnp.clip((x0 - (_centers(model) - 0.5 * h)) / h, 0.0, 1.0)[:, None]
    state0 = theta * u_l + (1.0 - theta) * u_r
    params: dict[str, Any] = {}
    n_steps = math.ceil(t_end / float(cfl * model.max_stable_dt(state0, params)))
    dt = float(t_end / n_steps)
    stepper = SSPRK3()
    objective = fv_objective(model, stepper, dt, n_steps, params, checkpoint_inner=True)
    return Case(model, stepper, state0, params, dt, n_steps, objective)
