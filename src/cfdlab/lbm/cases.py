"""Case builders for the registered lattice Boltzmann rows: factory, smoke case, objective, problems, rows.

Discretization
    ``make_model`` assembles a row class from its lattice name (``row_lattice``), its collision class
    (``row_collision``) with ``tau`` and options, a grid shape and face boundaries. Smoke cases run the row on a
    periodic ``16 x 16`` (D2Q9) or ``6^3`` (D3Q19, D3Q27) box for 8 steps of ``LatticeBoltzmannStep`` (``dt = 1``,
    lattice units). The problem builders map physical set-ups to lattice units: a shear wave, a force-driven
    Poiseuille channel between halfway bounce-back walls, a Kolmogorov flow, the Minion and Brown double shear layer
    and a lid-driven cavity.

Design order
    Not applicable (builders); the rows inherit ``space_order = 2`` and ``time_order = 2``.

AD modes
    ``lbm_objective`` is ``f0 -> mean(f(n)^2)`` through ``cfdlab.time.integrate`` with ``n_snapshots = gcd(n, 4)``
    and ``checkpoint_inner`` selectable (``True`` in the smoke case); pure ``jnp``, differentiable in forward and
    reverse mode. AD tests reach the case through ``cfdlab.registry.admodes.require_ad_mode``.

Invariants
    The smoke state is a non-equilibrium perturbation of a smooth, non-symmetric equilibrium with nonzero mass and
    momenta, so ``conservation``, ``translation`` and ``rotation_reflection`` run on it unchanged and every symmetry
    action moves it. The exact profiles returned by the builders are the continuum steady solutions (Poiseuille:
    exact for TRT with ``Lambda = 3/16`` and halfway bounce-back, Ginzburg et al. 2008b).

Limitations
    Shapes with a uniform periodic direction use extent 2 on it, not 1, since the model rejects extents below 2
    (Phase 08 amendment 6, applied to every builder with such an axis). Forced builders on a KBC row raise at the
    first step (``# PHASE2:`` forced KBC). The double shear layer is D2Q9 only. Lattice speeds are limited to
    ``(0, 0.3]`` (Mach guard ``|u| / c_s <= 0.52``).

References
----------
- Qian, Y. H., d'Humieres, D. and Lallemand, P. (1992). Lattice BGK models for Navier-Stokes equation. Europhys.
  Lett. 17, 479-484. doi:10.1209/0295-5075/17/6/001
- Kruger, T., Kusumaatmaja, H., Kuzmin, A., Shardt, O., Silva, G. and Viggen, E. M. (2017). The Lattice Boltzmann
  Method: Principles and Practice. Springer. doi:10.1007/978-3-319-44649-3
- Ginzburg, I., Verhaeghe, F. and d'Humieres, D. (2008). Study of simple hydrodynamic solutions with the
  two-relaxation-times lattice Boltzmann scheme. Commun. Comput. Phys. 3, 519-581. doi:10.4208/cicp.2008.v3.p519
- Minion, M. L. and Brown, D. L. (1997). Performance of under-resolved two-dimensional incompressible flow
  simulations, II. J. Comput. Phys. 138, 734-765. doi:10.1006/jcph.1997.5843
- Ladd, A. J. C. (1994). Numerical simulations of particulate suspensions via a discretized Boltzmann equation.
  Part 1. J. Fluid Mech. 271, 285-309. doi:10.1017/S0022112094001771
"""

import functools
import math
from collections.abc import Callable
from typing import cast

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Scalar

from cfdlab.core.interfaces import AbstractTimeStepper, Case, Params, SnapshotRecorder, SolverEntry
from cfdlab.lbm.boundaries import AbstractLatticeBoundary, HalfwayBounceBack
from cfdlab.lbm.lattices import Lattice, LatticeName, equilibrium, lattice
from cfdlab.lbm.models import (
    LBMD2Q9BGK,
    LBMD2Q9KBC,
    LBMD2Q9MRT,
    LBMD2Q9TRT,
    LBMD3Q19BGK,
    LBMD3Q19TRT,
    LBMD3Q27BGK,
    LBMD3Q27KBC,
    LBMD3Q27TRT,
    AbstractLatticeBoltzmannModel,
    LatticeBoltzmannStep,
)
from cfdlab.time.integrate import integrate

__all__ = [
    "LBM_ROWS",
    "ROW_CLASSES",
    "cavity_setup",
    "double_shear_layer_state",
    "kolmogorov_setup",
    "lbm_objective",
    "make_model",
    "poiseuille_setup",
    "shear_wave_state",
    "smoke_case",
    "smoke_state",
]

Pop = Float[Array, "*grid q"]

ROW_CLASSES: tuple[type[AbstractLatticeBoltzmannModel], ...] = (
    LBMD2Q9BGK,
    LBMD2Q9TRT,
    LBMD2Q9MRT,
    LBMD2Q9KBC,
    LBMD3Q19BGK,
    LBMD3Q19TRT,
    LBMD3Q27BGK,
    LBMD3Q27TRT,
    LBMD3Q27KBC,
)

SMOKE_TAU = 0.8
SMOKE_STEPS = 8
_TWO_PI = 2.0 * np.pi
_U_LIMIT = 0.3  # Mach guard |u| / c_s <= 0.3 sqrt(3) = 0.52 (contract section 2.2)


def _check_n(field: str, n: int) -> None:
    if n < 4:
        raise ValueError(f"{field} must be >= 4, got {n}")


def _check_speed(field: str, u: float) -> None:
    if not 0.0 < u <= _U_LIMIT:
        raise ValueError(f"{field} must lie in (0, {_U_LIMIT}] (Mach guard), got {u}")


def _row_lattice(cls: type[AbstractLatticeBoltzmannModel]) -> Lattice:
    """Return the velocity set named by the row class's ``row_lattice``."""
    return lattice(cast(LatticeName, cls.row_lattice))


def _equilibrium_np(lat: Lattice, rho: np.ndarray, u: np.ndarray) -> Pop:
    """Equilibrium populations of NumPy float64 ``rho`` and ``u`` (setup data, cast with ``jnp.asarray``)."""
    return equilibrium(lat, jnp.asarray(rho), jnp.asarray(u))


def make_model(
    cls: type[AbstractLatticeBoltzmannModel],
    *,
    shape: tuple[int, ...],
    tau: float | int = SMOKE_TAU,
    boundaries: tuple[AbstractLatticeBoundary, ...] = (),
    **collision_options: float | int,
) -> AbstractLatticeBoltzmannModel:
    """Build a row model: ``cls(lat, row_collision(lat, tau, **options), shape, boundaries)``.

    Parameters
    ----------
    cls : type
        A row class (one of ``ROW_CLASSES``).
    shape : tuple of int
        Grid shape, ``d`` entries each ``>= 2``.
    tau : float
        Shear relaxation time, ``> 1/2`` (``nu = (tau - 1/2)/3``).
    boundaries : tuple of AbstractLatticeBoundary
        Face boundaries; ``()`` for a periodic box.
    **collision_options : float
        Further collision options (TRT ``magic``; MRT ``s_e``, ``s_eps``, ``s_q``).

    Returns
    -------
    AbstractLatticeBoltzmannModel
        The row model.

    Raises
    ------
    ValueError
        From the collision (``tau <= 1/2``, invalid rates) or the model (shape, boundaries).
    """
    lat = _row_lattice(cls)
    collision = cls.row_collision(lat, tau, **collision_options)
    return cls(lat, collision, tuple(int(n) for n in shape), tuple(boundaries))


def smoke_state(lat: Lattice, shape: tuple[int, ...]) -> Pop:
    """Smooth non-equilibrium populations of the smoke cases (contract section 3.8).

    Parameters
    ----------
    lat : Lattice
        Velocity set.
    shape : tuple of int
        Grid shape with ``lat.d`` entries.

    Returns
    -------
    Array of shape ``(*shape, q)``
        ``e_i(rho, u) (1 + 0.01 cos(2 pi (x_0 + 2 x_1) + i))``, float64.

    Raises
    ------
    ValueError
        If ``shape`` does not have ``lat.d`` entries ``>= 2``.

    Notes
    -----
    With ``x_a = i_a / n_a``: ``rho = 1 + 0.05 sin(2 pi x_0) cos(2 pi x_1) [+ 0.02 sin(2 pi x_2)]`` and ``u = (0.05
    + 0.02 sin(2 pi x_1), 0.03 + 0.02 sin(2 pi x_0 + 0.3) [, -0.02 + 0.01 cos(2 pi x_2)])``. The equilibrium part
    has mass ``prod(shape)``; the population factor moves it by at most one percent.
    """
    if len(shape) != lat.d or any(n < 2 for n in shape):
        raise ValueError(f"shape must have d = {lat.d} entries >= 2, got {shape}")
    x = np.meshgrid(*[np.arange(n, dtype=np.float64) / n for n in shape], indexing="ij")
    rho = 1.0 + 0.05 * np.sin(_TWO_PI * x[0]) * np.cos(_TWO_PI * x[1])
    u = [0.05 + 0.02 * np.sin(_TWO_PI * x[1]), 0.03 + 0.02 * np.sin(_TWO_PI * x[0] + 0.3)]
    if lat.d == 3:
        rho = rho + 0.02 * np.sin(_TWO_PI * x[2])
        u.append(-0.02 + 0.01 * np.cos(_TWO_PI * x[2]))
    e = _equilibrium_np(lat, rho, np.stack(u, axis=-1))
    phase = _TWO_PI * (x[0] + 2.0 * x[1])[..., None] + np.arange(lat.q, dtype=np.float64)
    return e * jnp.asarray(1.0 + 0.01 * np.cos(phase))


def lbm_objective(
    model: AbstractLatticeBoltzmannModel,
    stepper: AbstractTimeStepper[Pop, None],
    params: Params,
    n_steps: int,
    *,
    checkpoint_inner: bool = True,
) -> Callable[[Pop], Scalar]:
    """Return ``f0 -> mean(f(n_steps)^2)``, the rollout through ``cfdlab.time.integrate``.

    Parameters
    ----------
    model : AbstractLatticeBoltzmannModel
        Model to advance.
    stepper : AbstractTimeStepper
        Stepper (``LatticeBoltzmannStep()``).
    params : PyTree
        Parameters of the step.
    n_steps : int
        Number of lattice steps, ``>= 1``.
    checkpoint_inner : bool
        Rematerialize the inner scan in reverse mode (``vjp_checkpointed``); ``False`` unrolls (``vjp_unrolled``).

    Returns
    -------
    callable
        Scalar objective of the initial populations, in their dtype.

    Raises
    ------
    ValueError
        If ``n_steps < 1``.

    Notes
    -----
    ``integrate`` runs ``n_snapshots = gcd(n_steps, 4)`` outer iterations of ``n_steps / n_snapshots`` steps from
    ``t0 = 0`` with ``dt = 1``; only the final state enters the objective.
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    n_snapshots = math.gcd(int(n_steps), 4)
    recorder = SnapshotRecorder((), int(n_steps) // n_snapshots)

    def objective(f0: Pop) -> Scalar:
        f, _ = integrate(
            model,
            stepper,
            f0,
            t0=0.0,
            dt=1.0,
            n_snapshots=n_snapshots,
            recorder=recorder,
            params=params,
            checkpoint_inner=checkpoint_inner,
        )
        return jnp.mean(f**2)

    return objective


def smoke_case(cls: type[AbstractLatticeBoltzmannModel]) -> Case:
    """Smoke case of a row: periodic ``16 x 16`` or ``6^3`` box, ``tau = 0.8``, 8 steps (contract section 3.8).

    Parameters
    ----------
    cls : type
        A row class (one of ``ROW_CLASSES``).

    Returns
    -------
    Case
        ``Case(model, LatticeBoltzmannStep(), smoke_state, {}, 1.0, 8, lbm_objective(model, stepper, {}, 8))``;
        TRT uses ``magic = 3/16`` and MRT its default rates.
    """
    shape = (16, 16) if _row_lattice(cls).d == 2 else (6, 6, 6)
    model = make_model(cls, shape=shape, tau=SMOKE_TAU)
    stepper = LatticeBoltzmannStep()
    state0 = smoke_state(model.lattice, shape)
    objective = lbm_objective(model, stepper, {}, SMOKE_STEPS, checkpoint_inner=True)
    return Case(model, stepper, state0, {}, 1.0, SMOKE_STEPS, objective)


def shear_wave_state(lat: Lattice, n: int, amplitude: float | int, boost: tuple[float, ...] | None = None) -> Pop:
    """Equilibrium shear wave ``rho = 1``, ``u_1 = A sin(2 pi i_0 / n)`` plus an optional uniform boost.

    Parameters
    ----------
    lat : Lattice
        Velocity set.
    n : int
        Wavelength in nodes (extent of axis 0), ``>= 4``.
    amplitude : float
        Wave amplitude ``A``.
    boost : tuple of float or None
        Uniform velocity of length ``d`` added to ``u``.

    Returns
    -------
    Array of shape ``(n, 2[, 2], q)``
        Equilibrium populations, float64.

    Raises
    ------
    ValueError
        If ``n < 4`` or ``boost`` does not have length ``d``.

    Notes
    -----
    The grid has extent 2 on the uniform periodic axes 1 (and 2); the model rejects extent 1 (amendment 6 pattern).
    """
    _check_n("n", n)
    if boost is not None and len(boost) != lat.d:
        raise ValueError(f"boost must have length d = {lat.d}, got {boost}")
    shape = (int(n), *(2,) * (lat.d - 1))
    i0 = np.arange(n, dtype=np.float64).reshape((n,) + (1,) * (lat.d - 1))
    u = np.zeros((*shape, lat.d))
    if boost is not None:
        u = u + np.asarray(boost, dtype=np.float64)
    u[..., 1] += float(amplitude) * np.sin(_TWO_PI * i0 / n)
    return _equilibrium_np(lat, np.ones(shape), u)


def poiseuille_setup(
    cls: type[AbstractLatticeBoltzmannModel],
    *,
    height: int,
    tau: float | int,
    u_max: float | int = 0.01,
    **opts: float | int,
) -> tuple[AbstractLatticeBoltzmannModel, Params, np.ndarray]:
    """Force-driven channel between halfway bounce-back walls on axis 1, and its exact parabolic profile.

    Parameters
    ----------
    cls : type
        A row class.
    height : int
        Channel height ``H`` in nodes, ``>= 4``.
    tau : float
        Shear relaxation time.
    u_max : float
        Centre-line speed of the exact profile, in ``(0, 0.3]``.
    **opts : float
        Collision options (for example TRT ``magic``).

    Returns
    -------
    model : AbstractLatticeBoltzmannModel
        Row model on the grid ``(2, H)`` (``(2, H, 2)`` in 3D), walls ``HalfwayBounceBack(1, 0)`` and ``(1, 1)``.
    params : dict
        ``{"force": (g, 0[, 0])}`` with ``g = 8 nu u_max / H^2``.
    u_exact : ndarray of shape ``(H,)``
        ``u(y) = (g / (2 nu)) (y + 1/2)(H - 1/2 - y)`` at ``y = 0 .. H - 1`` (walls at ``-1/2`` and ``H - 1/2``).

    Raises
    ------
    ValueError
        If ``height < 4`` or ``u_max`` is outside ``(0, 0.3]``.

    Notes
    -----
    Axis 0 (and 2) is periodic with extent 2 (amendment 6: the model rejects extent 1; the flow is uniform along
    it, so the steady state is that of the ``(1, H)`` channel). TRT with ``Lambda = 3/16`` reproduces the profile
    exactly (Ginzburg et al. 2008b).
    """
    _check_n("height", height)
    _check_speed("u_max", float(u_max))
    d = _row_lattice(cls).d
    shape = (2, int(height)) if d == 2 else (2, int(height), 2)
    walls = (HalfwayBounceBack(1, 0), HalfwayBounceBack(1, 1))
    model = make_model(cls, shape=shape, tau=tau, boundaries=walls, **opts)
    nu = model.collision.viscosity()
    h = float(height)
    g = 8.0 * nu * float(u_max) / h**2
    params: Params = {"force": jnp.asarray([g] + [0.0] * (d - 1))}
    y = np.arange(height, dtype=np.float64)
    u_exact = (g / (2.0 * nu)) * (y + 0.5) * (h - 0.5 - y)
    return model, params, u_exact


def kolmogorov_setup(
    cls: type[AbstractLatticeBoltzmannModel],
    *,
    n: int,
    tau: float | int,
    u_max: float | int = 0.01,
    **opts: float | int,
) -> tuple[AbstractLatticeBoltzmannModel, Params, np.ndarray]:
    """Periodic Kolmogorov flow driven by ``F_1(i_0) = u_max nu k^2 sin(k i_0)``, and its exact steady profile.

    Parameters
    ----------
    cls : type
        A row class.
    n : int
        Period in nodes (extent of axis 0), ``>= 4``.
    tau : float
        Shear relaxation time.
    u_max : float
        Amplitude of the steady profile, in ``(0, 0.3]``.
    **opts : float
        Collision options.

    Returns
    -------
    model : AbstractLatticeBoltzmannModel
        Row model on the periodic grid ``(n, 2[, 2])``.
    params : dict
        ``{"force": F}`` with ``F`` of shape ``(n, 2[, 2], d)``.
    u_exact : ndarray of shape ``(n,)``
        ``u_1 = u_max sin(k i_0)``, ``k = 2 pi / n`` (the steady state of ``nu u_1'' + F_1 = 0``).

    Raises
    ------
    ValueError
        If ``n < 4`` or ``u_max`` is outside ``(0, 0.3]``.

    Notes
    -----
    The uniform axes have extent 2 (amendment 6 pattern; the model rejects extent 1).
    """
    _check_n("n", n)
    _check_speed("u_max", float(u_max))
    d = _row_lattice(cls).d
    shape = (int(n), *(2,) * (d - 1))
    model = make_model(cls, shape=shape, tau=tau, boundaries=(), **opts)
    nu = model.collision.viscosity()
    k = _TWO_PI / n
    i0 = np.arange(n, dtype=np.float64)
    force = np.zeros((*shape, d))
    force[..., 1] = (float(u_max) * nu * k**2 * np.sin(k * i0)).reshape((n,) + (1,) * (d - 1))
    return model, {"force": jnp.asarray(force)}, float(u_max) * np.sin(k * i0)


def double_shear_layer_state(
    lat: Lattice, n: int, *, u0: float | int = 0.04, kappa: float | int = 80, delta: float | int = 0.05
) -> Pop:
    """Equilibrium populations of the Minion and Brown (1997) double periodic shear layer on ``[0, 1)^2``.

    Parameters
    ----------
    lat : Lattice
        Velocity set (D2Q9).
    n : int
        Nodes per side, ``>= 4``.
    u0 : float
        Shear-layer speed.
    kappa : float
        Shear-layer steepness.
    delta : float
        Relative amplitude of the transverse perturbation.

    Returns
    -------
    Array of shape ``(n, n, 9)``
        Equilibrium populations with ``rho = 1``, float64.

    Raises
    ------
    ValueError
        If ``n < 4`` or the lattice is not two-dimensional.

    Notes
    -----
    At node centres ``x = (i + 1/2)/n``: ``u_0 = u0 tanh(kappa (x_1 - 1/4))`` for ``x_1 <= 1/2``, ``u0 tanh(kappa
    (3/4 - x_1))`` otherwise; ``u_1 = delta u0 sin(2 pi (x_0 + 1/4))``. Configuration parameters, not reference
    values.
    """
    _check_n("n", n)
    if lat.d != 2:
        raise ValueError(f"double shear layer needs a 2D lattice, got {lat.name}")
    s = (np.arange(n, dtype=np.float64) + 0.5) / n
    x0, x1 = np.meshgrid(s, s, indexing="ij")
    a, k, b = float(u0), float(kappa), float(delta)
    ux = np.where(x1 <= 0.5, a * np.tanh(k * (x1 - 0.25)), a * np.tanh(k * (0.75 - x1)))
    uy = b * a * np.sin(_TWO_PI * (x0 + 0.25))
    return _equilibrium_np(lat, np.ones((n, n)), np.stack([ux, uy], axis=-1))


def cavity_setup(
    cls: type[AbstractLatticeBoltzmannModel],
    *,
    n: int,
    reynolds: float | int,
    u_lid: float | int = 0.1,
    **opts: float | int,
) -> tuple[AbstractLatticeBoltzmannModel, Pop]:
    """Lid-driven cavity: ``n^d`` box with halfway bounce-back walls, the face (axis 1, side 1) moving.

    Parameters
    ----------
    cls : type
        A row class.
    n : int
        Nodes per side, ``>= 4``.
    reynolds : float
        Reynolds number ``Re = u_lid n / nu``, ``> 0``.
    u_lid : float
        Lid speed along axis 0, in ``(0, 0.3]``.
    **opts : float
        Collision options.

    Returns
    -------
    model : AbstractLatticeBoltzmannModel
        Row model with ``tau = 3 u_lid n / Re + 1/2`` and walls on both sides of every axis, in the order axis 0,
        axis 1 (lid last), axis 2.
    f0 : Array of shape ``(n, ..., n, q)``
        Rest equilibrium (``rho = 1``, ``u = 0``), float64.

    Raises
    ------
    ValueError
        If ``n < 4``, ``reynolds <= 0`` or ``u_lid`` is outside ``(0, 0.3]``.

    Notes
    -----
    Halfway bounce-back with a tangential wall velocity conserves mass exactly (Ladd 1994).
    """
    _check_n("n", n)
    if not float(reynolds) > 0.0:
        raise ValueError(f"reynolds must be > 0, got {reynolds}")
    _check_speed("u_lid", float(u_lid))
    d = _row_lattice(cls).d
    tau = 3.0 * float(u_lid) * n / float(reynolds) + 0.5
    lid = (float(u_lid),) + (0.0,) * (d - 1)
    walls: list[AbstractLatticeBoundary] = [HalfwayBounceBack(0, 0), HalfwayBounceBack(0, 1), HalfwayBounceBack(1, 0)]
    walls.append(HalfwayBounceBack(1, 1, wall_velocity=lid))
    walls += [HalfwayBounceBack(a, s) for a in range(2, d) for s in (0, 1)]
    model = make_model(cls, shape=(int(n),) * d, tau=tau, boundaries=tuple(walls), **opts)
    shape = model.shape
    f0 = _equilibrium_np(model.lattice, np.ones(shape), np.zeros((*shape, d)))
    return model, f0


LBM_ROWS: tuple[SolverEntry, ...] = tuple(
    SolverEntry(
        metadata=C.metadata,
        factory=functools.partial(make_model, C),
        smoke_case=functools.partial(smoke_case, C),
    )
    for C in ROW_CLASSES
)
