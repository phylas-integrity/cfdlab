"""DEM case builders and the registry rows of the DEM family (contract sections 3.11, 4 and 8).

Builders return ``DEMSpheres`` (and walls, or a full ``Case``): ``sphere_state`` (generic), ``two_sphere_collision``
and ``sphere_wall_impact`` (P09-C07, C08), ``sliding_sphere`` (P09-C09), ``frictional_cluster`` (the rows' state,
P09-C08) and ``elastic_box_gas`` (P09-C08). ``DEM_ROWS`` holds ``dem.linear.kdk`` and ``dem.hertz_mindlin.kdk``;
each smoke objective is ``mean |v|^2`` over the active slots of the final state of ``integrate(...,
checkpoint_inner=True)`` (``gcd(n_steps, 4)`` snapshots).

Design order, AD modes and invariants: those of the models (``cfdlab.dem.models``) and the stepper
(``cfdlab.dem.integrators``).

Limitations: builders are setup code (concrete arguments, NumPy), not traced. Seeds are NumPy ``default_rng`` seeds
(the ``key`` arguments are integers), as the contract's row text specifies ``default_rng(1)`` and ``default_rng(0)``.

References
----------
- Cundall, P. A. and Strack, O. D. L. (1979). doi:10.1680/geot.1979.29.1.47
- Hertz, H. (1882). doi:10.1515/crll.1882.92.156
"""

import math
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
from jaxtyping import Scalar

from cfdlab.core.interfaces import Case, SnapshotRecorder, SolverEntry
from cfdlab.dem.contact import (
    ContactModel,
    DEMSpheres,
    HertzMindlin,
    LinearSpringDashpot,
    PlaneWall,
)
from cfdlab.dem.integrators import DEMKDK
from cfdlab.dem.models import AbstractDEMModel, HertzMindlinDEM, LinearDEM, hertz_contact_time, linear_contact_time
from cfdlab.particles.container import ParticleContainer
from cfdlab.time.integrate import integrate

__all__ = [
    "DEM_ROWS",
    "dem_objective",
    "elastic_box_gas",
    "frictional_cluster",
    "hertz_mindlin_smoke_case",
    "linear_smoke_case",
    "make_hertz_mindlin_dem",
    "make_linear_dem",
    "max_approach_speed",
    "sliding_sphere",
    "sphere_state",
    "sphere_wall_impact",
    "two_sphere_collision",
]

FLOOR = PlaneWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
SMOKE_N = 8
SMOKE_STEPS = 100
SMOKE_RADIUS = 0.1
SMOKE_MASS = 1.0


def _positive(**kw: float | int) -> None:
    for name, val in kw.items():
        if not val > 0:
            raise ValueError(f"{name} must be > 0, got {val}")


def sphere_state(
    x: Any,
    *,
    radius: Any,
    mass: Any,
    v: Any = None,
    omega: Any = None,
    n_walls: int = 0,
    cap: int | None = None,
    dtype: Any = jnp.float64,
) -> DEMSpheres:
    """Build a ``DEMSpheres`` with the first ``m`` slots active, zero contact history and ``I = 2/5 m R^2``.

    Parameters
    ----------
    x : array of shape ``(m, 3)``
        Centres.
    radius, mass : float or array of shape ``(m,)``
        Radii and masses.
    v, omega : array of shape ``(m, 3)`` or None, default None
        Velocities and angular velocities (``None``: zero).
    n_walls : int, default 0
        Wall slots of the history (``len(contact.walls)`` of the model it is used with).
    cap : int or None, default None
        Slots (``None``: ``m``); slots beyond ``m`` are zero and inactive.
    dtype : dtype, default float64
        Floating dtype of every leaf.

    Returns
    -------
    DEMSpheres
        The state; volumes ``pi d^3 / 6``.

    Raises
    ------
    ValueError
        If ``cap < m`` or ``n_walls < 0``.
    """
    xs = np.asarray(x, float).reshape(-1, 3)
    m = xs.shape[0]
    cap = m if cap is None else int(cap)
    if cap < m:
        raise ValueError(f"cap={cap} is below the number of spheres {m}")
    if n_walls < 0:
        raise ValueError(f"n_walls must be >= 0, got {n_walls}")

    def pad(a: Any, shape: tuple[int, ...]) -> Any:
        out = np.zeros(shape)
        out[:m] = np.broadcast_to(np.asarray(a, float), (m, *shape[1:]))
        return jnp.asarray(out, dtype=dtype)

    r = np.broadcast_to(np.asarray(radius, float), (m,))
    ms = np.broadcast_to(np.asarray(mass, float), (m,))
    pc = ParticleContainer(
        positions=pad(xs, (cap, 3)),
        velocities=pad(0.0 if v is None else v, (cap, 3)),
        volumes=pad(np.pi * (2.0 * r) ** 3 / 6.0, (cap,)),
        active=jnp.asarray(np.arange(cap) < m),
        overflow=jnp.zeros((), bool),
        ndim=3,
    )
    return DEMSpheres(
        particles=pc,
        omega=pad(0.0 if omega is None else omega, (cap, 3)),
        radius=pad(r, (cap,)),
        mass=pad(ms, (cap,)),
        inertia=pad(0.4 * ms * r * r, (cap,)),
        xi=jnp.zeros((cap, cap, 3), dtype),
        xi_wall=jnp.zeros((cap, n_walls, 3), dtype),
        theta_r=jnp.zeros((cap, cap, 3), dtype),
        theta_r_wall=jnp.zeros((cap, n_walls, 3), dtype),
    )


def two_sphere_collision(v0: float | int = 1.0, *, radius: float | int = 1.0, mass: float | int = 1.0) -> DEMSpheres:
    """Two equal spheres touching at ``t = 0`` (``delta = 0``) and approaching head-on at relative speed ``v0``.

    Parameters
    ----------
    v0 : float, default 1
        Approach speed (each sphere moves at ``v0 / 2`` toward the other along ``x``).
    radius, mass : float, default 1
        Radius and mass of each sphere (``R* = R / 2``, ``m* = m / 2``).

    Returns
    -------
    DEMSpheres
        Centres ``(-R, 0, 0)`` and ``(R, 0, 0)``, no wall slots, zero total momentum.

    Raises
    ------
    ValueError
        If ``radius <= 0`` or ``mass <= 0``.
    """
    _positive(radius=radius, mass=mass)
    r, h = float(radius), 0.5 * float(v0)
    return sphere_state([[-r, 0.0, 0.0], [r, 0.0, 0.0]], v=[[h, 0.0, 0.0], [-h, 0.0, 0.0]], radius=r, mass=float(mass))


def sphere_wall_impact(
    v0: float | int = 1.0, *, radius: float | int = 1.0, mass: float | int = 1.0
) -> tuple[DEMSpheres, tuple[PlaneWall, ...]]:
    """One sphere touching the floor ``z = 0`` at ``t = 0`` (``delta = 0``) and moving into it at speed ``v0``.

    Parameters
    ----------
    v0 : float, default 1
        Impact speed.
    radius, mass : float, default 1
        Sphere radius and mass (``R* = R``, ``m* = m`` at the wall).

    Returns
    -------
    tuple of (DEMSpheres, tuple of PlaneWall)
        The state (centre ``(0, 0, R)``, velocity ``(0, 0, -v0)``, one wall slot) and ``(FLOOR,)``.

    Raises
    ------
    ValueError
        If ``radius <= 0`` or ``mass <= 0``.
    """
    _positive(radius=radius, mass=mass)
    r = float(radius)
    s = sphere_state([[0.0, 0.0, r]], v=[[0.0, 0.0, -float(v0)]], radius=r, mass=float(mass), n_walls=1)
    return s, (FLOOR,)


def _cube_side(n: int) -> int:
    k = round(n ** (1.0 / 3.0))
    if n < 1 or k**3 != n:
        raise ValueError(f"n must be a positive cube (k^3 spheres on a k x k x k lattice), got n={n}")
    return k


def _unit_lattice(n: int) -> Any:
    k = _cube_side(n)
    c = (np.arange(k) + 0.5) / k
    return np.stack(np.meshgrid(c, c, c, indexing="ij"), axis=-1).reshape(-1, 3)


def frictional_cluster(n: int, key: int) -> DEMSpheres:
    """Build the section 4 cluster: ``n = k^3`` spheres ``R = 0.1``, ``m = 1`` converging on the box centre.

    Parameters
    ----------
    n : int
        Number of spheres, a cube ``k^3`` (the rows use 8: the lattice ``{0.25, 0.75}^3``).
    key : int
        NumPy ``default_rng`` seed (the rows use 1).

    Returns
    -------
    DEMSpheres
        Centres ``x = 0.5 + 0.35 (x0 - 0.5)`` for the midpoint lattice ``x0`` of the unit cube (no position noise),
        then from one stream velocities ``-4 (x - 0.5) + 0.5 N(0, 1)`` and spins ``N(0, 1)``; density
        ``1 / (pi 0.2^3 / 6)``; no wall slots.

    Raises
    ------
    ValueError
        If ``n`` is not a positive cube.
    """
    x0 = _unit_lattice(n)
    x = 0.5 + 0.35 * (x0 - 0.5)
    rng = np.random.default_rng(key)
    v = -4.0 * (x - 0.5) + 0.5 * rng.standard_normal((n, 3))
    w = rng.standard_normal((n, 3))
    return sphere_state(x, v=v, omega=w, radius=SMOKE_RADIUS, mass=SMOKE_MASS)


def _box_walls() -> tuple[PlaneWall, ...]:
    lo = tuple(PlaneWall(point=(0.0, 0.0, 0.0), normal=tuple(float(i == k) for i in range(3))) for k in range(3))
    hi = tuple(PlaneWall(point=(1.0, 1.0, 1.0), normal=tuple(-float(i == k) for i in range(3))) for k in range(3))
    return lo + hi


def elastic_box_gas(n: int, key: int) -> tuple[DEMSpheres, tuple[PlaneWall, ...]]:
    """Build the P09-C08 gas: ``n = k^3`` spheres ``R = 0.1``, ``m = 1`` in the unit box with six plane walls.

    Parameters
    ----------
    n : int
        Number of spheres, a cube (the test uses 8).
    key : int
        NumPy ``default_rng`` seed (the test uses 0).

    Returns
    -------
    tuple of (DEMSpheres, tuple of PlaneWall)
        Centres: the midpoint lattice of the unit cube plus ``0.03 N(0, 1)``, then velocities ``N(0, 1)`` from the
        same stream, no spin, six wall slots; the walls ``x_k = 0`` and ``x_k = 1`` with inward normals.

    Raises
    ------
    ValueError
        If ``n`` is not a positive cube.
    """
    x0 = _unit_lattice(n)
    rng = np.random.default_rng(key)
    x = x0 + 0.03 * rng.standard_normal((n, 3))
    v = rng.standard_normal((n, 3))
    walls = _box_walls()
    return sphere_state(x, v=v, radius=SMOKE_RADIUS, mass=SMOKE_MASS, n_walls=len(walls)), walls


def max_approach_speed(s: DEMSpheres) -> float:
    """Return the largest normal approach speed ``max_{i<j} (v_i - v_j) . n_ij`` over active pairs.

    Parameters
    ----------
    s : DEMSpheres
        State with concrete leaves.

    Returns
    -------
    float
        The speed (negative when every pair separates), ``n_ij = (x_j - x_i) / |x_j - x_i|``.

    Raises
    ------
    ValueError
        If fewer than two slots are active.
    """
    act = np.asarray(s.particles.active)
    x = np.asarray(s.particles.positions)[act]
    v = np.asarray(s.particles.velocities)[act]
    m = x.shape[0]
    if m < 2:
        raise ValueError(f"max_approach_speed needs at least 2 active spheres, got {m}")
    i, j = np.triu_indices(m, 1)
    d = x[j] - x[i]
    n = d / np.linalg.norm(d, axis=1)[:, None]
    return float(np.max(np.sum((v[i] - v[j]) * n, axis=1)))


def dem_objective(
    model: AbstractDEMModel,
    stepper: DEMKDK,
    dt: float,
    n_steps: int,
    params: Any = None,
    *,
    checkpoint_inner: bool = True,
) -> Callable[[DEMSpheres], Scalar]:
    """Return ``J(s0) = mean |v|^2`` over the active slots of the state after ``n_steps`` steps of ``integrate``.

    Parameters
    ----------
    model : AbstractDEMModel
        Model.
    stepper : DEMKDK
        Time integrator.
    dt : float
        Time step (``> 0``).
    n_steps : int
        Number of steps (``>= 1``), as ``gcd(n_steps, 4)`` snapshots.
    params : PyTree, default None
        Physical parameters (``None``: ``{}``).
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
    _positive(dt=dt)
    n_snap = math.gcd(int(n_steps), 4)
    recorder = SnapshotRecorder((), int(n_steps) // n_snap)
    p = {} if params is None else params

    def objective(s0: DEMSpheres) -> Scalar:
        s, _ = integrate(
            model,
            stepper,
            s0,
            t0=0.0,
            dt=dt,
            n_snapshots=n_snap,
            recorder=recorder,
            params=p,
            checkpoint_inner=checkpoint_inner,
        )
        a = s.particles.active
        v2 = jnp.sum(s.particles.velocities**2, axis=-1)
        return jnp.sum(jnp.where(a, v2, jnp.zeros_like(v2))) / jnp.sum(a)

    return objective


def sliding_sphere(steps_per_period: int = 50) -> Case:
    """Build the P09-C09 case: a sphere sliding on the floor until it rolls (Coulomb friction, no initial spin).

    Parameters
    ----------
    steps_per_period : int, default 50
        ``dt = 2 pi sqrt(m / k_n) / steps_per_period`` (the gate also runs 100 and 200).

    Returns
    -------
    Case
        ``LinearDEM`` with ``LinearSpringDashpot(k_n = 1e3 m g / R, e = 1)``, ``mu = 0.3``, ``mu_r = 0``,
        ``k_t = (2/7) k_n``, ``gamma_t = 2 x 0.5 sqrt(k_t (2/7) m)`` and the floor; one sphere ``R = 0.01``,
        density 2500, at the equilibrium overlap ``delta_eq = m g / k_n`` with velocity ``(1, 0, 0)``; ``DEMKDK``;
        ``params = {"g": (0, 0, -9.81)}``; ``n_steps = ceil(3 t* / dt)`` with
        ``t* = v0 / (mu g (1 + m a^2 / I))``, ``a = R - delta_eq / 2``; the objective ``mean |v|^2``.

    Raises
    ------
    ValueError
        If ``steps_per_period < 1``.
    """
    if steps_per_period < 1:
        raise ValueError(f"steps_per_period must be >= 1, got {steps_per_period}")
    R, g, mu, v0 = 0.01, 9.81, 0.3, 1.0
    m = 2500.0 * 4.0 * math.pi * R**3 / 3.0
    k_n = 1e3 * m * g / R
    k_t = 2.0 / 7.0 * k_n
    gamma_t = 2.0 * 0.5 * math.sqrt(k_t * 2.0 / 7.0 * m)
    cm = ContactModel(
        normal=LinearSpringDashpot(k_n=k_n, e=1.0), mu=mu, gamma_t=gamma_t, mu_r=0.0, k_t_linear=k_t, walls=(FLOOR,)
    )
    model = LinearDEM(contact=cm, cap=1)
    d_eq = m * g / k_n
    s0 = sphere_state([[0.0, 0.0, R - d_eq]], v=[[v0, 0.0, 0.0]], radius=R, mass=m, n_walls=1)
    dt = 2.0 * math.pi * math.sqrt(m / k_n) / steps_per_period
    a = R - d_eq / 2.0
    t_star = v0 / (mu * g * (1.0 + m * a * a / (0.4 * m * R * R)))
    n_steps = math.ceil(3.0 * t_star / dt)
    params = {"g": jnp.asarray([0.0, 0.0, -g])}
    stepper = DEMKDK()
    return Case(model, stepper, s0, params, dt, n_steps, dem_objective(model, stepper, dt, n_steps, params))


def _row_contact(normal: LinearSpringDashpot | HertzMindlin, k_t: float | None) -> ContactModel:
    return ContactModel(normal=normal, mu=0.5, gamma_t=2.0, mu_r=0.1, k_t_linear=k_t, walls=())


def make_linear_dem(**kw: Any) -> LinearDEM:
    """Build the ``dem.linear.kdk`` row model (section 4); keywords override the row values.

    Parameters
    ----------
    **kw
        ``LinearDEM`` fields: ``contact`` (row: ``LinearSpringDashpot(k_n = 1e3, e = 0.5)``, ``mu = 0.5``,
        ``k_t = 200``, ``gamma_t = 2``, ``mu_r = 0.1``, no walls) and ``cap`` (row: 8).

    Returns
    -------
    LinearDEM
        The model.
    """
    contact = _row_contact(LinearSpringDashpot(k_n=1e3, e=0.5), 200.0)
    return LinearDEM(**{"contact": contact, "cap": SMOKE_N, **kw})


def make_hertz_mindlin_dem(**kw: Any) -> HertzMindlinDEM:
    """Build the ``dem.hertz_mindlin.kdk`` row model (section 4); keywords override the row values.

    Parameters
    ----------
    **kw
        ``HertzMindlinDEM`` fields: ``contact`` (row: ``HertzMindlin(E = 2e3 (1 - 0.3^2), nu_p = 0.3, alpha_T =
        0.3)``, so ``E* = 1e3``, the Mindlin tangential stiffness (``k_t_linear = None``), ``mu = 0.5``,
        ``gamma_t = 2``, ``mu_r = 0.1``, no walls) and ``cap`` (row: 8).

    Returns
    -------
    HertzMindlinDEM
        The model.
    """
    contact = _row_contact(HertzMindlin(E=2e3 * (1 - 0.3**2), nu_p=0.3, alpha_T=0.3), None)
    return HertzMindlinDEM(**{"contact": contact, "cap": SMOKE_N, **kw})


def _smoke(model: AbstractDEMModel, dt: float) -> Case:
    s0 = frictional_cluster(SMOKE_N, 1)
    stepper = DEMKDK()
    return Case(model, stepper, s0, {}, dt, SMOKE_STEPS, dem_objective(model, stepper, dt, SMOKE_STEPS))


def linear_smoke_case() -> Case:
    """Smoke case of ``dem.linear.kdk``: the 8-sphere cluster, ``DEMKDK``, ``dt = t_c / 40`` (``m* = 0.5``), 100 steps.

    Returns
    -------
    Case
        ``make_linear_dem()`` on ``frictional_cluster(8, 1)``, ``params = {}``, the checkpointed objective;
        ``t_c = linear_contact_time(1e3, 0.5, 0.5)``.
    """
    return _smoke(make_linear_dem(), linear_contact_time(1e3, 0.5, 0.5) / 40)


def hertz_mindlin_smoke_case() -> Case:
    """Smoke case of ``dem.hertz_mindlin.kdk``: as the linear case with ``dt = t_c / 40`` of the Hertz law.

    Returns
    -------
    Case
        ``t_c = hertz_contact_time(E*, 0.05, 0.5, v)`` at ``R* = 0.05``, ``m* = 0.5`` and the largest pair approach
        speed ``v`` of the initial state (``max_approach_speed``).
    """
    model = make_hertz_mindlin_dem()
    law: Any = model.contact.normal  # HertzMindlin (fixed by make_hertz_mindlin_dem)
    v = max_approach_speed(frictional_cluster(SMOKE_N, 1))
    return _smoke(model, float(hertz_contact_time(law.e_star, 0.05, 0.5, v)) / 40)


DEM_ROWS: tuple[SolverEntry, ...] = (
    SolverEntry(metadata=LinearDEM.metadata, factory=make_linear_dem, smoke_case=linear_smoke_case),
    SolverEntry(metadata=HertzMindlinDEM.metadata, factory=make_hertz_mindlin_dem, smoke_case=hertz_mindlin_smoke_case),
)
