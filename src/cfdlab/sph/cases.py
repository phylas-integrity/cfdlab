"""SPH case builders and the registry rows of the WCSPH and delta-WCSPH models (contract sections 3.8 and 4).

Discretization
    Builders return ``SPHState`` objects on cell-centred lattices ``x = (k + 1/2) dx`` (``dx = 1/n`` on the unit
    box), optionally perturbed by normal noise, with reference volumes ``dx^d`` (masses ``rho0 dx^d``). Tank and
    dam-break states add ``wall_layers`` dummy particles (3 layers on the bottom and both sides) and a hydrostatic
    initial density ``eos.density(rho0 g (H - y))``.
Design order
    Not applicable (builders). The rows' models claim no spatial order; ``PredictorKDK`` is order 2.
AD modes
    The smoke ``objective`` is ``s0 -> mean |v_fluid(T)|^2`` (``sph_objective``) through ``cfdlab.time.integrate``
    with 4 snapshots of ``n_steps / 4`` steps and ``checkpoint_inner=True``. AD tests reach it only through
    ``cfdlab.registry.admodes.require_ad_mode``.
Invariants
    Both rows claim ``conservation`` (linear momentum of the periodic, wall-free smoke state; ``P(0)`` about
    ``(0.5, 0.2)``, the mean flow, so the claim is not vacuous).
Limitations
    2D builders (the models also run in 3D); the smoke cases test properties, not accuracy. ``h_ratio`` of
    ``periodic_box_state`` and ``taylor_green_state`` is validated but does not enter the state (the smoothing length
    belongs to the model built with ``h = h_ratio dx``).

References
----------
- Martin, J. C. and Moyce, W. J. (1952). An experimental study of the collapse of liquid columns on a rigid
  horizontal plane. Phil. Trans. R. Soc. A 244, 312-324. doi:10.1098/rsta.1952.0006
- Adami, S., Hu, X. Y. and Adams, N. A. (2012). A generalized wall boundary condition for smoothed particle
  hydrodynamics. J. Comput. Phys. 231, 7057-7075. doi:10.1016/j.jcp.2012.05.005
"""

import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray, Scalar

from cfdlab.core.interfaces import Case, SnapshotRecorder, SolverEntry
from cfdlab.particles.cell_list import CellListSpec
from cfdlab.particles.container import ParticleContainer
from cfdlab.particles.kdk import PredictorKDK
from cfdlab.sph.delta_sph import DeltaWCSPH
from cfdlab.sph.eos import TaitEOS
from cfdlab.sph.kernels import WendlandC2
from cfdlab.sph.walls import DummyWall, SPHState, wall_layers
from cfdlab.sph.wcsph import WCSPH, AbstractSPHModel
from cfdlab.time.integrate import integrate

__all__ = [
    "SPH_ROWS",
    "dam_break_state",
    "deltawcsph_smoke_case",
    "droplet_state",
    "front_position",
    "hydrostatic_tank_state",
    "make_deltawcsph",
    "make_wcsph_av",
    "periodic_box_state",
    "perturbed_lattice",
    "sph_objective",
    "sph_smoke_objective",
    "taylor_green_state",
    "wcsph_av_smoke_case",
]

TAU = 2.0 * math.pi
SMOKE_N = 16
"""Lattice size of the smoke cases (16 x 16 particles on the periodic unit box)."""
SMOKE_STEPS = 100
"""Steps of the smoke cases (section 4)."""


def perturbed_lattice(n: int, ndim: int, *, amplitude: float, key: PRNGKeyArray) -> Float[Array, "m ndim"]:
    """Cell-centred lattice of the unit box plus normal noise.

    Parameters
    ----------
    n : int
        Points per axis, ``>= 1``.
    ndim : int
        Dimension, 1 to 3.
    amplitude : float
        Noise amplitude (standard deviation per component).
    key : PRNGKeyArray
        Noise key; the noise is ``amplitude * jax.random.normal(key, (n^ndim, ndim))``.

    Returns
    -------
    Array of shape ``(n^ndim, ndim)``
        ``(k + 1/2) / n`` in lexicographic (``ij``) order plus the noise.

    Raises
    ------
    ValueError
        If ``n < 1`` or ``ndim`` is outside 1..3.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if not 1 <= ndim <= 3:
        raise ValueError(f"ndim must be 1, 2 or 3, got {ndim}")
    k = (jnp.arange(n) + 0.5) / n
    x = jnp.stack(jnp.meshgrid(*([k] * ndim), indexing="ij"), axis=-1).reshape(-1, ndim)
    return x + amplitude * jax.random.normal(key, x.shape, x.dtype)


def _state(x: Array, v: Array, rho: Array, vol: float, is_wall: Array | None = None) -> SPHState:
    m = x.shape[0]
    c = ParticleContainer(
        positions=x,
        velocities=v,
        volumes=jnp.full(m, vol, x.dtype),
        active=jnp.ones(m, bool),
        overflow=jnp.zeros((), bool),
        ndim=x.shape[1],
    )
    wall = jnp.zeros(m, bool) if is_wall is None else is_wall
    return SPHState(particles=c, rho=rho, is_wall=wall, nl_overflow=jnp.zeros((), bool))


def _check_h_ratio(h_ratio: float) -> None:
    if not h_ratio > 0:
        raise ValueError(f"h_ratio must be > 0, got {h_ratio}")


def periodic_box_state(n: int, *, h_ratio: float, key: PRNGKeyArray, mean_flow: tuple[float, ...]) -> SPHState:
    """Perturbed lattice on the periodic unit square with a smooth shear flow plus a mean flow (section 4 rows).

    Parameters
    ----------
    n : int
        Lattice size (``n x n`` particles, ``dx = 1/n``).
    h_ratio : float
        ``h / dx`` of the model the state is used with (validated, ``> 0``; not used by the state).
    key : PRNGKeyArray
        Split in two: position noise ``0.1 dx N(0, 1)`` and density noise ``0.01 N(0, 1)``.
    mean_flow : tuple of 2 float
        Uniform velocity added to the shear field.

    Returns
    -------
    SPHState
        ``v = (sin 2 pi y, 0.3 cos 2 pi x) + mean_flow``, ``rho = 1 + 0.01 N(0, 1)``, volumes ``1/n^2``, no walls.

    Raises
    ------
    ValueError
        If ``h_ratio <= 0``, ``mean_flow`` does not have 2 entries, or from ``perturbed_lattice``.
    """
    _check_h_ratio(h_ratio)
    if len(mean_flow) != 2:
        raise ValueError(f"mean_flow must have 2 entries, got {mean_flow}")
    k1, k2 = jax.random.split(key)
    x = perturbed_lattice(n, 2, amplitude=0.1 / n, key=k1)
    v = jnp.stack([jnp.sin(TAU * x[:, 1]), 0.3 * jnp.cos(TAU * x[:, 0])], axis=-1) + jnp.asarray(mean_flow, x.dtype)
    rho = 1.0 + 0.01 * jax.random.normal(k2, (x.shape[0],), x.dtype)
    return _state(x, v, rho, 1.0 / n**2)


def droplet_state(n: int, *, omega: float, key: PRNGKeyArray) -> SPHState:
    """Square patch of side 1 centred at ``(1/2, 1/2)`` in rigid rotation plus a drift and noise (no walls).

    Parameters
    ----------
    n : int
        Lattice size (``n x n`` particles).
    omega : float
        Angular velocity of the rigid rotation.
    key : PRNGKeyArray
        Velocity noise key.

    Returns
    -------
    SPHState
        ``v = omega (-(y - 1/2), x - 1/2) + (0.3, 0.1) + 0.2 N(0, 1)``, ``rho = 1``, volumes ``1/n^2``.

    Raises
    ------
    ValueError
        From ``perturbed_lattice``.
    """
    x = perturbed_lattice(n, 2, amplitude=0.0, key=key)
    rigid = omega * jnp.stack([-(x[:, 1] - 0.5), x[:, 0] - 0.5], axis=-1) + jnp.asarray([0.3, 0.1], x.dtype)
    v = rigid + 0.2 * jax.random.normal(key, x.shape, x.dtype)
    return _state(x, v, jnp.ones(x.shape[0], x.dtype), 1.0 / n**2)


def _tank(
    nx: int,
    dx: float,
    fluid_w: float,
    fluid_h: float,
    box: tuple[float, float],
    n_layers: int,
    g: float,
    free_slip: bool = False,
    **extra: Any,
) -> tuple[SPHState, dict[str, Any]]:
    """Fluid block ``[0, fluid_w] x [0, fluid_h]`` in a walled box ``[0, box_w] x [0, box_h]`` (open top)."""
    if nx < 2:
        raise ValueError(f"nx must be >= 2, got {nx}")
    if not g > 0:
        raise ValueError(f"g must be > 0, got {g}")
    nxf = math.ceil(round(fluid_w / dx, 9) - 0.5)
    nyf = math.ceil(round(fluid_h / dx, 9) - 0.5)
    xs = (jnp.arange(nxf) + 0.5) * dx
    ys = (jnp.arange(nyf) + 0.5) * dx
    fluid = jnp.stack(jnp.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
    walls = wall_layers((0.0, 0.0), box, dx, n_layers, ("left", "right", "bottom"))
    x = jnp.concatenate([fluid, walls.astype(fluid.dtype)], axis=0)
    is_wall = jnp.concatenate([jnp.zeros(fluid.shape[0], bool), jnp.ones(walls.shape[0], bool)])
    rho0 = 1.0
    c0 = 10.0 * math.sqrt(g * fluid_h)
    eos = TaitEOS(rho0=rho0, c0=c0)
    rho = eos.density(rho0 * g * (fluid_h - x[:, 1]))
    h = 1.3 * dx
    pad = n_layers * dx
    spec = CellListSpec(
        lower=(-pad, -pad),
        upper=(box[0] + pad, 1.6 * box[1]),
        periodic=(False, False),
        cutoff=2.0 * h,
        max_per_cell=16,
        max_neighbours=48,
        ndim=2,
    )
    s = _state(x, jnp.zeros_like(x), rho, dx * dx, is_wall)
    cfg: dict[str, Any] = {
        "g": jnp.asarray([0.0, -g], x.dtype),
        "h": h,
        "c0": c0,
        "dx": dx,
        "rho0": rho0,
        "eos": eos,
        "spec": spec,
        "wall": DummyWall(n_layers=n_layers, free_slip=free_slip),
        "dt": 0.25 * h / c0,
        **extra,
    }
    return s, cfg


def hydrostatic_tank_state(nx: int, *, n_layers: int = 3, g: float = 1.0) -> tuple[SPHState, dict[str, Any]]:
    """Fluid at rest in a tank (P09-C03): ``[0, 1] x [0, H]``, ``H = 1/2``, dummy walls to ``y = 1.5 H``.

    Parameters
    ----------
    nx : int
        Particles across the tank, ``dx = 1/nx`` (``>= 2``).
    n_layers : int, default 3
        Dummy wall layers on the bottom and both sides.
    g : float, default 1
        Gravity magnitude (``> 0``), acting along ``-y``.

    Returns
    -------
    tuple of (SPHState, dict)
        The state (fluid slots first, then walls; ``v = 0``; ``rho = eos.density(rho0 g (H - y))`` on every slot) and
        the configuration: ``g`` (array), ``h = 1.3 dx``, ``c0 = 10 sqrt(g H)`` (``Ma = 0.1``), ``dx``, ``rho0 = 1``,
        ``eos``, ``spec`` (bounded ``CellListSpec``, cutoff ``2h``), ``wall`` (``DummyWall``), ``dt = 0.25 h / c0``
        and ``H``.

    Raises
    ------
    ValueError
        If ``nx < 2``, ``g <= 0`` or from ``wall_layers``.
    """
    H = 0.5
    dx = 1.0 / nx
    return _tank(nx, dx, 1.0, H, (1.0, 1.5 * H), n_layers, g, H=H)


def dam_break_state(
    nx: int, *, n_layers: int = 3, g: float = 1.0, free_slip: bool = False
) -> tuple[SPHState, dict[str, Any]]:
    """Dam break (P09-C05): column ``a x 2a`` (``a = 1``) in the corner of a tank ``4a x 2.5a`` (open top).

    Parameters
    ----------
    nx : int
        Particles across the column, ``dx = a / nx`` (``>= 2``).
    n_layers : int, default 3
        Dummy wall layers on the bottom and both sides.
    g : float, default 1
        Gravity magnitude (``> 0``).
    free_slip : bool, default False
        Free-slip dummy walls (``DummyWall(free_slip=True)``, no viscous wall force) instead of no slip; the P09-C05
        gate case (human ruling 2026-11-26, docs/decisions/gates.md). The state is the same either way.

    Returns
    -------
    tuple of (SPHState, dict)
        The state (``2 nx^2`` fluid slots, then walls; hydrostatic density with ``H = 2a``) and the configuration of
        ``hydrostatic_tank_state`` with ``c0 = 10 sqrt(2 g a)``, plus ``a`` and ``H = 2a``.

    Raises
    ------
    ValueError
        If ``nx < 2``, ``g <= 0`` or from ``wall_layers``.
    """
    a = 1.0
    dx = a / nx
    return _tank(nx, dx, a, 2.0 * a, (4.0 * a, 2.5 * a), n_layers, g, free_slip, a=a, H=2.0 * a)


def taylor_green_state(n: int, *, h_ratio: float) -> tuple[SPHState, Float[Array, "m ndim"]]:
    """Taylor-Green vortex on the regular periodic lattice (P09-C04), ``rho = 1``, volumes ``dx^2``.

    Parameters
    ----------
    n : int
        Lattice size.
    h_ratio : float
        ``h / dx`` of the model (validated, ``> 0``; not used by the state).

    Returns
    -------
    tuple of (SPHState, Array of shape ``(n^2, 2)``)
        The state with ``u = -cos 2 pi x sin 2 pi y``, ``v = sin 2 pi x cos 2 pi y`` and the lattice positions.

    Raises
    ------
    ValueError
        If ``h_ratio <= 0`` or from ``perturbed_lattice``.
    """
    _check_h_ratio(h_ratio)
    x = perturbed_lattice(n, 2, amplitude=0.0, key=jax.random.key(0))
    cx, sx = jnp.cos(TAU * x[:, 0]), jnp.sin(TAU * x[:, 0])
    cy, sy = jnp.cos(TAU * x[:, 1]), jnp.sin(TAU * x[:, 1])
    v = jnp.stack([-cx * sy, sx * cy], axis=-1)
    return _state(x, v, jnp.ones(x.shape[0], x.dtype), 1.0 / n**2), x


def front_position(s: SPHState, *, floor_y: float, dx: float) -> Float[Array, ""]:
    """Surge front: the largest ``x`` of fluid particles with ``y < floor_y + 2 dx``, plus ``dx / 2``.

    Parameters
    ----------
    s : SPHState
        State.
    floor_y : float
        Floor height.
    dx : float
        Particle spacing (``> 0``).

    Returns
    -------
    Array of shape ``()``
        Front position (``-inf`` if no fluid particle is near the floor).

    Raises
    ------
    ValueError
        If ``dx <= 0``.
    """
    if not dx > 0:
        raise ValueError(f"dx must be > 0, got {dx}")
    x = s.particles.positions
    sel = s.particles.active & ~s.is_wall & (x[:, 1] < floor_y + 2.0 * dx)
    return jnp.max(jnp.where(sel, x[:, 0], jnp.full_like(x[:, 0], -jnp.inf))) + 0.5 * dx


def sph_objective(s: SPHState) -> Scalar:
    """Mean ``|v|^2`` over the fluid slots (the rows' quantity of interest).

    Parameters
    ----------
    s : SPHState
        State.

    Returns
    -------
    Scalar
        ``sum_f |v_f|^2 / n_f`` over active non-wall slots.
    """
    f = s.particles.active & ~s.is_wall
    v2 = jnp.sum(s.particles.velocities**2, axis=-1)
    return jnp.sum(jnp.where(f, v2, jnp.zeros_like(v2))) / jnp.sum(f)


def _smoke_spec(h: float) -> CellListSpec:
    return CellListSpec(
        lower=(0.0, 0.0),
        upper=(1.0, 1.0),
        periodic=(True, True),
        cutoff=2.0 * h,
        max_per_cell=16,
        max_neighbours=32,
        ndim=2,
    )


def _row_kwargs(kw: dict[str, Any]) -> dict[str, Any]:
    h = 1.3 / SMOKE_N
    base: dict[str, Any] = {
        "kernel": WendlandC2(ndim=2),
        "eos": TaitEOS(rho0=1.0, c0=10.0),
        "spec": _smoke_spec(h),
        "h": h,
        "cap": SMOKE_N * SMOKE_N,
        "nu": 0.0,
        "eta": 0.01,
        "wall": None,
        "ops_pair": 120,
    }
    return {**base, **kw}


def make_deltawcsph(**kw: Any) -> DeltaWCSPH:
    """Build the ``sph.deltawcsph.wendland2.kdk`` row model (section 4); keywords override the row values.

    Parameters
    ----------
    **kw
        ``DeltaWCSPH`` fields. Defaults: Wendland C2 (2D), ``TaitEOS(rho0 = 1, c0 = 10)``, the periodic unit-box
        ``CellListSpec(cutoff = 2h, max_per_cell = 16, max_neighbours = 32)``, ``h = 1.3 / 16``, ``cap = 256``,
        ``alpha = 0``, ``nu = 0``, ``eta = 0.01``, ``delta = 0.1``, no wall, ``ops_pair = 120``.

    Returns
    -------
    DeltaWCSPH
        The model.

    Raises
    ------
    ValueError
        From ``DeltaWCSPH``.
    """
    return DeltaWCSPH(**_row_kwargs({"alpha": 0.0, "delta": 0.1, **kw}))


def make_wcsph_av(**kw: Any) -> WCSPH:
    """Build the ``sph.wcsph.av.wendland2.kdk`` row model (section 4): as ``make_deltawcsph`` with ``alpha = 0.1``.

    Parameters
    ----------
    **kw
        ``WCSPH`` fields overriding the row values.

    Returns
    -------
    WCSPH
        The model.

    Raises
    ------
    ValueError
        From ``WCSPH``.
    """
    return WCSPH(**_row_kwargs({"alpha": 0.1, **kw}))


def sph_smoke_objective(
    model: AbstractSPHModel, stepper: PredictorKDK, dt: float, n_steps: int, *, checkpoint_inner: bool = True
) -> Callable[[SPHState], Scalar]:
    """Return ``J(s0) = sph_objective(s(T))`` through ``integrate`` (4 snapshots of ``n_steps / 4`` steps).

    Parameters
    ----------
    model : AbstractSPHModel
        Model.
    stepper : PredictorKDK
        Time integrator.
    dt : float
        Time step (``> 0``).
    n_steps : int
        Number of steps (``>= 1``).
    checkpoint_inner : bool, default True
        Rematerialise the inner steps in reverse mode (``vjp_checkpointed``); ``False`` gives the unrolled objective.

    Returns
    -------
    callable
        ``J``, a scalar function of the initial state.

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
            stepper,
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


def _smoke(model: AbstractSPHModel) -> Case:
    s0 = periodic_box_state(SMOKE_N, h_ratio=1.3, key=jax.random.key(0), mean_flow=(0.5, 0.2))
    dt = 0.25 * model.h / 13.0
    stepper = PredictorKDK()
    return Case(model, stepper, s0, {}, dt, SMOKE_STEPS, sph_smoke_objective(model, stepper, dt, SMOKE_STEPS))


def deltawcsph_smoke_case() -> Case:
    """Smoke case of ``sph.deltawcsph.wendland2.kdk`` (section 4).

    Returns
    -------
    Case
        ``make_deltawcsph()`` on ``periodic_box_state(16, key = key(0), mean_flow = (0.5, 0.2))``, ``PredictorKDK``,
        ``dt = 0.25 h / 13``, 100 steps, ``params = {}``, the checkpointed objective.
    """
    return _smoke(make_deltawcsph())


def wcsph_av_smoke_case() -> Case:
    """Smoke case of ``sph.wcsph.av.wendland2.kdk`` (section 4): as ``deltawcsph_smoke_case`` with ``make_wcsph_av``.

    Returns
    -------
    Case
        The smoke case.
    """
    return _smoke(make_wcsph_av())


SPH_ROWS: tuple[SolverEntry, ...] = (
    SolverEntry(metadata=DeltaWCSPH.metadata, factory=make_deltawcsph, smoke_case=deltawcsph_smoke_case),
    SolverEntry(metadata=WCSPH.metadata, factory=make_wcsph_av, smoke_case=wcsph_av_smoke_case),
)
