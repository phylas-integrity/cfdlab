"""Vortex-method case builders and the registry rows of the vortex family (contract sections 3.9 and 4).

Builders return ``BlobState`` s: the counter-rotating and co-rotating pairs, Kirchhoff's elliptic vortex on an
elliptical-polar midpoint lattice, the Lamb-Oseen lattice, the PSE Lamb-Oseen lattice, and the 8 x 8 smoke lattice of
the three rows. ``VORTEX_ROWS`` holds the ``vortex.blobs.gaussian.rk4``, ``vortex.pse.gaussian.rk4`` and
``vortex.vic.m4.rk4`` entries; each smoke objective is ``mean |x|^2 + 100 mean Gamma^2`` over the active slots of
the final state of ``integrate(..., checkpoint_inner)`` (``gcd(n_steps, 4)`` snapshots).

Design order, AD modes and invariants: those of the models (``cfdlab.vortex.blobs``, ``pse``, ``vic``).

Limitations: builders are setup code (concrete arguments, NumPy), not traced.

References
----------
- Leonard, A. (1980). doi:10.1016/0021-9991(80)90040-6
- Lamb, H. (1906). Hydrodynamics, 3rd ed., Cambridge University Press, Art. 159 (Kirchhoff's elliptic vortex; no DOI).
"""

import math
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
from jaxtyping import Scalar

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, Case, SnapshotRecorder, SolverEntry
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.particles.container import ParticleContainer
from cfdlab.time.integrate import integrate
from cfdlab.vortex.blobs import BlobState, GaussianBlobs
from cfdlab.vortex.pse import PSE
from cfdlab.vortex.stepping import FloatRK4
from cfdlab.vortex.vic import M4Prime, VICRemeshStepper, VortexInCell

__all__ = [
    "VORTEX_ROWS",
    "blob_state",
    "corotating_pair",
    "counter_rotating_pair",
    "kirchhoff_ellipse",
    "lamb_oseen_lattice",
    "pse_lattice",
    "smoke_lattice",
    "vortex_objective",
]

PSE_PROBE_RADIUS = 3.0  # the r < 3 disk of P09-C06 test_pse_rate_order
PSE_KERNEL_REACH = 6.0  # exp(-36) < 1e-15: PSE neighbours beyond 6 eps do not contribute


def _positive(**kw: float | int) -> None:
    for name, val in kw.items():
        if not val > 0:
            raise ValueError(f"{name} must be > 0, got {val}")


def blob_state(
    x: Any,
    gamma: Any,
    sigma2: Any,
    volumes: Any,
    cap: int | None = None,
) -> BlobState:
    """Build a float64 ``BlobState`` with the first ``m`` slots active and the rest zero and inactive.

    Parameters
    ----------
    x : array of shape ``(m, 2)``
        Blob centres.
    gamma, sigma2, volumes : array of shape ``(m,)``
        Circulations, squared cores and quadrature weights.
    cap : int or None, default None
        Slots (``None``: ``m``).

    Returns
    -------
    BlobState
        The state (zero velocities, no overflow).

    Raises
    ------
    ValueError
        If ``cap < m``.
    """
    m = int(np.shape(x)[0])
    cap = m if cap is None else int(cap)
    if cap < m:
        raise ValueError(f"cap={cap} is below the number of blobs {m}")

    def pad(a: Any, shape: tuple[int, ...]) -> Any:
        out = np.zeros(shape)
        out[:m] = a
        return jnp.asarray(out)

    xs = pad(x, (cap, 2))
    p = ParticleContainer(
        positions=xs,
        velocities=jnp.zeros_like(xs),
        volumes=pad(volumes, (cap,)),
        active=jnp.asarray(np.arange(cap) < m),
        overflow=jnp.zeros((), bool),
        ndim=2,
    )
    return BlobState(particles=p, gamma=pad(gamma, (cap,)), sigma2=pad(sigma2, (cap,)))


def _pair(x: list[list[float]], gamma: list[float], sigma: float) -> BlobState:
    s2 = sigma * sigma
    return blob_state(np.asarray(x), np.asarray(gamma), np.full(2, s2), np.full(2, 2.0 * math.pi * s2))


def counter_rotating_pair(d: float, sigma: float, gamma: float) -> BlobState:
    """Blobs ``+gamma`` at ``(0, d/2)`` and ``-gamma`` at ``(0, -d/2)`` (translating in ``+x`` for ``gamma > 0``).

    Parameters
    ----------
    d : float
        Separation.
    sigma : float
        Core size of both blobs.
    gamma : float
        Circulation magnitude.

    Returns
    -------
    BlobState
        Two slots; volumes ``2 pi sigma^2`` (the blob's effective area).

    Raises
    ------
    ValueError
        If ``d <= 0`` or ``sigma <= 0``.
    """
    _positive(d=d, sigma=sigma)
    return _pair([[0.0, 0.5 * d], [0.0, -0.5 * d]], [gamma, -gamma], sigma)


def corotating_pair(d: float, sigma: float, gamma: float) -> BlobState:
    """Equal blobs ``gamma`` at ``(-d/2, 0)`` and ``(d/2, 0)`` (rotating about the origin).

    Parameters
    ----------
    d : float
        Separation.
    sigma : float
        Core size of both blobs.
    gamma : float
        Circulation of each blob.

    Returns
    -------
    BlobState
        Two slots; volumes ``2 pi sigma^2``.

    Raises
    ------
    ValueError
        If ``d <= 0`` or ``sigma <= 0``.
    """
    _positive(d=d, sigma=sigma)
    return _pair([[-0.5 * d, 0.0], [0.5 * d, 0.0]], [gamma, gamma], sigma)


def kirchhoff_ellipse(a: float, b: float, omega: float, n_rho: int, *, core_ratio: float = 1.0) -> BlobState:
    """Kirchhoff's elliptic vortex patch on an elliptical-polar midpoint lattice (section 3.9).

    Parameters
    ----------
    a, b : float
        Semi-axes along ``x`` and ``y``.
    omega : float
        Uniform vorticity of the patch.
    n_rho : int
        Radial levels; ``n_theta = 4 n_rho`` angles.
    core_ratio : float, default 1
        ``sigma = core_ratio a / n_rho``.

    Returns
    -------
    BlobState
        ``4 n_rho^2`` blobs at ``x = a rho cos theta``, ``y = b rho sin theta`` with midpoint ``rho, theta``,
        ``Gamma = omega a b rho d_rho d_theta`` (volumes ``a b rho d_rho d_theta``), so ``sum Gamma = pi a b omega``.

    Raises
    ------
    ValueError
        If ``a``, ``b``, ``core_ratio`` or ``n_rho`` is not positive.
    """
    _positive(a=a, b=b, core_ratio=core_ratio, n_rho=n_rho)
    n_theta = 4 * n_rho
    d_rho, d_theta = 1.0 / n_rho, 2.0 * math.pi / n_theta
    rho = (np.arange(n_rho) + 0.5) * d_rho
    theta = (np.arange(n_theta) + 0.5) * d_theta
    rr, tt = (q.reshape(-1) for q in np.meshgrid(rho, theta, indexing="ij"))
    x = np.stack([a * rr * np.cos(tt), b * rr * np.sin(tt)], axis=-1)
    vol = a * b * rr * d_rho * d_theta
    sigma = core_ratio * a / n_rho
    return blob_state(x, omega * vol, np.full(rr.size, sigma * sigma), vol)


def _square_lattice(h: float, extent: float) -> Any:
    k = np.arange(-math.floor(extent / h + 1e-9), math.floor(extent / h + 1e-9) + 1) * h
    return np.stack(np.meshgrid(k, k, indexing="ij"), axis=-1).reshape(-1, 2)


def lamb_oseen_lattice(h: float, c0: float, L: float) -> BlobState:  # why: contract signature name
    """Lamb-Oseen vortex (``Gamma = 1``) sampled on the lattice ``k h`` in ``[-L, L]^2`` with cores ``sigma0 = h``.

    Parameters
    ----------
    h : float
        Lattice spacing.
    c0 : float
        ``c = 4 nu t`` of the sampled vortex, ``omega_LO = exp(-r^2 / c) / (pi c)``.
    L : float
        Half-width of the lattice (at least ``h``).

    Returns
    -------
    BlobState
        ``Gamma_i = h^2 omega_LO(x_i)``, volumes ``h^2``, ``sigma2 = h^2``; slots with ``Gamma_i < 1e-16 max Gamma``
        dropped. The blob sum represents the variance ``c0 / 2 + h^2`` (an ``O(h^2)`` smoothing offset).

    Raises
    ------
    ValueError
        If ``h <= 0``, ``c0 <= 0`` or ``L < h``.
    """
    _positive(h=h, c0=c0)
    if not h <= L:
        raise ValueError(f"L must be >= h, got L={L}, h={h}")
    x = _square_lattice(h, L)
    g = h * h * np.exp(-np.sum(x * x, axis=1) / c0) / (math.pi * c0)
    keep = g >= 1e-16 * g.max()
    n = int(keep.sum())
    return blob_state(x[keep], g[keep], np.full(n, h * h), np.full(n, h * h))


def pse_lattice(h: float, eps_ratio: float, c: float) -> BlobState:
    """Lamb-Oseen vorticity ``exp(-r^2 / c) / (pi c)`` on the lattice ``k h`` inside ``r < 3 + 6 eps`` (PSE rates).

    Parameters
    ----------
    h : float
        Lattice spacing.
    eps_ratio : float
        ``eps = eps_ratio h`` (the exchange width the PSE model is built with).
    c : float
        Vortex parameter.

    Returns
    -------
    BlobState
        ``Gamma_i = h^2 omega(x_i)``, volumes ``h^2``, cores ``sigma = eps``; every PSE neighbour (within ``6 eps``) of
        a particle in ``r < 3`` is present, so the exchange there is not truncated by the lattice.

    Raises
    ------
    ValueError
        If ``h``, ``eps_ratio`` or ``c`` is not positive.
    """
    _positive(h=h, eps_ratio=eps_ratio, c=c)
    eps = eps_ratio * h
    reach = PSE_PROBE_RADIUS + PSE_KERNEL_REACH * eps
    x = _square_lattice(h, reach)
    r2 = np.sum(x * x, axis=1)
    x = x[r2 < reach * reach]
    r2 = np.sum(x * x, axis=1)
    n = x.shape[0]
    return blob_state(x, h * h * np.exp(-r2 / c) / (math.pi * c), np.full(n, eps * eps), np.full(n, h * h))


def smoke_lattice(cap: int) -> BlobState:
    """Build the section 4 smoke lattice: 8 x 8 blobs, spacing 0.075 from 0.2, ``default_rng(0)`` noise.

    Parameters
    ----------
    cap : int
        Slots (``>= 64``); slots beyond 64 inactive.

    Returns
    -------
    BlobState
        Positions ``0.2 + 0.075 k + 0.01 N(0, 1)``, then ``Gamma = 0.02 (1 + 0.5 N(0, 1))`` from the same stream,
        ``sigma2 = 0.01``, volumes ``0.075^2``.

    Raises
    ------
    ValueError
        If ``cap < 64``.
    """
    rng = np.random.default_rng(0)
    k = 0.2 + 0.075 * np.arange(8)
    x = np.stack(np.meshgrid(k, k, indexing="ij"), axis=-1).reshape(-1, 2) + 0.01 * rng.standard_normal((64, 2))
    gam = 0.02 * (1.0 + 0.5 * rng.standard_normal(64))
    return blob_state(x, gam, np.full(64, 0.01), np.full(64, 0.075**2), cap)


def vortex_objective(
    model: AbstractModel[BlobState],
    stepper: AbstractTimeStepper[BlobState, Any],
    dt: float,
    n_steps: int,
    *,
    checkpoint_inner: bool = True,
) -> Callable[[BlobState], Scalar]:
    """Return ``J(s0) = mean |x|^2 + 100 mean Gamma^2`` over active slots of the state after ``n_steps`` steps.

    Parameters
    ----------
    model : AbstractModel
        Model.
    stepper : AbstractTimeStepper
        Time integrator.
    dt : float
        Time step (``> 0``).
    n_steps : int
        Number of steps (``>= 1``), as ``gcd(n_steps, 4)`` snapshots.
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

    def objective(s0: BlobState) -> Scalar:
        s, _ = integrate(
            model,
            stepper,
            s0,
            t0=0.0,
            dt=dt,
            n_snapshots=n_snap,
            recorder=recorder,
            params={},
            checkpoint_inner=checkpoint_inner,
        )
        a = s.particles.active
        n = jnp.sum(a)
        x2 = jnp.sum(jnp.where(a[:, None], s.particles.positions**2, jnp.zeros_like(s.particles.positions)))
        g2 = jnp.sum(jnp.where(a, s.gamma**2, jnp.zeros_like(s.gamma)))
        return (x2 + 100.0 * g2) / n

    return objective


SMOKE_DT = 0.01


def make_gaussian_blobs(**kw: Any) -> GaussianBlobs:
    """Build the ``vortex.blobs.gaussian.rk4`` row model: ``sigma = 0.1``, ``nu = 1e-3``, ``cap = 64`` (overridable).

    Parameters
    ----------
    **kw
        ``GaussianBlobs`` fields overriding the row values.

    Returns
    -------
    GaussianBlobs
        The model.
    """
    return GaussianBlobs(**{"sigma": 0.1, "nu": 1e-3, "cap": 64, **kw})


def make_pse(**kw: Any) -> PSE:
    """Build the ``vortex.pse.gaussian.rk4`` row model: ``epsilon = 0.15``, ``nu = 1e-3``, ``cap = 64``.

    Parameters
    ----------
    **kw
        ``PSE`` fields overriding the row values.

    Returns
    -------
    PSE
        The model.
    """
    return PSE(**{"epsilon": 0.15, "nu": 1e-3, "cap": 64, **kw})


def make_vic(**kw: Any) -> VortexInCell:
    """Build the ``vortex.vic.m4.rk4`` row model: 16 x 16 periodic unit square (halo 1), ``M4Prime``, remesh every step.

    Parameters
    ----------
    **kw
        ``VortexInCell`` fields overriding the row values (``cap = 256``).

    Returns
    -------
    VortexInCell
        The model.
    """
    grid = StaggeredGrid(shape=(16, 16), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, True), halo=1)
    return VortexInCell(**{"grid": grid, "kernel": M4Prime(), "remesh_every": 1, "cap": 256, **kw})


def _case(model: Any, stepper: Any, n_steps: int) -> Case:
    s0 = smoke_lattice(model.cap)
    return Case(model, stepper, s0, {}, SMOKE_DT, n_steps, vortex_objective(model, stepper, SMOKE_DT, n_steps))


def gaussian_blobs_smoke_case() -> Case:
    """Smoke case of ``vortex.blobs.gaussian.rk4``: the smoke lattice, ``FloatRK4``, ``dt = 0.01``, 20 steps.

    Returns
    -------
    Case
        The case with the checkpointed objective.
    """
    return _case(make_gaussian_blobs(), FloatRK4(), 20)


def pse_smoke_case() -> Case:
    """Smoke case of ``vortex.pse.gaussian.rk4``: as the blob case with ``make_pse``.

    Returns
    -------
    Case
        The case.
    """
    return _case(make_pse(), FloatRK4(), 20)


def vic_smoke_case() -> Case:
    """Smoke case of ``vortex.vic.m4.rk4``: the lattice in the first 64 of 256 slots, ``VICRemeshStepper``, 10 steps.

    Returns
    -------
    Case
        The case.
    """
    return _case(make_vic(), VICRemeshStepper(inner=FloatRK4()), 10)


VORTEX_ROWS: tuple[SolverEntry, ...] = (
    SolverEntry(metadata=GaussianBlobs.metadata, factory=make_gaussian_blobs, smoke_case=gaussian_blobs_smoke_case),
    SolverEntry(metadata=PSE.metadata, factory=make_pse, smoke_case=pse_smoke_case),
    SolverEntry(metadata=VortexInCell.metadata, factory=make_vic, smoke_case=vic_smoke_case),
)
