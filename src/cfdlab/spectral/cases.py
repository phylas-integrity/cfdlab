"""Registry rows of the five Phase 06 spectral models: factories, smoke cases and ``SPECTRAL_ENTRIES``.

Discretization
    Factories build the models on ``FourierGrid`` boxes with a ``Dealiasing`` rule (default
    ``two_thirds``). Smoke cases use ``ETDRK4(linear=model.linear_part(), n_points=16, radius=1.0)``
    with a fixed step and the configurations of contract docs/design/phase-06.md section 4.
    Random initial fields are built at construction from an explicit ``numpy.random.default_rng(seed)``
    in float64 NumPy (setup-time data, nothing traced).
Design order
    Not applicable (builders).
AD modes
    The smoke ``objective`` is ``s0 -> mean(to_physical(s(T))^2)`` on the coefficient state through
    ``cfdlab.time.integrate`` with ``checkpoint_inner=True``. No mode check here: AD
    tests reach the case through ``cfdlab.registry.admodes.require_ad_mode``.
Invariants
    Claims (section 4): ``conservation`` for ``spectral.burgers1d``, ``spectral.ks1d`` and
    ``spectral.ins3d.rotational`` (nonzero means 0.5, 0.3 and (0.3, -0.2, 0.1)), ``dt_independence``
    for ``spectral.ins2d.vorticity`` and ``steady_state`` for ``spectral.ins2d.kolmogorov`` (laminar
    state, ``max|s0| = 5120``).
Limitations
    The smoke cases test properties, not accuracy; they run on CPU in float64 in well under 10 s each.

References
----------
- A.-K. Kassam, L. N. Trefethen, SIAM J. Sci. Comput. 26, 1214-1233, 2005, doi:10.1137/S1064827502410633.
"""

import math
from collections.abc import Callable
from typing import Any, Literal

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Complex, Scalar

from cfdlab.core.interfaces import AbstractModel, Case, PyTree, SnapshotRecorder, SolverEntry
from cfdlab.spectral.dealias import Dealiasing
from cfdlab.spectral.fourier import FourierGrid, to_physical
from cfdlab.spectral.models1d import Burgers1D, KuramotoSivashinsky1D
from cfdlab.spectral.ns2d import KolmogorovFlow2D, VorticityNS2D
from cfdlab.spectral.ns3d import RotationalNS3D, leray_project
from cfdlab.time.exponential import ETDRK4
from cfdlab.time.integrate import integrate

__all__ = [
    "SPECTRAL_ENTRIES",
    "burgers1d_smoke_case",
    "kolmogorov2d_smoke_case",
    "ks1d_smoke_case",
    "make_burgers1d",
    "make_kolmogorov2d",
    "make_ks1d",
    "make_rotational3d",
    "make_vorticity2d",
    "random_velocity3d",
    "random_vorticity2d",
    "rotational3d_smoke_case",
    "spectral_objective",
    "vorticity2d_smoke_case",
]

Rule = Literal["none", "two_thirds", "three_halves"]
TWO_PI = 2.0 * math.pi


def _box(n: int, ndim: int, length: float) -> FourierGrid:
    return FourierGrid(shape=(int(n),) * ndim, lower=(0.0,) * ndim, upper=(float(length),) * ndim)


def make_burgers1d(
    *, n: int = 64, length: float = TWO_PI, nu: float = 0.02, b: float = 1.0, rule: Rule = "two_thirds"
) -> Burgers1D:
    """Return ``Burgers1D`` on ``n`` nodes of ``[0, length)`` (registry factory; defaults = smoke case).

    Parameters
    ----------
    n : int, optional
        Nodes (even, >= 4).
    length : float, optional
        Period.
    nu, b : float, optional
        Viscosity and convection coefficient.
    rule : {"none", "two_thirds", "three_halves"}, optional
        Dealiasing rule.

    Returns
    -------
    Burgers1D
        The model.

    Examples
    --------
    >>> make_burgers1d(n=16).grid.shape
    (16,)
    """
    return Burgers1D(_box(n, 1, length), Dealiasing(rule), nu=nu, b=b)


def make_ks1d(
    *,
    n: int = 64,
    length: float = 22.0,
    b: float = 1.0,
    psi1: float = 1.0,
    psi2: float = 1.0,
    rule: Rule = "two_thirds",
) -> KuramotoSivashinsky1D:
    """Return ``KuramotoSivashinsky1D`` on ``n`` nodes of ``[0, length)`` (registry factory).

    Parameters
    ----------
    n : int, optional
        Nodes (even, >= 4).
    length : float, optional
        Period (default 22).
    b, psi1, psi2 : float, optional
        Coefficients of the convective, second- and fourth-order terms.
    rule : {"none", "two_thirds", "three_halves"}, optional
        Dealiasing rule.

    Returns
    -------
    KuramotoSivashinsky1D
        The model.
    """
    return KuramotoSivashinsky1D(_box(n, 1, length), Dealiasing(rule), b=b, psi1=psi1, psi2=psi2)


def make_vorticity2d(
    *, n: int = 32, length: float = TWO_PI, nu: float = 0.01, rule: Rule = "two_thirds"
) -> VorticityNS2D:
    """Return ``VorticityNS2D`` on ``n x n`` nodes of ``[0, length)^2`` (registry factory).

    Parameters
    ----------
    n : int, optional
        Nodes per axis.
    length : float, optional
        Period of both axes.
    nu : float, optional
        Viscosity (0 for the inviscid model).
    rule : {"none", "two_thirds", "three_halves"}, optional
        Dealiasing rule.

    Returns
    -------
    VorticityNS2D
        The model.
    """
    return VorticityNS2D(_box(n, 2, length), Dealiasing(rule), nu=nu)


def make_kolmogorov2d(
    *,
    n: int = 32,
    length: float = TWO_PI,
    nu: float = 1.0 / 40.0,
    chi: float = 1.0,
    kf: int = 4,
    rule: Rule = "two_thirds",
) -> KolmogorovFlow2D:
    """Return ``KolmogorovFlow2D`` on ``n x n`` nodes of ``[0, length)^2`` (registry factory).

    Parameters
    ----------
    n : int, optional
        Nodes per axis.
    length : float, optional
        Period of both axes.
    nu, chi : float, optional
        Viscosity (> 0) and forcing amplitude.
    kf : int, optional
        Forcing mode number.
    rule : {"none", "two_thirds", "three_halves"}, optional
        Dealiasing rule.

    Returns
    -------
    KolmogorovFlow2D
        The model.
    """
    return KolmogorovFlow2D(_box(n, 2, length), Dealiasing(rule), nu=nu, chi=chi, kf=kf)


def make_rotational3d(
    *, n: int = 16, length: float = TWO_PI, nu: float = 0.05, rule: Rule = "two_thirds"
) -> RotationalNS3D:
    """Return ``RotationalNS3D`` on ``n^3`` nodes of ``[0, length)^3`` (registry factory).

    Parameters
    ----------
    n : int, optional
        Nodes per axis.
    length : float, optional
        Period of every axis.
    nu : float, optional
        Viscosity (0 for the inviscid model).
    rule : {"none", "two_thirds", "three_halves"}, optional
        Dealiasing rule.

    Returns
    -------
    RotationalNS3D
        The model.
    """
    return RotationalNS3D(_box(n, 3, length), Dealiasing(rule), nu=nu)


def _signed(grid: FourierGrid) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for d, n in enumerate(grid.shape):
        freq = np.fft.rfftfreq(n, 1.0 / n) if d == grid.ndim - 1 else np.fft.fftfreq(n, 1.0 / n)
        shp = [1] * grid.ndim
        shp[d] = -1
        out.append(freq.reshape(shp))
    return out


def _band(grid: FourierGrid, k0: int) -> np.ndarray:
    """Mask of ``|n_d| <= k0`` on every axis without the mean mode ``n = 0``."""
    modes = _signed(grid)
    keep = np.ones(grid.spectral_shape(), dtype=bool)
    nonzero = np.zeros(grid.spectral_shape(), dtype=bool)
    for m in modes:
        keep = keep & (np.abs(m) <= k0)
        nonzero = nonzero | (m != 0)
    return keep & nonzero


def _axes(grid: FourierGrid) -> tuple[int, ...]:
    return tuple(range(-grid.ndim, 0))


def random_vorticity2d(grid: FourierGrid, seed: int, k0: int, amp: float) -> Complex[Array, "nx my"]:
    """Return the band-limited random vorticity spectrum ``R2(seed, k0, amp)`` of contract section 4.

    Parameters
    ----------
    grid : FourierGrid
        2D periodic grid.
    seed : int
        Seed of ``numpy.random.default_rng``.
    k0 : int
        Largest mode number ``|n_x|, n_y <= k0`` (the mean mode is excluded).
    amp : float
        ``max|omega|`` of the physical field.

    Returns
    -------
    Complex array of shape ``grid.spectral_shape()``
        ``rfft2`` of the scaled field (default complex dtype).

    Raises
    ------
    ValueError
        If ``grid.ndim != 2`` or ``k0 < 1``.

    Notes
    -----
    Spectrum ``normal + 1j normal`` on the band, ``irfft2``, scaled to ``max|omega| = amp``, ``rfft2``.
    """
    if grid.ndim != 2:
        raise ValueError(f"grid.ndim must be 2, got grid.ndim={grid.ndim}")
    if k0 < 1:
        raise ValueError(f"k0 must be >= 1, got k0={k0}")
    rng = np.random.default_rng(seed)
    shp = grid.spectral_shape()
    spec = (rng.standard_normal(shp) + 1j * rng.standard_normal(shp)) * _band(grid, k0)
    w = np.fft.irfftn(spec, s=grid.shape, axes=_axes(grid))
    w = w * (float(amp) / np.max(np.abs(w)))
    return jnp.asarray(np.fft.rfftn(w, axes=_axes(grid)), dtype=jnp.result_type(complex))


def random_velocity3d(
    grid: FourierGrid, seed: int, k0: int, amp: float, mean: tuple[float, float, float]
) -> Complex[Array, "3 nx ny mz"]:
    """Return the solenoidal random velocity spectrum ``R3(seed, k0, amp, mean)`` of contract section 4.

    Parameters
    ----------
    grid : FourierGrid
        3D periodic grid.
    seed : int
        Seed of ``numpy.random.default_rng``.
    k0 : int
        Largest mode number on every axis (the mean mode is excluded).
    amp : float
        ``max|u_d|`` over all components before the mean is added.
    mean : tuple of float
        Mean velocity added to the three components.

    Returns
    -------
    Complex array of shape ``(3, *grid.spectral_shape())``
        ``rfftn`` of the field (default complex dtype).

    Raises
    ------
    ValueError
        If ``grid.ndim != 3`` or ``k0 < 1``.

    Notes
    -----
    Three components ``normal + 1j normal`` on the band, ``irfftn``, ``rfftn``, ``leray_project``,
    ``irfftn``, scaled to ``max|u| = amp``, mean added, ``rfftn``.
    """
    if grid.ndim != 3:
        raise ValueError(f"grid.ndim must be 3, got grid.ndim={grid.ndim}")
    if k0 < 1:
        raise ValueError(f"k0 must be >= 1, got k0={k0}")
    rng = np.random.default_rng(seed)
    shp = (3, *grid.spectral_shape())
    spec = (rng.standard_normal(shp) + 1j * rng.standard_normal(shp)) * _band(grid, k0)
    ax = _axes(grid)
    u = np.fft.irfftn(spec, s=grid.shape, axes=ax)
    proj = np.asarray(leray_project(jnp.asarray(np.fft.rfftn(u, axes=ax), dtype=jnp.result_type(complex)), grid))
    u = np.fft.irfftn(proj, s=grid.shape, axes=ax)
    u = u * (float(amp) / np.max(np.abs(u))) + np.asarray(mean, dtype=np.float64).reshape(3, 1, 1, 1)
    return jnp.asarray(np.fft.rfftn(u, axes=ax), dtype=jnp.result_type(complex))


def spectral_objective(
    model: AbstractModel[Any], grid: FourierGrid, stepper: ETDRK4, dt: float, n_steps: int
) -> Callable[[PyTree], Scalar]:
    """Return ``s0 -> mean(to_physical(s(T))^2)``, ``T = n_steps dt``, with checkpointing.

    Parameters
    ----------
    model : AbstractModel
        Spectral model.
    grid : FourierGrid
        Its grid.
    stepper : ETDRK4
        Time integrator.
    dt : float
        Time step.
    n_steps : int
        Number of steps.

    Returns
    -------
    callable
        ``integrate(..., checkpoint_inner=True)`` from the coefficient state ``s0``, with 4 snapshots
        if ``4 | n_steps``, else 2 if ``2 | n_steps``, else 1 (``rollout_objective`` takes a real
        physical field, so the coefficient-state objective calls ``integrate`` directly).
    """
    snaps = 4 if n_steps % 4 == 0 else (2 if n_steps % 2 == 0 else 1)
    recorder = SnapshotRecorder((), n_steps // snaps)

    def objective(s0: PyTree) -> Scalar:
        s_final, _ = integrate(
            model, stepper, s0, t0=0.0, dt=dt, n_snapshots=snaps, recorder=recorder, params={}, checkpoint_inner=True
        )
        return jnp.mean(to_physical(s_final, grid) ** 2)

    return objective


def _case(model: Any, state0: Any, dt: float, n_steps: int) -> Case:
    stepper = ETDRK4(linear=model.linear_part(), n_points=16, radius=1.0)
    objective = spectral_objective(model, model.grid, stepper, dt, n_steps)
    return Case(model, stepper, state0, {}, dt, n_steps, objective)


def burgers1d_smoke_case() -> Case:
    """Return the ``spectral.burgers1d`` smoke case: N 64, ``nu = 0.02``, ``u0 = sin x + 0.5``, dt 0.01, 40 steps.

    Returns
    -------
    Case
        ETDRK4 (16 points, radius 1) on the two_thirds model of ``make_burgers1d()``.
    """
    model = make_burgers1d()
    x = np.arange(64) * (TWO_PI / 64)
    s0 = jnp.fft.rfft(jnp.asarray(np.sin(x) + 0.5))
    return _case(model, s0, 0.01, 40)


def ks1d_smoke_case() -> Case:
    """Return the ``spectral.ks1d`` smoke case: N 64 on ``[0, 22)``, dt 0.05, 40 steps.

    Returns
    -------
    Case
        ``u0 = cos(2 pi x/22) + 0.1 sin(4 pi x/22) + 0.3``, ETDRK4 (16 points, radius 1).
    """
    model = make_ks1d()
    x = np.arange(64) * (22.0 / 64)
    u0 = np.cos(2 * np.pi * x / 22.0) + 0.1 * np.sin(4 * np.pi * x / 22.0) + 0.3
    return _case(model, jnp.fft.rfft(jnp.asarray(u0)), 0.05, 40)


def vorticity2d_smoke_case() -> Case:
    """Return the ``spectral.ins2d.vorticity`` smoke case: N 32, ``nu = 0.01``, ``R2(4, 4, 8)``, dt 0.05, 16 steps.

    Returns
    -------
    Case
        ETDRK4 (16 points, radius 1) on the two_thirds model of ``make_vorticity2d()``.
    """
    model = make_vorticity2d()
    return _case(model, random_vorticity2d(model.grid, seed=4, k0=4, amp=8.0), 0.05, 16)


def kolmogorov2d_smoke_case() -> Case:
    """Return the ``spectral.ins2d.kolmogorov`` smoke case: laminar state, N 32, ``nu = 1/40``, dt 0.01, 100 steps.

    Returns
    -------
    Case
        ETDRK4 (16 points, radius 1) from ``laminar_state()`` (``max|s0| = 5120``).
    """
    model = make_kolmogorov2d()
    return _case(model, model.laminar_state(), 0.01, 100)


def rotational3d_smoke_case() -> Case:
    """Return the ``spectral.ins3d.rotational`` smoke case: N 16, ``nu = 0.05``, dt 0.02, 50 steps.

    Returns
    -------
    Case
        ``R3(7, 2, 2, (0.3, -0.2, 0.1))``, ETDRK4 (16 points, radius 1).
    """
    model = make_rotational3d()
    s0 = random_velocity3d(model.grid, seed=7, k0=2, amp=2.0, mean=(0.3, -0.2, 0.1))
    return _case(model, s0, 0.02, 50)


SPECTRAL_ENTRIES: tuple[SolverEntry, ...] = (
    SolverEntry(metadata=Burgers1D.metadata, factory=make_burgers1d, smoke_case=burgers1d_smoke_case),
    SolverEntry(metadata=KuramotoSivashinsky1D.metadata, factory=make_ks1d, smoke_case=ks1d_smoke_case),
    SolverEntry(metadata=VorticityNS2D.metadata, factory=make_vorticity2d, smoke_case=vorticity2d_smoke_case),
    SolverEntry(metadata=KolmogorovFlow2D.metadata, factory=make_kolmogorov2d, smoke_case=kolmogorov2d_smoke_case),
    SolverEntry(metadata=RotationalNS3D.metadata, factory=make_rotational3d, smoke_case=rotational3d_smoke_case),
)
"""The five Phase 06 rows; each ``metadata`` is the model class's own ``ClassVar`` (identity rule, section 4)."""
