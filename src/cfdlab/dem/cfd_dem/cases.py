"""Unresolved CFD-DEM case builders and the registry row of the CFD-DEM family (contract sections 3.13 and 4).

``CFD_DEM_ROWS`` holds ``cfd_dem.unresolved.stokes.peskin4``: ``UnresolvedCFDDEM`` with ``StokesDrag`` on an 8^3
periodic unit cube. Its smoke state comes from one NumPy ``default_rng(0)`` stream drawn in this order: 16 sphere
centres uniform in ``[0.1, 0.9]^3``, velocities ``0.1 N(0, 1)``, then for each face component ``d = 0, 1, 2`` the
two Fourier modes ``0.1 a_i sin(2 pi k_i . x + phi_i)`` as ``a = N(0, 1)`` (2 values), ``k`` integers in
``{1, 2}`` (shape ``(2, 3)``) and ``phi = U(0, 2 pi)`` (2 values). The smoke objective is ``mean |u|^2`` (sum of
the three components' means of ``u_d^2``) of the final state of ``integrate(..., checkpoint_inner=True)``.

Design order, AD modes and invariants: those of ``cfdlab.dem.cfd_dem.unresolved`` (time order 1, no AD mode,
momentum conservation with ``g = f_mean = 0``).

Limitations: builders are setup code (concrete arguments, NumPy), not traced.

References
----------
- Anderson, T. B. and Jackson, R. (1967). doi:10.1021/i160024a007
- Zhou, Z. Y., Kuang, S. B., Chu, K. W. and Yu, A. B. (2010). doi:10.1017/S002211201000306X
"""

import math
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
from jaxtyping import Scalar

from cfdlab.core.interfaces import Case, Location, SnapshotRecorder, SolverEntry
from cfdlab.dem.cases import sphere_state
from cfdlab.dem.cfd_dem.drag import StokesDrag
from cfdlab.dem.cfd_dem.unresolved import CFDDEMState, CFDDEMStepper, UnresolvedCFDDEM, make_cfd_dem_state
from cfdlab.dem.cfd_dem.voidage import VoidFraction
from cfdlab.dem.contact import ContactModel, LinearSpringDashpot
from cfdlab.dem.models import LinearDEM
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.kernels import Peskin4
from cfdlab.linalg.krylov import CG
from cfdlab.time.integrate import integrate

__all__ = [
    "CFD_DEM_ROWS",
    "cfd_dem_objective",
    "fourier_velocity",
    "make_unresolved_cfd_dem",
    "periodic_unit_grid",
    "random_suspension",
    "unresolved_smoke_case",
]

SMOKE_N_GRID = 8
SMOKE_N_PARTICLES = 16
SMOKE_D = 0.06
SMOKE_RHO_P = 2.0
SMOKE_MU = 0.05
SMOKE_STEPS = 10


def periodic_unit_grid(n: int) -> StaggeredGrid:
    """Return the ``n^3`` fully periodic ``StaggeredGrid`` on the unit cube with halo 1.

    Parameters
    ----------
    n : int
        Cells per axis (``>= 1``).

    Returns
    -------
    StaggeredGrid
        The grid.

    Raises
    ------
    ValueError
        If ``n < 1``.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return StaggeredGrid(shape=(n, n, n), lower=(0.0,) * 3, upper=(1.0,) * 3, periodic=(True,) * 3, halo=1)


def fourier_velocity(grid: StaggeredGrid, rng: np.random.Generator, n_modes: int = 2, amplitude: float = 0.1) -> Any:
    """Draw ``u_d = sum_i amplitude a_i sin(2 pi k_i . x + phi_i)`` on each face set ``d`` of ``grid``.

    Parameters
    ----------
    grid : StaggeredGrid
        3D grid.
    rng : numpy.random.Generator
        Stream; per component it draws ``a`` (``n_modes`` normals), ``k`` (integers in ``{1, 2}``, shape
        ``(n_modes, 3)``) and ``phi`` (``n_modes`` uniforms in ``[0, 2 pi)``), in that order.
    n_modes : int, default 2
        Modes per component (``>= 1``).
    amplitude : float, default 0.1
        Amplitude factor.

    Returns
    -------
    tuple of three Arrays
        Face velocities (float64), component ``d`` at ``"face{d}"``.

    Raises
    ------
    ValueError
        If ``n_modes < 1`` or the grid is not 3D.
    """
    if n_modes < 1:
        raise ValueError(f"n_modes must be >= 1, got {n_modes}")
    if grid.ndim != 3:
        raise ValueError(f"fourier_velocity needs a 3D grid, got ndim={grid.ndim}")
    out = []
    locs: tuple[Location, ...] = ("face0", "face1", "face2")
    for loc in locs:
        a = rng.standard_normal(n_modes)
        k = rng.integers(1, 3, (n_modes, 3))
        phi = rng.uniform(0.0, 2.0 * np.pi, n_modes)
        xf = np.asarray(grid.coordinates(loc))
        u = sum(amplitude * a[i] * np.sin(2.0 * np.pi * (xf @ k[i]) + phi[i]) for i in range(n_modes))
        out.append(jnp.asarray(u, jnp.float64))
    return tuple(out)


def random_suspension(model: UnresolvedCFDDEM, seed: int = 0) -> CFDDEMState:
    """Build the section 4 smoke state of ``cfd_dem.unresolved.stokes.peskin4`` on ``model.grid``.

    Parameters
    ----------
    model : UnresolvedCFDDEM
        Model (grid and void fraction).
    seed : int, default 0
        NumPy ``default_rng`` seed.

    Returns
    -------
    CFDDEMState
        16 spheres ``d = 0.06``, ``rho_p = 2`` (centres ``U(0.1, 0.9)^3``, velocities ``0.1 N(0, 1)``, no spin) and
        the Fourier velocity of ``fourier_velocity``, from one stream in that order.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.1, 0.9, (SMOKE_N_PARTICLES, 3))
    v = 0.1 * rng.standard_normal((SMOKE_N_PARTICLES, 3))
    mass = SMOKE_RHO_P * math.pi * SMOKE_D**3 / 6.0
    spheres = sphere_state(x, v=v, radius=SMOKE_D / 2.0, mass=mass)
    return make_cfd_dem_state(model, spheres, fourier_velocity(model.grid, rng))


def make_unresolved_cfd_dem(**kw: Any) -> UnresolvedCFDDEM:
    """Build the ``cfd_dem.unresolved.stokes.peskin4`` row model (section 4); keywords override the row values.

    Parameters
    ----------
    **kw
        ``UnresolvedCFDDEM`` fields. Row: 8^3 periodic unit cube, ``LinearDEM`` (``LinearSpringDashpot(k_n = 1,
        e = 0.5)``, ``mu = 0.5``, ``gamma_t = 0``, ``mu_r = 0``, ``k_t = 0.5``, no walls, ``cap = 16``),
        ``StokesDrag(mu = 0.05)``, ``VoidFraction(Peskin4, eps_min = 0.05)``, ``rho_f = 1``, ``mu = 0.05``,
        ``CG(rtol = 1e-10, atol = 1e-10, max_steps = 2000, throw = False)``, two-way, moving particles.

    Returns
    -------
    UnresolvedCFDDEM
        The model.
    """
    contact = ContactModel(
        normal=LinearSpringDashpot(k_n=1.0, e=0.5), mu=0.5, gamma_t=0.0, mu_r=0.0, k_t_linear=0.5, walls=()
    )
    fields: dict[str, Any] = {
        "grid": periodic_unit_grid(SMOKE_N_GRID),
        "dem": LinearDEM(contact=contact, cap=SMOKE_N_PARTICLES),
        "drag": StokesDrag(mu=SMOKE_MU),
        "voidage": VoidFraction(kernel=Peskin4(), eps_min=0.05),
        "rho_f": 1.0,
        "mu": SMOKE_MU,
        "solver": CG(rtol=1e-10, atol=1e-10, max_steps=2000, throw=False),
        "frozen_particles": False,
        "two_way": True,
    }
    fields.update(kw)
    return UnresolvedCFDDEM(**fields)


def cfd_dem_objective(
    model: UnresolvedCFDDEM,
    stepper: CFDDEMStepper,
    dt: float,
    n_steps: int,
    params: Any = None,
    *,
    checkpoint_inner: bool = True,
) -> Callable[[CFDDEMState], Scalar]:
    """Return ``J(s0) = mean |u|^2`` (sum over components of ``mean u_d^2``) after ``n_steps`` steps.

    Parameters
    ----------
    model : UnresolvedCFDDEM
        Model.
    stepper : CFDDEMStepper
        Stepper.
    dt : float
        Time step (``> 0``).
    n_steps : int
        Number of steps (``>= 1``), as ``gcd(n_steps, 4)`` snapshots of ``integrate``.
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
    if not dt > 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    n_snap = math.gcd(int(n_steps), 4)
    recorder = SnapshotRecorder((), int(n_steps) // n_snap)
    p = {} if params is None else params

    def objective(s0: CFDDEMState) -> Scalar:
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
        return sum((jnp.mean(c * c) for c in s.u), start=jnp.zeros((), s.u[0].dtype))

    return objective


def unresolved_smoke_case() -> Case:
    """Smoke case of ``cfd_dem.unresolved.stokes.peskin4`` (section 4): ``dt = max_stable_dt(s0)``, 10 steps, g = 0.

    Returns
    -------
    Case
        ``make_unresolved_cfd_dem()`` on ``random_suspension(model, 0)``, ``CFDDEMStepper``, ``params = {}``, the
        checkpointed objective.
    """
    model = make_unresolved_cfd_dem()
    s0 = random_suspension(model, 0)
    dt = float(model.max_stable_dt(s0, {}))
    stepper = CFDDEMStepper()
    return Case(model, stepper, s0, {}, dt, SMOKE_STEPS, cfd_dem_objective(model, stepper, dt, SMOKE_STEPS))


CFD_DEM_ROWS: tuple[SolverEntry, ...] = (
    SolverEntry(metadata=UnresolvedCFDDEM.metadata, factory=make_unresolved_cfd_dem, smoke_case=unresolved_smoke_case),
)
