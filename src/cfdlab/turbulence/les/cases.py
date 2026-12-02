"""Factories, smoke cases and the Taylor-Green run of the spectral LES rows (contract sections 3.7 and 4).

Discretization
    The models of ``cfdlab.turbulence.les.models`` on ``N^3`` nodes of ``[0, 2 pi)^3``, advanced by ``ETDRK4`` (16
    contour points, radius 1) with the base viscous operator as the exact linear part.
Design order
    None in space (spectral); ETDRK4 order 4 in time.
AD modes
    The smoke cases declare ``jvp``, ``vjp_unrolled`` and ``vjp_checkpointed`` (section 6); the objective is the
    kinetic energy of a state (Parseval).
Invariants
    Smoke cases (section 4): ``N = 8``, ``nu = 0.05``, two_thirds, ``R3(seed 7, k0 2, amp 2, mean (0.3, -0.2,
    0.1))``, ``dt = 0.02``, 4 steps. Coefficients come from the case parameters (Phase 10 amendments 5 and 6):
    ``C_s = 0.17`` (conventional, unverified, no numerical claim) and ``C_w = 0.5`` (Nicoud and Ducros 1999).
    The dynamic row's smoke case (Phase 10 amendment 18, pre-registered) is ``N = 16``, ``R3(seed 0, k0 3, amp 1,
    mean (0.3, -0.2, 0.1))``, otherwise as above: Lilly's ratio ``<LM>/<MM>`` is positive at every step (minimum
    about ``+1.45e-3``), so the dynamic term is active; the section 4 case clips it to 0 (amendment 15).
Limitations
    ``tgv_les_run`` is the P10-C08 setup (``Re = 1600``); at ``N = 64`` and ``T = 20`` it is a GPU job.

References
----------
- M. E. Brachet, D. I. Meiron, S. A. Orszag, B. G. Nickel, R. H. Morf, U. Frisch, Small-scale structure of the
  Taylor-Green vortex, J. Fluid Mech. 130, 411-452, 1983, doi:10.1017/S0022112083001159.
- F. Nicoud, F. Ducros, Flow Turbul. Combust. 62, 183-200, 1999, doi:10.1023/A:1009995426001.
"""

import math
from typing import Any, Literal

import jax.numpy as jnp
import numpy as np

from cfdlab.core.interfaces import AbstractModel, Case, SnapshotRecorder, SolverEntry
from cfdlab.spectral.cases import make_rotational3d, random_velocity3d
from cfdlab.spectral.ns3d import KineticEnergy3D, RotationalNS3D, taylor_green_state
from cfdlab.time.exponential import ETDRK4
from cfdlab.time.integrate import integrate
from cfdlab.turbulence.diagnostics import kinetic_energy
from cfdlab.turbulence.les.models import WALELES3D, AbstractSpectralLES, DynamicLES3D, SmagorinskyLES3D
from cfdlab.turbulence.les.smagorinsky import SmagorinskyCoefficients
from cfdlab.turbulence.les.wale import WALECoefficients

__all__ = [
    "LES_ROWS",
    "dynamic_smoke_case",
    "make_les",
    "smagorinsky_smoke_case",
    "tgv_les_run",
    "wale_smoke_case",
]

Rule = Literal["none", "two_thirds", "three_halves"]
_KINDS: dict[str, type[AbstractSpectralLES]] = {
    "smagorinsky": SmagorinskyLES3D,
    "wale": WALELES3D,
    "dynamic": DynamicLES3D,
}
SMOKE_N, SMOKE_NU, SMOKE_DT, SMOKE_STEPS = 8, 0.05, 0.02, 4
SMOKE_C_S = 0.17  # conventional, unverified (amendment 6): a case parameter without a numerical claim
SMOKE_C_W = 0.5  # Nicoud and Ducros 1999, section 3.1 (amendment 6 source check)
DYNAMIC_SMOKE_N, DYNAMIC_SMOKE_SEED, DYNAMIC_SMOKE_K0, DYNAMIC_SMOKE_AMP = 16, 0, 3, 1.0  # amendment 18
TGV_NU = 1.0 / 1600.0
TGV_RECORD_EVERY = 0.05


def make_les(kind: str, n: int = SMOKE_N, nu: float | int = SMOKE_NU, rule: Rule = "two_thirds") -> AbstractSpectralLES:
    """Return the LES model ``kind`` on ``n^3`` nodes of ``[0, 2 pi)^3`` (registry factory).

    Parameters
    ----------
    kind : {"smagorinsky", "wale", "dynamic"}
        Closure.
    n : int, optional
        Nodes per axis.
    nu : float, optional
        Molecular viscosity ``>= 0`` (int accepted).
    rule : {"none", "two_thirds", "three_halves"}, optional
        Dealiasing rule of the base model.

    Returns
    -------
    AbstractSpectralLES
        The final model wrapping ``make_rotational3d(n=n, nu=nu, rule=rule)``.

    Raises
    ------
    ValueError
        If ``kind`` is unknown, or (from ``RotationalNS3D``) ``nu < 0`` or the rule is not admissible.
    """
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {sorted(_KINDS)}, got kind={kind!r}")
    return _KINDS[kind](make_rotational3d(n=int(n), nu=float(nu), rule=rule))


def _params(kind: str) -> dict[str, Any]:
    if kind == "smagorinsky":
        return {"coeffs": SmagorinskyCoefficients(c_s=jnp.asarray(SMOKE_C_S))}
    if kind == "wale":
        return {"coeffs": WALECoefficients(C_w=jnp.asarray(SMOKE_C_W))}
    return {}


def _smoke(kind: str, n: int = SMOKE_N, seed: int = 7, k0: int = 2, amp: float = 2.0) -> Case:
    model = make_les(kind, n)
    grid = model.base.grid
    s0 = random_velocity3d(grid, seed=seed, k0=k0, amp=amp, mean=(0.3, -0.2, 0.1))
    stepper = ETDRK4(linear=model.linear_part(), n_points=16, radius=1.0)

    def objective(s: Any) -> Any:
        return kinetic_energy(s, grid)

    return Case(model, stepper, s0, _params(kind), SMOKE_DT, SMOKE_STEPS, objective)


def smagorinsky_smoke_case() -> Case:
    """Return the ``les3d.smagorinsky.etdrk4`` smoke case (section 4), ``params["coeffs"].c_s = 0.17``.

    Returns
    -------
    Case
        ``N = 8``, ``nu = 0.05``, two_thirds, ``R3(7, 2, 2, (0.3, -0.2, 0.1))``, ETDRK4(16, 1), dt 0.02, 4 steps.
    """
    return _smoke("smagorinsky")


def wale_smoke_case() -> Case:
    """Return the ``les3d.wale.etdrk4`` smoke case (section 4), ``params["coeffs"].C_w = 0.5``.

    Returns
    -------
    Case
        As ``smagorinsky_smoke_case`` with the WALE model.
    """
    return _smoke("wale")


def dynamic_smoke_case() -> Case:
    """Return the ``les3d.dynamic.etdrk4`` smoke case (Phase 10 amendment 18); no coefficient parameter.

    Returns
    -------
    Case
        ``N = 16``, ``nu = 0.05``, two_thirds, ``R3(0, 3, 1, (0.3, -0.2, 0.1))``, ETDRK4(16, 1), dt 0.02, 4 steps,
        the dynamic model and ``params = {}``.

    Notes
    -----
    Pre-registered selection (amendment 18: seeds 4, 0, 1 in order, first with ``<LM>/<MM> > 0`` at all 5 states):
    seed 4 is negative throughout (``-1.54e-3`` to ``-2.0e-4``), seed 0 is positive throughout (``+1.450e-3`` to
    ``+2.559e-3``), so the clipped coefficient is the active Lilly ratio at every step.
    """
    return _smoke("dynamic", DYNAMIC_SMOKE_N, DYNAMIC_SMOKE_SEED, DYNAMIC_SMOKE_K0, DYNAMIC_SMOKE_AMP)


def tgv_les_run(
    model_cls: type[AbstractSpectralLES] | None, n: int, dt: float, t_end: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return snapshot times and the resolved kinetic energy of the ``Re = 1600`` Taylor-Green LES run (P10-C08).

    Parameters
    ----------
    model_cls : type of AbstractSpectralLES or None
        ``SmagorinskyLES3D``, ``WALELES3D`` or ``DynamicLES3D``; ``None`` runs the base ``RotationalNS3D`` (no model).
    n : int
        Nodes per axis of ``[0, 2 pi)^3``.
    dt : float
        Time step; ``0.05 / dt`` must be a positive integer.
    t_end : float
        Final time, a positive multiple of 0.05.

    Returns
    -------
    tuple of ndarray
        ``times = 0.05 k`` (``k = 1..t_end / 0.05``) and ``E(times)`` in float64.

    Raises
    ------
    ValueError
        If ``0.05 / dt`` or ``t_end / 0.05`` is not a positive integer, or ``model_cls`` is not a final LES model.

    Notes
    -----
    ``nu = 1 / 1600``, two_thirds, ``taylor_green_state`` (Brachet et al. 1983), ETDRK4(16, 1), the case
    coefficients of the smoke rows (``C_s = 0.17`` conventional, ``C_w = 0.5``); snapshots every 0.05, the P06-C09
    setup. P10-C08 forms ``eps = -dE/dt`` by central differences of these energies.
    """
    every = round(TGV_RECORD_EVERY / dt)
    n_snap = round(t_end / TGV_RECORD_EVERY)
    if every < 1 or not math.isclose(every * dt, TGV_RECORD_EVERY):
        raise ValueError(f"dt must divide {TGV_RECORD_EVERY}, got dt={dt}")
    if n_snap < 1 or not math.isclose(n_snap * TGV_RECORD_EVERY, t_end):
        raise ValueError(f"t_end must be a positive multiple of {TGV_RECORD_EVERY}, got t_end={t_end}")
    kinds = {cls: kind for kind, cls in _KINDS.items()}
    if model_cls is None:
        model: AbstractModel[Any] = make_rotational3d(n=int(n), nu=TGV_NU, rule="two_thirds")
        params: dict[str, Any] = {}
    elif model_cls in kinds:
        model = make_les(kinds[model_cls], n, TGV_NU, "two_thirds")
        params = _params(kinds[model_cls])
    else:
        raise ValueError(f"model_cls must be None or one of {sorted(c.__name__ for c in kinds)}, got {model_cls}")
    base = model.base if isinstance(model, AbstractSpectralLES) else model
    assert isinstance(base, RotationalNS3D)
    grid = base.grid
    stepper = ETDRK4(linear=base.linear_part(), n_points=16, radius=1.0)
    _, (energy,) = integrate(
        model,
        stepper,
        taylor_green_state(grid),
        t0=0.0,
        dt=float(dt),
        n_snapshots=n_snap,
        recorder=SnapshotRecorder((KineticEnergy3D(grid),), every),
        params=params,
        checkpoint_inner=False,
    )
    times = float(dt) * every * np.arange(1, n_snap + 1)
    return times, np.asarray(energy, dtype=np.float64)


LES_ROWS: tuple[SolverEntry, ...] = (
    SolverEntry(
        metadata=SmagorinskyLES3D.metadata, factory=lambda: make_les("smagorinsky"), smoke_case=smagorinsky_smoke_case
    ),
    SolverEntry(metadata=WALELES3D.metadata, factory=lambda: make_les("wale"), smoke_case=wale_smoke_case),
    SolverEntry(metadata=DynamicLES3D.metadata, factory=lambda: make_les("dynamic"), smoke_case=dynamic_smoke_case),
)
"""Registry rows ``les3d.smagorinsky.etdrk4``, ``les3d.wale.etdrk4``, ``les3d.dynamic.etdrk4`` (class metadata)."""
