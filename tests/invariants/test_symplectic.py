"""Velocity Verlet: bounded energy error and time reversibility on the harmonic oscillator (criterion P02-C06).

Velocity Verlet (Swope, Andersen, Berens and Wilson 1982) on ``q' = p``, ``p' = -omega^2 q`` with
``omega = 1`` is the linear map ``M = [[1 - h^2/2, h], [-h (1 - h^2/4), 1 - h^2/2]]``, which conserves
the modified energy ``Ht = p^2/2 + (1 - h^2/4) q^2/2`` exactly (Hairer, Lubich and Wanner 2006,
chapters I.1, IX). Hence the true energy ``E = (p^2 + q^2)/2`` satisfies
``E_n - E_0 = (h^2/8)(q_n^2 - q_0^2)`` and, since ``q_n^2 <= 2 Ht_0/(1 - h^2/4)``,
``max_n |E_n - E_0| <= (h^2/8) max(q_0^2, 2 Ht_0/(1 - h^2/4) - q_0^2) = h^2/8`` from ``(1, 0)``: the
error is bounded, without drift, over all ``10^6`` steps. Both energies are recorded after every
step (``SnapshotRecorder(..., every=1)``, ``10^6`` snapshots, ``checkpoint_inner=False``). The method
is symmetric and time reversible under ``p -> -p``: forward ``n`` steps, negate ``p``, forward ``n``
steps, negate ``p`` returns the initial state to round-off. The contract is docs/design/phase-02.md,
section 10 P02-C06 and section 9; this file parametrizes over step sizes instead of
``registry.select`` by the scoped exception "Phase 02 stepper properties" in
docs/decisions/invariants.md. No reference-registry key is used (every expected value is derived).

References
----------
- Swope, W. C., Andersen, H. C., Berens, P. H. and Wilson, K. R. (1982), A computer simulation
  method for the calculation of equilibrium constants for the formation of physical clusters of
  molecules, Journal of Chemical Physics 76, 637-649. doi:10.1063/1.442716
- Hairer, E., Lubich, C. and Wanner, G. (2006), Geometric Numerical Integration, 2nd ed., Springer.
  doi:10.1007/3-540-30666-8
"""

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.testing.problems import HarmonicEnergy, HarmonicOscillator, VerletModifiedEnergy
from cfdlab.testing.tolerances import assert_roundoff, roundoff_atol
from cfdlab.time.integrate import integrate
from cfdlab.time.symplectic import VelocityVerlet

pytestmark = pytest.mark.invariants

OMEGA = 1.0
Q0 = 1.0
P0 = 0.0
N_STEPS = 10**6  # steps of the energy runs, every one recorded
STEP_SIZES = (0.1, 0.05)
REVERSAL_STEPS = (1000, 10**6)
ENERGY_N_OPS = 8 * N_STEPS  # contract: 8 operations per step (one force evaluation and two kicks)
REVERSAL_OPS_PER_STEP = 16  # contract: forward and backward run, 8 operations per step each
ATTAINED_FRACTION = 0.5  # the bound h^2/8 is attained: max error >= h^2/16 (truncation, not round-off)

MODEL = HarmonicOscillator(omega=OMEGA)
STEPPER = VelocityVerlet()
PARAMS: dict[str, Any] = {}
DTYPE = "float64"


def _initial_state() -> tuple[jax.Array, jax.Array]:
    """Return ``(q0, p0) = (1, 0)`` as float64 arrays of shape ``(1,)``."""
    return (jnp.array([Q0], dtype=jnp.float64), jnp.array([P0], dtype=jnp.float64))


@functools.cache
def _energy_histories(h: float) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Return ``E_0``, ``Ht_0`` and the histories of ``E`` and ``Ht`` after each of ``N_STEPS`` steps."""
    s0 = _initial_state()
    energy, modified = HarmonicEnergy(omega=OMEGA), VerletModifiedEnergy(h=h, omega=OMEGA)
    recorder = SnapshotRecorder((energy, modified), every=1)

    @jax.jit
    def run(s: tuple[jax.Array, jax.Array]) -> tuple[Any, ...]:
        _, snaps = integrate(
            MODEL,
            STEPPER,
            s,
            t0=0.0,
            dt=h,
            n_snapshots=N_STEPS,
            recorder=recorder,
            params=PARAMS,
            checkpoint_inner=False,
        )
        return snaps

    e_hist, ht_hist = run(s0)
    e0 = float(energy(s0, 0.0, PARAMS))
    ht0 = float(modified(s0, 0.0, PARAMS))
    return e0, ht0, np.asarray(e_hist), np.asarray(ht_hist)


def _forward(h: float, n_steps: int, s: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
    """Return the state after ``n_steps`` velocity Verlet steps of size ``h`` through ``integrate``."""
    recorder = SnapshotRecorder((), every=n_steps)

    @jax.jit
    def run(state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        s_final, _ = integrate(
            MODEL,
            STEPPER,
            state,
            t0=0.0,
            dt=h,
            n_snapshots=1,
            recorder=recorder,
            params=PARAMS,
            checkpoint_inner=False,
        )
        return s_final

    return run(s)


@pytest.mark.parametrize("h", STEP_SIZES)
def test_energy_error_bounded(h: float) -> None:
    """Bounded energy error of velocity Verlet: ``max_n |E_n - E_0| = h^2/8`` over 10^6 steps (Hairer et al. 2006, IX).

    Law: ``Ht`` is exactly conserved, so ``E_n - E_0 = (h^2/8)(q_n^2 - q_0^2)`` and
    ``max_n |E_n - E_0| <= (h^2/8) max(q_0^2, 2 Ht_0/(1 - h^2/4) - q_0^2) = h^2/8`` from ``(1, 0)``.
    The defect ``max_n |E_n - E_0| - bound`` over every one of the 10^6 steps is asserted at round-off
    (``scale = E_0``, ``n_ops = 8 * 10^6``), which is the contract's upper bound plus equality to the
    bound; the bound is attained, ``max_n |E_n - E_0| >= h^2/16`` (truncation, not round-off).
    No reference key.
    """
    e0, ht0, e_hist, _ = _energy_histories(h)
    assert e_hist.shape == (N_STEPS,)
    q0_sq = Q0 * Q0
    bound = (h * h / 8.0) * max(q0_sq, 2.0 * ht0 / (1.0 - h * h / 4.0) - q0_sq)
    max_err = float(np.max(np.abs(e_hist - e0)))
    assert_roundoff(
        max_err - bound,
        scale=e0,
        n_ops=ENERGY_N_OPS,
        dtype=DTYPE,
        label=f"verlet max |E_n - E_0| - h^2/8 bound, h={h}, {N_STEPS} steps",
    )
    assert max_err >= ATTAINED_FRACTION * h * h / 8.0, f"max energy error {max_err:.3e} below h^2/16"


@pytest.mark.parametrize("h", STEP_SIZES)
def test_modified_energy_conserved(h: float) -> None:
    """Velocity Verlet conserves ``Ht = p^2/2 + (1 - h^2/4) q^2/2`` exactly (Hairer et al. 2006, I.1, IX).

    Law: ``Ht`` is an exact quadratic invariant of the one-step map ``M`` (``M^T G M = G``), so
    ``max_n |Ht_n - Ht_0|`` over all 10^6 steps is round-off (``scale = E_0``,
    ``n_ops = 8 * 10^6``). No reference key.
    """
    e0, ht0, _, ht_hist = _energy_histories(h)
    assert ht_hist.shape == (N_STEPS,)
    assert_roundoff(
        float(np.max(np.abs(ht_hist - ht0))),
        scale=e0,
        n_ops=ENERGY_N_OPS,
        dtype=DTYPE,
        label=f"verlet max |Ht_n - Ht_0|, h={h}, {N_STEPS} steps",
    )


@pytest.mark.parametrize("n_steps", REVERSAL_STEPS)
@pytest.mark.parametrize("h", STEP_SIZES)
def test_time_reversible(h: float, n_steps: int) -> None:
    """Time reversibility of velocity Verlet under ``p -> -p`` (Hairer et al. 2006, V.1).

    Law: the method is symmetric and the oscillator is reversible, so forward ``n`` steps, negate
    ``p``, forward ``n`` steps, negate ``p`` returns ``(q_0, p_0)``;
    ``max(|q - q_0|, |p - p_0|)`` is round-off (``scale = 1``, ``n_ops = 16 n``). No reference key.
    """
    s0 = _initial_state()
    q1, p1 = _forward(h, n_steps, s0)
    q2, p2 = _forward(h, n_steps, (q1, -p1))
    q_back, p_back = q2, -p2
    defect = max(float(jnp.max(jnp.abs(q_back - s0[0]))), float(jnp.max(jnp.abs(p_back - s0[1]))))
    # the forward run really moved the state (the check is not vacuous): |q_n - q_0| above round-off
    moved = max(float(jnp.max(jnp.abs(q1 - s0[0]))), float(jnp.max(jnp.abs(p1 - s0[1]))))
    assert moved > roundoff_atol(REVERSAL_OPS_PER_STEP * n_steps, 1.0, DTYPE), f"forward run moved only {moved:.3e}"
    assert_roundoff(
        defect,
        scale=1.0,
        n_ops=REVERSAL_OPS_PER_STEP * n_steps,
        dtype=DTYPE,
        label=f"verlet reversibility defect, h={h}, {n_steps} steps",
    )
