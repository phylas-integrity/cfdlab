"""SSP Runge-Kutta: total variation does not increase at CFL <= 1 and visibly increases above (criterion P02-C03).

First-order upwind advection ``u_t + a u_x = 0`` (``UpwindAdvection1D``, ``n = 100``, ``a = 1``,
periodic) is total-variation diminishing under forward Euler for ``nu = a dt / h <= 1``, since the
update ``u_i + nu (u_{i-1} - u_i)`` has non-negative coefficients ``1 - nu`` and ``nu`` (Harten 1983).
SSPRK2 and SSPRK3 are convex combinations of forward Euler steps with SSP coefficient 1 (Shu and Osher
1988; Gottlieb, Shu and Tadmor 2001), so the periodic total variation
``TV(u) = sum_{i=0}^{n-1} |u_{(i+1) mod n} - u_i|`` does not increase in any step for ``nu <= 1``.
Above it the property is lost: the SSPRK3 update is ``sum_j c_j u_{i-j}`` with
``c_2 = nu^2 (1 - nu)/2 < 0`` for ``nu > 1``. The initial state is ``1`` on ``(0.25, 0.5)``, ``0.5`` on
``(0.6, 0.8)`` and 0 elsewhere (``TV(u0) = 3``); after 50 steps at ``nu = 1`` the second pulse crosses
``x = 1``, so the wrap term matters. Every step is taken through ``cfdlab.time.integrate``.

The contract is docs/design/phase-02.md, section 10 P02-C03; this file parametrizes over steppers
and step sizes instead of ``registry.select`` by the scoped exception "Phase 02 stepper properties"
in docs/decisions/invariants.md. No reference-registry key is used (every expected value is derived).

References
----------
- Harten, A. (1983), High resolution schemes for hyperbolic conservation laws, Journal of
  Computational Physics 49, 357-393. doi:10.1016/0021-9991(83)90136-5
- Shu, C.-W. and Osher, S. (1988), Efficient implementation of essentially non-oscillatory
  shock-capturing schemes, Journal of Computational Physics 77, 439-471.
  doi:10.1016/0021-9991(88)90177-5
- Gottlieb, S., Shu, C.-W. and Tadmor, E. (2001), Strong stability-preserving high-order time
  discretization methods, SIAM Review 43, 89-112. doi:10.1137/S003614450036757X
"""

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.interfaces import AbstractTimeStepper, SnapshotRecorder
from cfdlab.testing.problems import UpwindAdvection1D
from cfdlab.testing.tolerances import assert_roundoff
from cfdlab.time.explicit import ForwardEuler
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK2, SSPRK3

pytestmark = pytest.mark.invariants

N_CELLS = 100
WIND = 1.0
N_STEPS = 50
TV_INITIAL = 3.0  # 1 + 1 + 0.5 + 0.5: the four jumps of the two pulses
SSP_CFLS = (0.25, 0.5, 0.9, 1.0)
VIOLATING_CFL = 1.1
VISIBLE_TV_INCREASE = 0.05  # named threshold defining "visibly": TV(u^1) - TV(u^0) >= 5 percent of TV(u^0)
STAGES: dict[str, int] = {"ForwardEuler": 1, "SSPRK2": 2, "SSPRK3": 3}
STEPPERS: dict[str, AbstractTimeStepper[Any, Any]] = {
    "ForwardEuler": ForwardEuler(),
    "SSPRK2": SSPRK2(),
    "SSPRK3": SSPRK3(),
}

MODEL = UpwindAdvection1D(n=N_CELLS, a=WIND)
PARAMS: dict[str, Any] = {}
DTYPE = "float64"
H = MODEL.grid.spacing[0]


def _initial_state() -> jax.Array:
    """Return the two-pulse state ``1`` on ``(0.25, 0.5)``, ``0.5`` on ``(0.6, 0.8)``, 0 elsewhere."""
    x = MODEL.grid.coordinates("cell")[:, 0]
    return jnp.where((x > 0.25) & (x < 0.5), 1.0, jnp.where((x > 0.6) & (x < 0.8), 0.5, 0.0)).astype(jnp.float64)


def _tv(u: np.ndarray) -> float:
    """Return the periodic total variation ``sum_i |u_{(i+1) mod n} - u_i|``."""
    return float(jnp.sum(jnp.abs(jnp.roll(u, -1) - u)))


def _tv_scale(u: np.ndarray) -> float:
    """Return the summed term magnitudes ``sum_i (|u_{(i+1) mod n}| + |u_i|)`` of ``TV(u)``."""
    return float(jnp.sum(jnp.abs(jnp.roll(u, -1)) + jnp.abs(u)))


@functools.cache
def _history(stepper_name: str, cfl: float) -> np.ndarray:
    """Return the states ``u^0 .. u^50`` (shape ``(51, n)``), one ``integrate`` call per step of ``dt = cfl h / a``."""
    stepper = STEPPERS[stepper_name]
    dt = cfl * H / WIND
    recorder = SnapshotRecorder((), every=1)

    @jax.jit
    def one_step(u: jax.Array, t: jax.Array) -> jax.Array:
        u_next, _ = integrate(
            MODEL,
            stepper,
            u,
            t0=t,
            dt=dt,
            n_snapshots=1,
            recorder=recorder,
            params=PARAMS,
            checkpoint_inner=False,
        )
        return u_next

    states = [np.asarray(_initial_state())]
    u = jnp.asarray(states[0])
    for k in range(N_STEPS):
        u = one_step(u, jnp.asarray(k * dt, jnp.float64))
        states.append(np.asarray(u))
    return np.stack(states)


def _assert_tv_nonincreasing(stepper_name: str, cfl: float) -> None:
    """Assert ``max(TV(u^{k+1}) - TV(u^k), 0)`` is round-off at every one of the 50 steps."""
    states = _history(stepper_name, cfl)
    assert states.shape == (N_STEPS + 1, N_CELLS)
    assert _tv(states[0]) == TV_INITIAL, f"TV(u0) = {_tv(states[0])!r}, expected exactly 3 (sums of 0, 0.5, 1)"
    n_ops = 4 * STAGES[stepper_name] + N_CELLS
    for k in range(N_STEPS):
        u_old, u_new = states[k], states[k + 1]
        assert_roundoff(
            max(_tv(u_new) - _tv(u_old), 0.0),
            scale=_tv_scale(u_new) + _tv_scale(u_old),
            n_ops=n_ops,
            dtype=DTYPE,
            label=f"{stepper_name} TV increase, cfl={cfl}, step {k + 1}",
        )


def _first_step_tv_increase(stepper_name: str, cfl: float) -> float:
    """Return ``TV(u^1) - TV(u^0)`` for one step of ``dt = cfl h / a``."""
    states = _history(stepper_name, cfl)
    return _tv(states[1]) - _tv(states[0])


@pytest.mark.parametrize("cfl", SSP_CFLS)
@pytest.mark.parametrize("stepper_name", ["SSPRK2", "SSPRK3"])
def test_tv_nonincreasing(stepper_name: str, cfl: float) -> None:
    """SSP property (Gottlieb, Shu and Tadmor 2001): TV does not increase at ``cfl <= 1`` in any step.

    Law: forward Euler upwind is TVD for ``nu <= 1`` (Harten 1983) and SSPRK2/SSPRK3 are convex
    combinations of forward Euler steps with SSP coefficient 1, so every step satisfies
    ``TV(u^{k+1}) <= TV(u^k)``. Per step the positive part of the increase is round-off with
    ``scale = sum_i (|u^{k+1}_{(i+1) mod n}| + |u^{k+1}_i|) + sum_i (|u^k_{(i+1) mod n}| + |u^k_i|)``
    and ``n_ops = 4 s + n``. No reference key.
    """
    _assert_tv_nonincreasing(stepper_name, cfl)


@pytest.mark.parametrize("stepper_name", ["SSPRK2", "SSPRK3"])
def test_tv_violated_above_cfl_one(stepper_name: str) -> None:
    """Loss of the SSP property above the SSP coefficient 1 (Harten 1983; Gottlieb, Shu and Tadmor 2001).

    Law: for ``nu > 1`` the one-step upwind update has a negative coefficient (for SSPRK3
    ``c_2 = nu^2 (1 - nu)/2``), so TV can grow. At ``cfl = 1.1`` the first step gives
    ``TV(u^1) - TV(u^0) >= VISIBLE_TV_INCREASE * TV(u^0)`` (5 percent, a named threshold, not a
    tolerance). No reference key.
    """
    increase = _first_step_tv_increase(stepper_name, VIOLATING_CFL)
    assert increase >= VISIBLE_TV_INCREASE * TV_INITIAL, (
        f"{stepper_name} TV increase {increase:.4e} at cfl={VIOLATING_CFL} below {VISIBLE_TV_INCREASE} TV(u0)"
    )


def test_tv_bound_uses_forward_euler_cfl() -> None:
    """Forward Euler upwind is TVD exactly up to ``nu = 1`` (Harten 1983), the bound SSP methods inherit.

    Law: ``u_i + nu (u_{i-1} - u_i)`` has coefficients ``1 - nu, nu >= 0`` iff ``nu <= 1``. At
    ``cfl = 1.0`` every one of 50 steps has round-off TV increase (same scale and
    ``n_ops = 4 + n``); at ``cfl = 1.1`` the first step increases TV by at least
    ``VISIBLE_TV_INCREASE * TV(u^0)``. No reference key.
    """
    _assert_tv_nonincreasing("ForwardEuler", 1.0)
    increase = _first_step_tv_increase("ForwardEuler", VIOLATING_CFL)
    assert increase >= VISIBLE_TV_INCREASE * TV_INITIAL, (
        f"ForwardEuler TV increase {increase:.4e} at cfl={VIOLATING_CFL} below {VISIBLE_TV_INCREASE} TV(u0)"
    )
