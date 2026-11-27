"""Nested-scan time integration with two-level checkpointing.

Discretization: none (drives any ``AbstractTimeStepper``). AD modes: forward (jvp) and
reverse (vjp_unrolled, vjp_checkpointed). Invariants: bitwise equal to a Python loop of
jitted steps on CPU. Limitations: fixed ``dt`` and a static number of steps.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar, cast

import jax
import jax.numpy as jnp
from jaxtyping import ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, Params, PyTree, SnapshotRecorder

__all__ = ["integrate"]

_F = TypeVar("_F", bound=Callable[..., Any])


def _remat(f: _F) -> _F:
    """Return ``jax.checkpoint(f)`` with the signature of ``f`` (jax types it as partially Unknown)."""
    return cast(_F, jax.checkpoint(f))  # pyright: ignore[reportUnknownMemberType]


def integrate(
    model: AbstractModel[Any],
    stepper: AbstractTimeStepper[Any, Any],
    state0: PyTree,
    *,
    t0: ScalarLike,
    dt: ScalarLike,
    n_snapshots: int,
    recorder: SnapshotRecorder,
    params: Params,
    checkpoint_inner: bool = True,
) -> tuple[PyTree, tuple[Any, ...]]:
    """Nested lax.scan: outer loop records snapshots, inner loop takes recorder.every steps.

    With checkpoint_inner the inner body is rematerialized in reverse mode, giving
    two-level checkpointing: memory O(n_snapshots + every) states instead of O(total steps).

    Parameters
    ----------
    model : AbstractModel
        Semi-discrete model passed to the stepper.
    stepper : AbstractTimeStepper
        Time integrator.
    state0 : PyTree
        Initial state.
    t0 : ScalarLike
        Initial time.
    dt : ScalarLike
        Fixed time step.
    n_snapshots : int
        Number of outer iterations; ``n_snapshots * recorder.every`` steps in total.
    recorder : SnapshotRecorder
        Observables evaluated after every ``recorder.every`` steps.
    params : PyTree
        Physical parameters.
    checkpoint_inner : bool, optional
        Rematerialize in reverse mode instead of storing every intermediate.

    Returns
    -------
    tuple
        Final state and, per observable, an array stacked over snapshots.

    References
    ----------
    Griewank and Walther, Algorithm 799: Revolve, ACM TOMS 26 (2000), doi:10.1145/347837.347846.
    """
    ss0 = stepper.init(model, state0, t0, dt, params)

    def inner(carry: Any, _: None) -> tuple[Any, None]:
        s, ss, t = carry
        s, ss = stepper.step(model, s, ss, t, dt, params)
        return (s, ss, t + dt), None

    # Two-level checkpointing. Measured in Phase 0 (docs/decisions/integrate.md): wrapping
    # only the step body in jax.checkpoint still stores one carry per step, O(total steps).
    # Rematerializing the whole inner segment as well stores one carry per snapshot in the
    # outer scan plus one carry per step of the single segment being replayed.
    body = _remat(inner) if checkpoint_inner else inner

    def segment(carry: Any) -> Any:
        return jax.lax.scan(body, carry, None, length=recorder.every)[0]

    run_segment = _remat(segment) if checkpoint_inner else segment

    def outer(carry: Any, _: None) -> tuple[Any, tuple[Any, ...]]:
        carry = run_segment(carry)
        s, _, t = cast(tuple[Any, Any, Any], carry)
        return carry, tuple(o(s, t, params) for o in recorder.observables)

    t0 = jnp.asarray(t0, dtype=jnp.result_type(dt))  # pyright: ignore[reportUnknownMemberType]
    (s_final, _, _), snaps = jax.lax.scan(outer, (state0, ss0, t0), None, length=n_snapshots)
    return s_final, snaps
