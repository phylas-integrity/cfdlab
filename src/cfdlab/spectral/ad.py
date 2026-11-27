"""Scalar rollout objectives for the differentiability tests of the spectral models.

Discretization
    None: ``rollout_objective`` composes a lift ``to_state``, ``cfdlab.time.integrate`` (nested
    ``lax.scan``, ``n_snapshots`` outer iterations of ``every`` steps of fixed ``dt``) and a scalar
    quantity of interest ``qoi`` of the final state.
Design order
    Not applicable (inherits the order of the injected stepper).
AD modes
    ``jvp``, ``vjp_unrolled`` (``checkpoint_inner=False``) and ``vjp_checkpointed``
    (``checkpoint_inner=True``, two-level checkpointing inside ``integrate``), exactly as far as the
    model, stepper, ``to_state`` and ``qoi`` are differentiable. Real physical input keeps every
    gradient real; complex coefficient states stay internal. No mode check is performed here: AD tests
    obtain the case through ``cfdlab.registry.admodes.require_ad_mode`` first (contract section 6).
Invariants
    ``J(u0) = qoi(integrate(model, stepper, to_state(u0), t0=0, ...)[0])`` with no other arithmetic.
Limitations
    Fixed step and static step count; ``t0 = 0``; no observables are recorded. This module never
    imports ``cfdlab.registry`` (``registry.entries`` imports ``spectral.cases``; a registry import
    here would close a cycle).

References
----------
- A. Griewank, A. Walther, Algorithm 799: Revolve, ACM TOMS 26, 19-45, 2000, doi:10.1145/347837.347846.
"""

from collections.abc import Callable
from typing import Any

from jaxtyping import Array, Float, Scalar

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, Params, PyTree, SnapshotRecorder
from cfdlab.time.integrate import integrate

__all__ = ["rollout_objective"]


def rollout_objective(
    model: AbstractModel[Any],
    stepper: AbstractTimeStepper[Any, Any],
    dt: float,
    n_snapshots: int,
    every: int,
    params: Params,
    *,
    to_state: Callable[[Float[Array, "*phys"]], PyTree],
    qoi: Callable[[PyTree], Scalar],
    checkpoint_inner: bool,
) -> Callable[[Float[Array, "*phys"]], Scalar]:
    """Return ``u0 -> qoi(final state of integrate(model, stepper, to_state(u0), ...))``.

    Parameters
    ----------
    model : AbstractModel
        Semi-discrete model (usually ``case.model`` of a ``require_ad_mode`` case).
    stepper : AbstractTimeStepper
        Time integrator.
    dt : float
        Fixed time step.
    n_snapshots : int
        Outer scan length; the rollout takes ``n_snapshots * every`` steps.
    every : int
        Steps per snapshot (inner scan length).
    params : PyTree
        Physical parameters passed to the model.
    to_state : callable
        Lift of the real physical field to the model state (e.g. a forward transform).
    qoi : callable
        Scalar quantity of interest of the final state.
    checkpoint_inner : bool
        Two-level checkpointing in reverse mode (``vjp_checkpointed``) if true, unrolled otherwise.

    Returns
    -------
    callable
        ``J(u0)``, a scalar function of the physical initial field.

    Raises
    ------
    ValueError
        If ``n_snapshots < 1`` or ``every < 1``.

    Notes
    -----
    ``J(u0) = qoi(s_n)`` with ``s_0 = to_state(u0)``, ``s_{k+1} = step(s_k, t_k, dt)``,
    ``t_k = k dt``, ``n = n_snapshots every``. Mode checks belong to the caller (contract section 6).

    References
    ----------
    - A. Griewank, A. Walther, ACM TOMS 26, 19-45, 2000, doi:10.1145/347837.347846.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.testing.fixtures import LinearDecay
    >>> from cfdlab.time.explicit import ForwardEuler
    >>> J = rollout_objective(LinearDecay(), ForwardEuler(), 0.5, 1, 1, {"k": 1.0},
    ...                       to_state=lambda u: u, qoi=jnp.sum, checkpoint_inner=False)
    >>> float(J(jnp.ones(2)))
    1.0
    """
    if n_snapshots < 1:
        raise ValueError(f"n_snapshots must be >= 1, got {n_snapshots}")
    if every < 1:
        raise ValueError(f"every must be >= 1, got {every}")
    recorder = SnapshotRecorder((), int(every))

    def objective(u0: Float[Array, "*phys"]) -> Scalar:
        s_final, _ = integrate(
            model,
            stepper,
            to_state(u0),
            t0=0.0,
            dt=dt,
            n_snapshots=int(n_snapshots),
            recorder=recorder,
            params=params,
            checkpoint_inner=checkpoint_inner,
        )
        return qoi(s_final)

    return objective
