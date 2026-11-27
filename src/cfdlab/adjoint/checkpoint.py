"""Checkpointing policies for reverse-mode time integration and their memory models.

Discretization: none; every policy drives any ``AbstractTimeStepper`` for a fixed number of steps of size ``dt``.
Design order: not applicable (the policies change how reverse mode stores residuals, never the forward values).
AD modes: ``Unrolled`` is ``vjp_unrolled``, ``TwoLevel`` and ``Recursive`` are ``vjp_checkpointed``, and all
three support ``jvp``. Invariants: the three policies give the same forward values and gradients up to round-off,
and ``TwoLevel`` equals ``cfdlab.time.integrate`` with ``checkpoint_inner=True`` bitwise. Memory models
(carries kept by reverse mode, measured with ``reverse_temp_bytes`` on the Phase 00 probe): ``n`` for
``Unrolled`` (a lower bound), ``n / every + every + 2`` for ``TwoLevel`` and ``sum(branching) + 2`` for
``Recursive``. Limitations: fixed ``dt`` and a static step count that the schedule must divide exactly; no
binomial (Revolve) schedule.
"""

import abc
import math
from collections.abc import Callable
from typing import Any, TypeVar, cast

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import PyTree, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, Params, SnapshotRecorder
from cfdlab.time.integrate import integrate

__all__ = [
    "AbstractCheckpointPolicy",
    "Recursive",
    "TwoLevel",
    "Unrolled",
    "balanced_two_level",
    "reverse_temp_bytes",
]

_F = TypeVar("_F", bound=Callable[..., Any])


def _remat(f: _F) -> _F:
    """Return ``jax.checkpoint(f)`` with the signature of ``f``."""
    return cast(_F, jax.checkpoint(f))  # pyright: ignore[reportUnknownMemberType]


def _check_n_steps(n_steps: int) -> None:
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")


class AbstractCheckpointPolicy(eqx.Module):
    """How reverse mode stores or recomputes the carries of a fixed-step time integration.

    Notes
    -----
    A policy maps ``state0`` to the state after ``n_steps`` steps of ``stepper``; the forward value does not
    depend on the policy. ``stored_states(n)`` is the memory model: the number of carries reverse mode keeps.
    """

    @abc.abstractmethod
    def rollout(
        self,
        model: AbstractModel[Any],
        stepper: AbstractTimeStepper[Any, Any],
        state0: PyTree,
        *,
        t0: ScalarLike,
        dt: ScalarLike,
        n_steps: int,
        params: Params,
    ) -> PyTree:
        """Return the state after ``n_steps`` steps of size ``dt`` from ``state0`` at ``t0``.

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
        n_steps : int
            Number of steps (static).
        params : PyTree
            Physical parameters.

        Returns
        -------
        PyTree
            Final state, same structure and dtypes as ``state0``.

        Raises
        ------
        ValueError
            If ``n_steps`` does not fit the policy's schedule.
        """

    @abc.abstractmethod
    def stored_states(self, n_steps: int) -> int:
        """Return the memory model: the number of carries reverse mode keeps for ``n_steps`` steps.

        Parameters
        ----------
        n_steps : int
            Number of steps.

        Returns
        -------
        int
            Stored carries.

        Raises
        ------
        ValueError
            If ``n_steps`` does not fit the policy's schedule.
        """


class Unrolled(AbstractCheckpointPolicy):
    """Final. Plain reverse mode: one ``lax.scan`` over all steps, every step's carry is a residual.

    Notes
    -----
    ``rollout`` is ``integrate(..., n_snapshots=1, recorder=SnapshotRecorder((), n_steps),
    checkpoint_inner=False)[0]``. Memory model ``stored_states(n) = n``, a lower bound: a Runge-Kutta stepper
    also stores its stage values (measured ``4 n + 1`` states for RK4 on the Phase 00 probe).

    References
    ----------
    - Griewank and Walther, Algorithm 799: Revolve, ACM TOMS 26 (2000), doi:10.1145/347837.347846.
    """

    def rollout(
        self,
        model: AbstractModel[Any],
        stepper: AbstractTimeStepper[Any, Any],
        state0: PyTree,
        *,
        t0: ScalarLike,
        dt: ScalarLike,
        n_steps: int,
        params: Params,
    ) -> PyTree:
        """Return the final state of a plain (stored) rollout; see ``AbstractCheckpointPolicy.rollout``."""
        _check_n_steps(n_steps)
        recorder = SnapshotRecorder((), n_steps)
        out = integrate(
            model,
            stepper,
            state0,
            t0=t0,
            dt=dt,
            n_snapshots=1,
            recorder=recorder,
            params=params,
            checkpoint_inner=False,
        )
        return out[0]

    def stored_states(self, n_steps: int) -> int:
        """Return ``n_steps``; see ``AbstractCheckpointPolicy.stored_states``."""
        _check_n_steps(n_steps)
        return n_steps


class TwoLevel(AbstractCheckpointPolicy):
    """Final. Two-level checkpointing through ``integrate``: one carry per segment of ``every`` steps.

    Parameters
    ----------
    every : int
        Steps per segment (static, ``>= 1``, must divide ``n_steps``).

    Raises
    ------
    ValueError
        If ``every < 1``, or (at use) if ``n_steps % every != 0``.

    Notes
    -----
    ``rollout`` is ``integrate(..., n_snapshots=n_steps // every, recorder=SnapshotRecorder((), every),
    checkpoint_inner=True)[0]``. The outer scan stores one carry per segment and the backward pass replays one
    segment at a time, storing one carry per step of it, so

    .. math:: S(n) = n / e + e + 2,

    exact in every configuration measured in Phase 00 (docs/decisions/integrate.md). The split
    ``e = sqrt(n)`` minimizes it to ``2 sqrt(n) + 2`` (``balanced_two_level``).

    References
    ----------
    - Griewank and Walther, Algorithm 799: Revolve, ACM TOMS 26 (2000), doi:10.1145/347837.347846.
    """

    every: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Raise ValueError if ``every < 1``."""
        if self.every < 1:
            raise ValueError(f"TwoLevel.every must be >= 1, got {self.every}")

    def _segments(self, n_steps: int) -> int:
        _check_n_steps(n_steps)
        if n_steps % self.every != 0:
            raise ValueError(f"TwoLevel.every = {self.every} must divide n_steps = {n_steps}")
        return n_steps // self.every

    def rollout(
        self,
        model: AbstractModel[Any],
        stepper: AbstractTimeStepper[Any, Any],
        state0: PyTree,
        *,
        t0: ScalarLike,
        dt: ScalarLike,
        n_steps: int,
        params: Params,
    ) -> PyTree:
        """Return the final state of a two-level checkpointed rollout; see ``AbstractCheckpointPolicy.rollout``."""
        n_segments = self._segments(n_steps)
        recorder = SnapshotRecorder((), self.every)
        out = integrate(
            model,
            stepper,
            state0,
            t0=t0,
            dt=dt,
            n_snapshots=n_segments,
            recorder=recorder,
            params=params,
            checkpoint_inner=True,
        )
        return out[0]

    def stored_states(self, n_steps: int) -> int:
        """Return ``n_steps // every + every + 2``; see ``AbstractCheckpointPolicy.stored_states``."""
        return self._segments(n_steps) + self.every + 2


class Recursive(AbstractCheckpointPolicy):
    """Final. Multi-level checkpointing: nested ``lax.scan`` levels, each body rematerialized.

    Parameters
    ----------
    branching : tuple of int
        Steps per level from the outermost to the innermost (static, ``L = len(branching) >= 2`` entries, each
        ``>= 1``, product equal to ``n_steps``).

    Raises
    ------
    ValueError
        If ``L < 2`` or an entry is below 1, or (at use) if ``prod(branching) != n_steps``.

    Notes
    -----
    Level ``L`` is one stepper step and level ``l < L`` is ``lax.scan(jax.checkpoint(level_{l+1}), carry, None,
    length=branching[l])``, with the model, stepper and parameters closed over so ``jax.checkpoint`` sees only
    array leaves (docs/decisions/integrate.md). Reverse mode keeps one carry per iteration of the level being
    replayed at each depth, so

    .. math:: S(n) = b_1 + b_2 + ... + b_L + 2.

    ``Recursive((n // e, e))`` is the same algorithm as ``TwoLevel(e)``; only ``TwoLevel`` goes through
    ``integrate``. With ``L`` levels of ``n^{1/L}`` steps the memory is ``L n^{1/L} + 2`` at the cost of ``L - 1``
    extra forward sweeps (Griewank 1992).

    References
    ----------
    - Griewank, Achieving logarithmic growth of temporal and spatial complexity in reverse automatic
      differentiation, Optim. Methods Softw. 1 (1992), doi:10.1080/10556789208805505.
    - Griewank and Walther, Algorithm 799: Revolve, ACM TOMS 26 (2000), doi:10.1145/347837.347846.
    """

    branching: tuple[int, ...] = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Raise ValueError if ``branching`` has fewer than 2 levels or an entry below 1."""
        if len(self.branching) < 2:
            raise ValueError(f"Recursive.branching needs at least 2 levels, got {self.branching}")
        if any(b < 1 for b in self.branching):
            raise ValueError(f"Recursive.branching entries must be >= 1, got {self.branching}")

    def _check(self, n_steps: int) -> None:
        _check_n_steps(n_steps)
        if math.prod(self.branching) != n_steps:
            raise ValueError(
                f"Recursive.branching = {self.branching} has product {math.prod(self.branching)} != n_steps = {n_steps}"
            )

    def rollout(
        self,
        model: AbstractModel[Any],
        stepper: AbstractTimeStepper[Any, Any],
        state0: PyTree,
        *,
        t0: ScalarLike,
        dt: ScalarLike,
        n_steps: int,
        params: Params,
    ) -> PyTree:
        """Return the final state of a multi-level checkpointed rollout; see ``AbstractCheckpointPolicy.rollout``."""
        self._check(n_steps)

        def step(carry: Any) -> Any:
            s, ss, t = carry
            s, ss = stepper.step(model, s, ss, t, dt, params)
            return (s, ss, t + dt)

        def nest(inner: Callable[[Any], Any], length: int) -> Callable[[Any], Any]:
            body = _remat(lambda c, _: (inner(c), None))

            def level(carry: Any) -> Any:
                return jax.lax.scan(body, carry, None, length=length)[0]

            return level

        run = step
        for b in reversed(self.branching):
            run = nest(run, b)
        ss0 = stepper.init(model, state0, t0, dt, params)
        t = jnp.asarray(t0, dtype=jnp.result_type(dt))  # pyright: ignore[reportUnknownMemberType]
        s_final, _, _ = run((state0, ss0, t))
        return s_final

    def stored_states(self, n_steps: int) -> int:
        """Return ``sum(branching) + 2``; see ``AbstractCheckpointPolicy.stored_states``."""
        self._check(n_steps)
        return sum(self.branching) + 2


def balanced_two_level(n_steps: int) -> TwoLevel:
    """Return ``TwoLevel(every)`` with ``every`` the largest divisor of ``n_steps`` not above ``sqrt(n_steps)``.

    Parameters
    ----------
    n_steps : int
        Number of steps (``>= 1``).

    Returns
    -------
    TwoLevel
        The policy minimizing ``n / e + e`` over divisors ``e <= sqrt(n)``.

    Raises
    ------
    ValueError
        If ``n_steps < 1``.

    Notes
    -----
    ``n / e + e`` is decreasing in ``e`` on ``e <= sqrt(n)``, so the largest admissible divisor gives the least
    memory (``2 sqrt(n) + 2`` states when ``n`` is a square).
    """
    _check_n_steps(n_steps)
    every = max(e for e in range(1, math.isqrt(n_steps) + 1) if n_steps % e == 0)
    return TwoLevel(every)


def reverse_temp_bytes(fn: Callable[[PyTree], Scalar], x: PyTree) -> int:
    """Return the temporary bytes XLA allocates for ``jax.grad(fn)`` at ``x`` (the Phase 00 memory probe).

    Parameters
    ----------
    fn : callable
        Scalar objective of a PyTree.
    x : PyTree
        Point of the gradient.

    Returns
    -------
    int
        ``jax.jit(jax.grad(fn)).lower(x).compile().memory_analysis().temp_size_in_bytes``.

    Raises
    ------
    RuntimeError
        If the backend provides no memory analysis (``memory_analysis()`` returns ``None``).

    Notes
    -----
    Forward-only measurement on the compiled program; the value depends on the backend and the XLA version.
    """
    compiled = jax.jit(jax.grad(fn)).lower(x).compile()
    analysis = compiled.memory_analysis()
    if analysis is None:
        raise RuntimeError(f"memory_analysis() returned None on backend {jax.default_backend()!r}")
    return int(analysis.temp_size_in_bytes)
