"""Steady states of a semi-discrete model and their parameter derivatives (implicit function theorem or pseudo time).

Discretization
    None of its own. For a model ``ds/dt = F(s, p)`` with ``F = explicit_rhs + implicit_rhs`` (leafwise sum),
    ``steady_state`` solves ``F(s*, p) = 0`` with an injected Phase 02 ``AbstractNonlinearSolver``
    (``NewtonSolver``, ``JFNK``, or ``OneStepNewton`` for one linearly implicit step), and ``pseudo_time_state``
    integrates ``ds/dtau = F(s, p)`` for ``n_steps`` fixed steps of an injected time stepper through an
    ``AbstractCheckpointPolicy``.

Design order
    ``steady_state`` returns the root to the solver's tolerance; ``pseudo_time_state`` approaches it
    geometrically, ``|s_n - s*| = O(rho^n)`` with ``rho = rho(R(dt F_s)) < 1`` for an explicit Runge-Kutta map
    with stability function ``R`` at a stable root.

AD modes
    ``steady_state``: ``vjp_implicit`` and ``jvp`` through the solver's implicit differentiation (optimistix
    ``ImplicitAdjoint`` for ``NewtonSolver`` and ``JFNK``), ``ds*/dp = -F_s^{-1} F_p`` (implicit function
    theorem), no unrolled loop. ``pseudo_time_state``: ``jvp`` and the policy's reverse mode (``vjp_unrolled``
    for ``Unrolled``, ``vjp_checkpointed`` for ``TwoLevel`` and ``Recursive``); its derivative converges to the
    implicit one with the same factor ``rho`` (Christianson 1994; Gilbert 1992).

Invariants
    Values keep the structure and dtype of the state (float32 stays float32). ``pseudo_time_state`` is
    ``policy.rollout`` with ``t0 = 0`` (the same program).

Limitations
    The module only composes Phase 00 and Phase 02 code: convergence of the root, choice of ``dt`` inside the
    stepper's stability region and the stability of the root (``-F_s`` with spectrum in the left half plane for
    pseudo time) are the caller's responsibility. The residual closes over ``model``, so derivatives with respect
    to model fields are not claimed (parameters go through ``params``).

References
----------
- Christianson, B. (1994). Reverse accumulation and attractive fixed points. Optimization Methods and Software
  3(4), 311-326. doi:10.1080/10556789408805572
- Gilbert, J. C. (1992). Automatic differentiation and iterative processes. Optimization Methods and Software
  1(1), 13-21. doi:10.1080/10556789208805503
- Kelley, C. T. (2003). Solving Nonlinear Equations with Newton's Method. SIAM. doi:10.1137/1.9780898718898
- Griewank, A. and Walther, A. (2008). Evaluating Derivatives, 2nd ed. SIAM. doi:10.1137/1.9780898717761
"""

from collections.abc import Callable
from typing import Any

import jax
from jaxtyping import PyTree

from cfdlab.adjoint.checkpoint import AbstractCheckpointPolicy
from cfdlab.core.interfaces import AbstractModel, AbstractNonlinearSolver, AbstractTimeStepper, Params

__all__ = ["model_residual", "pseudo_time_state", "steady_state"]


def model_residual(model: AbstractModel[Any], t: float | int = 0.0) -> Callable[[PyTree, Params], PyTree]:
    """Return the steady residual ``F(s, p) = explicit_rhs(s, t, p) + implicit_rhs(s, t, p)`` of ``model``.

    Parameters
    ----------
    model : AbstractModel
        Semi-discrete model ``ds/dt = explicit_rhs + implicit_rhs``.
    t : float or int
        Time at which the right-hand sides are evaluated (autonomous models ignore it); default 0.

    Returns
    -------
    callable
        ``fn(s, params)`` returning the leafwise sum of the two tendencies, with the structure of ``s``.

    Notes
    -----
    A steady state is a root ``F(s*, p) = 0``. The callable closes over ``model`` and ``t`` only, so it is a
    valid ``fn`` for ``AbstractNonlinearSolver.root``.
    """
    tt = float(t)

    def fn(s: PyTree, params: Params) -> PyTree:
        explicit = model.explicit_rhs(s, tt, params)
        implicit = model.implicit_rhs(s, tt, params)
        return jax.tree.map(lambda a, b: a + b, explicit, implicit)

    return fn


def steady_state(
    model: AbstractModel[Any],
    s_guess: PyTree,
    params: Params,
    solver: AbstractNonlinearSolver,
    t: float | int = 0.0,
) -> PyTree:
    """Return the steady state ``s*`` with ``F(s*, params) = 0`` found by ``solver`` from ``s_guess``.

    Parameters
    ----------
    model : AbstractModel
        Semi-discrete model; its residual is ``model_residual(model, t)``.
    s_guess : PyTree
        Initial guess with the state's structure and dtype.
    params : PyTree
        Model parameters; derivatives flow through them.
    solver : AbstractNonlinearSolver
        Phase 02 root finder (``NewtonSolver``, ``JFNK`` or ``OneStepNewton``).
    t : float or int
        Time argument of the right-hand sides; default 0.

    Returns
    -------
    PyTree
        ``solver.root(model_residual(model, t), s_guess, params)``, structure and dtype of ``s_guess``.

    Notes
    -----
    Implicit function theorem: differentiating ``F(s*(p), p) = 0`` gives ``ds*/dp = -F_s^{-1} F_p``, which the
    solver's implicit adjoint applies with one linear solve per tangent or cotangent (Kelley 2003). With
    ``OneStepNewton`` the result is the first Newton iterate and its derivative is that of the one-step map.
    """
    return solver.root(model_residual(model, t), s_guess, params)


def pseudo_time_state(
    model: AbstractModel[Any],
    stepper: AbstractTimeStepper[Any, Any],
    s0: PyTree,
    params: Params,
    *,
    dt: float | int,
    n_steps: int,
    policy: AbstractCheckpointPolicy,
) -> PyTree:
    """Return the state after ``n_steps`` pseudo-time steps of ``ds/dtau = F(s, params)`` from ``s0``.

    Parameters
    ----------
    model : AbstractModel
        Semi-discrete model integrated by ``stepper``.
    stepper : AbstractTimeStepper
        Time integrator (an explicit Runge-Kutta method for the convergence law of the Notes).
    s0 : PyTree
        Initial state.
    params : PyTree
        Model parameters; derivatives flow through them.
    dt : float or int
        Pseudo-time step.
    n_steps : int
        Number of steps, ``>= 1`` (static).
    policy : AbstractCheckpointPolicy
        Reverse-mode storage policy (``Unrolled``, ``TwoLevel`` or ``Recursive``).

    Returns
    -------
    PyTree
        ``policy.rollout(model, stepper, s0, t0=0, dt=dt, n_steps=n_steps, params=params)``.

    Raises
    ------
    ValueError
        If ``n_steps < 1``.

    Notes
    -----
    For a Runge-Kutta map ``Phi(s, p)`` with stability function ``R`` and a root ``F(s*, p) = 0``, the
    linearized iteration is ``delta_{k+1} = R(dt F_s) delta_k + (R(dt F_s) - I) F_s^{-1} F_p dp``, so the
    derivative of the iterate converges to ``-F_s^{-1} F_p`` geometrically with factor ``rho(R(dt F_s)) < 1``
    (Christianson 1994; Gilbert 1992): the unrolled gradient tends to the implicit one.
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    return policy.rollout(model, stepper, s0, t0=0.0, dt=float(dt), n_steps=n_steps, params=params)
