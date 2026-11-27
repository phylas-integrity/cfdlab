"""Symplectic time stepper: velocity Verlet (Stormer-Verlet, kick-drift-kick form).

Discretization: for a separable system with state ``s = (q, p)`` and
``L(s, t) = explicit_rhs(s, t) + implicit_rhs(s, t) = (v(p), a(q, t))`` (both model parts are
evaluated explicitly, contract section 2.2), one step from ``t`` to ``t + dt`` is (Swope, Andersen,
Berens and Wilson 1982)

``p_half = p + (dt/2) a(q, t)``, ``q_new = q + dt v(p_half)``,
``a_new = a(q_new, t + dt)``, ``p_new = p_half + (dt/2) a_new``.

``a(q, t)`` is cached in ``VerletState`` (first same as last), so each step needs one new force
evaluation. ``v`` is read from ``L((q, p_half), t + dt/2)`` and ``a_new`` from
``L((q_new, p_half), t + dt)``; the unused halves of those two evaluations are dead code that XLA
removes under jit.

Design order: 2. On ``q' = p``, ``p' = -w^2 q`` one step is the linear map
``M = [[1 - x/2, dt], [-dt w^2 (1 - x/4), 1 - x/2]]`` with ``x = (dt w)^2`` and ``det M = 1``.

AD modes: forward (jvp) and reverse (``vjp_unrolled``, ``vjp_checkpointed`` through
cfdlab.time.integrate); the step is pure ``jax.numpy`` arithmetic on PyTrees.

Invariants: for a separable Hamiltonian ``H = T(p) + V(q)`` (``v = grad T``, ``a = -grad V``) the
one-step map is symplectic, ``J^T Omega J = Omega`` for its Jacobian ``J``, hence volume
preserving; it is symmetric (``Phi_{-dt} = Phi_dt^{-1}``) and time reversible under ``p -> -p``
when ``T`` is even; it conserves a modified energy exactly on the harmonic oscillator
(``p^2/2 + (1 - w^2 dt^2/4) w^2 q^2/2``) and up to exponentially small terms in general, so the
energy error stays bounded without drift (Hairer, Lubich and Wanner 2006, chapters V, VI, IX).
Coefficients are weakly typed Python floats, so float32 states stay float32; ``t`` and ``dt`` are
``ScalarLike`` and may be traced.

Limitations: the model must be separable (``dq/dt`` depends only on ``p``, ``dp/dt`` only on
``q`` and ``t``); this precondition is not checked (it is a property of the model's functions,
tested per model). The contract models have ``implicit_rhs = 0``; a non-zero ``implicit_rhs`` is
advanced explicitly and must keep the sum separable. Conditionally stable (``w dt < 2`` on the
harmonic oscillator); fixed step size (the cache is valid for the current ``q`` only, and the
symplectic and reversibility properties are lost under step-size control); ``q`` and ``p`` are
arrays or PyTrees of arrays with matching structure of ``q`` and ``dp/dt``.

References
----------
- Verlet, L., 1967, Computer "experiments" on classical fluids. I. Thermodynamical properties of
  Lennard-Jones molecules, Phys. Rev. 159, 98-103, doi:10.1103/PhysRev.159.98.
- Swope, W. C., Andersen, H. C., Berens, P. H. and Wilson, K. R., 1982, A computer simulation
  method for the calculation of equilibrium constants for the formation of physical clusters of
  molecules, J. Chem. Phys. 76, 637-649, doi:10.1063/1.442716 (velocity form).
- Hairer, E., Lubich, C. and Wanner, G., 2006, Geometric Numerical Integration, 2nd ed.,
  Springer, doi:10.1007/3-540-30666-8 (symplecticity, reversibility, modified energy).
"""

from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias

import equinox as eqx
from jaxtyping import ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, Params
from cfdlab.time._pytree import lincomb, tree_add

if TYPE_CHECKING:
    # jaxtyping.PyTree is deliberately opaque to static checkers (same pattern as core.interfaces).
    PyTree: TypeAlias = Any
else:
    from jaxtyping import PyTree

__all__ = ["VelocityVerlet", "VerletState"]


def _rhs(model: AbstractModel[Any], q: PyTree, p: PyTree, t: ScalarLike, params: Params) -> tuple[PyTree, PyTree]:
    """Return ``(dq/dt, dp/dt) = explicit_rhs((q, p), t) + implicit_rhs((q, p), t)``."""
    s = (q, p)
    dq, dp = tree_add(model.explicit_rhs(s, t, params), model.implicit_rhs(s, t, params))
    return dq, dp


class VerletState(eqx.Module):
    """Final. Stepper state of ``VelocityVerlet``: the cached acceleration.

    Attributes
    ----------
    acceleration : PyTree
        ``dp/dt`` at the current position and time (first-same-as-last cache), with the
        structure of ``p``.
    """

    acceleration: PyTree


class VelocityVerlet(AbstractTimeStepper[tuple[PyTree, PyTree], VerletState]):
    """Final. Velocity Verlet (kick-drift-kick Stormer-Verlet), order 2, symplectic.

    Notes
    -----
    State ``s = (q, p)``, with ``(v(p), a(q, t)) = explicit_rhs + implicit_rhs`` separable:

    ``p_half = p + (dt/2) a``, ``q_new = q + dt v(p_half)``, ``a_new = a(q_new, t + dt)``,
    ``p_new = p_half + (dt/2) a_new``.

    The acceleration ``a`` is carried in ``VerletState``, so one new force evaluation is needed per
    step. The map is symplectic and symmetric for separable Hamiltonian systems; on the harmonic
    oscillator it conserves ``p^2/2 + (1 - w^2 dt^2/4) w^2 q^2/2`` exactly. ``VelocityVerlet`` has
    no fields, so it has no ValueError rule.

    References
    ----------
    - Swope, W. C., Andersen, H. C., Berens, P. H. and Wilson, K. R., 1982, J. Chem. Phys. 76,
      637-649, doi:10.1063/1.442716.
    - Hairer, E., Lubich, C. and Wanner, G., 2006, Geometric Numerical Integration, 2nd ed.,
      Springer, doi:10.1007/3-540-30666-8 (sections I.1, V.1, VI.3).

    Examples
    --------
    >>> VelocityVerlet.order
    2
    """

    order: ClassVar[int] = 2

    def init(
        self, model: AbstractModel[Any], s: tuple[PyTree, PyTree], t0: ScalarLike, dt: ScalarLike, params: Params
    ) -> VerletState:
        """Return the cached acceleration ``dp/dt(q0, t0)``.

        Parameters
        ----------
        model : AbstractModel
            Separable model with state ``(q, p)``.
        s : tuple of (PyTree, PyTree)
            Initial position and momentum ``(q0, p0)``.
        t0, dt : ScalarLike
            Initial time and time step (``dt`` is unused).
        params : PyTree
            Physical parameters.

        Returns
        -------
        VerletState
            The acceleration at ``(q0, t0)``.
        """
        q, p = s
        _, a = _rhs(model, q, p, t0, params)
        return VerletState(acceleration=a)

    def step(
        self,
        model: AbstractModel[Any],
        s: tuple[PyTree, PyTree],
        ss: VerletState,
        t: ScalarLike,
        dt: ScalarLike,
        params: Params,
    ) -> tuple[tuple[PyTree, PyTree], VerletState]:
        """Advance one velocity Verlet step from ``t`` to ``t + dt``.

        Parameters
        ----------
        model : AbstractModel
            Separable model with state ``(q, p)``.
        s : tuple of (PyTree, PyTree)
            Position and momentum at ``t``.
        ss : VerletState
            Acceleration at ``(q, t)``, from ``init`` or the previous step.
        t, dt : ScalarLike
            Current time and time step (may be traced; a negative ``dt`` steps backward).
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of (tuple of (PyTree, PyTree), VerletState)
            ``(q_new, p_new)`` at ``t + dt`` and the acceleration at ``(q_new, t + dt)``.
        """
        q, p = s
        half = 0.5 * dt
        p_half = lincomb((1.0, half), (p, ss.acceleration))
        v, _ = _rhs(model, q, p_half, t + half, params)
        q_new = lincomb((1.0, dt), (q, v))
        _, a_new = _rhs(model, q_new, p_half, t + dt, params)
        p_new = lincomb((1.0, half), (p_half, a_new))
        return (q_new, p_new), VerletState(acceleration=a_new)
