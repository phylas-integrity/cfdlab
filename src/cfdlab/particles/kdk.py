"""Predictor kick-drift-kick time stepper for particle models (velocity Verlet with a velocity predictor).

Discretization: the model state ``s`` is split by the model into positions ``x``, velocities ``v``
and auxiliary fields ``aux`` (SPH density, vortex core size), ``(x, v, aux) = split_state(s)``.
With ``a_n`` cached from the previous step (first same as last), one step from ``t`` to ``t + dt``
is

``v_half = v_n + (dt/2) a_n``, ``x_{n+1} = x_n + dt v_half``, predictor ``v* = v_n + dt a_n``,
``(_, a_{n+1}, r) = split_state(L(merge_state(x_{n+1}, v*, aux_n), t + dt))``,
``aux_{n+1} = aux_n + dt r``, ``v_{n+1} = v_half + (dt/2) a_{n+1}``,

where ``L = explicit_rhs + implicit_rhs`` (both parts evaluated explicitly, as Phase 02
``VelocityVerlet`` does). One right-hand-side evaluation per step. The position component of ``L``
is not used: the drift moves particles with ``v_half`` (``dx/dt = v``). The predicted velocity
follows the modified velocity Verlet of Groot and Warren 1997 with ``lambda = 1``.

Design order: 2 for ``x`` and ``v``. For forces that depend on positions (and time) only the step
is velocity Verlet (Swope, Andersen, Berens and Wilson 1982), operation for operation. With
velocity-dependent forces (artificial viscosity, drag, friction) ``v* - v(t + dt) = O(dt^2)``, so the
force error is ``O(dt^2)`` per evaluation, the local error ``O(dt^3)`` and the global error still
``O(dt^2)``. The auxiliary update is a forward step at the new state, first order.

AD modes: forward (jvp) and reverse (``vjp_unrolled``, ``vjp_checkpointed`` through
cfdlab.time.integrate): pure ``jax.numpy`` arithmetic on PyTrees; differentiability is that of the
model.

Invariants: for position-only forces derived from a separable Hamiltonian the map is symplectic and
time reversible (Hairer, Lubich and Wanner 2006). Kicks of central pairwise forces (``F_ij``
parallel to ``x_ij``, also when the magnitude depends on ``v``) leave ``L = sum m x x v``
unchanged, and the drift adds ``dt v_half x v_half = 0``, so angular momentum is conserved to
round-off; antisymmetric pair forces conserve linear momentum to round-off. Coefficients are weakly
typed Python floats, so float32 states stay float32; ``t`` and ``dt`` are ``ScalarLike`` and may be
traced.

Limitations: the model must implement the ``KDKModel`` protocol (``split_state``, ``merge_state``),
otherwise ``TypeError``; a model with sticky bool flags (such as ``nl_overflow``) also defines
``merge_flags(s, tendency)``, called at the end of every step (contract revision 5);
``v`` and ``dv/dt`` share one PyTree structure, as do ``aux`` and its rate.
Fixed step size (the cache belongs to the current state). With velocity-dependent forces the method
is neither symplectic nor reversible. Phase 02 ``VelocityVerlet`` is not reused because it requires
a separable model.

References
----------
- Verlet, L., 1967, Computer "experiments" on classical fluids. I. Thermodynamical properties of
  Lennard-Jones molecules, Phys. Rev. 159, 98-103, doi:10.1103/PhysRev.159.98.
- Swope, W. C., Andersen, H. C., Berens, P. H. and Wilson, K. R., 1982, A computer simulation
  method for the calculation of equilibrium constants for the formation of physical clusters of
  molecules, J. Chem. Phys. 76, 637-649, doi:10.1063/1.442716 (velocity form).
- Groot, R. D. and Warren, P. B., 1997, Dissipative particle dynamics: Bridging the gap between
  atomistic and mesoscopic simulation, J. Chem. Phys. 107, 4423-4435, doi:10.1063/1.474784
  (velocity predictor for velocity-dependent forces).
- Hairer, E., Lubich, C. and Wanner, G., 2006, Geometric Numerical Integration, 2nd ed.,
  Springer, doi:10.1007/3-540-30666-8 (symplecticity, reversibility).
"""

from typing import TYPE_CHECKING, Any, ClassVar, Protocol, TypeAlias, runtime_checkable

import equinox as eqx
from jaxtyping import ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, Params
from cfdlab.time._pytree import lincomb, tree_add

if TYPE_CHECKING:
    # jaxtyping.PyTree is deliberately opaque to static checkers (same pattern as core.interfaces).
    PyTree: TypeAlias = Any
else:
    from jaxtyping import PyTree

__all__ = ["KDKModel", "KDKState", "PredictorKDK"]


@runtime_checkable
class KDKModel(Protocol):
    """Structural protocol of models advanced by ``PredictorKDK``.

    A model implements ``split_state(s) -> (x, v, aux)`` and
    ``merge_state(x, v, aux, like) -> s`` (``like`` supplies every other leaf of the state, such
    as masses). ``split_state`` is also applied to right-hand-side tendencies, giving
    ``(dx/dt, dv/dt, daux/dt)``.
    """

    def split_state(self, s: PyTree) -> tuple[PyTree, PyTree, PyTree]:
        """Return the positions, velocities and auxiliary fields of ``s``."""
        ...

    def merge_state(self, x: PyTree, v: PyTree, aux: PyTree, like: PyTree) -> PyTree:
        """Return the state ``like`` with positions, velocities and auxiliary fields replaced."""
        ...

    # Optional member (not part of the runtime isinstance check, so flag-free models still match):
    # ``merge_flags(s, tendency) -> s`` ORs the tendency's bool flag leaves into ``s``.


class KDKState(eqx.Module):
    """Final. Stepper state of ``PredictorKDK``: the cached acceleration.

    Attributes
    ----------
    acceleration : PyTree
        ``dv/dt`` at the current state and time (first same as last), with the structure of ``v``.
    """

    acceleration: PyTree


def _check_model(model: object) -> None:
    if not isinstance(model, KDKModel):
        raise TypeError(f"PredictorKDK needs a KDKModel (split_state and merge_state); got {type(model).__name__}")


def _tendency(model: AbstractModel[Any], s: PyTree, t: ScalarLike, params: Params) -> PyTree:
    """Return ``explicit_rhs(s, t) + implicit_rhs(s, t)``."""
    return tree_add(model.explicit_rhs(s, t, params), model.implicit_rhs(s, t, params))


def _rhs(model: AbstractModel[Any], s: PyTree, t: ScalarLike, params: Params) -> tuple[PyTree, PyTree, PyTree]:
    """Return ``split_state(explicit_rhs(s, t) + implicit_rhs(s, t))``."""
    kdk: Any = model  # KDKModel checked by the caller (structural protocol)
    return kdk.split_state(_tendency(model, s, t, params))


class PredictorKDK(AbstractTimeStepper[PyTree, KDKState]):
    """Final. Predictor kick-drift-kick, order 2 (conservative forces; also velocity-dependent ones).

    Notes
    -----
    With ``(x, v, aux) = split_state(s)`` and ``a_n`` cached:

    ``v_half = v_n + (dt/2) a_n``, ``x_{n+1} = x_n + dt v_half``, ``v* = v_n + dt a_n``,
    ``(_, a_{n+1}, r) = split_state(L(merge_state(x_{n+1}, v*, aux_n, s), t + dt))``,
    ``aux_{n+1} = aux_n + dt r``, ``v_{n+1} = v_half + (dt/2) a_{n+1}``,

    with ``L = explicit_rhs + implicit_rhs``. For position-only forces this is velocity Verlet.
    Sticky flags (contract revision 5): the step ends with ``model.merge_flags(s_{n+1}, L(...))``,
    which ORs the tendency's bool flag leaves (such as ``nl_overflow``) into the new state; a model
    without bool flag leaves may omit ``merge_flags`` and the state is returned unchanged.
    ``PredictorKDK`` has no fields, so it has no ValueError rule; a model that is not a
    ``KDKModel`` raises ``TypeError``.

    References
    ----------
    - Swope, W. C., Andersen, H. C., Berens, P. H. and Wilson, K. R., 1982, J. Chem. Phys. 76,
      637-649, doi:10.1063/1.442716.
    - Groot, R. D. and Warren, P. B., 1997, J. Chem. Phys. 107, 4423-4435, doi:10.1063/1.474784.

    Examples
    --------
    >>> PredictorKDK.order
    2
    """

    order: ClassVar[int] = 2

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> KDKState:
        """Return the cached acceleration ``dv/dt(s0, t0)``.

        Parameters
        ----------
        model : AbstractModel
            Model implementing the ``KDKModel`` protocol.
        s : PyTree
            Initial state.
        t0, dt : ScalarLike
            Initial time and time step (``dt`` is unused).
        params : PyTree
            Physical parameters.

        Returns
        -------
        KDKState
            The acceleration at ``(s0, t0)``.

        Raises
        ------
        TypeError
            If ``model`` is not a ``KDKModel``.
        """
        _check_model(model)
        _, a, _ = _rhs(model, s, t0, params)
        return KDKState(acceleration=a)

    def step(
        self, model: AbstractModel[Any], s: PyTree, ss: KDKState, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, KDKState]:
        """Advance one predictor kick-drift-kick step from ``t`` to ``t + dt``.

        Parameters
        ----------
        model : AbstractModel
            Model implementing the ``KDKModel`` protocol.
        s : PyTree
            State at ``t``.
        ss : KDKState
            Acceleration at ``(s, t)``, from ``init`` or the previous step.
        t, dt : ScalarLike
            Current time and time step (may be traced).
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of (PyTree, KDKState)
            The state at ``t + dt`` and the acceleration there.

        Raises
        ------
        TypeError
            If ``model`` is not a ``KDKModel``.
        """
        _check_model(model)
        kdk: Any = model
        x, v, aux = kdk.split_state(s)
        a = ss.acceleration
        half = 0.5 * dt
        v_half = lincomb((1.0, half), (v, a))
        x_new = lincomb((1.0, dt), (x, v_half))
        v_star = lincomb((1.0, dt), (v, a))
        tend = _tendency(model, kdk.merge_state(x_new, v_star, aux, s), t + dt, params)
        _, a_new, r = kdk.split_state(tend)
        aux_new = lincomb((1.0, dt), (aux, r))
        v_new = lincomb((1.0, half), (v_half, a_new))
        s_new = kdk.merge_state(x_new, v_new, aux_new, s)
        merge_flags = getattr(model, "merge_flags", None)
        if merge_flags is not None:  # static Python check on the model type, not on traced values
            s_new = merge_flags(s_new, tend)
        return s_new, KDKState(acceleration=a_new)
