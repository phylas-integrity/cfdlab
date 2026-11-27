"""Strong-stability-preserving Runge-Kutta steppers: SSP-RK2 (Heun) and SSP-RK3 in Shu-Osher form.

Discretization: one-step explicit methods for ``ds/dt = L(s, t)`` with
``L = explicit_rhs + implicit_rhs`` (both model parts are evaluated explicitly), written as
convex combinations of forward Euler steps ``F(u, t) = u + dt L(u, t)`` (Shu and Osher 1988):

- ``SSPRK2``: ``u1 = F(s, t)``, ``s^{n+1} = s/2 + F(u1, t + dt)/2``;
- ``SSPRK3``: ``u1 = F(s, t)``, ``u2 = 3 s/4 + F(u1, t + dt)/4``,
  ``s^{n+1} = s/3 + 2 F(u2, t + dt/2)/3``.

Design order: 2 (SSPRK2) and 3 (SSPRK3), each with ``s = p`` stages, so one step on
``y' = lambda y`` multiplies by the degree-``p`` Taylor polynomial of ``exp(lambda dt)``. The
equivalent Butcher forms are ``SSPRK2_TABLEAU`` and ``SSPRK3_TABLEAU`` in cfdlab.time.tableaus.

AD modes: forward (jvp) and reverse (``vjp_unrolled``, ``vjp_checkpointed`` through
cfdlab.time.integrate); the steps are pure ``jax.numpy`` arithmetic on PyTrees.

Invariants: the SSP coefficient of both methods is 1, so any convex functional (for example total
variation) that does not increase under forward Euler for ``dt <= dt_FE`` does not increase under
one step of either method for the same ``dt`` (Gottlieb, Shu and Tadmor 2001). The convex weights
are positive and sum to one. Coefficients are weakly typed Python floats, so float32 states stay
float32; ``t`` and ``dt`` are ``ScalarLike`` and may be traced. Stepper state is ``None``.

Limitations: the SSP property holds only under the forward-Euler stability restriction of the
spatial discretization (it is lost for ``dt`` above it); conditionally stable only; fixed step
size; states are arrays or PyTrees of arrays whose every leaf is a state variable.

References
----------
- Shu, C.-W. and Osher, S., 1988, Efficient implementation of essentially non-oscillatory
  shock-capturing schemes, J. Comput. Phys. 77, 439-471, doi:10.1016/0021-9991(88)90177-5.
- Gottlieb, S., Shu, C.-W. and Tadmor, E., 2001, Strong stability-preserving high-order time
  discretization methods, SIAM Rev. 43, 89-112, doi:10.1137/S003614450036757X.
- Hairer, E. and Wanner, G., 1996, Solving Ordinary Differential Equations II, 2nd ed., Springer,
  doi:10.1007/978-3-642-05221-7 (stability functions, section IV.2).
"""

from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias

from jaxtyping import ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, Params
from cfdlab.time._pytree import lincomb, tree_add

if TYPE_CHECKING:
    # jaxtyping.PyTree is deliberately opaque to static checkers (same pattern as core.interfaces).
    PyTree: TypeAlias = Any
else:
    from jaxtyping import PyTree

__all__ = ["SSPRK2", "SSPRK3"]


def _euler(model: AbstractModel[Any], u: PyTree, t: ScalarLike, dt: ScalarLike, params: Params) -> PyTree:
    """Return the forward Euler substep ``u + dt L(u, t)`` with ``L = explicit_rhs + implicit_rhs``."""
    k = tree_add(model.explicit_rhs(u, t, params), model.implicit_rhs(u, t, params))
    return lincomb((1.0, dt), (u, k))


class SSPRK2(AbstractTimeStepper[PyTree, None]):
    """Final. Two-stage, second-order SSP Runge-Kutta method (Heun) in Shu-Osher form.

    Notes
    -----
    ``u1 = s + dt L(s, t)``, ``s^{n+1} = s/2 + (u1 + dt L(u1, t + dt))/2``; SSP coefficient 1;
    stability function ``R(z) = 1 + z + z^2/2``.

    References
    ----------
    - Shu, C.-W. and Osher, S., 1988, J. Comput. Phys. 77, 439-471, doi:10.1016/0021-9991(88)90177-5.
    - Gottlieb, S., Shu, C.-W. and Tadmor, E., 2001, SIAM Rev. 43, 89-112,
      doi:10.1137/S003614450036757X.
    """

    order: ClassVar[int] = 2

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None``: SSP-RK2 keeps no stepper state.

        Parameters
        ----------
        model : AbstractModel
            Model being integrated.
        s : PyTree
            Initial state.
        t0, dt : ScalarLike
            Initial time and time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        None
            No stepper state.
        """
        return None

    def step(
        self, model: AbstractModel[Any], s: PyTree, ss: None, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, None]:
        """Advance one SSP-RK2 step from ``t`` to ``t + dt``.

        Parameters
        ----------
        model : AbstractModel
            Model being integrated.
        s : PyTree
            State at ``t``.
        ss : None
            Stepper state (unused).
        t, dt : ScalarLike
            Current time and time step (may be traced).
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of (PyTree, None)
            State at ``t + dt`` and the (empty) stepper state.
        """
        u1 = _euler(model, s, t, dt, params)
        u2 = _euler(model, u1, t + dt, dt, params)
        return lincomb((0.5, 0.5), (s, u2)), None


class SSPRK3(AbstractTimeStepper[PyTree, None]):
    """Final. Three-stage, third-order SSP Runge-Kutta method in Shu-Osher form.

    Notes
    -----
    ``u1 = s + dt L(s, t)``, ``u2 = 3 s/4 + (u1 + dt L(u1, t + dt))/4``,
    ``s^{n+1} = s/3 + 2 (u2 + dt L(u2, t + dt/2))/3``; SSP coefficient 1; stability function
    ``R(z) = 1 + z + z^2/2 + z^3/6``.

    References
    ----------
    - Shu, C.-W. and Osher, S., 1988, J. Comput. Phys. 77, 439-471, doi:10.1016/0021-9991(88)90177-5.
    - Gottlieb, S., Shu, C.-W. and Tadmor, E., 2001, SIAM Rev. 43, 89-112,
      doi:10.1137/S003614450036757X.
    """

    order: ClassVar[int] = 3

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None``: SSP-RK3 keeps no stepper state.

        Parameters
        ----------
        model : AbstractModel
            Model being integrated.
        s : PyTree
            Initial state.
        t0, dt : ScalarLike
            Initial time and time step.
        params : PyTree
            Physical parameters.

        Returns
        -------
        None
            No stepper state.
        """
        return None

    def step(
        self, model: AbstractModel[Any], s: PyTree, ss: None, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, None]:
        """Advance one SSP-RK3 step from ``t`` to ``t + dt``.

        Parameters
        ----------
        model : AbstractModel
            Model being integrated.
        s : PyTree
            State at ``t``.
        ss : None
            Stepper state (unused).
        t, dt : ScalarLike
            Current time and time step (may be traced).
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of (PyTree, None)
            State at ``t + dt`` and the (empty) stepper state.
        """
        u1 = _euler(model, s, t, dt, params)
        u2 = lincomb((0.75, 0.25), (s, _euler(model, u1, t + dt, dt, params)))
        u3 = _euler(model, u2, t + 0.5 * dt, dt, params)
        return lincomb((1.0 / 3.0, 2.0 / 3.0), (s, u3)), None
