"""Limited SSP-RK3 for RKDG: the Shu-Osher SSPRK3 with the model's limiter after every stage and the result.

Discretization
    For ``ds/dt = L(s, t)`` (``L = explicit_rhs + implicit_rhs``) and the forward Euler substep
    ``F(u, t) = u + dt L(u, t)`` (Shu and Osher 1988), with ``Lim = model.limit`` (Cockburn and Shu 1989):
    ``u1 = Lim(F(s, t))``, ``u2 = Lim(3 s/4 + F(u1, t + dt)/4)``, ``s^{n+1} = Lim(s/3 + 2 F(u2, t + dt/2)/3)``.
Design order
    3 for smooth solutions where the limiter is inactive (it is then the identity and the step is SSPRK3);
    the TVB modification keeps smooth extrema unlimited (Shu 1987), so the order is not lost there.
AD modes
    Pure ``jnp`` on PyTrees: ``jvp`` and reverse mode as far as the model's ``limit`` allows (the TVB minmod
    is piecewise linear, so the limited DG rows declare ``jvp`` only; contract section 6).
Invariants
    With a mean-preserving limiter and a conservative ``L`` the conserved totals are preserved to round-off
    (each stage is a convex combination of conservative updates); with ``limit`` the identity the step equals
    ``cfdlab.time.ssp.SSPRK3``; convex weights are positive and sum to one; weakly typed coefficients, so
    float32 states stay float32. Stepper state is ``None``.
Limitations
    Fixed step size; requires a model that implements ``AbstractLimitedModel`` (TypeError otherwise); the
    limiter is applied to the stage values, not to ``s`` itself (the initial state is the caller's choice).

References
----------
- C.-W. Shu, S. Osher, Efficient implementation of essentially non-oscillatory shock-capturing schemes,
  J. Comput. Phys. 77 (1988) 439-471, doi:10.1016/0021-9991(88)90177-5.
- B. Cockburn, C.-W. Shu, TVB Runge-Kutta local projection discontinuous Galerkin finite element method for
  conservation laws II: general framework, Math. Comp. 52 (1989) 411-435, doi:10.1090/S0025-5718-1989-0983311-4.
- C.-W. Shu, TVB uniformly high-order schemes for conservation laws, Math. Comp. 49 (1987) 105-121,
  doi:10.1090/S0025-5718-1987-0890256-5.
"""

import abc
from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias

import equinox as eqx
import jax
from jaxtyping import ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, Params

if TYPE_CHECKING:
    # jaxtyping.PyTree is deliberately opaque to static checkers (same pattern as core.interfaces).
    PyTree: TypeAlias = Any
else:
    from jaxtyping import PyTree

__all__ = ["AbstractLimitedModel", "LimitedSSPRK3"]


class AbstractLimitedModel(eqx.Module):
    """Abstract mixin. A model whose states are post-processed by a limiter after every Runge-Kutta stage."""

    @abc.abstractmethod
    def limit(self, s: PyTree) -> PyTree:
        """Return the limited state.

        Parameters
        ----------
        s : PyTree
            State (a Runge-Kutta stage value).

        Returns
        -------
        PyTree
            Limited state of the same structure, shapes and dtypes.
        """


def _require_limited(model: object) -> AbstractLimitedModel:
    if not isinstance(model, AbstractLimitedModel):
        raise TypeError(f"LimitedSSPRK3 needs an AbstractLimitedModel, got {type(model).__name__}")
    return model


def _euler(model: AbstractModel[Any], u: PyTree, t: ScalarLike, dt: ScalarLike, params: Params) -> PyTree:
    """Return the forward Euler substep ``u + dt (explicit_rhs + implicit_rhs)(u, t)``."""
    ke, ki = model.explicit_rhs(u, t, params), model.implicit_rhs(u, t, params)
    return jax.tree_util.tree_map(lambda a, b, c: a + dt * (b + c), u, ke, ki)


def _combine(wa: float, a: PyTree, wb: float, b: PyTree) -> PyTree:
    return jax.tree_util.tree_map(lambda x, y: wa * x + wb * y, a, b)


class LimitedSSPRK3(AbstractTimeStepper[PyTree, None]):
    """Final. Shu-Osher SSPRK3 with ``model.limit`` applied to every stage and to the result (RKDG).

    Notes
    -----
    ``u1 = Lim(F(s, t))``, ``u2 = Lim(3 s/4 + F(u1, t + dt)/4)``, ``s^{n+1} = Lim(s/3 + 2 F(u2, t + dt/2)/3)``
    with ``F(u, t) = u + dt L(u, t)`` (Cockburn and Shu 1989). No static configuration and no ValueError rule.

    Examples
    --------
    >>> LimitedSSPRK3.order
    3
    """

    order: ClassVar[int] = 3

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None`` after checking that the model is limited.

        Parameters
        ----------
        model : AbstractModel
            Model implementing ``AbstractLimitedModel``.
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

        Raises
        ------
        TypeError
            If ``model`` is not an ``AbstractLimitedModel``.
        """
        _require_limited(model)
        return None

    def step(
        self, model: AbstractModel[Any], s: PyTree, ss: None, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, None]:
        """Advance one limited SSP-RK3 step from ``t`` to ``t + dt``.

        Parameters
        ----------
        model : AbstractModel
            Model implementing ``AbstractLimitedModel``.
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
            Limited state at ``t + dt`` and the (empty) stepper state.

        Raises
        ------
        TypeError
            If ``model`` is not an ``AbstractLimitedModel``.
        """
        lim = _require_limited(model)
        u1 = lim.limit(_euler(model, s, t, dt, params))
        u2 = lim.limit(_combine(0.75, s, 0.25, _euler(model, u1, t + dt, dt, params)))
        out = lim.limit(_combine(1.0 / 3.0, s, 2.0 / 3.0, _euler(model, u2, t + 0.5 * dt, dt, params)))
        return out, None
