"""Classical RK4 on the inexact leaves of a state, for particle states with bool and integer leaves.

Discretization: the Phase 02 classical tableau ``RK4_CLASSICAL`` (Kutta 1901), ``k_1 = L(s, t)``, ``k_2 = L(s + dt
k_1 / 2, t + dt / 2)``, ``k_3 = L(s + dt k_2 / 2, t + dt / 2)``, ``k_4 = L(s + dt k_3, t + dt)``, ``s^{n+1} = s + dt
(k_1 + 2 k_2 + 2 k_3 + k_4) / 6`` with ``L = explicit_rhs + implicit_rhs``, applied to ``f`` of
``(f, rest) = eqx.partition(s, eqx.is_inexact_array)`` only. Every stage evaluates the model at ``combine(f_stage,
rest)`` and keeps the inexact part of the tendency; ``rest`` (bool masks, overflow flags, integers) is carried
unchanged. Phase 02 ``RK4`` forms linear combinations of every leaf, which turns the ``ParticleContainer`` bool
leaves into floats and fails the ``lax.scan`` carry check (contract revision 5, step B defect 3).

Design order: 4. On a state whose leaves are all inexact the step is bitwise equal to Phase 02 ``RK4`` (same
tableau, same ``lincomb`` order).

AD modes: a composition of the model's tendencies with linear combinations; forward and reverse mode follow the
model.

Invariants: linear invariants of the semi-discrete model (``sum Gamma``, the linear impulse) are preserved exactly by
every Runge-Kutta method; quadratic ones drift at ``O(dt^4)``.

Limitations: a model that must update a bool or integer leaf has to do it outside the stepper (no flag merging).

References
----------
- Hairer, E., Norsett, S. P. and Wanner, G. (1993). Solving Ordinary Differential Equations I, 2nd ed., Springer.
  doi:10.1007/978-3-540-78862-1 (section II.1, Table 1.2).
- Butcher, J. C. (1963). Coefficients for the study of Runge-Kutta integration processes. J. Austral. Math. Soc. 3,
  185-201. doi:10.1017/S1446788700027932
"""

from typing import Any, ClassVar

import equinox as eqx
from jaxtyping import PyTree, ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, Params
from cfdlab.time._pytree import lincomb, tree_add
from cfdlab.time.tableaus import RK4_CLASSICAL

__all__ = ["FloatRK4"]


class FloatRK4(AbstractTimeStepper[PyTree, None]):
    """Final. Classical four-stage Runge-Kutta on the inexact leaves; bool and integer leaves carried unchanged.

    Notes
    -----
    Tableau ``RK4_CLASSICAL`` (Phase 02), stage ``i``: ``k_i = P(L(combine(f + dt sum_j a_ij k_j, rest), t + c_i dt))``
    with ``P`` the inexact part; ``f^{n+1} = f + dt sum_i b_i k_i``.

    References
    ----------
    - Hairer, Norsett and Wanner (1993), doi:10.1007/978-3-540-78862-1

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.testing.fixtures import LinearDecay
    >>> y1, _ = FloatRK4().step(LinearDecay(), jnp.ones(2), None, 0.0, 0.1, {"k": 1.0})
    >>> y1.shape
    (2,)
    """

    order: ClassVar[int] = 4

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None``: no stepper state.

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
        """Advance one classical RK4 step on the inexact leaves.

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
            State at ``t + dt`` (non-inexact leaves unchanged) and the empty stepper state.
        """
        f, rest = eqx.partition(s, eqx.is_inexact_array)

        def rhs(u: PyTree, t_i: ScalarLike) -> PyTree:
            st = eqx.combine(u, rest)
            k = tree_add(model.explicit_rhs(st, t_i, params), model.implicit_rhs(st, t_i, params))
            return eqx.partition(k, eqx.is_inexact_array)[0]

        tab = RK4_CLASSICAL
        ks: list[PyTree] = []
        for i, c_i in enumerate(tab.c):
            pairs = [(a_ij, ks[j]) for j, a_ij in enumerate(tab.a[i][:i]) if a_ij != 0.0]
            u = f if not pairs else lincomb((1.0, *(dt * a for a, _ in pairs)), (f, *(k for _, k in pairs)))
            t_i = t if c_i == 0.0 else t + c_i * dt
            ks.append(rhs(u, t_i))
        pairs = [(b_i, ks[i]) for i, b_i in enumerate(tab.b) if b_i != 0.0]
        f1 = lincomb((1.0, *(dt * b for b, _ in pairs)), (f, *(k for _, k in pairs)))
        return eqx.combine(f1, rest), None
