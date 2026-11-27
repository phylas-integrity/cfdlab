"""Explicit Runge-Kutta time steppers: forward Euler, RK2 (explicit midpoint), RK4, Williamson RK3.

Discretization: one-step explicit Runge-Kutta methods for ``ds/dt = L(s, t)`` with
``L = explicit_rhs + implicit_rhs`` (both model parts are evaluated explicitly). ``ForwardEuler``,
``RK2`` and ``RK4`` evaluate stage ``i`` at ``t + c_i dt`` from their Butcher tableaus in
cfdlab.time.tableaus (``RK4`` at ``t, t + dt/2, t + dt/2, t + dt``); ``LowStorageRK3`` uses
Williamson's 2N-storage recursion ``q_i = A_i q_{i-1} + dt L(u_{i-1}, t + c_i dt)``,
``u_i = u_{i-1} + B_i q_i`` with ``A = (0, -5/9, -153/128)``, ``B = (1/3, 15/16, 8/15)`` and
``c = (0, 1/3, 3/4)``, not its Butcher form.

Design order: 1 (ForwardEuler), 2 (RK2), 4 (RK4), 3 (LowStorageRK3), each with ``s = p`` stages,
so one step on ``y' = lambda y`` multiplies by the degree-``p`` Taylor polynomial of
``exp(lambda dt)``.

AD modes: forward (jvp) and reverse (``vjp_unrolled``, ``vjp_checkpointed`` through
cfdlab.time.integrate); the steps are pure ``jax.numpy`` arithmetic on PyTrees.

Invariants: none claimed beyond consistency (no SSP, symplectic or stability property).
Coefficients are weakly typed Python floats, so float32 states stay float32; ``t`` and ``dt``
are ``ScalarLike`` and may be traced. Stepper state is ``None`` (no history).

Limitations: conditionally stable only (no part of the stiff term is treated implicitly);
fixed step size; states are arrays or PyTrees of arrays whose every leaf is a state variable.

References
----------
- Kutta, W., 1901, Beitrag zur naeherungsweisen Integration totaler Differentialgleichungen,
  Z. Math. Phys. 46, 435-453 (classical RK4; no DOI).
- Butcher, J. C., 1963, Coefficients for the study of Runge-Kutta integration processes,
  J. Austral. Math. Soc. 3, 185-201, doi:10.1017/S1446788700027932 (Butcher tableau form).
- Hairer, E., Norsett, S. P. and Wanner, G., 1993, Solving Ordinary Differential Equations I,
  2nd ed., Springer, doi:10.1007/978-3-540-78862-1 (explicit Runge-Kutta methods, section II.1).
- Hairer, E. and Wanner, G., 1996, Solving Ordinary Differential Equations II, 2nd ed., Springer,
  doi:10.1007/978-3-642-05221-7 (stability functions, section IV.2).
- Williamson, J. H., 1980, Low-storage Runge-Kutta schemes, J. Comput. Phys. 35, 48-56,
  doi:10.1016/0021-9991(80)90033-9 (2N-storage RK3).
"""

from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias

from jaxtyping import ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, Params
from cfdlab.time._pytree import lincomb, tree_add
from cfdlab.time.tableaus import (
    FORWARD_EULER,
    RK2_MIDPOINT,
    RK4_CLASSICAL,
    WILLIAMSON_LSRK3,
    WILLIAMSON_LSRK3_A,
    WILLIAMSON_LSRK3_B,
    ButcherTableau,
)

if TYPE_CHECKING:
    # jaxtyping.PyTree is deliberately opaque to static checkers (same pattern as core.interfaces).
    PyTree: TypeAlias = Any
else:
    from jaxtyping import PyTree

__all__ = ["RK2", "RK4", "ForwardEuler", "LowStorageRK3"]


def _rhs(model: AbstractModel[Any], s: PyTree, t: ScalarLike, params: Params) -> PyTree:
    """Return ``L(s, t) = explicit_rhs(s, t) + implicit_rhs(s, t)``."""
    return tree_add(model.explicit_rhs(s, t, params), model.implicit_rhs(s, t, params))


def _explicit_rk_step(
    tab: ButcherTableau, model: AbstractModel[Any], s: PyTree, t: ScalarLike, dt: ScalarLike, params: Params
) -> PyTree:
    """Return one explicit Runge-Kutta step ``s + dt sum_i b_i k_i`` of the tableau ``tab``.

    Stage ``i`` is ``k_i = L(s + dt sum_{j<i} a_ij k_j, t + c_i dt)``. Coefficients that are exactly
    zero in the (static) tableau are skipped, which reproduces the native form of each method.
    """
    ks: list[PyTree] = []
    for i, c_i in enumerate(tab.c):
        pairs = [(a_ij, ks[j]) for j, a_ij in enumerate(tab.a[i][:i]) if a_ij != 0.0]
        u = s if not pairs else lincomb((1.0, *(dt * a for a, _ in pairs)), (s, *(k for _, k in pairs)))
        t_i = t if c_i == 0.0 else t + c_i * dt
        ks.append(_rhs(model, u, t_i, params))
    pairs = [(b_i, ks[i]) for i, b_i in enumerate(tab.b) if b_i != 0.0]
    return lincomb((1.0, *(dt * b for b, _ in pairs)), (s, *(k for _, k in pairs)))


class ForwardEuler(AbstractTimeStepper[PyTree, None]):
    """Final. Forward Euler, ``s^{n+1} = s^n + dt L(s^n, t)``, order 1.

    Notes
    -----
    One stage (tableau ``FORWARD_EULER``); stability function ``R(z) = 1 + z``. Both model parts
    are evaluated explicitly, ``L = explicit_rhs + implicit_rhs``.

    References
    ----------
    - Hairer, E., Norsett, S. P. and Wanner, G., 1993, Solving Ordinary Differential Equations I,
      2nd ed., Springer, doi:10.1007/978-3-540-78862-1 (section I.7).
    """

    order: ClassVar[int] = 1

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None``: forward Euler keeps no stepper state.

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
        """Advance one forward Euler step from ``t`` to ``t + dt``.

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
        return _explicit_rk_step(FORWARD_EULER, model, s, t, dt, params), None


class RK2(AbstractTimeStepper[PyTree, None]):
    """Final. Explicit midpoint rule, order 2.

    Notes
    -----
    ``k_1 = L(s, t)``, ``k_2 = L(s + dt k_1 / 2, t + dt/2)``, ``s^{n+1} = s + dt k_2`` (tableau
    ``RK2_MIDPOINT``); stability function ``R(z) = 1 + z + z^2/2``.

    References
    ----------
    - Hairer, E., Norsett, S. P. and Wanner, G., 1993, Solving Ordinary Differential Equations I,
      2nd ed., Springer, doi:10.1007/978-3-540-78862-1 (section II.1).
    """

    order: ClassVar[int] = 2

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None``: the midpoint rule keeps no stepper state.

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
        """Advance one explicit midpoint step from ``t`` to ``t + dt``.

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
        return _explicit_rk_step(RK2_MIDPOINT, model, s, t, dt, params), None


class RK4(AbstractTimeStepper[PyTree, None]):
    """Final. Classical four-stage Runge-Kutta method (Kutta 1901), order 4.

    Notes
    -----
    ``k_1 = L(s, t)``, ``k_2 = L(s + dt k_1/2, t + dt/2)``, ``k_3 = L(s + dt k_2/2, t + dt/2)``,
    ``k_4 = L(s + dt k_3, t + dt)``, ``s^{n+1} = s + dt (k_1 + 2 k_2 + 2 k_3 + k_4)/6`` (tableau
    ``RK4_CLASSICAL``); stability function ``R(z) = sum_{k<=4} z^k / k!``. Distinct from the
    Phase 0 fixture cfdlab.testing.fixtures.RK4, which evaluates ``explicit_rhs`` only.

    References
    ----------
    - Kutta, W., 1901, Z. Math. Phys. 46, 435-453 (no DOI).
    - Hairer, E., Norsett, S. P. and Wanner, G., 1993, Solving Ordinary Differential Equations I,
      2nd ed., Springer, doi:10.1007/978-3-540-78862-1 (section II.1, Table 1.2).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.testing.fixtures import LinearDecay
    >>> y1, _ = RK4().step(LinearDecay(), jnp.ones(2), None, 0.0, 0.1, {"k": 1.0})
    >>> y1.shape
    (2,)
    """

    order: ClassVar[int] = 4

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None``: RK4 keeps no stepper state.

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
        """Advance one classical RK4 step from ``t`` to ``t + dt``.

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
        return _explicit_rk_step(RK4_CLASSICAL, model, s, t, dt, params), None


class LowStorageRK3(AbstractTimeStepper[PyTree, None]):
    """Final. Williamson (1980) three-stage, third-order 2N-storage Runge-Kutta method.

    Notes
    -----
    With ``u_0 = s`` and, for ``i = 1, 2, 3``,

    ``q_i = A_i q_{i-1} + dt L(u_{i-1}, t + c_i dt)``, ``u_i = u_{i-1} + B_i q_i``,

    ``A = (0, -5/9, -153/128)``, ``B = (1/3, 15/16, 8/15)``, ``c = (0, 1/3, 3/4)`` and
    ``s^{n+1} = u_3``. Only two registers (``u`` and ``q``) are live. The equivalent Butcher form
    is ``WILLIAMSON_LSRK3`` (``b = (1/6, 3/10, 8/15)``); stability function
    ``R(z) = sum_{k<=3} z^k / k!``. Since ``A_1 = 0`` the first register is ``q_1 = dt L(s, t)``.

    References
    ----------
    - Williamson, J. H., 1980, Low-storage Runge-Kutta schemes, J. Comput. Phys. 35, 48-56,
      doi:10.1016/0021-9991(80)90033-9.
    """

    order: ClassVar[int] = 3

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None``: the registers live only inside one step.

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
        """Advance one Williamson 2N step from ``t`` to ``t + dt``.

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
        u = s
        q: PyTree = None
        for a_i, b_i, c_i in zip(WILLIAMSON_LSRK3_A, WILLIAMSON_LSRK3_B, WILLIAMSON_LSRK3.c, strict=True):
            t_i = t if c_i == 0.0 else t + c_i * dt
            k = _rhs(model, u, t_i, params)
            q = lincomb((dt,), (k,)) if a_i == 0.0 else lincomb((a_i, dt), (q, k))
            u = lincomb((1.0, b_i), (u, q))
        return u, None
