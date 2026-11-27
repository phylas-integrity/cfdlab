# why: jax.numpy signatures are partially Unknown to pyright (docs/decisions/tooling.md)
# pyright: reportUnknownMemberType=false
"""Implicit time steppers: backward Euler (BDF1), Crank-Nicolson, SDIRK2, SDIRK3 and BDF2.

Discretization: ``ds/dt = F(s, t)`` with ``F = explicit_rhs + implicit_rhs``, the sum treated
implicitly. The one-step methods are diagonally implicit Runge-Kutta methods with the tableaus of
cfdlab.time.tableaus. Stage ``i`` forms ``base_i = s + dt sum_{j<i} a_ij k_j`` and solves

    z_i - base_i - a_ii dt F(z_i, t + c_i dt) = 0

through cfdlab.time._dirk.solve_stage with the injected ``AbstractNonlinearSolver`` (initial guess
``base_i``); the stage derivative is ``k_i = (z_i - base_i)/(a_ii dt)``, never a re-evaluation of the
stiff ``F`` (design section 11, finding 3). A stage with ``a_ii = 0`` (the first stage of
Crank-Nicolson) is explicit, ``k_1 = F(s, t)``. Backward Euler is ``a = ((1,))``, Crank-Nicolson the
ESDIRK ``a = ((0, 0), (1/2, 1/2))``, SDIRK2 and SDIRK3 Alexander's L-stable methods with
``gamma = 1 - 1/sqrt(2)`` and ``gamma = 0.43586652150845899942``. All four tableaus are stiffly
accurate (last row of ``a`` equal to ``b``), so the step returns the last stage ``z_s``, equal in
exact arithmetic to ``s + dt sum_i b_i k_i`` but without the cancellation of that sum, whose terms
are ``O(|z|)`` larger than the result on a stiff stage (``|R(z)| << 1``). BDF2 solves

    z - c1 s_n - c2 s_{n-1} - beta dt F(z, t + dt) = 0,

``(c1, c2, beta) = (4/3, -1/3, 2/3)`` once started and ``(1, 0, 1)`` (one BDF1 step) on the first
step, selected with ``jnp.where`` on the scalars: one solve per step and no ``lax.cond``.

Design order: 1 (BackwardEuler), 2 (CrankNicolson, SDIRK2, BDF2), 3 (SDIRK3). The BDF1 start of BDF2
contributes ``O(dt^2)`` globally. Stability functions: ``1/(1 - z)``, ``(1 + z/2)/(1 - z/2)``,
``(1 + (1 - 2g) z)/(1 - g z)^2``, ``(1 + (1 - 3g) z + (1/2 - 3g + 3g^2) z^2)/(1 - g z)^3``.

AD modes: forward (jvp) and reverse (``vjp_unrolled``, ``vjp_checkpointed`` through
cfdlab.time.integrate), each stage solve differentiated by the injected solver (optimistix
``ImplicitAdjoint`` for ``NewtonSolver``, the linear solve for ``OneStepNewton``).

Invariants (claimed, gated by P02-C02): A- and L-stability of BackwardEuler, SDIRK2, SDIRK3 and BDF2
(BDF2 is A-stable and its roots vanish as ``|z| -> inf``); A-stability without L-stability of
CrankNicolson (``|R(-inf)| = 1``). Coefficients are weakly typed Python floats, so float32 states stay
float32; ``t`` and ``dt`` are ``ScalarLike`` and may be traced.

Limitations: fixed step size (BDF2's coefficients assume a constant ``dt``; its state is valid only for
the ``dt`` it was built with); the accuracy of each stage is that of the injected solver. On stiff
stages ``NewtonSolver`` cannot meet its Cauchy test (design section 5.1); use ``OneStepNewton``
there, which is exact for affine stages. States are arrays or PyTrees of arrays whose every leaf is a
state variable.

References
----------
- Crank, J. and Nicolson, P., 1947, A practical method for numerical evaluation of solutions of
  partial differential equations of the heat-conduction type, Math. Proc. Cambridge Philos. Soc.
  43(1), 50-67, doi:10.1017/S0305004100023197.
- Alexander, R., 1977, Diagonally implicit Runge-Kutta methods for stiff O.D.E.'s, SIAM J. Numer.
  Anal. 14, 1006-1021, doi:10.1137/0714068 (SDIRK2 and SDIRK3).
- Hairer, E. and Wanner, G., 1996, Solving Ordinary Differential Equations II, 2nd ed., Springer,
  doi:10.1007/978-3-642-05221-7 (stability functions section IV.3, SDIRK section IV.6, BDF
  section V.1).
"""

from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractNonlinearSolver, AbstractTimeStepper, Params
from cfdlab.time._dirk import solve_stage
from cfdlab.time._pytree import lincomb, tree_add
from cfdlab.time.tableaus import CRANK_NICOLSON, SDIRK2_ALEXANDER, SDIRK3_ALEXANDER, ButcherTableau

if TYPE_CHECKING:
    # jaxtyping.PyTree is deliberately opaque to static checkers (same pattern as core.interfaces).
    PyTree: TypeAlias = Any
else:
    from jaxtyping import PyTree

__all__ = ["BDF2", "SDIRK2", "SDIRK3", "BDF2State", "BackwardEuler", "CrankNicolson"]


def _rhs(model: AbstractModel[Any], s: PyTree, t: ScalarLike, params: Params) -> PyTree:
    """Return ``F(s, t) = explicit_rhs(s, t) + implicit_rhs(s, t)``."""
    return tree_add(model.explicit_rhs(s, t, params), model.implicit_rhs(s, t, params))


def _dirk_step(
    tab: ButcherTableau,
    solver: AbstractNonlinearSolver,
    model: AbstractModel[Any],
    s: PyTree,
    t: ScalarLike,
    dt: ScalarLike,
    params: Params,
) -> PyTree:
    """Return one diagonally implicit Runge-Kutta step of the tableau ``tab``.

    Stage ``i``: ``base_i = s + dt sum_{j<i} a_ij k_j``; if ``a_ii != 0`` then
    ``(z_i, k_i) = solve_stage(..., base_i, t + c_i dt, a_ii dt, ..., "full")``, else ``z_i = base_i`` and
    ``k_i = F(z_i, t + c_i dt)``. A stiffly accurate tableau returns ``z_s``; otherwise the step is
    ``s + dt sum_i b_i k_i``. Coefficients that are exactly zero in the (static) tableau are skipped.
    """
    ks: list[PyTree] = []
    z: PyTree = s
    for i, c_i in enumerate(tab.c):
        pairs = [(a_ij, ks[j]) for j, a_ij in enumerate(tab.a[i][:i]) if a_ij != 0.0]
        base = s if not pairs else lincomb((1.0, *(dt * a for a, _ in pairs)), (s, *(k for _, k in pairs)))
        t_i = t if c_i == 0.0 else t + c_i * dt
        a_ii = tab.a[i][i]
        if a_ii == 0.0:
            z = base
            k = _rhs(model, z, t_i, params)
        else:
            z, k = solve_stage(solver, model, base, t_i, a_ii * dt, params, "full")
        ks.append(k)
    if tab.a[-1] == tab.b:
        return z
    pairs = [(b_i, ks[i]) for i, b_i in enumerate(tab.b) if b_i != 0.0]
    return lincomb((1.0, *(dt * b for b, _ in pairs)), (s, *(k for _, k in pairs)))


_BACKWARD_EULER = ButcherTableau(a=((1.0,),), b=(1.0,), c=(1.0,), order=1)
"""Backward Euler as a one-stage DIRK tableau (private; exact coefficients)."""


class BackwardEuler(AbstractTimeStepper[PyTree, None]):
    """Final. Backward Euler (BDF1), ``s^{n+1} = s^n + dt F(s^{n+1}, t + dt)``, order 1.

    Parameters
    ----------
    solver : AbstractNonlinearSolver
        Injected solver of the stage equation ``z - s - dt F(z, t + dt) = 0``.

    Notes
    -----
    One implicit stage, tableau ``a = ((1,))``, ``b = (1,)``, ``c = (1,)``; stability function
    ``R(z) = 1/(1 - z)``, A- and L-stable. No ``ValueError`` rule applies (design section 2.2).

    References
    ----------
    - Hairer, E. and Wanner, G., 1996, Solving Ordinary Differential Equations II, 2nd ed.,
      Springer, doi:10.1007/978-3-642-05221-7 (sections IV.3 and V.1).
    """

    order: ClassVar[int] = 1
    solver: AbstractNonlinearSolver

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None``: this one-step method keeps no stepper state.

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
        """Advance one backward Euler step from ``t`` to ``t + dt``.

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
        return _dirk_step(_BACKWARD_EULER, self.solver, model, s, t, dt, params), None


class CrankNicolson(AbstractTimeStepper[PyTree, None]):
    """Final. Crank-Nicolson (trapezoidal rule), ``s^{n+1} = s^n + dt/2 (F(s^n, t) + F(s^{n+1}, t + dt))``, order 2.

    Parameters
    ----------
    solver : AbstractNonlinearSolver
        Injected solver of the stage equation ``z - base - dt/2 F(z, t + dt) = 0``.

    Notes
    -----
    The ESDIRK ``a = ((0, 0), (1/2, 1/2))``, ``b = (1/2, 1/2)``, ``c = (0, 1)``: ``k_1 = F(s, t)`` is
    the only explicit evaluation, ``base = s + dt/2 k_1``, then one implicit stage at ``t + dt``.
    Stiffly accurate, so the step returns the stage value. ``SState = None`` (no FSAL cache).
    Stability function ``R(z) = (1 + z/2)/(1 - z/2)``: A-stable, not L-stable (``|R(-inf)| = 1``).
    No ``ValueError`` rule applies (design section 2.2).

    References
    ----------
    - Crank, J. and Nicolson, P., 1947, Math. Proc. Cambridge Philos. Soc. 43(1), 50-67,
      doi:10.1017/S0305004100023197.
    """

    order: ClassVar[int] = 2
    solver: AbstractNonlinearSolver

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None``: this one-step method keeps no stepper state.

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
        """Advance one Crank-Nicolson step from ``t`` to ``t + dt``.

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
        return _dirk_step(CRANK_NICOLSON, self.solver, model, s, t, dt, params), None


class SDIRK2(AbstractTimeStepper[PyTree, None]):
    """Final. Alexander's two-stage L-stable SDIRK, ``gamma = 1 - 1/sqrt(2)``, order 2.

    Parameters
    ----------
    solver : AbstractNonlinearSolver
        Injected solver of the stage equations ``z_i - base_i - gamma dt F(z_i, t + c_i dt) = 0``.

    Notes
    -----
    Tableau ``a = ((g, 0), (1 - g, g))``, ``b = (1 - g, g)``, ``c = (g, 1)``; stiffly accurate.
    Stability function ``R(z) = (1 + (1 - 2g) z)/(1 - g z)^2``, A- and L-stable. Stage derivatives
    ``k_i = (z_i - base_i)/(g dt)``. No ``ValueError`` rule applies (design section 2.2).

    References
    ----------
    - Alexander, R., 1977, SIAM J. Numer. Anal. 14, 1006-1021, doi:10.1137/0714068.
    """

    order: ClassVar[int] = 2
    solver: AbstractNonlinearSolver

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None``: this one-step method keeps no stepper state.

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
        """Advance one SDIRK2 step from ``t`` to ``t + dt``.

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
        return _dirk_step(SDIRK2_ALEXANDER, self.solver, model, s, t, dt, params), None


class SDIRK3(AbstractTimeStepper[PyTree, None]):
    """Final. Alexander's three-stage L-stable SDIRK, ``gamma = 0.43586652150845899942``, order 3.

    Parameters
    ----------
    solver : AbstractNonlinearSolver
        Injected solver of the stage equations ``z_i - base_i - gamma dt F(z_i, t + c_i dt) = 0``.

    Notes
    -----
    ``gamma`` is the root of ``x^3 - 3x^2 + 3x/2 - 1/6`` in ``(1/6, 1/2)``; ``c = (g, (1 + g)/2, 1)``,
    ``a21 = (1 - g)/2``, ``a31 = b1 = -(6g^2 - 16g + 1)/4``, ``a32 = b2 = (6g^2 - 20g + 5)/4``,
    ``a33 = b3 = g`` (stiffly accurate). Stability function
    ``R(z) = (1 + (1 - 3g) z + (1/2 - 3g + 3g^2) z^2)/(1 - g z)^3``, A- and L-stable. No ``ValueError``
    rule applies (design section 2.2).

    References
    ----------
    - Alexander, R., 1977, SIAM J. Numer. Anal. 14, 1006-1021, doi:10.1137/0714068.
    """

    order: ClassVar[int] = 3
    solver: AbstractNonlinearSolver

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None``: this one-step method keeps no stepper state.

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
        """Advance one SDIRK3 step from ``t`` to ``t + dt``.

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
        return _dirk_step(SDIRK3_ALEXANDER, self.solver, model, s, t, dt, params), None


class BDF2State(eqx.Module):
    """Final. Stepper state of ``BDF2``.

    Parameters
    ----------
    previous : PyTree
        ``s_{n-1}``, the state one step back (equal to ``s_0`` before the first step).
    started : Array of shape (), bool
        False before the first step; the first step is one BDF1 step.
    """

    previous: PyTree
    started: Bool[Array, ""]


class BDF2(AbstractTimeStepper[PyTree, BDF2State]):
    """Final. Two-step backward differentiation formula, order 2, started by one BDF1 step.

    Parameters
    ----------
    solver : AbstractNonlinearSolver
        Injected solver of ``z - c1 s_n - c2 s_{n-1} - beta dt F(z, t + dt) = 0``.

    Notes
    -----
    ``3/2 s_{n+1} - 2 s_n + 1/2 s_{n-1} = dt F(s_{n+1}, t_{n+1})``, i.e.
    ``(c1, c2, beta) = (4/3, -1/3, 2/3)``; on the first step ``(1, 0, 1)`` (backward Euler), selected
    by ``jnp.where(ss.started, ...)`` on the scalars, so every step is one stage solve with no
    ``lax.cond``. The BDF1 start has local error ``O(dt^2)``, which keeps global order 2. On
    ``y' = lambda y`` the started step map has roots of ``(3/2 - z) r^2 - 2 r + 1/2 = 0``; BDF2 is
    A-stable and the roots vanish as ``z -> -inf``. Fixed ``dt`` only. No ``ValueError`` rule applies
    (design section 2.2).

    References
    ----------
    - Hairer, E. and Wanner, G., 1996, Solving Ordinary Differential Equations II, 2nd ed.,
      Springer, doi:10.1007/978-3-642-05221-7 (section V.1).
    """

    order: ClassVar[int] = 2
    solver: AbstractNonlinearSolver

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> BDF2State:
        """Return the initial BDF2 state, ``previous = s`` and ``started = False``.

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
        BDF2State
            ``BDF2State(previous=s, started=False)``.
        """
        return BDF2State(previous=s, started=jnp.asarray(False))

    def step(
        self, model: AbstractModel[Any], s: PyTree, ss: BDF2State, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, BDF2State]:
        """Advance one BDF2 step (one BDF1 step if not yet started) from ``t`` to ``t + dt``.

        Parameters
        ----------
        model : AbstractModel
            Model being integrated.
        s : PyTree
            State ``s_n`` at ``t``.
        ss : BDF2State
            Stepper state holding ``s_{n-1}`` and the start flag.
        t, dt : ScalarLike
            Current time and the fixed time step (may be traced).
        params : PyTree
            Physical parameters.

        Returns
        -------
        tuple of (PyTree, BDF2State)
            ``s_{n+1}`` and ``BDF2State(previous=s_n, started=True)``.
        """
        c1 = jnp.where(ss.started, 4.0 / 3.0, 1.0)
        c2 = jnp.where(ss.started, -1.0 / 3.0, 0.0)
        beta = jnp.where(ss.started, 2.0 / 3.0, 1.0)
        base = lincomb((c1, c2), (s, ss.previous))
        z, _ = solve_stage(self.solver, model, base, t + dt, beta * dt, params, "full")
        return z, BDF2State(previous=s, started=jnp.asarray(True))
