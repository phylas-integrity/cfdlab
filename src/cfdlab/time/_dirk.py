"""Private stage solve shared by the diagonally implicit steppers (cfdlab.time.implicit, cfdlab.time.imex).

Discretization: one diagonally implicit Runge-Kutta stage. Given ``base = s + dt sum_{j<i} a_ij k_j``
the stage value ``z`` solves the stage equation

    r(z) = z - base - gamma dt F(z, t_stage) = 0,

with ``F = explicit_rhs + implicit_rhs`` (``part = "full"``, implicit steppers) or ``F = implicit_rhs``
(``part = "implicit"``, IMEX steppers). The injected ``AbstractNonlinearSolver`` finds the root from
the initial guess ``base``, and the stage derivative is formed from the stage relation,

    k = (z - base) / (gamma dt),

never by re-evaluating ``F(z)``. In exact arithmetic the two agree; in floating point, re-evaluating a
stiff ``F`` (for example ``(sin x - y)/eps``) amplifies the round-off of ``z`` by ``1/eps``
(design section 11, finding 3: ARS(2,2,2) manifold deviation 4.7e6 eps at ``eps = 1e-12`` with
re-evaluation, 1.5 eps with the stage relation).

Design order: exact up to the nonlinear solve (the solver's tolerance, or one Newton step for
``OneStepNewton``, exact on affine stages).

AD modes: forward and reverse through the injected solver (optimistix ``ImplicitAdjoint`` for
``NewtonSolver``, the linear solve for ``OneStepNewton``). Everything the residual depends on
(``model, base, t_stage, gamma_dt, params, part``) is passed through the solver's ``params``
argument, so derivatives with respect to ``base``, ``gamma_dt`` and the model parameters are taken
by implicit differentiation; ``stage_residual`` is a module-level function and captures nothing.

Invariants: ``z`` and ``k`` have the structure and leaf dtypes of ``base`` (weakly typed Python
coefficients keep float32 states float32).

Limitations: ``gamma_dt`` must be nonzero (explicit stages are handled by the caller); the stage
derivative inherits the solver residual divided by ``gamma dt``, so a loosely converged solve gives
``k - F(z) = r(z)/(gamma dt)``.

References
----------
- Alexander, R., 1977, Diagonally implicit Runge-Kutta methods for stiff O.D.E.'s, SIAM J. Numer.
  Anal. 14, 1006-1021, doi:10.1137/0714068 (stage equations of SDIRK methods).
- Hairer, E. and Wanner, G., 1996, Solving Ordinary Differential Equations II, 2nd ed., Springer,
  doi:10.1007/978-3-642-05221-7 (section IV.8, implementation of implicit Runge-Kutta stages).
"""

from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import jax
from jaxtyping import ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractNonlinearSolver, Params
from cfdlab.time._pytree import lincomb, tree_add

if TYPE_CHECKING:
    # jaxtyping.PyTree is deliberately opaque to static checkers (same pattern as core.interfaces).
    PyTree: TypeAlias = Any
else:
    from jaxtyping import PyTree

__all__ = ["solve_stage", "stage_residual"]


def stage_residual(z: PyTree, args: tuple[Any, ...]) -> PyTree:
    """Return the stage residual ``z - base - gamma_dt F(z, t_stage)``.

    Parameters
    ----------
    z : PyTree
        Stage value.
    args : tuple
        ``(model, base, t_stage, gamma_dt, params, part)``: the ``AbstractModel``, the explicit part
        of the stage ``base``, the stage time, the diagonal coefficient times the step, the model
        parameters and ``part`` in ``{"full", "implicit"}``.

    Returns
    -------
    PyTree
        Residual with the structure of ``z``.

    Notes
    -----
    ``F = explicit_rhs + implicit_rhs`` for ``part = "full"`` and ``F = implicit_rhs`` for
    ``part = "implicit"``. ``part`` is a Literal and gets no hand-written check (design section 2.2).
    """
    model, base, t_stage, gamma_dt, params, part = args
    f = model.implicit_rhs(z, t_stage, params)
    if part == "full":
        f = tree_add(model.explicit_rhs(z, t_stage, params), f)
    return lincomb((1.0, -1.0, -gamma_dt), (z, base, f))


def solve_stage(
    solver: AbstractNonlinearSolver,
    model: AbstractModel[Any],
    base: PyTree,
    t_stage: ScalarLike,
    gamma_dt: ScalarLike,
    params: Params,
    part: Literal["full", "implicit"],
) -> tuple[PyTree, PyTree]:
    """Solve one implicit stage and return its value and stage derivative.

    Parameters
    ----------
    solver : AbstractNonlinearSolver
        Injected root finder (``NewtonSolver``, ``JFNK`` or ``OneStepNewton``).
    model : AbstractModel
        Model whose right-hand side defines ``F``.
    base : PyTree
        Explicit part of the stage, also the initial guess of the solve.
    t_stage : ScalarLike
        Stage time ``t + c_i dt`` (may be traced).
    gamma_dt : ScalarLike
        Diagonal coefficient times the step, ``a_ii dt`` (nonzero; may be traced).
    params : PyTree
        Model parameters.
    part : {"full", "implicit"}
        Which right-hand side is treated implicitly (see ``stage_residual``).

    Returns
    -------
    tuple of (PyTree, PyTree)
        ``(z, k)``: the root ``z`` of ``z - base - gamma_dt F(z, t_stage) = 0`` and the stage
        derivative ``k = (z - base) / gamma_dt``.

    Notes
    -----
    ``k`` comes from the stage relation, not from ``F(z)`` (design section 11, finding 3).
    """
    z = solver.root(stage_residual, base, (model, base, t_stage, gamma_dt, params, part))

    def derivative(zi: Any, bi: Any) -> Any:
        return (zi - bi) / gamma_dt

    return z, jax.tree.map(derivative, z, base)
