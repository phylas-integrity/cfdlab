"""One-step (linearly implicit) Newton solve for stiff stage equations.

Discretization
    None. ``OneStepNewton.root`` takes exactly one Newton step from ``y0``,
    ``y = y0 - J^{-1} fn(y0, params)`` with ``J = d fn / d y`` at ``y0`` as a
    ``lineax.JacobianLinearOperator`` (Jacobian-vector products by forward-mode AD), solved by an
    injected ``AbstractLinearSolver`` (dense LU, a Krylov method, multigrid or an FFT solver). It is the
    linearly implicit stage of Rosenbrock-type and semi-implicit IMEX methods (Rosenbrock 1963;
    Hairer and Wanner 1996, section IV.7).

Design order
    Exact (up to the linear solve) when ``fn`` is affine in ``y``, and for stage equations whose
    nonlinearity acts only on components the stage leaves unchanged (the implicit relaxation stage
    ``z - base - gamma dt (0, (sin x - y) / eps)`` changes ``y`` only and is affine in ``y`` given
    ``x``). On a general nonlinear ``fn`` the result is the first Newton iterate, with the local error
    ``|y_1 - y*| <= C |y0 - y*|^2`` of Newton's method (Kelley 2003), not a root.

AD modes
    Forward and reverse mode through ``lineax.linear_solve`` (implicit differentiation of the one
    linear solve, one ``linear_solve`` primitive in the backward pass) and through the JVP of ``fn``.
    Derivatives with respect to ``params`` and ``y0`` are the exact derivatives of the one-step map;
    they are the derivatives of the root when ``fn`` is affine.

Invariants
    The value has the structure and dtype of ``y0`` (float32 stays float32). There is no
    termination test, so the cost is one Jacobian build and one linear solve regardless of the
    residual round-off of a stiff stage.

Limitations
    No convergence check and no line search: on a general nonlinear ``fn`` ``root`` does not return a
    root (measured on Bratu, n = 16, ``lam = 6``, from 0: ``max |fn(root)| = 1.606``). Use
    ``cfdlab.nonlinear.jfnk.NewtonSolver`` there. Conversely, on a stiff stage ``NewtonSolver`` cannot
    meet its Cauchy test in ``f`` space (residual round-off about ``u gamma dt / eps``; measured 20 of
    20 steps, residual 9.86e-8, at ``eps = 1e-12``), which is why this solver exists
    (docs/decisions/solvers.md (v)). Linear solver failures follow the injected solver's ``throw``.

References
----------
- Rosenbrock, H. H. (1963). Some general implicit processes for the numerical solution of
  differential equations. The Computer Journal 5(4), 329-330. doi:10.1093/comjnl/5.4.329
- Hairer, E. and Wanner, G. (1996). Solving Ordinary Differential Equations II: Stiff and
  Differential-Algebraic Problems, 2nd ed. Springer. doi:10.1007/978-3-642-05221-7
- Kelley, C. T. (2003). Solving Nonlinear Equations with Newton's Method. SIAM. doi:10.1137/1.9780898718898
- Rader, J., Lyons, T. and Kidger, P. (2023). Lineax: unified linear solves and linear least-squares
  in JAX and Equinox. doi:10.48550/arXiv.2311.17283
"""

# why: lineax ships no py.typed or partial stubs, so member checks report Unknowns
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false

from collections.abc import Callable

import equinox as eqx
import jax
import lineax as lx

from cfdlab.core.interfaces import AbstractLinearSolver, AbstractNonlinearSolver, Params, PyTree

__all__ = ["OneStepNewton"]


class OneStepNewton(AbstractNonlinearSolver):
    """Final. One Newton step with an injected linear solver (linearly implicit stage solve).

    Parameters
    ----------
    linear_solver : AbstractLinearSolver
        Solver of ``J dy = fn(y0, params)``; any implementation (``DenseLU``, ``CG``, ``GMRES``,
        ``BiCGStab``, multigrid, FFT Poisson). Its own ``throw`` governs failure handling.
    tags : frozenset of object
        Static lineax tags of the Jacobian, e.g. ``{lineax.symmetric_tag,
        lineax.positive_semidefinite_tag}`` for a Helmholtz-type stage so that ``CG`` accepts it.
        The caller asserts the property; it is not checked.

    Notes
    -----
    ``root`` returns ``y = y0 - J(y0)^{-1} fn(y0, params)``, ``J = d fn / d y`` at ``(y0, params)``.
    For affine ``fn(y) = A y - b`` this is ``A^{-1} b`` for every ``y0``. On a general nonlinear ``fn``
    it is the first Newton iterate, not a root. The derivative of the result is the exact derivative of
    the one-step map, through the implicit differentiation of the linear solve.

    No ``ValueError`` rules apply (design section 2.2 table): both fields are type-checked only.

    References
    ----------
    - Rosenbrock, H. H. (1963). doi:10.1093/comjnl/5.4.329
    - Kelley, C. T. (2003). doi:10.1137/1.9780898718898
    """

    linear_solver: AbstractLinearSolver
    tags: frozenset[object] = eqx.field(static=True)

    def root(self, fn: Callable[[PyTree, Params], PyTree], y0: PyTree, params: Params) -> PyTree:
        """Take one Newton step for ``fn(y, params) = 0`` from ``y0``.

        Parameters
        ----------
        fn : callable
            Residual ``fn(y, params)`` with the structure of ``y``; must capture only static data.
        y0 : PyTree
            Linearization point and initial guess.
        params : PyTree
            Parameters; derivatives flow through the linear solve and the JVP of ``fn``.

        Returns
        -------
        PyTree
            ``y0 - J^{-1} fn(y0, params)`` with the structure and dtype of ``y0``; the exact root when
            ``fn`` is affine in ``y``, otherwise the first Newton iterate.
        """
        f0 = fn(y0, params)
        jac = lx.JacobianLinearOperator(fn, y0, params, tags=self.tags)
        dy = self.linear_solver.solve(jac, f0).value
        return jax.tree.map(lambda a, b: a - b, y0, dy)
