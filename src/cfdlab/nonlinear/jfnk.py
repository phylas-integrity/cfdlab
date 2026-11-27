"""Newton and Jacobian-free Newton-Krylov root solvers on optimistix with implicit differentiation.

Discretization
    None. The solvers find ``y`` with ``fn(y, params) = 0`` for a residual ``fn`` on a PyTree.
    ``NewtonSolver`` builds the Jacobian operator and solves each Newton system with an injected
    ``DenseLU``, ``GMRES`` or ``BiCGStab``; ``JFNK`` is the same iteration with a Krylov inner solver
    that only applies Jacobian-vector products (forward-mode AD of ``fn``), so no Jacobian is formed
    (Knoll and Keyes 2004). Both call ``optimistix.root_find`` with ``optimistix.Newton`` (Kelley 2003,
    Deuflhard 2011) and ``optimistix.ImplicitAdjoint``.

Design order
    Quadratic local convergence of exact Newton, ``|e_{k+1}| <= C |e_k|^2`` near a simple root; with
    an inner Krylov tolerance far below the outer one the convergence stays quadratic in practice.
    The requested accuracy is optimistix's Cauchy termination test (``atol``, ``rtol``) applied to
    the residual ``f`` (optimistix 0.1.0); the attained residual is reported in ``residual_norm``.

AD modes
    ``root`` is differentiable with respect to ``params`` (and to anything ``fn`` closes over) in
    forward and reverse mode by implicit differentiation, ``ImplicitAdjoint``: one linear solve with
    the Jacobian (``linear_solver`` of the adjoint, here ``adjoint_solver`` / ``adjoint_krylov``) per
    derivative, no unrolled Newton iterations. Derivatives with respect to ``y0`` are zero.

Invariants
    ``RootSolution.value`` has the structure and dtype of ``y0`` (float32 stays float32).
    ``residual_norm`` is ``max |fn(value, params)|`` over all leaves with the whole norm under ``stop_gradient``
    (a non-differentiable diagnostic: no tangent from ``value`` or ``params``).
    ``converged`` is true exactly when optimistix reports success. With ``throw=False`` and
    ``max_steps = k`` the value is the ``k``-th Newton iterate, bitwise (measured for k = 1..6). The
    optimistix solver is always built with ``cauchy_termination=True`` (not configurable;
    docs/decisions/solvers.md entry (ii)).

Limitations
    On a stiff stage equation the Cauchy test in ``f`` space cannot be met because the residual carries
    round-off of about ``u gamma dt / eps``; use ``OneStepNewton`` for such stages. JFNK is
    unpreconditioned: optimistix 0.1.0 ``Newton`` passes no ``options`` to the inner linear solve.
    Inner Krylov tolerances must be absolute (``rtol = 0``), see the ``JFNK`` Notes.

References
----------
- Kelley, C. T. (2003). Solving Nonlinear Equations with Newton's Method. doi:10.1137/1.9780898718898
- Deuflhard, P. (2011). Newton Methods for Nonlinear Problems. doi:10.1007/978-3-642-23899-4
- Knoll, D. A. and Keyes, D. E. (2004). Jacobian-free Newton-Krylov methods. doi:10.1016/j.jcp.2003.08.010
- Rader, J., Lyons, T. and Kidger, P. (2023). doi:10.48550/arXiv.2311.17283
"""

# why: optimistix and lineax ship no py.typed or partial stubs, so strict member checks report Unknowns
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
from jaxtyping import Array, Bool, Float, Int

from cfdlab.core.interfaces import AbstractNonlinearSolver, Params, PyTree
from cfdlab.linalg.dense import DenseLU
from cfdlab.linalg.krylov import GMRES, BiCGStab

__all__ = ["JFNK", "NewtonSolver", "RootSolution"]


class RootSolution(eqx.Module):
    """Final. Result of a root solve with iteration statistics.

    Parameters
    ----------
    value : PyTree
        The root (last Newton iterate), structure of ``y0``.
    num_steps : Array of shape ``()``, int
        Newton steps taken (optimistix ``stats["num_steps"]``).
    residual_norm : Array of shape ``()``, float
        ``max |fn(value, params)|`` over all leaves; the whole norm is under ``stop_gradient`` (no tangent from
        ``value`` or ``params``).
    converged : Array of shape ``()``, bool
        True exactly when optimistix reports success.
    """

    value: PyTree
    num_steps: Int[Array, ""]
    residual_norm: Float[Array, ""]
    converged: Bool[Array, ""]


def _check_config(rtol: float, atol: float, max_steps: int, name: str) -> None:
    if rtol < 0.0:
        raise ValueError(f"{name}: rtol must be >= 0, got {rtol}")
    if atol < 0.0:
        raise ValueError(f"{name}: atol must be >= 0, got {atol}")
    if rtol == 0.0 and atol == 0.0:
        raise ValueError(f"{name}: rtol and atol cannot both be zero")
    if max_steps < 1:
        raise ValueError(f"{name}: max_steps must be >= 1, got {max_steps}")


def _make_newton(rtol: float, atol: float, linear_solver: Any) -> optx.Newton:
    """Build the optimistix Newton solver; ``cauchy_termination=True`` is hard-coded (optimistix #221)."""
    return optx.Newton(rtol, atol, linear_solver=linear_solver, cauchy_termination=True)


def _newton_root(
    fn: Callable[[PyTree, Params], PyTree],
    y0: PyTree,
    params: Params,
    *,
    rtol: float,
    atol: float,
    max_steps: int,
    linear_solver: DenseLU | GMRES | BiCGStab,
    adjoint_solver: DenseLU | GMRES | BiCGStab,
    throw: bool,
) -> RootSolution:
    """Shared Newton driver of ``NewtonSolver`` and ``JFNK`` (optimistix ``Newton`` with ``ImplicitAdjoint``)."""
    solver = _make_newton(rtol, atol, linear_solver.as_lineax())
    sol = optx.root_find(
        fn,
        solver,
        y0,
        args=params,
        max_steps=max_steps,
        adjoint=optx.ImplicitAdjoint(linear_solver=adjoint_solver.as_lineax()),
        throw=throw,
    )
    value = sol.value
    res = jax.tree.leaves(fn(jax.lax.stop_gradient(value), params))
    norm = jax.lax.stop_gradient(jnp.max(jnp.stack([jnp.max(jnp.abs(r)) for r in res])))
    return RootSolution(
        value=value,
        num_steps=jnp.asarray(sol.stats["num_steps"]),
        residual_norm=norm,
        converged=sol.result == optx.RESULTS.successful,
    )


class NewtonSolver(AbstractNonlinearSolver):
    """Final. Newton's method with an injected linear solver (optimistix, implicit differentiation).

    Parameters
    ----------
    rtol, atol : float
        Termination tolerances of optimistix ``Newton``, ``>= 0``, not both zero (static).
    max_steps : int
        Maximum Newton steps, ``>= 1`` (static).
    linear_solver : DenseLU or GMRES or BiCGStab
        Solver of the Newton systems ``J dy = -f``. No ``CG``: optimistix's Jacobian operator carries
        no positive-definiteness tag.
    adjoint_solver : DenseLU or GMRES or BiCGStab
        Solver of the adjoint (implicit differentiation) system.
    throw : bool
        Static flag. If true optimistix raises when the solve fails; if false ``converged`` is false.

    Raises
    ------
    ValueError
        At construction if ``rtol < 0``, ``atol < 0``, ``rtol == atol == 0`` or ``max_steps < 1``.

    Notes
    -----
    Iteration ``y_{k+1} = y_k - J(y_k)^{-1} f(y_k)`` with the optimistix Cauchy termination in ``f``
    space, always on (``cauchy_termination=True``, docs/decisions/solvers.md (ii)). The derivative of the
    root with respect to ``params`` is ``-J^{-1} (df/dp)`` by ``ImplicitAdjoint`` (no unrolling).

    Limitation (stiff stages): on a stiff stage equation ``z - base - gamma dt g(z) = 0`` the residual
    carries round-off of about ``u gamma dt / eps``, so the Cauchy test with ``atol = 1e-12`` can
    never be met. Measured at ``eps = 1e-12``: ``num_steps = max_steps = 20``, not converged, residual
    9.86e-8, although the value equals the exact stage solution; at ``eps = 1e-2`` it converges in
    2 steps. Use ``cfdlab.nonlinear.linearized.OneStepNewton`` for such stages: that solver does one
    linear solve and has no termination test (decision record solvers.md (v)).

    References
    ----------
    - Kelley, C. T. (2003). doi:10.1137/1.9780898718898
    - Deuflhard, P. (2011). doi:10.1007/978-3-642-23899-4
    """

    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    linear_solver: DenseLU | GMRES | BiCGStab
    adjoint_solver: DenseLU | GMRES | BiCGStab
    throw: bool = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError)."""
        _check_config(self.rtol, self.atol, self.max_steps, "NewtonSolver")

    def root(self, fn: Callable[[PyTree, Params], PyTree], y0: PyTree, params: Params) -> PyTree:
        """Find ``y`` with ``fn(y, params) = 0`` by Newton's method.

        Parameters
        ----------
        fn : callable
            Residual ``fn(y, params)`` with the structure of ``y``; must capture only static data.
        y0 : PyTree
            Initial guess.
        params : PyTree
            Parameters; derivatives flow through them by implicit differentiation.

        Returns
        -------
        PyTree
            The root with the structure and dtype of ``y0``.
        """
        return self.root_with_stats(fn, y0, params).value

    def root_with_stats(self, fn: Callable[[PyTree, Params], PyTree], y0: PyTree, params: Params) -> RootSolution:
        """Like ``root`` but also return the iteration count, residual norm and convergence flag.

        Parameters
        ----------
        fn : callable
            Residual ``fn(y, params)``.
        y0 : PyTree
            Initial guess.
        params : PyTree
            Parameters.

        Returns
        -------
        RootSolution
            ``value``, ``num_steps``, ``residual_norm`` (max-norm of ``fn(value)``) and ``converged``.
        """
        return _newton_root(
            fn,
            y0,
            params,
            rtol=self.rtol,
            atol=self.atol,
            max_steps=self.max_steps,
            linear_solver=self.linear_solver,
            adjoint_solver=self.adjoint_solver,
            throw=self.throw,
        )


class JFNK(AbstractNonlinearSolver):
    """Final. Jacobian-free Newton-Krylov: Newton with a matrix-free Krylov inner solver.

    Parameters
    ----------
    rtol, atol : float
        Newton termination tolerances, ``>= 0``, not both zero (static).
    max_steps : int
        Maximum Newton steps, ``>= 1`` (static).
    krylov : GMRES or BiCGStab
        Inner solver of the Newton systems; it only applies Jacobian-vector products.
    adjoint_krylov : GMRES or BiCGStab
        Inner solver of the adjoint (implicit differentiation) system.
    throw : bool
        Static flag. If true optimistix raises when the solve fails; if false ``converged`` is false.

    Raises
    ------
    ValueError
        At construction if ``rtol < 0``, ``atol < 0``, ``rtol == atol == 0`` or ``max_steps < 1``.

    Notes
    -----
    The Jacobian-vector product ``J v`` is formed by forward-mode AD of the residual (Knoll and Keyes
    2004); no Jacobian is built. Use an absolute inner tolerance (``krylov.rtol = 0``,
    ``krylov.atol = 1e-12``): lineax's componentwise relative criterion ``|r_i| <= rtol |b_i|`` cannot
    be met where the Newton residual has tiny entries, and GMRES with ``rtol = 1e-12``, ``atol = 0``
    reported stagnation in Newton step 4 of Bratu (``lam = 6.5``, n = 16); ``rtol = 0``,
    ``atol = 1e-12`` converged in 6 steps and ``atol = 1e-13`` stalled in step 1 (round-off limit)
    (docs/decisions/solvers.md (iii)).

    Limitations: JFNK is unpreconditioned in Phase 02, because optimistix 0.1.0 ``Newton`` calls the
    inner ``lineax.linear_solve`` with no ``options`` (decision (iv)); Bratu at n = 16 needs about
    31 GMRES iterations per Newton step. On a stiff stage equation the Cauchy test in ``f`` space
    cannot be met (residual round-off about ``u gamma dt / eps``; measured 20 of 20 steps, residual
    9.86e-8 at ``eps = 1e-12``); use ``OneStepNewton`` for such stages.

    References
    ----------
    - Knoll, D. A. and Keyes, D. E. (2004). doi:10.1016/j.jcp.2003.08.010
    - Kelley, C. T. (2003). doi:10.1137/1.9780898718898
    """

    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    krylov: GMRES | BiCGStab
    adjoint_krylov: GMRES | BiCGStab
    throw: bool = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError)."""
        _check_config(self.rtol, self.atol, self.max_steps, "JFNK")

    def root(self, fn: Callable[[PyTree, Params], PyTree], y0: PyTree, params: Params) -> PyTree:
        """Find ``y`` with ``fn(y, params) = 0`` by Newton-Krylov.

        Parameters
        ----------
        fn : callable
            Residual ``fn(y, params)`` with the structure of ``y``; must capture only static data.
        y0 : PyTree
            Initial guess.
        params : PyTree
            Parameters; derivatives flow through them by implicit differentiation.

        Returns
        -------
        PyTree
            The root with the structure and dtype of ``y0``.
        """
        return self.root_with_stats(fn, y0, params).value

    def root_with_stats(self, fn: Callable[[PyTree, Params], PyTree], y0: PyTree, params: Params) -> RootSolution:
        """Like ``root`` but also return the iteration count, residual norm and convergence flag.

        Parameters
        ----------
        fn : callable
            Residual ``fn(y, params)``.
        y0 : PyTree
            Initial guess.
        params : PyTree
            Parameters.

        Returns
        -------
        RootSolution
            ``value``, ``num_steps``, ``residual_norm`` (max-norm of ``fn(value)``) and ``converged``.
        """
        return _newton_root(
            fn,
            y0,
            params,
            rtol=self.rtol,
            atol=self.atol,
            max_steps=self.max_steps,
            linear_solver=self.krylov,
            adjoint_solver=self.adjoint_krylov,
            throw=self.throw,
        )
