"""Dense LU linear solver behind the ``AbstractLinearSolver`` interface.

Discretization
    None. The solver materializes a linear operator to an ``n x n`` matrix and factorizes it by
    LU with partial pivoting (``lineax.LU``, LAPACK ``getrf`` semantics; Higham 2002, ch. 9).

Design order
    Not applicable (direct method). The computed solution satisfies ``(A + dA) x = b`` with
    ``|dA| <= gamma_{3n} |L||U|`` (Higham 2002, Thm 9.4), so residuals are at round-off relative to
    the summed term magnitudes ``|A||x|``.

AD modes
    ``jvp`` and reverse mode through ``lineax.linear_solve``, whose primitive carries JVP and
    transpose rules (implicit differentiation): the backward pass is one more linear solve and
    never differentiates through factorization steps or a loop. Derivatives with respect to the
    right-hand side and to every parameter the operator closes over are supported.

Invariants
    ``num_steps`` is 0 (direct); ``x0`` is ignored; the solution dtype is the dtype of the data
    (float32 stays float32); ``residual_norm`` is ``max |op x - b|`` over all leaves, evaluated at
    the returned solution with the whole norm under ``stop_gradient`` (a non-differentiable diagnostic);
    ``converged`` is true exactly when lineax reports success.

Limitations
    Memory and work are ``O(n^2)`` and ``O(n^3)``: for small systems, coarsest multigrid levels,
    Newton Jacobians in tests and reference solutions, not for production-size problems. A
    singular operator raises when ``throw`` is true; otherwise ``converged`` is false and the
    value is unreliable.
"""

# why: lineax ships no py.typed, and partially Unknown jax.numpy signatures trip strict member checks
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false

from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx

from cfdlab.core.interfaces import AbstractLinearSolver, LinearSolution, PyTree

__all__ = ["DenseLU"]


class DenseLU(AbstractLinearSolver):
    """Final. Dense LU solve of ``op x = b`` via ``lineax.linear_solve`` (implicit differentiation).

    Parameters
    ----------
    throw : bool
        Static flag. If true a singular operator raises (lineax ``eqx.error_if``); if false the
        returned ``converged`` is false instead.

    Notes
    -----
    Solves ``A x = b`` with ``A`` the materialized operator, using LU with partial pivoting,
    ``P A = L U``. By Higham (2002, Thm 9.4) the computed ``x`` solves ``(A + dA) x = b`` with
    ``|dA| <= gamma_{3n} |L||U|``. Reverse mode uses the transpose solve of the lineax primitive.

    References
    ----------
    - Higham, N. J. (2002), Accuracy and Stability of Numerical Algorithms, 2nd ed., SIAM, ch. 9.
      doi:10.1137/1.9780898718027
    - Rader, J., Lyons, T., Kidger, P. (2023), Lineax: unified linear solves and linear least-squares
      in JAX and Equinox. doi:10.48550/arXiv.2311.17283
    """

    throw: bool = eqx.field(static=True)

    def solve(self, op: lx.AbstractLinearOperator, b: PyTree, *, x0: PyTree | None = None) -> LinearSolution:
        """Solve ``op x = b`` by dense LU.

        Parameters
        ----------
        op : lineax.AbstractLinearOperator
            Linear operator; materialized to a dense matrix.
        b : PyTree
            Right-hand side with the output structure of ``op``.
        x0 : PyTree, optional
            Ignored (direct solve).

        Returns
        -------
        LinearSolution
            ``value`` the solution, ``num_steps`` 0, ``residual_norm`` the max-norm of
            ``op x - b`` under ``stop_gradient`` (no tangent), ``converged`` true when lineax reports success.

        Raises
        ------
        Exception
            An ``eqx.error_if`` runtime error if ``op`` is singular and ``throw`` is true.
        """
        del x0
        sol = lx.linear_solve(op, b, lx.LU(), throw=self.throw)
        value = cast("PyTree", sol.value)
        applied = jax.tree.leaves(op.mv(jax.lax.stop_gradient(value)))
        resid = [jnp.max(jnp.abs(r - c)) for r, c in zip(applied, jax.tree.leaves(b), strict=True)]
        norm = jax.lax.stop_gradient(jnp.max(jnp.stack(resid)))
        return LinearSolution(
            value=value,
            num_steps=jnp.zeros((), dtype=jnp.int32),
            residual_norm=norm,
            converged=sol.result == lx.RESULTS.successful,
        )

    def as_lineax(self) -> lx.LU:
        """Return the underlying lineax solver, ``lineax.LU()``.

        Returns
        -------
        lineax.LU
            The LU solver for use in ``lineax.linear_solve`` or optimistix.
        """
        return lx.LU()
