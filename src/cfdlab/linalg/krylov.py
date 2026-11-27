"""Krylov linear solvers (CG, GMRES, BiCGStab) behind the ``AbstractLinearSolver`` interface.

Discretization
    None. The solvers are matrix-free: they only apply ``op.mv`` and, optionally, a preconditioner
    operator. They are thin wrappers over ``lineax.CG``, ``lineax.GMRES`` and ``lineax.BiCGStab``
    (Rader, Lyons and Kidger 2023) following Hestenes and Stiefel (1952), Saad and Schultz (1986)
    and van der Vorst (1992).

Design order
    Not applicable (iterative methods). The requested accuracy is lineax's componentwise criterion
    ``|r_i| <= atol + rtol |b_i|`` in the max norm, together with a step-size test in ``x`` (lineax
    0.1.1 source). The attained residual is at round-off of the summed term magnitudes
    ``|A||x| + |b|`` above the requested level.

AD modes
    Forward and reverse mode through ``lineax.linear_solve``, a primitive with its own JVP and
    transpose rules (implicit differentiation): one more Krylov solve per derivative, no unrolled
    iterations. No ``jax.lax.custom_linear_solve`` wrapper is added (docs/decisions/solvers.md,
    entry (i)); that is reserved for multigrid, which owns its iteration. Derivatives flow to ``b``
    and to every parameter ``op`` closes over; ``x0`` and the preconditioner do not change the
    solution of a converged solve and are not differentiated through.

Invariants
    The solution dtype is the dtype of ``b`` (float32 stays float32). ``residual_norm`` is
    ``max |b - op x|`` over all leaves at the returned solution, with the whole norm under ``stop_gradient`` (a
    non-differentiable diagnostic: no tangent from ``x``, ``op`` or ``b``).
    ``converged`` is true exactly when lineax reports success. ``CG`` accepts only operators tagged
    symmetric and positive semi-definite. ``num_steps`` is lineax's count: CG and BiCGStab
    iterations; for GMRES the passes of lineax's outer restart loop (lineax 0.1.1 source and a
    measurement): the first pass only forms the initial residual, each later pass runs at most
    ``restart`` Arnoldi steps, and the step-size test needs one more pass whose update is below
    the tolerance, so a system solved exactly by the first Arnoldi cycle reports 3.

Limitations
    ``max_steps = None`` lets lineax use ``10 * size`` iterations (reported as a failure when
    exhausted). BiCGStab and GMRES give no breakdown-free guarantee. Preconditioning is by the
    left (CG, GMRES) or right (BiCGStab) operator passed in ``preconditioner``; the preconditioner
    must be positive definite for CG and share the structure of ``op``.

References
----------
- Hestenes, M. R. and Stiefel, E. (1952). doi:10.6028/jres.049.044
- Saad, Y. and Schultz, M. H. (1986). doi:10.1137/0907058
- van der Vorst, H. A. (1992). doi:10.1137/0913035
- Rader, J., Lyons, T. and Kidger, P. (2023). doi:10.48550/arXiv.2311.17283
"""

# why: lineax ships no py.typed, and partially Unknown jax.numpy signatures trip strict member checks
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false

from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx

from cfdlab.core.interfaces import AbstractLinearSolver, LinearSolution, PyTree

__all__ = ["CG", "GMRES", "BiCGStab"]


def _check_common(rtol: float, atol: float, max_steps: int | None, name: str) -> None:
    """Validate the tolerance fields shared by every wrapper (ValueError with the offending value)."""
    if rtol < 0:
        raise ValueError(f"{name}: rtol must be >= 0, got {rtol}")
    if atol < 0:
        raise ValueError(f"{name}: atol must be >= 0, got {atol}")
    if max_steps is not None and max_steps < 1:
        raise ValueError(f"{name}: max_steps must be >= 1 or None, got {max_steps}")
    if rtol == 0 and atol == 0 and max_steps is None:
        raise ValueError(
            f"{name}: at least one of rtol, atol, max_steps must be set (rtol = atol = 0, max_steps = None)"
        )


def _krylov_solve(
    inner: lx.CG | lx.GMRES | lx.BiCGStab,
    op: lx.AbstractLinearOperator,
    b: PyTree,
    x0: PyTree | None,
    preconditioner: lx.AbstractLinearOperator | None,
    throw: bool,
) -> LinearSolution:
    """Run ``lineax.linear_solve`` with ``inner`` and package the result as a ``LinearSolution``."""
    options: dict[str, Any] = {}
    if x0 is not None:
        options["y0"] = x0
    if preconditioner is not None:
        options["preconditioner"] = preconditioner
    sol = lx.linear_solve(op, b, inner, options=options or None, throw=throw)
    value = cast("PyTree", sol.value)
    applied = jax.tree.leaves(op.mv(jax.lax.stop_gradient(value)))
    resid = [jnp.max(jnp.abs(c - r)) for r, c in zip(applied, jax.tree.leaves(b), strict=True)]
    norm = jnp.max(jnp.stack(resid))
    steps = jnp.asarray(sol.stats["num_steps"], dtype=jnp.int32)
    return LinearSolution(
        value=value,
        num_steps=steps,
        residual_norm=jax.lax.stop_gradient(norm),
        converged=sol.result == lx.RESULTS.successful,
    )


class CG(AbstractLinearSolver):
    """Final. Conjugate gradients for a symmetric positive (semi-)definite operator.

    Parameters
    ----------
    rtol : float
        Relative tolerance of lineax's componentwise criterion, ``>= 0`` (static).
    atol : float
        Absolute tolerance, ``>= 0`` (static).
    max_steps : int or None
        Maximum iterations, ``>= 1``; ``None`` lets lineax use ``10 * size`` (static).
    preconditioner : lineax.AbstractLinearOperator or None
        Symmetric positive definite operator approximating ``op^{-1}`` (left preconditioning).
    throw : bool
        Static flag. If true lineax raises when the solve fails; if false ``converged`` is false.

    Raises
    ------
    ValueError
        If ``rtol < 0``, ``atol < 0``, ``max_steps < 1``, or ``rtol == atol == 0`` with
        ``max_steps`` unset.

    Notes
    -----
    Minimizes the ``A``-norm of the error over the Krylov space ``span{r, A r, A^2 r, ...}`` for
    ``A x = b`` with ``A = A^T`` positive semi-definite; in exact arithmetic the iteration count is
    at most the number of distinct eigenvalues. The error contracts like
    ``(sqrt(kappa) - 1) / (sqrt(kappa) + 1)`` per step with ``kappa`` the condition number
    (Hestenes and Stiefel 1952).

    References
    ----------
    - Hestenes, M. R. and Stiefel, E. (1952). doi:10.6028/jres.049.044
    - Rader, J., Lyons, T. and Kidger, P. (2023). doi:10.48550/arXiv.2311.17283
    """

    rtol: float = eqx.field(static=True, default=1.0e-6)
    atol: float = eqx.field(static=True, default=1.0e-8)
    max_steps: int | None = eqx.field(static=True, default=None)
    preconditioner: lx.AbstractLinearOperator | None = None
    throw: bool = eqx.field(static=True, default=True)

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError)."""
        _check_common(self.rtol, self.atol, self.max_steps, "CG")

    def solve(self, op: lx.AbstractLinearOperator, b: PyTree, *, x0: PyTree | None = None) -> LinearSolution:
        """Solve ``op x = b`` by (preconditioned) conjugate gradients.

        Parameters
        ----------
        op : lineax.AbstractLinearOperator
            Square operator tagged symmetric and positive semi-definite.
        b : PyTree
            Right-hand side with the output structure of ``op``.
        x0 : PyTree, optional
            Initial guess (zeros if omitted).

        Returns
        -------
        LinearSolution
            ``value``, ``num_steps`` (CG iterations), ``residual_norm`` (``max |b - op x|``) and
            ``converged`` (lineax success).

        Raises
        ------
        ValueError
            If ``op`` is not tagged both symmetric and positive semi-definite (checked at trace
            time).
        """
        if not (lx.is_symmetric(op) and lx.is_positive_semidefinite(op)):
            raise ValueError("CG requires an operator tagged symmetric_tag and positive_semidefinite_tag")
        return _krylov_solve(self.as_lineax(), op, b, x0, self.preconditioner, self.throw)

    def as_lineax(self) -> lx.CG:
        """Return the equivalent ``lineax.CG(rtol, atol, max_steps=...)``.

        Returns
        -------
        lineax.CG
            Solver for use in ``lineax.linear_solve`` or optimistix (without the preconditioner).
        """
        return lx.CG(rtol=self.rtol, atol=self.atol, max_steps=self.max_steps)


class GMRES(AbstractLinearSolver):
    """Final. Restarted GMRES for general square operators.

    Parameters
    ----------
    rtol : float
        Relative tolerance, ``>= 0`` (static).
    atol : float
        Absolute tolerance, ``>= 0`` (static).
    max_steps : int or None
        Maximum outer (restart) iterations, ``>= 1``; ``None`` lets lineax use ``10 * size``.
    preconditioner : lineax.AbstractLinearOperator or None
        Operator approximating ``op^{-1}`` (left preconditioning).
    throw : bool
        Static flag. If true lineax raises when the solve fails; if false ``converged`` is false.
    restart : int
        Krylov subspace size between restarts, ``>= 1`` (static).
    stagnation_iters : int
        Outer iterations without a new residual minimum before lineax reports stagnation,
        ``>= 1`` (static).

    Raises
    ------
    ValueError
        If ``rtol < 0``, ``atol < 0``, ``max_steps < 1``, ``rtol == atol == 0`` with ``max_steps``
        unset, ``restart < 1`` or ``stagnation_iters < 1``.

    Notes
    -----
    Each outer pass minimizes ``||b - A x||_2`` over ``x_0 + K_m(A, r_0)`` with ``m = restart``
    (Saad and Schultz 1986). ``num_steps`` is the number of outer passes lineax ran: a first pass
    that only forms the initial residual, the Arnoldi cycles, and a final pass confirming the
    step-size test, so a system solved exactly by one cycle reports 3 (measured, lineax 0.1.1).

    References
    ----------
    - Saad, Y. and Schultz, M. H. (1986). doi:10.1137/0907058
    - Rader, J., Lyons, T. and Kidger, P. (2023). doi:10.48550/arXiv.2311.17283
    """

    rtol: float = eqx.field(static=True, default=1.0e-6)
    atol: float = eqx.field(static=True, default=1.0e-8)
    max_steps: int | None = eqx.field(static=True, default=None)
    preconditioner: lx.AbstractLinearOperator | None = None
    throw: bool = eqx.field(static=True, default=True)
    restart: int = eqx.field(static=True, default=20)
    stagnation_iters: int = eqx.field(static=True, default=20)

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError)."""
        _check_common(self.rtol, self.atol, self.max_steps, "GMRES")
        if self.restart < 1:
            raise ValueError(f"GMRES: restart must be >= 1, got {self.restart}")
        if self.stagnation_iters < 1:
            raise ValueError(f"GMRES: stagnation_iters must be >= 1, got {self.stagnation_iters}")

    def solve(self, op: lx.AbstractLinearOperator, b: PyTree, *, x0: PyTree | None = None) -> LinearSolution:
        """Solve ``op x = b`` by restarted GMRES.

        Parameters
        ----------
        op : lineax.AbstractLinearOperator
            Square operator (no tags required).
        b : PyTree
            Right-hand side with the output structure of ``op``.
        x0 : PyTree, optional
            Initial guess (zeros if omitted).

        Returns
        -------
        LinearSolution
            ``value``, ``num_steps`` (outer passes, see Notes), ``residual_norm`` and ``converged``.
        """
        return _krylov_solve(self.as_lineax(), op, b, x0, self.preconditioner, self.throw)

    def as_lineax(self) -> lx.GMRES:
        """Return the equivalent ``lineax.GMRES``.

        Returns
        -------
        lineax.GMRES
            Solver with the same ``rtol``, ``atol``, ``max_steps``, ``restart``, ``stagnation_iters``.
        """
        return lx.GMRES(
            rtol=self.rtol,
            atol=self.atol,
            max_steps=self.max_steps,
            restart=self.restart,
            stagnation_iters=self.stagnation_iters,
        )


class BiCGStab(AbstractLinearSolver):
    """Final. Stabilized bi-conjugate gradients for general square operators.

    Parameters
    ----------
    rtol : float
        Relative tolerance, ``>= 0`` (static).
    atol : float
        Absolute tolerance, ``>= 0`` (static).
    max_steps : int or None
        Maximum iterations, ``>= 1``; ``None`` lets lineax use ``10 * size``.
    preconditioner : lineax.AbstractLinearOperator or None
        Operator approximating ``op^{-1}`` (right preconditioning in lineax).
    throw : bool
        Static flag. If true lineax raises when the solve fails; if false ``converged`` is false.

    Raises
    ------
    ValueError
        If ``rtol < 0``, ``atol < 0``, ``max_steps < 1``, or ``rtol == atol == 0`` with
        ``max_steps`` unset.

    Notes
    -----
    Combines a BiCG step with a one-dimensional residual minimization (van der Vorst 1992); two
    operator applications per iteration and short recurrences (constant memory), but no residual
    monotonicity.

    References
    ----------
    - van der Vorst, H. A. (1992). doi:10.1137/0913035
    - Rader, J., Lyons, T. and Kidger, P. (2023). doi:10.48550/arXiv.2311.17283
    """

    rtol: float = eqx.field(static=True, default=1.0e-6)
    atol: float = eqx.field(static=True, default=1.0e-8)
    max_steps: int | None = eqx.field(static=True, default=None)
    preconditioner: lx.AbstractLinearOperator | None = None
    throw: bool = eqx.field(static=True, default=True)

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError)."""
        _check_common(self.rtol, self.atol, self.max_steps, "BiCGStab")

    def solve(self, op: lx.AbstractLinearOperator, b: PyTree, *, x0: PyTree | None = None) -> LinearSolution:
        """Solve ``op x = b`` by BiCGStab.

        Parameters
        ----------
        op : lineax.AbstractLinearOperator
            Square operator (no tags required).
        b : PyTree
            Right-hand side with the output structure of ``op``.
        x0 : PyTree, optional
            Initial guess (zeros if omitted).

        Returns
        -------
        LinearSolution
            ``value``, ``num_steps`` (iterations), ``residual_norm`` and ``converged``.
        """
        return _krylov_solve(self.as_lineax(), op, b, x0, self.preconditioner, self.throw)

    def as_lineax(self) -> lx.BiCGStab:
        """Return the equivalent ``lineax.BiCGStab``.

        Returns
        -------
        lineax.BiCGStab
            Solver with the same ``rtol``, ``atol`` and ``max_steps``.
        """
        return lx.BiCGStab(rtol=self.rtol, atol=self.atol, max_steps=self.max_steps)
