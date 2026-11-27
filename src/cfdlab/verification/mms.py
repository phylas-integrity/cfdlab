"""Method of manufactured solutions (MMS): SymPy source codegen into jax.numpy and a dense affine solve.

Discretization
    None. The module turns a symbolic manufactured solution ``u(x)`` and a symbolic differential
    operator ``L`` into the source ``f = L(u)`` and evaluates it on arrays of points, so that a
    discretized problem ``L_h(u_h) = f`` has a known exact solution (Roache 2002,
    doi:10.1115/1.1436090; Salari and Knupp 2000, doi:10.2172/759450).

Design order
    Not applicable to the code generation (exact symbolic differentiation). The dense solve is
    exact for affine residuals up to round-off, so it adds no discretization error.

AD modes
    The generated functions are pure ``jax.numpy`` compositions: ``jvp`` and reverse mode are exact
    (the SymPy expression tree is traced as ordinary jnp operations). ``solve_affine_dense``
    differentiates through ``lineax.linear_solve`` with the LU solver, so forward and reverse mode
    with respect to data closed over by the residual (right-hand sides, boundary data) are
    supported.

Invariants
    ``lambdify_jax`` preserves the input dtype (float32 stays float32); the output shape is the
    input shape without its trailing coordinate axis. ``solve_affine_dense`` returns a solution
    whose reported max residual equals ``max |R(u)|`` evaluated at the returned ``u``.

Limitations
    Only functions that ``jax.numpy`` provides under the same name as SymPy's printer uses are
    supported (sin, cos, tan, exp, log, sqrt, tanh, sinh, cosh, Abs, ...); an unsupported function
    fails at call time. SymPy expressions are static: rebuilding a generated callable inside a
    jitted function retraces, so build it once outside. The dense solve materializes an ``n x n``
    matrix and is a verification utility for at most a few thousand unknowns, not a solver
    (Phase 02 brings matrix-free solvers).

Codegen path
    ``sympy.lambdify(symbols, expr, modules=[jax.numpy])`` was measured under the jaxtyping/beartype
    import hook (eager, jit, grad, float32 dtype preservation) and works, so the explicit
    name-to-``jnp`` fallback mapping of the design contract is not needed.
"""

# why: lineax ships no py.typed, and partially Unknown jax.numpy signatures trip strict member checks
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import lineax as lx
import sympy as sp
from jaxtyping import Array, Float

__all__ = ["lambdify_jax", "manufactured_source", "solve_affine_dense"]


def _check_symbols(expr: sp.Expr, symbols: tuple[sp.Symbol, ...]) -> None:
    """Raise ValueError unless ``symbols`` is non-empty, duplicate free and covers ``expr``."""
    if len(symbols) == 0:
        raise ValueError("symbols must contain at least one coordinate symbol")
    if len(set(symbols)) != len(symbols):
        raise ValueError(f"duplicate symbols in {symbols}")
    extra = expr.free_symbols - set(symbols)
    if extra:
        raise ValueError(f"expression has free symbols {sorted(map(str, extra))} not listed in symbols {symbols}")


def lambdify_jax(
    expr: sp.Expr, symbols: tuple[sp.Symbol, ...]
) -> Callable[[Float[Array, "*pts ndim"]], Float[Array, "*pts"]]:
    """Compile a SymPy expression into a function of point arrays using the ``jax.numpy`` namespace.

    Parameters
    ----------
    expr : sympy.Expr
        Expression in ``symbols``; no other free symbols are allowed.
    symbols : tuple of sympy.Symbol
        Coordinate symbols; symbol ``k`` is read from ``x[..., k]``.

    Returns
    -------
    callable
        ``f(x)`` mapping points of shape ``(*pts, ndim)`` to values of shape ``(*pts)`` in the
        dtype of ``x``. Differentiable and jit/vmap compatible.

    Raises
    ------
    ValueError
        If ``symbols`` is empty or has duplicates, or ``expr`` has free symbols outside
        ``symbols``. The returned callable raises ``ValueError`` if ``x.shape[-1] != len(symbols)``.

    Notes
    -----
    Uses ``sympy.lambdify(symbols, expr, modules=[jax.numpy])`` so the output is an ordinary jnp
    computation (Roache 2002, doi:10.1115/1.1436090). Python-number constants adopt the dtype of
    ``x`` (weak typing), so float32 input gives float32 output. A symbol-free expression is
    broadcast to ``x.shape[:-1]``.

    References
    ----------
    Roache, P. J. (2002), Code verification by the method of manufactured solutions,
    J. Fluids Eng. 124(1), 4-10. doi:10.1115/1.1436090
    """
    _check_symbols(expr, symbols)
    fn = sp.lambdify(symbols, expr, modules=[jnp])
    ndim = len(symbols)

    def evaluate(x: Float[Array, "*pts ndim"]) -> Float[Array, "*pts"]:
        if x.shape[-1] != ndim:
            raise ValueError(f"x has {x.shape[-1]} coordinates in its last axis, expected len(symbols) = {ndim}")
        val = fn(*[x[..., k] for k in range(ndim)])
        return jnp.broadcast_to(jnp.asarray(val, dtype=x.dtype), x.shape[:-1])

    return evaluate


def manufactured_source(
    u: sp.Expr,
    operator: Callable[[sp.Expr], sp.Expr],
    symbols: tuple[sp.Symbol, ...],
) -> Callable[[Float[Array, "*pts ndim"]], Float[Array, "*pts"]]:
    """Form ``f = operator(u)`` symbolically and compile it with :func:`lambdify_jax`.

    Parameters
    ----------
    u : sympy.Expr
        Manufactured solution in ``symbols``.
    operator : callable
        Symbolic differential operator ``L`` mapping a SymPy expression to a SymPy expression
        (for example ``lambda u: sp.diff(u, x) - nu * sp.diff(u, x, 2)``).
    symbols : tuple of sympy.Symbol
        Coordinate symbols, see :func:`lambdify_jax`.

    Returns
    -------
    callable
        ``f(x)`` of shape ``(*pts)`` for points of shape ``(*pts, ndim)``: the source term that
        makes ``u`` the exact solution of ``L(u) = f``.

    Raises
    ------
    ValueError
        If ``operator`` does not return a SymPy expression, or the result has free symbols outside
        ``symbols``.

    Notes
    -----
    ``f = L(u)`` is exact (no discretization). Boundary data are obtained the same way from ``u``
    itself, e.g. ``lambdify_jax(u, symbols)`` on the boundary points (Salari and Knupp 2000,
    doi:10.2172/759450).

    References
    ----------
    Roache, P. J. (2002), doi:10.1115/1.1436090.
    Salari, K. and Knupp, P. (2000), Code verification by the method of manufactured solutions,
    SAND2000-1444, Sandia National Laboratories. doi:10.2172/759450
    """
    f = operator(u)
    if not isinstance(f, sp.Basic):
        raise ValueError(f"operator must return a sympy expression, got {type(f).__name__}")
    return lambdify_jax(sp.sympify(f), symbols)


def solve_affine_dense(
    residual: Callable[[Float[Array, " n"]], Float[Array, " n"]],
    n: int,
    dtype: Any,
) -> tuple[Float[Array, " n"], Float[Array, ""]]:
    """Solve an affine residual equation ``R(u) = 0`` by dense LU.

    Parameters
    ----------
    residual : callable
        Affine map ``R(u) = A u + r0`` on vectors of length ``n``. Data it closes over (right-hand
        sides, boundary values) may be traced, so the solve is differentiable with respect to them.
    n : int
        Number of unknowns, at least 1; intended for at most a few thousand.
    dtype : dtype-like
        Floating dtype of the unknowns and the returned arrays.

    Returns
    -------
    u : Array, shape (n,)
        Solution of ``A u = -r0``.
    rmax : Array, shape ()
        ``max |R(u)|`` at the returned ``u``, for logging.

    Raises
    ------
    ValueError
        If ``n < 1``, ``dtype`` is not a floating dtype, or ``residual`` does not return shape ``(n,)``.

    Notes
    -----
    ``r0 = R(0)`` and ``A = jacfwd(R)(0)``, exact for an affine map. The system
    ``A u = -r0`` is solved with ``lineax.linear_solve(MatrixLinearOperator(A), -r0, LU())``.
    Nonaffine residuals give meaningless results (the Jacobian at zero is used). Memory is
    ``O(n^2)``.

    References
    ----------
    Higham, N. J. (2002), Accuracy and Stability of Numerical Algorithms, 2nd ed., SIAM,
    ch. 9 (LU with partial pivoting). doi:10.1137/1.9780898718027
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if not jnp.issubdtype(dtype, jnp.floating):
        raise ValueError(f"dtype must be a floating dtype, got {dtype}")
    zero = jnp.zeros((n,), dtype=dtype)
    r0 = residual(zero)
    if r0.shape != (n,):
        raise ValueError(f"residual must return shape ({n},), got {r0.shape}")
    a = jax.jacfwd(residual)(zero)
    sol = lx.linear_solve(lx.MatrixLinearOperator(a), -r0, lx.LU())
    u = sol.value
    rmax = jnp.max(jnp.abs(residual(u)))
    return u, rmax
