# why: lineax ships no py.typed, and partially Unknown jax.numpy signatures trip strict member checks
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
"""Cell-centered geometric multigrid (V, W and F cycles) for the 2D ``PoissonProblem`` operator.

Discretization
    The hierarchy is ``problem, problem.coarsen(), ...`` (rediscretization: the coarse operators are the same
    5-point ``-Lap_h + sigma`` on twice the spacing, with the same side kinds) down to ``coarsest`` cells on the
    shorter axis. Restriction is the average of the four children; prolongation is cell-centered bilinear
    interpolation with weights 9/16, 3/16, 3/16, 1/16, taking ghost values by the operator's rule (``-c_0``
    Dirichlet, ``c_0`` Neumann, wrap-around periodic). The coarsest level is solved by dense LU of the materialized
    coarsest operator (``A + 1 1^T / n`` for a singular problem, which gives the zero-mean solution of a
    compatible system). Smoothers are red-black Gauss-Seidel or weighted Jacobi from ``cfdlab.linalg.precond``.
    ``W`` recurses twice per level, ``F`` once with ``F`` and then once with ``V`` (Trottenberg, Oosterlee and
    Schuller 2001, section 2.4).

    Two cycles (Phase 02 contract amendment). The solve cycle (``cycle_once``, ``solve``) restricts by the
    four-child average and post-smooths in the forward color order (red then black). The preconditioner cycle
    (``as_preconditioner``) restricts by ``(1/4) P^T``, the exact transpose of the prolongation, and post-smooths in
    reverse order (black then red), so its error propagator is a palindromic product of A-self-adjoint factors and
    ``M^{-1}`` is symmetric. Measured (power iteration, 20 cycles, n = 32..256, Dirichlet and Neumann): V(2,2)
    red-black factor 0.071 to 0.088 for the solve cycle, 0.18 to 0.187 for the symmetric cycle; at n = 8 the
    materialized preconditioner asymmetry ``max |M - M^T|`` is 3.3e-5 (largest entry 7.2e-3) with the average
    restriction and reverse order, 4e-19 with ``(1/4) P^T``. The average restriction is not proportional to
    ``P^T``, so no order makes the solve cycle symmetric, and the symmetric cycle misses the 0.15 bound of
    criterion P02-C08; each cycle is therefore used where its property is needed.

Design order
    Not applicable (iterative method). The asymptotic convergence factor of V(2,2) with red-black Gauss-Seidel is
    0.071 to 0.088 for 32 to 256 cells per axis, Dirichlet and Neumann (criterion P02-C08 gates ``< 0.15`` and
    h-independence); ``solve`` iterates to the normwise criterion ``max |b - A x| <= atol + rtol max |b|``.

AD modes
    ``solve`` is wrapped in ``jax.lax.custom_linear_solve(symmetric=True)``: forward and reverse derivatives are
    implicit (one more multigrid solve with the tangent or cotangent right-hand side), never unrolled cycles
    (docs/decisions/solvers.md, entry (i)). Derivatives flow to ``b`` and to every parameter ``op`` closes over;
    ``x0`` is a starting guess and is not differentiated. ``cycle_once`` and ``as_preconditioner`` are linear maps in
    plain ``jax.numpy`` (``fori_loop`` over static counts), differentiable but not claimed.

Invariants
    The exact solution is a fixed point of every cycle. Pure Neumann or periodic problems with ``sigma == 0`` keep
    right-hand sides and iterates at zero mean on every level. Outputs keep the dtype of the input data. The
    preconditioner cycle of a V or W cycle with ``pre_sweeps == post_sweeps`` is symmetric positive definite (tags
    symmetric and positive semi-definite); other configurations are left untagged. The solve cycle is not
    symmetric.

Limitations
    2D only (the Phase 05 projection methods are 2D); every ``n_d = coarsest * 2^k_d`` with ``k_d >= 1`` and the
    hierarchy depth ``min_d k_d``. Single-array right-hand sides. A singular problem needs a compatible (zero-mean)
    right-hand side, otherwise ``solve`` cannot converge. No line smoothers, so strongly anisotropic grids converge
    slowly.

References
----------
- Brandt, A. (1977). Multi-level adaptive solutions to boundary-value problems. Math. Comp. 31, 333-390.
  doi:10.1090/S0025-5718-1977-0431719-X
- Briggs, W. L., Henson, V. E. and McCormick, S. F. (2000). A Multigrid Tutorial, 2nd ed.
  doi:10.1137/1.9780898719505
- Trottenberg, U., Oosterlee, C. W. and Schuller, A. (2001). Multigrid. Academic Press (no DOI).
"""

from collections.abc import Callable
from typing import Any, Literal, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float, Int

from cfdlab.core.interfaces import AbstractLinearSolver, LinearSolution, PyTree
from cfdlab.linalg.poisson import PoissonProblem, SideKind
from cfdlab.linalg.precond import red_black_gauss_seidel, weighted_jacobi

__all__ = ["MultigridSolver"]

CycleKind = Literal["V", "W", "F"]
_SPD_TAGS: frozenset[object] = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})


def _is_singular(problem: PoissonProblem) -> bool:
    """Return True for ``sigma == 0`` without any Dirichlet side (constants span the null space)."""
    return problem.sigma == 0.0 and all(kind != "dirichlet" for pair in problem.kinds for kind in pair)


def _levels(n: int, coarsest: int) -> int:
    """Return ``k`` with ``n == coarsest * 2^k`` and ``k >= 1``, or ``-1`` if there is none."""
    if n % coarsest:
        return -1
    q, k = n // coarsest, 0
    while q % 2 == 0:
        q, k = q // 2, k + 1
    return k if q == 1 and k >= 1 else -1


def _ghost(edge: Float[Array, "..."], wrap: Float[Array, "..."], kind: SideKind) -> Float[Array, "..."]:
    """Ghost layer next to ``edge`` (``wrap`` is the opposite edge, used when periodic)."""
    if kind == "periodic":
        return wrap
    if kind == "neumann":
        return edge
    return -edge


def _prolong_axis(c: Float[Array, "nx ny"], axis: int, low: SideKind, high: SideKind) -> Float[Array, "mx my"]:
    """Interpolate linearly from coarse to fine cell centers along ``axis``.

    Child ``2I`` is ``3/4 c_I + 1/4 c_{I-1}``, child ``2I + 1`` is ``3/4 c_I + 1/4 c_{I+1}``, with ghost values by
    the side rule.
    """
    n = c.shape[axis]
    first = jax.lax.slice_in_dim(c, 0, 1, axis=axis)
    last = jax.lax.slice_in_dim(c, n - 1, n, axis=axis)
    padded = jnp.concatenate([_ghost(first, last, low), c, _ghost(last, first, high)], axis=axis)
    left = jax.lax.slice_in_dim(padded, 0, n, axis=axis)
    right = jax.lax.slice_in_dim(padded, 2, n + 2, axis=axis)
    even = 0.75 * c + 0.25 * left
    odd = 0.75 * c + 0.25 * right
    stacked = jnp.stack([even, odd], axis=axis + 1)
    shape = list(c.shape)
    shape[axis] = 2 * n
    return stacked.reshape(shape)


def _prolong(problem: PoissonProblem, c: Float[Array, "nx ny"]) -> Float[Array, "mx my"]:
    """Bilinear prolongation from ``problem.coarsen()`` to ``problem`` (tensor product of the 1D factors)."""
    (lx0, hx0), (ly0, hy0) = problem.kinds
    return _prolong_axis(_prolong_axis(c, 0, lx0, hx0), 1, ly0, hy0)


def _restrict(r: Float[Array, "mx my"]) -> Float[Array, "nx ny"]:
    """Average of the four children of each coarse cell."""
    mx, my = r.shape
    return 0.25 * jnp.sum(r.reshape(mx // 2, 2, my // 2, 2), axis=(1, 3))


def _restrict_adjoint(problem: PoissonProblem, r: Float[Array, "mx my"]) -> Float[Array, "nx ny"]:
    """Variational restriction ``(1/4) P^T r`` with ``P`` the bilinear prolongation of ``problem`` (exact transpose)."""
    nx, ny = problem.grid.shape
    coarse = jax.ShapeDtypeStruct((nx // 2, ny // 2), r.dtype)

    def prolong(c: Float[Array, "nx ny"]) -> Float[Array, "mx my"]:
        return _prolong(problem, c)

    transpose = cast(Callable[[Array], tuple[Array]], jax.linear_transpose(prolong, coarse))
    (out,) = transpose(r)
    return 0.25 * out


def _coarsest_solve(problem: PoissonProblem, f: Float[Array, "nx ny"]) -> Float[Array, "nx ny"]:
    """Dense LU solve on the coarsest level (``A + 1 1^T / n`` if singular, the zero-mean solution)."""
    shape = problem.grid.shape
    size = f.size
    eye = jnp.eye(size, dtype=f.dtype).reshape((size, *shape))
    rows = jax.vmap(problem.apply)(eye).reshape(size, size)  # row k is A e_k, i.e. column k of A
    mat = rows.T
    if _is_singular(problem):
        mat = mat + 1.0 / size
    sol = cast(Array, jnp.linalg.solve(mat, f.reshape(size)))
    return sol.reshape(shape)


class MultigridSolver(AbstractLinearSolver):
    """Final. Geometric multigrid solver and preconditioner for a 2D ``PoissonProblem``.

    Parameters
    ----------
    problem : PoissonProblem
        Finest-level problem on a 2D grid with every ``n_d = coarsest * 2^k_d``, ``k_d >= 1``.
    cycle : {"V", "W", "F"}
        Cycle type (static).
    smoother : {"rbgs", "jacobi"}
        Red-black Gauss-Seidel or weighted Jacobi (static).
    pre_sweeps, post_sweeps : int
        Smoothing sweeps before and after the coarse-grid correction, each ``>= 0`` with sum ``>= 1`` (static).
    jacobi_weight : float
        Jacobi damping in ``(0, 1]``, used when ``smoother == "jacobi"``; ``4/5`` is optimal in 2D (static).
    coarsest : int
        Cells on the shorter axis of the coarsest level, ``>= 2`` (static).
    rtol, atol : float
        Normwise stopping criterion ``max |b - A x| <= atol + rtol max |b|``, each ``>= 0`` (static).
    max_cycles : int
        Maximum number of cycles in ``solve``, ``>= 1`` (static).
    throw : bool
        Static flag. If true an unconverged ``solve`` raises through ``eqx.error_if``; if false ``converged`` is
        false instead.

    Raises
    ------
    ValueError
        At construction if ``grid.ndim != 2``; some ``n_d`` is not ``coarsest * 2^k`` with ``k >= 1``;
        ``pre_sweeps < 0``; ``post_sweeps < 0``; ``pre_sweeps + post_sweeps < 1``; ``coarsest < 2``; ``rtol < 0``;
        ``atol < 0``; ``max_cycles < 1``; ``jacobi_weight`` outside ``(0, 1]``. ``solve`` raises if ``op`` is not
        tagged symmetric.

    Notes
    -----
    One cycle on level ``l`` with operator ``A_l``, restriction ``R`` and prolongation ``P``:
    ``u <- S_pre(u, f)``, ``r_c = R (f - A_l u)``, ``e_c = MG_{l+1}(0, r_c)`` (exact on the coarsest level;
    applied twice for W, as F then V for F), ``u <- u + P e_c``, ``u <- S_post(u, f)``. The error propagator of
    V(nu_1, nu_2) is ``E = S_post (I - P A_c^{-1} R A) S_pre`` with ``A_c^{-1}`` replaced by the recursive cycle
    (Briggs, Henson and McCormick 2000, ch. 3-4). The solve cycle uses ``R`` = four-child average and a forward-order
    ``S_post``; the preconditioner cycle uses ``R = P^T / 4`` and ``S_post = S_pre^*`` (reverse order), see the
    module docstring for the measured factors. ``solve`` is the defect correction ``x <- x + MG(0, b - A x)``
    until the normwise criterion holds.

    References
    ----------
    - Brandt, A. (1977). doi:10.1090/S0025-5718-1977-0431719-X
    - Briggs, W. L., Henson, V. E. and McCormick, S. F. (2000). doi:10.1137/1.9780898719505
    - Trottenberg, U., Oosterlee, C. W. and Schuller, A. (2001). Multigrid. Academic Press (no DOI).
    """

    problem: PoissonProblem
    cycle: CycleKind = eqx.field(static=True, default="V")
    smoother: Literal["rbgs", "jacobi"] = eqx.field(static=True, default="rbgs")
    pre_sweeps: int = eqx.field(static=True, default=2)
    post_sweeps: int = eqx.field(static=True, default=2)
    jacobi_weight: float = eqx.field(static=True, default=0.8)
    coarsest: int = eqx.field(static=True, default=2)
    rtol: float = eqx.field(static=True, default=1.0e-10)
    atol: float = eqx.field(static=True, default=0.0)
    max_cycles: int = eqx.field(static=True, default=50)
    throw: bool = eqx.field(static=True, default=True)

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError naming the field)."""
        grid = self.problem.grid
        if grid.ndim != 2:
            raise ValueError(f"MultigridSolver: grid.ndim must be 2, got {grid.ndim}")
        if self.coarsest < 2:
            raise ValueError(f"MultigridSolver: coarsest must be >= 2, got {self.coarsest}")
        for d, n in enumerate(grid.shape):
            if _levels(n, self.coarsest) < 1:
                raise ValueError(
                    f"MultigridSolver: n_{d} = {n} is not coarsest * 2^k with k >= 1 (coarsest = {self.coarsest})"
                )
        if self.pre_sweeps < 0:
            raise ValueError(f"MultigridSolver: pre_sweeps must be >= 0, got {self.pre_sweeps}")
        if self.post_sweeps < 0:
            raise ValueError(f"MultigridSolver: post_sweeps must be >= 0, got {self.post_sweeps}")
        if self.pre_sweeps + self.post_sweeps < 1:
            raise ValueError(
                f"MultigridSolver: pre_sweeps + post_sweeps must be >= 1, got {self.pre_sweeps} + {self.post_sweeps}"
            )
        if self.rtol < 0:
            raise ValueError(f"MultigridSolver: rtol must be >= 0, got {self.rtol}")
        if self.atol < 0:
            raise ValueError(f"MultigridSolver: atol must be >= 0, got {self.atol}")
        if self.max_cycles < 1:
            raise ValueError(f"MultigridSolver: max_cycles must be >= 1, got {self.max_cycles}")
        if not 0.0 < self.jacobi_weight <= 1.0:
            raise ValueError(f"MultigridSolver: jacobi_weight must lie in (0, 1], got {self.jacobi_weight}")

    def _hierarchy(self) -> tuple[PoissonProblem, ...]:
        """Return the problems from the finest to the coarsest level."""
        depth = min(_levels(n, self.coarsest) for n in self.problem.grid.shape)
        levels = [self.problem]
        for _ in range(depth):
            levels.append(levels[-1].coarsen())
        return tuple(levels)

    def _smooth(
        self, problem: PoissonProblem, u: Float[Array, "nx ny"], f: Float[Array, "nx ny"], sweeps: int, reverse: bool
    ) -> Float[Array, "nx ny"]:
        if self.smoother == "rbgs":
            return red_black_gauss_seidel(problem, u, f, sweeps, reverse)
        return weighted_jacobi(problem, u, f, sweeps, self.jacobi_weight)

    def _cycle(
        self,
        levels: tuple[PoissonProblem, ...],
        level: int,
        u: Float[Array, "nx ny"],
        f: Float[Array, "nx ny"],
        kind: CycleKind,
        symmetric: bool,
    ) -> Float[Array, "nx ny"]:
        """One cycle of type ``kind`` on ``levels[level]`` from the iterate ``u``.

        ``symmetric`` False: average restriction and forward (red then black) post-smoothing, the solve cycle.
        ``symmetric`` True: restriction ``(1/4) P^T`` and reverse (black then red) post-smoothing, the
        preconditioner cycle.
        """
        problem = levels[level]
        singular = _is_singular(problem)
        if singular:
            f = f - jnp.mean(f)
            u = u - jnp.mean(u)
        if level == len(levels) - 1:
            return _coarsest_solve(problem, f)
        u = self._smooth(problem, u, f, self.pre_sweeps, False)
        residual = f - problem.apply(u)
        rc = _restrict_adjoint(problem, residual) if symmetric else _restrict(residual)
        zero = jnp.zeros_like(rc)
        if kind == "V":
            ec = self._cycle(levels, level + 1, zero, rc, "V", symmetric)
        elif kind == "W":

            def again(_: Any, e: Float[Array, "nx ny"]) -> Float[Array, "nx ny"]:
                return self._cycle(levels, level + 1, e, rc, "W", symmetric)

            ec = cast(Array, jax.lax.fori_loop(0, 2, again, zero))
        else:
            ec = self._cycle(levels, level + 1, zero, rc, "F", symmetric)
            ec = self._cycle(levels, level + 1, ec, rc, "V", symmetric)
        u = self._smooth(problem, u + _prolong(problem, ec), f, self.post_sweeps, symmetric)
        if singular:
            u = u - jnp.mean(u)  # the smoothers do not preserve the mean
        return u

    def cycle_once(self, u: Float[Array, "nx ny"], f: Float[Array, "nx ny"]) -> Float[Array, "nx ny"]:
        """Apply one cycle of type ``self.cycle`` to ``A u = f`` on the finest level.

        Parameters
        ----------
        u : Array of shape ``grid.shape``
            Current iterate; its dtype is kept.
        f : Array of shape ``grid.shape``
            Right-hand side (cast to the dtype of ``u``).

        Returns
        -------
        Array of shape ``grid.shape``
            New iterate. With ``f = 0`` this is the error propagation ``E u``.

        Notes
        -----
        For a singular problem ``f`` and ``u`` are projected to zero mean first, so the output has zero mean.
        """
        return self._cycle(self._hierarchy(), 0, u, f.astype(u.dtype), self.cycle, False)

    def _symmetric(self) -> bool:
        """Return whether the preconditioner cycle is symmetric (V or W cycle, equal pre and post sweeps)."""
        return self.cycle != "F" and self.pre_sweeps == self.post_sweeps

    def solve(self, op: lx.AbstractLinearOperator, b: PyTree, *, x0: PyTree | None = None) -> LinearSolution:
        """Solve ``op x = b`` by multigrid defect correction inside ``jax.lax.custom_linear_solve``.

        Parameters
        ----------
        op : lineax.AbstractLinearOperator
            Operator tagged symmetric, equal to ``problem.apply`` (the cycles use ``problem``; ``op`` supplies the
            residuals and the derivatives).
        b : Array of shape ``grid.shape``
            Right-hand side (zero mean for a singular problem).
        x0 : Array of shape ``grid.shape``, optional
            Starting iterate (not differentiated). It is used when its residual ``max |b - A x0|`` is below
            ``max |b|``, otherwise the start is zero; the same rule keeps it from slowing the tangent and
            transpose solves of the implicit derivative.

        Returns
        -------
        LinearSolution
            ``value``; ``num_steps`` the number of cycles; ``residual_norm`` ``max |b - op x|`` under
            ``stop_gradient`` (no tangent); ``converged``
            whether ``residual_norm <= atol + rtol max |b|``.

        Raises
        ------
        ValueError
            If ``op`` is not tagged symmetric (trace time).

        Notes
        -----
        ``x_{k+1} = x_k + MG(0, b - A x_k)`` until ``max |b - A x_k| <= atol + rtol max |b|`` or ``max_cycles``
        cycles. The derivative is the implicit one, ``dx = A^{-1} (db - dA x)``, with the transpose solve equal to
        the solve (``symmetric=True``).
        """
        if not lx.is_symmetric(op):
            raise ValueError("MultigridSolver.solve requires an operator tagged symmetric_tag")
        rhs_b = cast(Array, b)
        dtype = rhs_b.dtype
        rtol, atol, max_cycles = self.rtol, self.atol, self.max_cycles
        guess = None if x0 is None else jax.lax.stop_gradient(jnp.asarray(cast(Array, x0), dtype=dtype))

        def run(matvec: Any, rhs: Float[Array, "nx ny"]) -> tuple[Float[Array, "nx ny"], Int[Array, ""]]:
            zero = jnp.zeros_like(rhs)
            limit = atol + rtol * jnp.max(jnp.abs(rhs))
            start = zero
            if guess is not None:
                better = jnp.max(jnp.abs(rhs - matvec(guess))) < jnp.max(jnp.abs(rhs))
                start = jnp.where(better, guess, zero)

            def cond(carry: tuple[Array, Array, Array]) -> Array:
                _, r, k = carry
                return (jnp.max(jnp.abs(r)) > limit) & (k < max_cycles)

            def body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
                x, r, k = carry
                x = x + self.cycle_once(zero, r)
                return x, rhs - matvec(x), k + 1

            init = (start, rhs - matvec(start), jnp.zeros((), dtype=jnp.int32))
            x, _, k = jax.lax.while_loop(cond, body, init)
            return x, k

        value, steps = cast(
            tuple[Array, Array], jax.lax.custom_linear_solve(op.mv, rhs_b, run, symmetric=True, has_aux=True)
        )
        applied = cast(Array, op.mv(jax.lax.stop_gradient(value)))
        resid = jax.lax.stop_gradient(jnp.max(jnp.abs(rhs_b - applied)))
        limit = jax.lax.stop_gradient(atol + rtol * jnp.max(jnp.abs(rhs_b)))
        converged = resid <= limit
        if self.throw:
            value = cast(
                Array, eqx.error_if(value, jnp.logical_not(converged), "MultigridSolver did not converge in max_cycles")
            )
        return LinearSolution(
            value=value, num_steps=jax.lax.stop_gradient(steps), residual_norm=resid, converged=converged
        )

    def as_preconditioner(self, dtype: Any) -> lx.FunctionLinearOperator:
        """Return one preconditioner cycle from zero, ``v -> MG_sym(0, v)``, as a lineax operator.

        Parameters
        ----------
        dtype : dtype
            Floating dtype of the input structure.

        Returns
        -------
        lineax.FunctionLinearOperator
            Operator on arrays of shape ``grid.shape``. It uses the preconditioner cycle (restriction ``P^T / 4``,
            reverse-order post-smoothing), not the solve cycle. Tagged symmetric and positive semi-definite for V
            and W cycles with ``pre_sweeps == post_sweeps`` (``M^{-1} = (I - E) A^{-1}`` with an A-self-adjoint
            propagator ``E`` of spectral radius below 1), untagged otherwise.
        """
        levels = self._hierarchy()

        def apply(v: Float[Array, "nx ny"]) -> Float[Array, "nx ny"]:
            return self._cycle(levels, 0, jnp.zeros_like(v), v, self.cycle, True)

        structure = jax.ShapeDtypeStruct(self.problem.grid.shape, jnp.dtype(dtype))
        tags: frozenset[object] = _SPD_TAGS if self._symmetric() else frozenset()
        return lx.FunctionLinearOperator(apply, structure, tags=tags)
