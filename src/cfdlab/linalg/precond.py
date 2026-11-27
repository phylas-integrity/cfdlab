# why: lineax ships no py.typed, and partially Unknown jax.numpy signatures trip strict member checks
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
"""Matrix-free smoothers and preconditioners for the cell-centered ``PoissonProblem`` operator.

Discretization
    None of its own. Every map is a stationary splitting iteration on ``A = problem.apply`` with the
    diagonal ``D = problem.diagonal()``: weighted (damped) Jacobi ``u <- u + w D^{-1} (f - A u)`` and
    red-black Gauss-Seidel, where cells are colored by ``(sum of cell indices) mod 2`` and each color is
    updated simultaneously by ``u <- u + P_c D^{-1} (f - A u)`` (``P_c`` the color mask). For the 5-point
    (2D) or 2d+1-point stencil the colors decouple, so the simultaneous update equals the sequential
    Gauss-Seidel update ``u <- u + (D + L)^{-1} (f - A u)`` in red-black ordering (Saad 2003, section 4.1;
    Briggs, Henson and McCormick 2000, chapter 2).

    ``SymmetricGaussSeidelPreconditioner`` applies ``sweeps`` forward red-black sweeps and then ``sweeps``
    reverse (black-red) sweeps from a zero start. For ``sweeps = 1`` this is the SSOR(1) preconditioner
    ``M = (D + L) D^{-1} (D + U)`` in red-black ordering, the matrix-free analogue of ILU(0) for the
    5-point stencil (Saad 2003, section 10.2). ``JacobiPreconditioner`` is ``M^{-1} v = v / diagonal``.

Design order
    Not applicable (iterative maps). Each sweep costs two (Gauss-Seidel) or one (Jacobi) applications of
    ``problem.apply``.

AD modes
    Not claimed (contract section 8: preconditioners and smoothers are forward-only components). The maps
    are pure ``jax.numpy`` with ``lax.fori_loop`` over a static count, so forward and reverse mode work and
    are exact (each map is linear in ``u``, ``f`` and ``v``), but no solver relies on differentiating them.

Invariants
    Both smoothers are consistent: the solution of ``A u = f`` is a fixed point. The preconditioner
    operators are linear, tagged symmetric and positive semi-definite, and are symmetric positive definite
    when ``A`` is: the forward and reverse color updates ``E_c = I - P_c D^{-1} A`` are self-adjoint in the
    ``A`` inner product, so the palindromic product ``E = E_r E_b ... E_b E_r`` is too and
    ``M^{-1} = (I - E) A^{-1}`` is symmetric. Outputs keep the dtype of ``u`` (smoothers) or of the
    operator structure (preconditioners); the float64 diagonal never promotes float32 data.

Limitations
    Only the operator of ``PoissonProblem`` (any dimension, any side kinds). The red-black update equals
    Gauss-Seidel only when the colors decouple, which fails on a periodic axis with an odd cell count
    (the map is then a two-color block Jacobi iteration; still symmetric). A positive diagonal is
    required (every ``n_d >= 2`` or ``sigma > 0``). No line or block smoothers, no ILU with fill.

References
----------
- Saad, Y. (2003). Iterative Methods for Sparse Linear Systems, 2nd ed. doi:10.1137/1.9780898718003
- Briggs, W. L., Henson, V. E. and McCormick, S. F. (2000). A Multigrid Tutorial, 2nd ed.
  doi:10.1137/1.9780898719505
"""

from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float

from cfdlab.linalg.poisson import PoissonProblem

__all__ = [
    "JacobiPreconditioner",
    "SymmetricGaussSeidelPreconditioner",
    "red_black_gauss_seidel",
    "weighted_jacobi",
]

_SPD_TAGS = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})


def _red_mask(shape: tuple[int, ...], dtype: Any) -> Float[Array, "*shape"]:
    """Return 1 on red cells (``sum of indices`` even) and 0 on black cells."""
    parity = jnp.sum(jnp.indices(shape), axis=0) % 2
    return jnp.asarray(parity == 0, dtype=dtype)


def red_black_gauss_seidel(
    problem: PoissonProblem, u: Float[Array, "*shape"], f: Float[Array, "*shape"], sweeps: int, reverse: bool
) -> Float[Array, "*shape"]:
    """Apply ``sweeps`` red-black Gauss-Seidel sweeps to ``A u = f`` (red then black; black then red if ``reverse``).

    Parameters
    ----------
    problem : PoissonProblem
        Operator ``A = problem.apply`` with positive diagonal ``D = problem.diagonal()``.
    u : Array of shape ``grid.shape``
        Initial iterate; its dtype is kept.
    f : Array of shape ``grid.shape``
        Right-hand side (cast to the dtype of ``u``).
    sweeps : int
        Number of sweeps, ``>= 0`` (static); ``0`` returns ``u``.
    reverse : bool
        Static flag; if true each sweep updates the black cells first.

    Returns
    -------
    Array of shape ``grid.shape``
        Iterate after ``sweeps`` sweeps, dtype of ``u``.

    Raises
    ------
    ValueError
        If ``sweeps < 0`` (or the shapes differ from ``grid.shape``, raised by ``problem.apply``).

    Notes
    -----
    Color update ``u <- u + P_c D^{-1} (f - A u)`` with ``P_c`` the mask of color ``c``; one sweep is the
    Gauss-Seidel step ``u <- u + (D + L)^{-1} (f - A u)`` in red-black ordering (``D + U`` if ``reverse``)
    when the colors decouple (Saad 2003, section 4.1).

    References
    ----------
    - Saad, Y. (2003). doi:10.1137/1.9780898718003
    """
    if sweeps < 0:
        raise ValueError(f"sweeps must be >= 0, got {sweeps}")
    dtype = u.dtype
    f = f.astype(dtype)
    inv_diag = (1.0 / problem.diagonal()).astype(dtype)
    red = _red_mask(problem.grid.shape, dtype)
    first, second = (1.0 - red, red) if reverse else (red, 1.0 - red)

    def color(v: Float[Array, "*shape"], mask: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
        return v + mask * inv_diag * (f - problem.apply(v))

    def sweep(_: Any, v: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
        return color(color(v, first), second)

    if sweeps == 0:
        return u
    out = cast(Array, jax.lax.fori_loop(0, sweeps, sweep, u))
    return out


def weighted_jacobi(
    problem: PoissonProblem, u: Float[Array, "*shape"], f: Float[Array, "*shape"], sweeps: int, weight: float
) -> Float[Array, "*shape"]:
    """Apply ``sweeps`` weighted Jacobi sweeps ``u <- u + weight D^{-1} (f - A u)`` to ``A u = f``.

    Parameters
    ----------
    problem : PoissonProblem
        Operator ``A = problem.apply`` with positive diagonal ``D = problem.diagonal()``.
    u : Array of shape ``grid.shape``
        Initial iterate; its dtype is kept.
    f : Array of shape ``grid.shape``
        Right-hand side (cast to the dtype of ``u``).
    sweeps : int
        Number of sweeps, ``>= 0`` (static); ``0`` returns ``u``.
    weight : float
        Damping factor in ``(0, 1]`` (static). ``4/5`` is the optimal
        smoothing weight in 2D, ``2/3`` in 1D (Briggs, Henson and McCormick 2000, chapter 2).

    Returns
    -------
    Array of shape ``grid.shape``
        Iterate after ``sweeps`` sweeps, dtype of ``u``.

    Raises
    ------
    ValueError
        If ``sweeps < 0`` or ``weight`` is outside ``(0, 1]``.

    Notes
    -----
    Error propagation ``e <- (I - w D^{-1} A) e``; for symmetric positive definite ``A`` the iteration
    converges for ``0 < w < 2 / lambda_max(D^{-1} A)`` (Saad 2003, section 4.1).

    References
    ----------
    - Saad, Y. (2003). doi:10.1137/1.9780898718003
    - Briggs, W. L., Henson, V. E. and McCormick, S. F. (2000). doi:10.1137/1.9780898719505
    """
    if sweeps < 0:
        raise ValueError(f"sweeps must be >= 0, got {sweeps}")
    w = float(weight)
    if not 0.0 < w <= 1.0:
        raise ValueError(f"weight must lie in (0, 1], got {weight}")
    dtype = u.dtype
    f = f.astype(dtype)
    scaled_inv_diag = (w / problem.diagonal()).astype(dtype)

    def sweep(_: Any, v: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
        return v + scaled_inv_diag * (f - problem.apply(v))

    if sweeps == 0:
        return u
    out = cast(Array, jax.lax.fori_loop(0, sweeps, sweep, u))
    return out


class JacobiPreconditioner(eqx.Module):
    """Final. Diagonal (Jacobi) preconditioner ``M^{-1} v = v / diagonal``.

    Parameters
    ----------
    diagonal : Array
        Diagonal of the operator, e.g. ``problem.diagonal()``; must be positive entrywise. It may be traced,
        so there is no construction check.

    Notes
    -----
    ``M = diag(A)``; with a positive diagonal ``M^{-1}`` is symmetric positive definite and is a valid CG
    preconditioner. It undoes a diagonal scaling ``S A S`` exactly (Saad 2003, section 10.2).

    References
    ----------
    - Saad, Y. (2003). doi:10.1137/1.9780898718003
    """

    diagonal: Float[Array, "*shape"]

    def operator(self, dtype: Any) -> lx.FunctionLinearOperator:
        """Return ``v -> v / diagonal`` as a lineax operator tagged symmetric and positive semi-definite.

        Parameters
        ----------
        dtype : dtype
            Floating dtype of the solve; ``diagonal`` is cast to it, so a float32 solve gets a float32
            preconditioner even from a float64 diagonal.

        Returns
        -------
        lineax.FunctionLinearOperator
            Operator on arrays of the shape of ``diagonal`` and dtype ``dtype``.
        """
        diagonal = self.diagonal.astype(jnp.dtype(dtype))

        def apply(v: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
            return v / diagonal

        structure = jax.ShapeDtypeStruct(diagonal.shape, diagonal.dtype)
        return lx.FunctionLinearOperator(apply, structure, tags=_SPD_TAGS)


class SymmetricGaussSeidelPreconditioner(eqx.Module):
    """Final. Matrix-free red-black symmetric Gauss-Seidel ("ILU-like", SSOR(1) for ``sweeps = 1``) preconditioner.

    Parameters
    ----------
    problem : PoissonProblem
        Operator ``A`` to precondition (positive diagonal required).
    sweeps : int
        Forward and reverse red-black sweeps per application, ``>= 1`` (static).

    Raises
    ------
    ValueError
        At construction if ``sweeps < 1``.

    Notes
    -----
    ``M^{-1} v`` is ``sweeps`` forward red-black sweeps on ``A u = v`` from ``u = 0`` followed by ``sweeps``
    reverse (black-red) sweeps. For ``sweeps = 1``,
    ``M^{-1} = (D + U)^{-1} D (D + L)^{-1}``, i.e. ``M = (D + L) D^{-1} (D + U)`` in red-black ordering
    (Saad 2003, section 10.2). In general ``M^{-1} = (I - E) A^{-1}`` with the palindromic error propagator
    ``E = (E_r E_b)^s (E_b E_r)^s``, ``E_c = I - P_c D^{-1} A``; ``M^{-1}`` is symmetric, and positive definite
    when ``A`` is.

    References
    ----------
    - Saad, Y. (2003). doi:10.1137/1.9780898718003
    """

    problem: PoissonProblem
    sweeps: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration (ValueError)."""
        if self.sweeps < 1:
            raise ValueError(f"sweeps must be >= 1, got {self.sweeps}")

    def operator(self, dtype: Any) -> lx.FunctionLinearOperator:
        """Return ``M^{-1}`` as a lineax operator tagged symmetric and positive semi-definite.

        Parameters
        ----------
        dtype : dtype
            Floating dtype of the input structure.

        Returns
        -------
        lineax.FunctionLinearOperator
            Operator on arrays of shape ``grid.shape``.
        """
        problem, sweeps = self.problem, self.sweeps

        def apply(v: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
            u = red_black_gauss_seidel(problem, jnp.zeros_like(v), v, sweeps, False)
            return red_black_gauss_seidel(problem, u, v, sweeps, True)

        structure = jax.ShapeDtypeStruct(problem.grid.shape, jnp.dtype(dtype))
        return lx.FunctionLinearOperator(apply, structure, tags=_SPD_TAGS)
