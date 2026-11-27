"""BCOO export helpers: materialize, wrap and probe linear operators as sparse matrices.

Discretization
    None. The helpers convert a ``lineax`` operator ``A`` (``m x n``) to a ``jax.experimental.sparse``
    BCOO matrix with static ``nse`` (stored entries), wrap a BCOO matrix back into a
    ``FunctionLinearOperator``, and recover a BCOO matrix from matrix-vector products only by
    compressed column probing (Curtis, Powell and Reid 1974; Coleman and More 1983).

Design order
    Not applicable. ``to_bcoo`` and ``probe_bcoo`` reproduce the entries of ``A`` up to the
    round-off of the underlying matvecs; the matvec of ``bcoo_operator`` is a sum of at most
    ``max_i nnz(row i)`` products per row.

AD modes
    ``bcoo_operator`` is a linear map whose ``jvp`` and reverse mode (BCOO matvec transpose rule)
    are supported, with respect to the vector and the stored values. ``probe_bcoo`` is differentiable
    with respect to everything ``op.mv`` closes over (the probe vectors are constants). ``to_bcoo``
    builds its sparsity pattern from concrete values and must run outside ``jit``.

Invariants
    ``nse`` is static: ``probe_bcoo`` returns exactly ``len(pattern)`` entries in pattern order;
    dtypes are those of the operator (float32 stays float32); one matvec per color.

Limitations
    Export helpers for small problems and Phase 07 consumers. ``to_bcoo`` materializes a dense
    ``m x n`` matrix, so it costs ``O(m n)`` memory and ``n`` matvecs. ``probe_bcoo`` requires a
    structurally exact ``pattern`` (every nonzero of ``A`` listed) and concrete ``colors`` and
    ``pattern`` (validated with NumPy outside ``jit``); entries of ``A`` outside the pattern are
    silently dropped. Duplicate pattern entries are stored twice (BCOO sums them).
"""

# why: lineax ships no py.typed, and jax.experimental.sparse plus partially Unknown jax.numpy
# signatures trip strict member checks
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false

from typing import cast

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jax.experimental import sparse as jsparse
from jaxtyping import Array, Float, Int

__all__ = ["bcoo_operator", "probe_bcoo", "to_bcoo"]


def to_bcoo(op: lx.AbstractLinearOperator) -> jsparse.BCOO:
    """Materialize ``op`` and convert it to a BCOO matrix holding its nonzero entries.

    Parameters
    ----------
    op : lineax.AbstractLinearOperator
        Linear operator with flat vector input and output structures (``m`` outputs, ``n`` inputs).

    Returns
    -------
    jax.experimental.sparse.BCOO
        Matrix of shape ``(m, n)`` and the dtype of ``op``, ``nse`` equal to the number of exactly
        nonzero entries.

    Notes
    -----
    ``A = op.as_matrix()`` then ``BCOO.fromdense(A)``. ``nse`` is inferred from concrete values,
    so the call must happen outside ``jit`` (under ``jit`` JAX raises its own concretization
    error).

    References
    ----------
    - Saad, Y. (2003), Iterative Methods for Sparse Linear Systems, 2nd ed., SIAM, sec. 3.4.
      doi:10.1137/1.9780898718003
    """
    dense: Array = op.as_matrix()
    return jsparse.BCOO.fromdense(dense)


def bcoo_operator(m: jsparse.BCOO, tags: frozenset[object]) -> lx.FunctionLinearOperator:
    """Wrap a BCOO matrix as a ``lineax`` linear operator ``v -> m @ v``.

    Parameters
    ----------
    m : jax.experimental.sparse.BCOO
        Matrix of shape ``(rows, cols)``.
    tags : frozenset
        ``lineax`` structure tags (for example ``lineax.symmetric_tag``) the caller asserts hold
        for ``m``; they are not verified.

    Returns
    -------
    lineax.FunctionLinearOperator
        Operator with input structure ``(cols,)`` and the dtype of ``m``.

    Raises
    ------
    ValueError
        If ``m`` is not a two-dimensional matrix.

    Notes
    -----
    The operator applies the sparse matvec ``(m v)_i = sum_k m_ik v_k`` over stored entries only.
    """
    if m.ndim != 2:
        raise ValueError(f"m must be a 2D BCOO matrix, got ndim={m.ndim}")
    struct = jax.ShapeDtypeStruct((m.shape[1],), m.dtype)

    def matvec(v: Float[Array, " n"]) -> Float[Array, " m"]:
        return cast("Array", m @ v)

    return lx.FunctionLinearOperator(matvec, struct, tags)


def probe_bcoo(op: lx.AbstractLinearOperator, colors: Int[Array, " n"], pattern: Int[Array, "nse 2"]) -> jsparse.BCOO:
    """Recover a sparse matrix from one matvec per color (compressed column probing).

    Parameters
    ----------
    op : lineax.AbstractLinearOperator
        Linear operator with flat vector structures, ``m`` outputs and ``n`` inputs.
    colors : jax.Array of int, shape (n,)
        Color of each column, values in ``0..n_colors-1``. Columns of one color must not share a
        row in ``pattern``.
    pattern : jax.Array of int, shape (nse, 2)
        Sparsity pattern, rows ``(i, j)`` of the entries of ``A`` to recover.

    Returns
    -------
    jax.experimental.sparse.BCOO
        Matrix of shape ``(m, n)`` with ``nse = len(pattern)`` entries in pattern order.

    Raises
    ------
    ValueError
        If ``len(colors) != n``, a color is negative, a pattern index is out of range, or two
        columns of one color share a row in ``pattern``.

    Notes
    -----
    With the seed vector ``s_c = sum_{j: color(j) = c} e_j``, the product ``w_c = A s_c`` has
    ``(w_c)_i = A_ij`` whenever column ``j`` is the only column of color ``c`` with an entry in
    row ``i``. The entry ``A_ij`` is therefore read from ``w_{color(j)}[i]``; the cost is
    ``n_colors`` matvecs instead of ``n``. The structural check runs in NumPy, so ``colors`` and
    ``pattern`` must be concrete.

    References
    ----------
    - Curtis, A. R., Powell, M. J. D., Reid, J. K. (1974), On the estimation of sparse Jacobian
      matrices, IMA J. Appl. Math. 13, 117-119. doi:10.1093/imamat/13.1.117
    - Coleman, T. F., More, J. J. (1983), Estimation of sparse Jacobian matrices and graph coloring
      problems, SIAM J. Numer. Anal. 20, 187-209. doi:10.1137/0720013
    """
    n_rows, n_cols = op.out_size(), op.in_size()
    col_np = np.asarray(colors)
    pat_np = np.asarray(pattern)
    if col_np.shape != (n_cols,):
        raise ValueError(f"colors must have shape ({n_cols},), got {col_np.shape}")
    if col_np.size and col_np.min() < 0:
        raise ValueError("colors must be non-negative")
    if pat_np.size and (
        pat_np[:, 0].min() < 0 or pat_np[:, 0].max() >= n_rows or pat_np[:, 1].min() < 0 or pat_np[:, 1].max() >= n_cols
    ):
        raise ValueError(f"pattern entries out of range for a {n_rows} x {n_cols} operator")
    entries = np.unique(pat_np, axis=0) if pat_np.size else pat_np
    slots = {(int(i), int(col_np[j])) for i, j in entries}
    if len(slots) != len(entries):
        raise ValueError("pattern has two columns of one color sharing a row (colors/pattern conflict)")
    n_colors = int(col_np.max()) + 1 if col_np.size else 0
    dtype = cast("jnp.dtype", op.out_structure().dtype)

    def matvec(v: Array) -> Array:
        return cast("Array", op.mv(v))

    seeds = jnp.asarray(col_np[None, :] == np.arange(n_colors)[:, None], dtype=dtype)
    products = jax.vmap(matvec)(seeds)
    data = products[col_np[pat_np[:, 1]], pat_np[:, 0]]
    return jsparse.BCOO((data, jnp.asarray(pat_np, dtype=jnp.int32)), shape=(n_rows, n_cols))
