"""Sparse direct linear solver on a static CSR pattern, with implicit differentiation.

Discretization
    None. ``SparsePattern`` maps the stacked element matrices of a finite element form (global row and column
    index per entry) onto the compressed sparse row (CSR) storage of the free-free block ``A_FF``: the entries
    whose row and column are free are kept, duplicates (the same global pair from several cells) are summed by
    ``jax.ops.segment_sum`` into their CSR slot, and the CSR of ``A_FF^T`` is a permutation of the same values.
    The pattern is computed once in NumPy (float64-free integer work) from concrete indices. ``SparseDirect``
    factorizes those values with ``jax.experimental.sparse.linalg.spsolve`` (SciPy SuperLU on CPU through a host
    callback, cuSolver QR on GPU) and is called only inside ``jax.lax.custom_linear_solve``, whose matvec is the
    matrix-free operator ``op.mv``.

Design order
    Not applicable (direct method). Sparse LU with partial pivoting is backward stable: the computed ``x`` solves
    ``(A + dA) x = b`` with ``|dA| <= gamma_{3n} |L||U|`` (Higham 2002, Thm 9.4), so residuals are at round-off of
    the summed term magnitudes ``|A||x| + |b|``.

AD modes
    ``jvp`` and reverse mode (``vjp_implicit``) through ``jax.lax.custom_linear_solve``: ``dx = A^{-1} (db - dA
    x)`` with ``dA x`` the tangent of ``op.mv``, and the cotangent solve uses the precomputed transposed CSR (or
    the forward solve when ``symmetric``). The stored ``values`` are under ``stop_gradient``: they only select the
    factorization, and every derivative (load, coefficients, node coordinates) flows through ``op.mv``.

Invariants
    ``num_steps`` is 0; ``x0`` is ignored; the solution has the dtype of ``b`` (float32 stays float32);
    ``residual_norm = max |op x - b|`` under ``stop_gradient``; ``converged = isfinite(residual_norm)``. The
    pattern's CSR rows are sorted by column and contain every free-free pair present in some element matrix.

Limitations
    ``spsolve`` has no batching rule, so ``jax.vmap``, ``jax.jacfwd``, ``jax.jacrev`` and ``jax.hessian`` of a
    function containing a ``SparseDirect`` solve raise ``NotImplementedError`` ("Batching rule for 'spsolve' not
    implemented"); ``jax.jvp``, ``jax.vjp`` and ``jax.grad`` of a scalar work. ``spsolve`` is a
    ``jax.experimental`` API (pinned with jax 0.12.0.1). ``values`` must be the CSR values of the operator applied
    by ``op.mv`` (the solver does not check this; a mismatch gives a wrong solution with a large
    ``residual_norm``). The pattern is built outside ``jit`` from concrete indices.

References
----------
- Higham, N. J. (2002), Accuracy and Stability of Numerical Algorithms, 2nd ed., SIAM, ch. 9.
  doi:10.1137/1.9780898718027
- Li, X. S. (2005), An overview of SuperLU: algorithms, implementation, and user interface, ACM Trans. Math.
  Softw. 31(3), 302-325. doi:10.1145/1089014.1089017
"""

# why: lineax ships no py.typed, and jax.experimental.sparse plus partially Unknown jax.numpy
# signatures trip strict member checks
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false

from collections.abc import Callable
from typing import cast

import equinox as eqx
import jax
import jax.experimental.sparse.linalg as jsl
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Float, Int

from cfdlab.core.interfaces import AbstractLinearSolver, LinearSolution, PyTree

__all__ = ["SparseDirect", "SparsePattern"]


def _concrete_index(name: str, a: Int[Array, "..."]) -> np.ndarray:
    """Concrete int64 copy of an index array (raises ValueError when traced)."""
    try:
        return np.asarray(a, dtype=np.int64)
    except jax.errors.TracerArrayConversionError as err:
        raise ValueError(f"{name} must be concrete (the pattern is static; build it outside jit)") from err


def _check_free(name: str, free: np.ndarray, n: int) -> None:
    if free.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {free.shape}")
    if free.size > 1 and not bool(np.all(np.diff(free) > 0)):
        raise ValueError(f"{name} must be sorted and unique")
    if free.size and (free[0] < 0 or free[-1] >= n):
        raise ValueError(f"{name} index out of range [0, {n}): min {free.min()}, max {free.max()}")


def _indptr(counts: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)


class SparsePattern(eqx.Module):
    """Final. Static CSR pattern of the free-free block of a sum of element matrices.

    Parameters
    ----------
    rows, cols : Array of shape ``(n_cells, m, m2)``
        Global row (test) and column (trial) index of every entry of the stacked element matrices; concrete.
    free : Array of shape ``(nf,)``
        Free row indices, sorted and unique, in ``[0, shape[0])``; local row ``i`` of the block is ``free[i]``.
    shape : tuple of int
        ``(n_test, n_trial)``, the size of the full (unconstrained) operator.
    symmetric : bool, optional
        Static flag passed to ``jax.lax.custom_linear_solve``: the caller asserts that the block is symmetric
        (then the transpose solve is the forward solve). Default False.
    free_cols : Array of shape ``(nf2,)``, optional
        Free column indices (default ``free``); must have the length of ``free`` (square block).

    Attributes
    ----------
    keep : Array of shape ``(nk,)``
        Flat indices into ``element_matrices.reshape(-1)`` of the entries in the free-free block.
    segment : Array of shape ``(nk,)``
        CSR slot of each kept entry (duplicates share a slot and are summed).
    indices, indptr : Array
        CSR column indices (sorted per row) and row pointer of the block.
    transpose_perm, transpose_indices, transpose_indptr : Array
        CSR of the transposed block: values ``v[transpose_perm]`` with these indices and row pointer.
    nnz : int
        Number of stored entries (static).
    symmetric : bool
        See above (static).

    Raises
    ------
    ValueError
        If ``free`` (or ``free_cols``) is not sorted and unique or has an index out of range, if ``rows`` or
        ``cols`` has an index out of range, if ``free_cols`` has a different length, or if an index array is
        traced.

    Notes
    -----
    With ``loc(g)`` the local index of a free global index ``g``, entry ``(c, a, b)`` lands in slot
    ``(loc(rows[c, a, b]), loc(cols[c, a, b]))``; the slots are the sorted unique keys ``i nf + j``, which is
    CSR order. ``values`` computes ``v_s = sum_{k: segment_k = s} E_flat[keep_k]``.
    """

    keep: Int[Array, " nk"]
    segment: Int[Array, " nk"]
    indices: Int[Array, " nnz"]
    indptr: Int[Array, " nf1"]
    transpose_perm: Int[Array, " nnz"]
    transpose_indices: Int[Array, " nnz"]
    transpose_indptr: Int[Array, " nf1"]
    nnz: int = eqx.field(static=True)
    symmetric: bool = eqx.field(static=True)

    def __init__(
        self,
        rows: Int[Array, "n_cells m m2"],
        cols: Int[Array, "n_cells m m2"],
        free: Int[Array, " nf"],
        shape: tuple[int, int],
        *,
        symmetric: bool = False,
        free_cols: Int[Array, " nf2"] | None = None,
    ) -> None:
        n_test, n_trial = int(shape[0]), int(shape[1])
        r_np, c_np = _concrete_index("rows", rows).reshape(-1), _concrete_index("cols", cols).reshape(-1)
        fr = _concrete_index("free", free)
        _check_free("free", fr, n_test)
        fc = fr if free_cols is None else _concrete_index("free_cols", free_cols)
        if free_cols is not None:
            _check_free("free_cols", fc, n_trial)
            if fc.size != fr.size:
                raise ValueError(f"free_cols has {fc.size} entries, free has {fr.size} (the block must be square)")
        for name, idx, n in (("rows", r_np, n_test), ("cols", c_np, n_trial)):
            if idx.size and (idx.min() < 0 or idx.max() >= n):
                raise ValueError(f"{name} index out of range [0, {n}): min {idx.min()}, max {idx.max()}")
        nf = fr.size
        loc_r = np.full(n_test, -1, dtype=np.int64)
        loc_r[fr] = np.arange(nf)
        loc_c = np.full(n_trial, -1, dtype=np.int64)
        loc_c[fc] = np.arange(nf)
        lr, lc = loc_r[r_np], loc_c[c_np]
        keep = np.flatnonzero((lr >= 0) & (lc >= 0))
        key = lr[keep] * nf + lc[keep]
        uniq, segment = np.unique(key, return_inverse=True)
        row_of, col_of = uniq // max(nf, 1), uniq % max(nf, 1)
        perm = np.argsort(col_of * nf + row_of, kind="stable")
        dtype = jnp.asarray(rows).dtype
        self.keep = jnp.asarray(keep, dtype=dtype)
        self.segment = jnp.asarray(segment.reshape(-1), dtype=dtype)
        self.indices = jnp.asarray(col_of, dtype=dtype)
        self.indptr = jnp.asarray(_indptr(np.bincount(row_of, minlength=nf)), dtype=dtype)
        self.transpose_perm = jnp.asarray(perm, dtype=dtype)
        self.transpose_indices = jnp.asarray(row_of[perm], dtype=dtype)
        self.transpose_indptr = jnp.asarray(_indptr(np.bincount(col_of, minlength=nf)), dtype=dtype)
        self.nnz = int(uniq.size)
        self.symmetric = bool(symmetric)

    def values(self, element_matrices: Float[Array, "n_cells m m2"]) -> Float[Array, " nnz"]:
        """Return the CSR values of the free-free block (duplicates summed).

        Parameters
        ----------
        element_matrices : Array of shape ``(n_cells, m, m2)``
            Stacked element matrices with the index layout of ``rows`` and ``cols``.

        Returns
        -------
        Array of shape ``(nnz,)``
            ``segment_sum`` of the kept entries, in CSR order, dtype of the input (linear and differentiable).
        """
        flat = element_matrices.reshape(-1)[self.keep]
        return jax.ops.segment_sum(flat, self.segment, num_segments=self.nnz)


class SparseDirect(AbstractLinearSolver):
    """Final. Sparse direct solve of ``op x = b`` on a static CSR pattern (``spsolve`` in ``custom_linear_solve``).

    Parameters
    ----------
    pattern : SparsePattern
        CSR pattern of the operator (and of its transpose).
    values : Array of shape ``(nnz,)``
        CSR values of the operator applied by ``op.mv``, in pattern order (usually
        ``pattern.values(form.element_matrices(params))``).

    Notes
    -----
    ``solve`` returns ``x = custom_linear_solve(op.mv, b, solve=s, transpose_solve=t, symmetric)`` with
    ``s(_, r) = spsolve(v, indices, indptr, r)`` and ``t(_, r) = spsolve(v[transpose_perm], transpose_indices,
    transpose_indptr, r)``, ``v = stop_gradient(values)``. By the implicit function theorem the tangent is
    ``A^{-1} (db - dA x)`` and the cotangent ``A^{-T} g``, so no derivative passes through the factorization.

    References
    ----------
    - Higham, N. J. (2002), Accuracy and Stability of Numerical Algorithms, 2nd ed., SIAM, Thm 9.4.
      doi:10.1137/1.9780898718027
    """

    pattern: SparsePattern
    values: Float[Array, " nnz"]

    def solve(self, op: lx.AbstractLinearOperator, b: PyTree, *, x0: PyTree | None = None) -> LinearSolution:
        """Solve ``op x = b`` by sparse LU of the stored CSR values.

        Parameters
        ----------
        op : lineax.AbstractLinearOperator
            Matrix-free operator whose matrix has CSR values ``values`` on ``pattern``.
        b : PyTree
            Right-hand side with the output structure of ``op`` (flattened to one vector internally).
        x0 : PyTree, optional
            Ignored (direct solve).

        Returns
        -------
        LinearSolution
            ``value`` the solution (structure and dtype of ``b``), ``num_steps`` 0, ``residual_norm`` the max-norm
            of ``op x - b`` under ``stop_gradient``, ``converged`` true when it is finite.
        """
        del x0
        p = self.pattern
        flat_b, unravel = ravel_pytree(b)
        v = jax.lax.stop_gradient(self.values).astype(flat_b.dtype)

        def matvec(x: Array) -> Array:
            return ravel_pytree(op.mv(unravel(x)))[0]

        def forward(_: Callable[[Array], Array], r: Array) -> Array:
            return cast(Array, jsl.spsolve(v, p.indices, p.indptr, r, tol=0))

        def transpose(_: Callable[[Array], Array], r: Array) -> Array:
            return cast(Array, jsl.spsolve(v[p.transpose_perm], p.transpose_indices, p.transpose_indptr, r, tol=0))

        x = cast(
            Array,
            jax.lax.custom_linear_solve(matvec, flat_b, forward, transpose_solve=transpose, symmetric=p.symmetric),
        )
        resid = matvec(jax.lax.stop_gradient(x)) - flat_b
        norm = jax.lax.stop_gradient(jnp.max(jnp.abs(resid), initial=0.0))
        return LinearSolution(
            value=unravel(x),
            num_steps=jnp.zeros((), dtype=jnp.int32),
            residual_norm=norm,
            converged=jnp.isfinite(norm),
        )
