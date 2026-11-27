"""Matrix-free bilinear forms (mass, diffusion, viscous, divergence) and the load form on Lagrange spaces.

Discretization
    Galerkin forms ``a(u, v)`` on ``cfdlab.fem.space.FunctionSpace`` trial and test spaces, applied cell by cell:
    gather the local coefficients ``u_e``, apply the local action ``element_apply`` (a quadrature sum with the
    traced ``ElementGeometry``), scatter-add into the global vector. Local actions (``G`` physical gradients,
    ``phi`` / ``psi`` reference values, ``w`` the weights ``w_q det J_q``):

    - mass ``y_a = sum_q w_q c_q phi_qa sum_b phi_qb u_b`` (per component);
    - diffusion ``y_a = sum_q w_q kappa_q G_qa . (sum_b G_qb u_b)``;
    - viscous ``A[(a,i),(b,j)] = sum_q w_q eta_q (delta_ij G_qa . G_qb + G_qaj G_qbi)``, the ``2 eps(u) : eps(v)``
      form (natural condition: zero traction);
    - divergence ``B[c,(b,j)] = -sum_q w_q psi_qc G_qbj`` (``-int q div u``), on the trial rule's points;
    - load ``b_a = sum_q w_q f(x_q) phi_qa``.

    Coefficients ``c``, ``kappa``, ``eta`` and ``f`` are callables of the physical quadrature points in
    ``params`` (``c`` and ``kappa`` default to 1). Element matrices are ``jax.jacfwd`` of the (linear) local
    action; ``to_bcoo`` exports every element entry (duplicates summed by BCOO); ``pattern`` gives the static
    free-free CSR pattern of ``cfdlab.linalg.sparse_direct``. Vector fields interleave components (``d a + i``).
Design order
    Exact integration of polynomial integrands up to the rule degree (``2p + 3`` by default; Brenner and Scott
    2008, ch. 4); the forms are consistent, so Galerkin solutions converge at the interpolation order.
AD modes
    Pure ``jnp``: ``jvp``, reverse mode and ``vmap`` of ``apply``, ``element_matrices``, ``to_bcoo`` data and the
    load with respect to the coefficients, arrays closed over by the coefficient callables and ``mesh.nodes``
    (shape derivatives). Index arrays (dof maps, patterns) are setup-time constants.
Invariants
    ``apply`` is linear in ``u`` and equals the exported BCOO matvec; ``1^T M 1 = |Omega|``; diffusion rows sum
    to zero and the matrix is symmetric positive semidefinite with the constants as kernel; rigid motions are in
    the viscous kernel; mass, diffusion and viscous forms on one space are symmetric.
Limitations
    2D only (``# PHASE2:`` 3D cells). The divergence form evaluates the test basis on the trial rule, so both
    spaces must share the mesh. ``pattern`` is NumPy setup work (concrete indices, outside ``jit``); it flags a
    pattern symmetric only for a symmetric form whose trial and test are the same space with equal free sets.

References
----------
- T. J. R. Hughes, The Finite Element Method: Linear Static and Dynamic Finite Element Analysis, Dover, 2000,
  ch. 3 (ISBN 978-0-486-41181-1, no DOI).
- S. C. Brenner, L. R. Scott, The Mathematical Theory of Finite Element Methods, 3rd ed., Springer, 2008,
  doi:10.1007/978-0-387-75934-0.
- H. C. Elman, D. J. Silvester, A. J. Wathen, Finite Elements and Fast Iterative Solvers, 2nd ed., Oxford
  University Press, 2014, ch. 3, doi:10.1093/acprof:oso/9780199678792.001.0001.
"""

import abc
from collections.abc import Mapping
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from equinox import AbstractVar
from jax.experimental import sparse as jsparse
from jaxtyping import Array, Float, Int

from cfdlab.core.interfaces import Params
from cfdlab.fem.space import ElementGeometry, FunctionSpace
from cfdlab.linalg.sparse_direct import SparsePattern

__all__ = ["AbstractForm", "DiffusionForm", "DivergenceForm", "LoadForm", "MassForm", "ViscousForm"]


def _flat_cells(space: FunctionSpace) -> Int[Array, "n_cells m"]:
    """Flat (interleaved) global index of every local entry ``(a, i)`` at position ``d a + i``."""
    d = space.components
    cells = space.cells
    if d == 1:
        return cells
    return (cells[:, :, None] * d + jnp.arange(d, dtype=cells.dtype)).reshape(cells.shape[0], -1)


def _size(space: FunctionSpace) -> int:
    return space.dofmap.n_dofs * space.components


def _coefficient(params: Params, key: str, x: Float[Array, "n_cells q 2"], required: bool) -> Float[Array, "n_cells q"]:
    """Evaluate ``params[key](x)`` (or 1 when absent and not required), broadcast to ``(n_cells, q)``."""
    if isinstance(params, Mapping) and key in params:
        value: Any = params[key](x)  # pyright: ignore[reportUnknownVariableType]  # why: params is a PyTree
    elif required:
        raise KeyError(f"params must provide the coefficient callable {key!r}")
    else:
        value = 1.0
    return jnp.broadcast_to(jnp.asarray(value, dtype=x.dtype), x.shape[:-1])


def _require_components(name: str, space: FunctionSpace, want: int) -> None:
    if space.components != want:
        raise ValueError(f"{name} requires a space with components = {want}, got components = {space.components}")


class AbstractForm(eqx.Module):
    """Abstract. Bilinear form ``a(u, v)`` on trial space ``trial`` and test space ``test``, applied matrix-free.

    Subclasses implement ``element_apply`` (the local action, linear in ``ue``); ``apply``, ``element_matrices``,
    ``to_bcoo`` and ``pattern`` are concrete and shared (final classes never override them).
    """

    trial: AbstractVar[FunctionSpace]
    test: AbstractVar[FunctionSpace]
    _symmetric: ClassVar[bool] = False

    @abc.abstractmethod
    def element_apply(self, ue: Float[Array, "n_cells m_trial"], params: Params) -> Float[Array, "n_cells m_test"]:
        """Return the local action ``y_e = A_e u_e`` on every cell (linear in ``ue``).

        Parameters
        ----------
        ue : Array of shape ``(n_cells, m_trial)``
            Local trial coefficients, ``m_trial = n_loc components`` (interleaved).
        params : Params
            Mapping of coefficient callables of the quadrature points.

        Returns
        -------
        Array of shape ``(n_cells, m_test)``
            Local test-space vectors.
        """

    def apply(self, u: Float[Array, " n_trial"], params: Params) -> Float[Array, " n_test"]:
        """Return ``A u``: gather, ``element_apply``, scatter-add.

        Parameters
        ----------
        u : Array of shape ``(n_dofs_trial * components,)``
            Flat trial coefficients.
        params : Params
            Coefficient callables.

        Returns
        -------
        Array of shape ``(n_dofs_test * components,)``
            ``(A u)_i = sum_K sum_{a: g(K, a) = i} (A_K u_K)_a``, dtype of the element action.

        Raises
        ------
        ValueError
            If ``u`` has the wrong length.
        """
        n = _size(self.trial)
        if u.shape != (n,):
            raise ValueError(f"u has shape {u.shape}, expected length {n} (n_dofs * components of the trial space)")
        ye = self.element_apply(u[_flat_cells(self.trial)], params)
        idx = _flat_cells(self.test).reshape(-1)
        return jnp.zeros(_size(self.test), dtype=ye.dtype).at[idx].add(ye.reshape(-1))

    def element_matrices(self, params: Params) -> Float[Array, "n_cells m_test m_trial"]:
        """Return the stacked element matrices, ``jax.jacfwd`` of ``element_apply``.

        Parameters
        ----------
        params : Params
            Coefficient callables.

        Returns
        -------
        Array of shape ``(n_cells, m_test, m_trial)``
            ``A_K[a, b] = d (element_apply(u_e))_{K a} / d u_{K b}``, the same on every cell's own coefficients.

        Notes
        -----
        The local action is linear and acts cell by cell, so the Jacobian of ``z -> element_apply(1 z^T)`` at
        ``z = 0`` (``m_trial`` forward tangents) is the stack of element matrices.
        """
        n_cells = self.trial.cells.shape[0]
        m = self.trial.cells.shape[1] * self.trial.components
        dtype = self.trial.mesh.nodes.dtype

        def act(z: Float[Array, " m_trial"]) -> Float[Array, "n_cells m_test"]:
            return self.element_apply(jnp.broadcast_to(z, (n_cells, m)), params)

        return jax.jacfwd(act)(jnp.zeros((m,), dtype=dtype))

    def _index_blocks(self) -> tuple[Int[Array, "n_cells m_test m_trial"], Int[Array, "n_cells m_test m_trial"]]:
        rt, ct = _flat_cells(self.test), _flat_cells(self.trial)
        shape = (rt.shape[0], rt.shape[1], ct.shape[1])
        return jnp.broadcast_to(rt[:, :, None], shape), jnp.broadcast_to(ct[:, None, :], shape)

    def to_bcoo(self, params: Params) -> jsparse.BCOO:
        """Export the assembled matrix as BCOO with one stored entry per element-matrix entry.

        Parameters
        ----------
        params : Params
            Coefficient callables.

        Returns
        -------
        jax.experimental.sparse.BCOO
            Shape ``(n_test, n_trial)``, static ``nse = n_cells m_test m_trial``; duplicate (row, column) pairs
            from neighbouring cells are summed by the BCOO matvec and ``todense``.
        """
        em = self.element_matrices(params)
        rows, cols = self._index_blocks()
        indices = jnp.stack([rows.reshape(-1), cols.reshape(-1)], axis=1)
        return jsparse.BCOO((em.reshape(-1), indices), shape=(_size(self.test), _size(self.trial)))

    def pattern(self, free_test: Int[Array, " nf"], free_trial: Int[Array, " nf2"]) -> SparsePattern:
        """Return the static CSR pattern of the free-free block (NumPy setup, concrete indices).

        Parameters
        ----------
        free_test, free_trial : Array
            Sorted unique free test (row) and trial (column) indices, of equal length.

        Returns
        -------
        SparsePattern
            Pattern of ``A[free_test][:, free_trial]``; ``symmetric`` is true for the mass, diffusion and viscous
            forms when ``trial is test`` and the free sets are equal.

        Raises
        ------
        ValueError
            As ``SparsePattern`` (unsorted, out of range or unequal free sets, traced indices).
        """
        rows, cols = self._index_blocks()
        same = self.trial is self.test and np.array_equal(np.asarray(free_test), np.asarray(free_trial))
        return SparsePattern(
            rows,
            cols,
            free_test,
            (_size(self.test), _size(self.trial)),
            symmetric=bool(self._symmetric and same),
            free_cols=free_trial,
        )


class MassForm(AbstractForm):
    """Final. Mass form ``int c(x) u . v`` on one space (per component), ``c = params["c"]`` or 1.

    Parameters
    ----------
    space : FunctionSpace
        Trial and test space (any number of components).

    Examples
    --------
    >>> from cfdlab.meshes.simplex import structured_simplex_mesh
    >>> space = FunctionSpace(structured_simplex_mesh((2, 2), (0.0, 0.0), (1.0, 1.0)), 1)
    >>> round(float(MassForm(space).to_bcoo(None).todense().sum()), 12)
    1.0
    """

    trial: FunctionSpace
    test: FunctionSpace
    _symmetric: ClassVar[bool] = True

    def __init__(self, space: FunctionSpace) -> None:
        self.trial = space
        self.test = space

    def element_apply(self, ue: Float[Array, "n_cells m_trial"], params: Params) -> Float[Array, "n_cells m_test"]:
        """Return ``y_(a,i) = sum_q w_q c_q phi_qa sum_b phi_qb u_(b,i)`` per cell."""
        geo = self.trial.geometry()
        w = geo.weights * _coefficient(params, "c", geo.x, required=False)
        u = ue.reshape(ue.shape[0], geo.values.shape[1], self.trial.components)
        vals = jnp.einsum("qb,cbi->cqi", geo.values, u)
        return jnp.einsum("cq,qa,cqi->cai", w, geo.values, vals).reshape(ue.shape[0], -1)


class DiffusionForm(AbstractForm):
    """Final. Diffusion form ``int kappa(x) grad u . grad v`` on a scalar space, ``kappa = params["kappa"]`` or 1.

    Parameters
    ----------
    space : FunctionSpace
        Trial and test space with ``components = 1`` (vector diffusion uses ``ViscousForm``).

    Raises
    ------
    ValueError
        If ``space.components != 1``.
    """

    trial: FunctionSpace
    test: FunctionSpace
    _symmetric: ClassVar[bool] = True

    def __init__(self, space: FunctionSpace) -> None:
        _require_components("DiffusionForm", space, 1)
        self.trial = space
        self.test = space

    def element_apply(self, ue: Float[Array, "n_cells m_trial"], params: Params) -> Float[Array, "n_cells m_test"]:
        """Return ``y_a = sum_q w_q kappa_q G_qa . (sum_b G_qb u_b)`` per cell."""
        geo = self.trial.geometry()
        w = geo.weights * _coefficient(params, "kappa", geo.x, required=False)
        grad = jnp.einsum("cqbd,cb->cqd", geo.grads, ue)
        return jnp.einsum("cq,cqad,cqd->ca", w, geo.grads, grad)


class ViscousForm(AbstractForm):
    """Final. Viscous form ``int 2 eta(x) eps(u) : eps(v)`` on a 2-component space, ``eta = params["eta"]``.

    Parameters
    ----------
    space : FunctionSpace
        Trial and test space with ``components = 2``.

    Raises
    ------
    ValueError
        If ``space.components != 2``.

    Notes
    -----
    ``2 eps(u) : eps(v) = grad u : grad v + grad u : grad v^T``, so ``y_(a,i) = sum_q w_q eta_q sum_d G_qad
    (du_i/dx_d + du_d/dx_i)``. Its natural boundary condition is zero traction (free slip constrains only the
    normal component). ``params["eta"]`` is required (a ``KeyError`` names it otherwise).
    """

    trial: FunctionSpace
    test: FunctionSpace
    _symmetric: ClassVar[bool] = True

    def __init__(self, space: FunctionSpace) -> None:
        _require_components("ViscousForm", space, 2)
        self.trial = space
        self.test = space

    def element_apply(self, ue: Float[Array, "n_cells m_trial"], params: Params) -> Float[Array, "n_cells m_test"]:
        """Return ``y_(a,i) = sum_q w_q eta_q sum_d G_qad (G u)_{qid} + (G u)_{qdi}`` per cell."""
        geo = self.trial.geometry()
        w = geo.weights * _coefficient(params, "eta", geo.x, required=True)
        u = ue.reshape(ue.shape[0], geo.values.shape[1], 2)
        grad = jnp.einsum("cqbd,cbi->cqid", geo.grads, u)  # grad[c, q, i, d] = d u_i / d x_d
        sym = grad + jnp.swapaxes(grad, -1, -2)
        return jnp.einsum("cq,cqad,cqid->cai", w, geo.grads, sym).reshape(ue.shape[0], -1)


class DivergenceForm(AbstractForm):
    """Final. Divergence form ``-int q div u``: trial a 2-component velocity space, test a scalar pressure space.

    Parameters
    ----------
    trial : FunctionSpace
        Velocity space (P2 or P1, ``components = 2``).
    test : FunctionSpace
        Pressure space on the same mesh (``components = 1``).

    Raises
    ------
    ValueError
        If ``trial.components != 2`` or ``test.components != 1``.

    Notes
    -----
    ``B[c, (b, j)] = -sum_q w_q psi_qc G_qbj`` on the trial space's quadrature rule (exact for the velocity
    degree), with ``psi`` the pressure basis at the trial rule's reference points.
    """

    trial: FunctionSpace
    test: FunctionSpace

    def __check_init__(self) -> None:
        """Validate the component counts of the velocity and pressure spaces."""
        _require_components("DivergenceForm trial", self.trial, 2)
        _require_components("DivergenceForm test", self.test, 1)

    def element_apply(self, ue: Float[Array, "n_cells m_trial"], params: Params) -> Float[Array, "n_cells m_test"]:
        """Return ``y_c = -sum_q w_q psi_qc div u_h(x_q)`` per cell."""
        del params
        geo = self.trial.geometry()
        psi = self.test.element.basis(self.trial.rule.points.astype(geo.weights.dtype))
        u = ue.reshape(ue.shape[0], geo.values.shape[1], 2)
        div = jnp.einsum("cqbj,cbj->cq", geo.grads, u)
        return -jnp.einsum("cq,qa,cq->ca", geo.weights, psi, div)


class LoadForm(eqx.Module):
    """Final, plain. Load vector ``b_(a,i) = int f_i(x) phi_a``, ``f = params["f"]``.

    Parameters
    ----------
    space : FunctionSpace
        Test space; ``f`` returns ``(n_cells, q)`` values (scalar) or ``(n_cells, q, components)``.

    Examples
    --------
    >>> from cfdlab.meshes.simplex import structured_simplex_mesh
    >>> space = FunctionSpace(structured_simplex_mesh((2, 2), (0.0, 0.0), (1.0, 1.0)), 2)
    >>> round(float(LoadForm(space)({"f": lambda x: 1.0 + 0.0 * x[..., 0]}).sum()), 12)
    1.0
    """

    space: FunctionSpace

    def __call__(self, params: Params) -> Float[Array, " n"]:
        """Return the assembled load vector (flat, interleaved components).

        Parameters
        ----------
        params : Params
            Mapping with the callable ``"f"`` of the quadrature points ``(n_cells, q, 2)``.

        Returns
        -------
        Array of shape ``(n_dofs * components,)``
            ``b_(a,i) = sum_K sum_q w_q f_i(x_q) phi_a(xi_q)``, dtype of ``mesh.nodes``.
        """
        geo: ElementGeometry = self.space.geometry()
        d = self.space.components
        f = jnp.asarray(params["f"](geo.x), dtype=geo.weights.dtype)
        f = jnp.broadcast_to(f.reshape(*geo.weights.shape, -1), (*geo.weights.shape, d))
        be = jnp.einsum("cq,qa,cqi->cai", geo.weights, geo.values, f).reshape(geo.weights.shape[0], -1)
        idx = _flat_cells(self.space).reshape(-1)
        return jnp.zeros(_size(self.space), dtype=be.dtype).at[idx].add(be.reshape(-1))
