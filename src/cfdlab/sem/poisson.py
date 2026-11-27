"""Matrix-free spectral element Helmholtz/Poisson operator ``-Lap u + sigma u = f`` with ``u = 0`` on the boundary.

Discretization
    Continuous Galerkin on an ``SEMMesh`` (uniform box of line or quadrilateral elements of order
    ``p``) with Gauss-Lobatto-Legendre (GLL) quadrature at the element nodes (Patera 1984). With the
    GLL weights ``W = diag(w)`` and derivative matrix ``D`` on ``[-1, 1]``, the element stiffness on
    an element of widths ``h_d`` is ``(2/h) D^T W D`` in 1D and
    ``(h_1/h_0) (D^T W D) (x) W + (h_0/h_1) W (x) (D^T W D)`` in 2D, applied as tensor contractions;
    the mass is the assembled diagonal GLL mass ``M`` of ``SEMMesh.measure("dof")``. ``apply``
    gathers global dofs by ``mesh.cells``, applies the local kernel and scatter-adds:
    ``A u = (K + sigma M) u``. Homogeneous Dirichlet conditions are imposed by restriction to the
    interior dofs (``operator``); ``load(f) = M f``.
Design order
    Spectral in ``p`` (exponential convergence for analytic solutions); exact when the bilinear and
    load integrands have degree at most ``2p - 1`` per axis (GLL exactness).
AD modes
    ``apply`` and ``load`` are linear maps of pure ``jnp`` (``jvp``, reverse, ``vmap``).
    ``solve`` is ``jvp`` and ``vjp_implicit`` w.r.t. ``f`` through the injected
    ``AbstractLinearSolver``. GLL setup is forward-only NumPy evaluated at trace time
    (``jax.ensure_compile_time_eval``), so the mesh may be a traced ``eqx.filter_jit`` argument.
Invariants
    The Dirichlet-reduced operator is symmetric and positive definite (tagged symmetric and positive
    semi-definite for lineax); on a uniform 2D box the assembled matrix equals
    ``K1 (x) M1 + M1 (x) K1 + sigma M1 (x) M1``.
Limitations
    Uniform axis-aligned boxes (affine elements), constant ``sigma``, homogeneous Dirichlet data only.

References
----------
- A. T. Patera, J. Comput. Phys. 54, 468-488, 1984, doi:10.1016/0021-9991(84)90128-1.
- M. O. Deville, P. F. Fischer, E. H. Mund, High-Order Methods for Incompressible Fluid Flow,
  Cambridge University Press, 2002, doi:10.1017/CBO9780511546792.
- C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Fundamentals in Single
  Domains, Springer, 2006, doi:10.1007/978-3-540-30726-6.
"""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Float

from cfdlab.core.interfaces import AbstractLinearSolver
from cfdlab.sem.gll import gll_differentiation_matrix, gll_nodes_weights
from cfdlab.sem.mesh import SEMMesh

__all__ = ["SEMPoisson"]


def _reference_matrices(p: int) -> tuple[np.ndarray, np.ndarray]:
    """GLL weights ``w`` and ``A = D^T W D`` in float64 NumPy, also when called under a JAX trace."""
    with jax.ensure_compile_time_eval():
        w = np.asarray(gll_nodes_weights(p)[1], dtype=np.float64)
        d = np.asarray(gll_differentiation_matrix(p), dtype=np.float64)
    return w, d.T @ (w[:, None] * d)


def _interior_index(mesh: SEMMesh) -> np.ndarray:
    """Return the static NumPy indices of the dofs off the box boundary, ascending."""
    with jax.ensure_compile_time_eval():
        on = np.asarray(mesh.boundary_mask())
    return np.flatnonzero(~on)


class SEMPoisson(eqx.Module):
    """Final, plain. Matrix-free spectral element ``-Lap u + sigma u = f``, ``u = 0`` on the boundary.

    Parameters
    ----------
    mesh : SEMMesh
        Box of GLL spectral elements (1D or 2D).
    sigma : float, optional
        Non-negative Helmholtz shift (static), default 0.

    Raises
    ------
    ValueError
        If ``sigma < 0``.

    Notes
    -----
    Weak form: find ``u`` in the C0 GLL space with ``u = 0`` on the boundary such that
    ``(grad u, grad v)_N + sigma (u, v)_N = (f, v)_N`` for every test function ``v``, where
    ``(., .)_N`` is the element-wise GLL quadrature. In matrix form ``(K + sigma M)_II u_I = (M f)_I``.
    Local 2D kernel on the ``(p + 1) x (p + 1)`` element values ``U``:
    ``Y = (h_1/h_0) A U W + (h_0/h_1) W U A^T`` with ``A = D^T W D`` (sum factorization, Patera 1984).

    References
    ----------
    - A. T. Patera, J. Comput. Phys. 54, 468-488, 1984, doi:10.1016/0021-9991(84)90128-1.
    - M. O. Deville, P. F. Fischer, E. H. Mund, High-Order Methods for Incompressible Fluid Flow,
      Cambridge University Press, 2002, doi:10.1017/CBO9780511546792.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.linalg.dense import DenseLU
    >>> pois = SEMPoisson(SEMMesh((2,), 4, (-1.0,), (1.0,)))
    >>> u = pois.solve(2.0 * jnp.ones(9), DenseLU(throw=True))  # exact: 1 - x^2
    >>> round(float(u[4]), 4)
    1.0
    """

    mesh: SEMMesh
    sigma: float = eqx.field(static=True, default=0.0)

    def __init__(self, mesh: SEMMesh, sigma: float | int = 0.0) -> None:
        self.mesh = mesh
        self.sigma = float(sigma)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not self.sigma >= 0.0:
            raise ValueError(f"sigma={self.sigma} must be >= 0")

    def _widths(self) -> tuple[float, ...]:
        m = self.mesh
        return tuple((up - lo) / e for lo, up, e in zip(m.lower, m.upper, m.elements, strict=True))

    def _stiffness(self, u: Float[Array, " n_nodes"]) -> Float[Array, " n_nodes"]:
        """Matrix-free ``K u``: gather, local tensor kernel, scatter-add."""
        p = self.mesh.order
        w_np, a_np = _reference_matrices(p)
        w = jnp.asarray(w_np, dtype=u.dtype)
        a = jnp.asarray(a_np, dtype=u.dtype)
        cells = self.mesh.cells
        loc = u[cells]  # (n_cells, (p + 1)^d)
        h = self._widths()
        if self.mesh.ndim == 1:
            y = (2.0 / h[0]) * jnp.einsum("ij,ej->ei", a, loc)
        else:
            uu = loc.reshape(-1, p + 1, p + 1)
            y0 = (h[1] / h[0]) * jnp.einsum("ij,ejb->eib", a, uu) * w[None, None, :]
            y1 = (h[0] / h[1]) * w[None, :, None] * jnp.einsum("bj,eaj->eab", a, uu)
            y = (y0 + y1).reshape(loc.shape)
        return jnp.zeros_like(u).at[cells].add(y)

    def _mass(self, dtype: Any) -> Float[Array, " n_nodes"]:
        return self.mesh.measure("dof").astype(dtype)

    def apply(self, u: Float[Array, " n_nodes"]) -> Float[Array, " n_nodes"]:
        """Return ``(K + sigma M) u`` on all global dofs (no boundary condition applied).

        Parameters
        ----------
        u : Array of shape ``(n_nodes,)``
            Global dof values.

        Returns
        -------
        Array of shape ``(n_nodes,)``
            Assembled action, in the dtype of ``u``.
        """
        out = self._stiffness(u)
        if self.sigma != 0.0:
            out = out + self.sigma * self._mass(u.dtype) * u
        return out

    def operator(self, dtype: Any) -> lx.FunctionLinearOperator:
        """Return the Dirichlet-reduced operator ``(K + sigma M)_II`` on the interior dofs.

        Parameters
        ----------
        dtype : dtype
            Floating dtype of the operator's input and output vectors.

        Returns
        -------
        lineax.FunctionLinearOperator
            Maps ``(n_interior,)`` to ``(n_interior,)``; tagged symmetric and positive semi-definite.
        """
        interior = _interior_index(self.mesh)
        n_nodes = self.mesh.nodes.shape[0]

        def mv(v: Float[Array, " n_int"]) -> Float[Array, " n_int"]:
            full = jnp.zeros((n_nodes,), dtype=v.dtype).at[interior].set(v)
            return self.apply(full)[interior]

        structure = jax.ShapeDtypeStruct((interior.size,), jnp.dtype(dtype))
        return lx.FunctionLinearOperator(mv, structure, tags=(lx.symmetric_tag, lx.positive_semidefinite_tag))

    def load(self, f: Float[Array, " n_nodes"]) -> Float[Array, " n_nodes"]:
        """Return the GLL load vector ``M f`` with the diagonal assembled mass.

        Parameters
        ----------
        f : Array of shape ``(n_nodes,)``
            Source values at the global dofs.

        Returns
        -------
        Array of shape ``(n_nodes,)``
            ``M_I f_I``, in the dtype of ``f``.
        """
        return self._mass(f.dtype) * f

    def solve(self, f: Float[Array, " n_nodes"], solver: AbstractLinearSolver) -> Float[Array, " n_nodes"]:
        """Solve ``-Lap u + sigma u = f`` with ``u = 0`` on the boundary.

        Parameters
        ----------
        f : Array of shape ``(n_nodes,)``
            Source values at the global dofs.
        solver : AbstractLinearSolver
            Injected linear solver (for example ``DenseLU``); differentiation w.r.t. ``f`` is implicit.

        Returns
        -------
        Array of shape ``(n_nodes,)``
            ``u`` at every dof (exactly 0 on the boundary), in the dtype of ``f``.
        """
        interior = _interior_index(self.mesh)
        b = self.load(f)[interior]
        x = solver.solve(self.operator(f.dtype), b).value
        return jnp.zeros_like(f).at[interior].set(x)
