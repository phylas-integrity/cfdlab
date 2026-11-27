"""Symmetric Nitsche weak Dirichlet condition for ``-div(kappa grad u) = f`` on Lagrange spaces.

Discretization
    On every boundary facet ``e`` (outward unit normal ``n``, length ``h_e``) with the Gauss-Legendre rule of
    ``p + 2`` points mapped to the straight facet (Nitsche 1971):
    ``R_a(u) = sum_e int_e [-kappa (dn u) phi_a - kappa (dn phi_a)(u - g) + gamma kappa p^2 / h_e (u - g) phi_a]``,
    with ``g = value(x, t, params)`` and ``kappa = params["kappa"](x)`` at the facet quadrature points (the static
    ``kappa`` when ``params`` carries no ``"kappa"``; contract amendment 8). The residual is added to the Galerkin
    residual ``a(u, v) - (f, v)``; the first term is the boundary flux of integration by parts, the second makes
    the form symmetric (adjoint consistent) and the third is the penalty. ``R(u) = N u + R(0)``: ``bilinear``
    returns ``N`` as an ``AbstractForm`` acting on the cells that own boundary facets (for assembly, BCOO export
    and the CSR pattern); ``R(0)`` carries the data ``g``. Basis gradients on the facet are physical
    (``J^{-T} grad_xi phi`` with the affine or bilinear cell map at the facet points).
Design order
    With ``gamma`` above the inverse-estimate constant the discrete form is coercive and the error is optimal:
    ``O(h^{p+1})`` in L2 and ``O(h^p)`` in H1 (Nitsche 1971). Measured with ``gamma = 10`` (contract section 8,
    P07-C03): L2 orders 1.957 / 2.964 (P1 / P2, structured).
AD modes
    ``residual`` and the form's ``apply`` / ``element_matrices`` are pure ``jnp``: ``jvp``, reverse mode and
    ``vmap`` with respect to the field data, ``t``, arrays closed over by ``value`` and ``mesh.nodes``.
Invariants
    Consistency (Galerkin orthogonality): the residual of a solution in ``V_h`` vanishes; ``N`` is symmetric;
    ``sum_a R_a(0) = -gamma p^2 sum_e int_e kappa g / h_e`` (partition of unity); the output has length
    ``n_dofs`` and the dtype of the field data.
Limitations
    Scalar spaces only; 2D straight-sided cells with positive orientation (counterclockwise, so the outward
    normal is the tangent rotated clockwise); a variable ``kappa`` must be positive on the boundary (not checked
    at trace time). ``pad`` raises by design (weak family).
    ``PenaltyDirichlet`` (nodal SAT, ``cfdlab.bc.weak``) is unchanged.

References
----------
- J. Nitsche, Ueber ein Variationsprinzip zur Loesung von Dirichlet-Problemen bei Verwendung von Teilraeumen,
  die keinen Randbedingungen unterworfen sind, Abh. Math. Sem. Univ. Hamburg 36 (1971) 9-15,
  doi:10.1007/BF02995904.
- A. Ern, J.-L. Guermond, Theory and Practice of Finite Elements, Springer, 2004, doi:10.1007/978-1-4757-4355-5.
"""

from collections.abc import Mapping
from typing import Any, ClassVar, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int, ScalarLike

from cfdlab.bc.ghost import BoundaryData
from cfdlab.core.field import check_location
from cfdlab.core.interfaces import AbstractBoundaryCondition, Field, Params
from cfdlab.fem.elements import LagrangeElement
from cfdlab.fem.forms import AbstractForm
from cfdlab.fem.quadrature import gauss_legendre
from cfdlab.fem.space import FunctionSpace

__all__ = ["NitscheDirichlet"]

# Reference vertices and the (start, end) local vertices of each local facet, counterclockwise.
_TRI = (np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), np.array([[1, 2], [2, 0], [0, 1]]))  # opposite vertex k
_QUAD = (np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]), np.array([[0, 1], [1, 2], [2, 3], [3, 0]]))


class _FacetGeometry(eqx.Module):
    """Boundary-facet quadrature data, recomputed from ``mesh.nodes``."""

    cells: Int[Array, " n_bf"]
    x: Float[Array, "n_bf q 2"]
    weights: Float[Array, "n_bf q"]
    values: Float[Array, "n_bf q n_loc"]
    normal_grads: Float[Array, "n_bf q n_loc"]
    length: Float[Array, " n_bf"]


def _facet_geometry(space: FunctionSpace) -> _FacetGeometry:
    nodes = space.mesh.nodes
    dtype = nodes.dtype
    cell_f, local_f = space.dofmap.boundary_facets()
    ref, ends = _TRI if space.element.cell == "triangle" else _QUAD
    rule = gauss_legendre(space.element.degree + 2)
    s = (rule.points[:, 0].astype(dtype) + 1.0) / 2.0  # (q,) in [0, 1]
    ia, ib = jnp.asarray(ends[:, 0])[local_f], jnp.asarray(ends[:, 1])[local_f]
    ref_j = jnp.asarray(ref, dtype=dtype)
    xi = ref_j[ia][:, None, :] + s[None, :, None] * (ref_j[ib] - ref_j[ia])[:, None, :]  # (n_bf, q, 2)
    xv = nodes[space.mesh.cells[cell_f]]  # (n_bf, n_vert, 2)
    rows = jnp.arange(cell_f.shape[0])
    a, b = xv[rows, ia], xv[rows, ib]
    t = b - a
    length = jnp.sqrt(jnp.sum(t * t, axis=-1))
    normal = jnp.stack([t[:, 1], -t[:, 0]], axis=-1) / length[:, None]
    x = a[:, None, :] + s[None, :, None] * t[:, None, :]
    weights = (rule.weights.astype(dtype) / 2.0)[None, :] * length[:, None]
    n_bf, q = xi.shape[0], xi.shape[1]
    flat = xi.reshape(-1, 2)
    geo = LagrangeElement(space.element.cell, 1)
    dn = geo.grad_basis(flat).reshape(n_bf, q, -1, 2)
    jac = jnp.einsum("fqvk,fvd->fqdk", dn, xv)  # J[d, k] = d x_d / d xi_k
    det = jac[..., 0, 0] * jac[..., 1, 1] - jac[..., 0, 1] * jac[..., 1, 0]
    row0 = jnp.stack([jac[..., 1, 1], -jac[..., 0, 1]], axis=-1)
    row1 = jnp.stack([-jac[..., 1, 0], jac[..., 0, 0]], axis=-1)
    inv = jnp.stack([row0, row1], axis=-2) / det[..., None, None]  # inv[k, d] = d xi_k / d x_d
    n_loc = space.cells.shape[1]
    grads = jnp.einsum("fqak,fqkd->fqad", space.element.grad_basis(flat).reshape(n_bf, q, n_loc, 2), inv)
    return _FacetGeometry(
        cells=cell_f,
        x=x,
        weights=weights,
        values=space.element.basis(flat).reshape(n_bf, q, n_loc),
        normal_grads=jnp.einsum("fqad,fd->fqa", grads, normal),
        length=length,
    )


def _require_scalar(space: FunctionSpace) -> None:
    if space.components != 1:
        raise ValueError(f"NitscheDirichlet supports scalar spaces only, got components = {space.components}")


def _penalty(space: FunctionSpace, gamma: float, fg: _FacetGeometry) -> Float[Array, " n_bf"]:
    return gamma * float(space.element.degree) ** 2 / fg.length


def _kappa(default: float, params: Params, fg: _FacetGeometry) -> Float[Array, "n_bf q"]:
    """``params["kappa"]`` at the facet quadrature points, or the static default, broadcast to ``(n_bf, q)``."""
    if isinstance(params, Mapping) and "kappa" in params:
        value: Any = params["kappa"](fg.x)  # pyright: ignore[reportUnknownVariableType]  # why: params is a PyTree
    else:
        value = default
    return jnp.broadcast_to(jnp.asarray(value, dtype=fg.weights.dtype), fg.weights.shape)


class _NitscheForm(AbstractForm):
    """Final, private. ``N[a, b] = sum_e int_e kappa (-(dn phi_b phi_a + dn phi_a phi_b) + pen phi_a phi_b)``."""

    trial: FunctionSpace
    test: FunctionSpace
    gamma: float = eqx.field(static=True)
    kappa: float = eqx.field(static=True)
    _symmetric: ClassVar[bool] = True

    def element_apply(self, ue: Float[Array, "n_cells m_trial"], params: Params) -> Float[Array, "n_cells m_test"]:
        """Return the facet terms of ``N u`` accumulated on the cells that own boundary facets."""
        fg = _facet_geometry(self.trial)
        kq = _kappa(self.kappa, params, fg)
        uf = ue[fg.cells]
        uq = jnp.einsum("fqb,fb->fq", fg.values, uf)
        dnu = jnp.einsum("fqb,fb->fq", fg.normal_grads, uf)
        pen = _penalty(self.trial, self.gamma, fg)[:, None]
        coef_v = fg.weights * kq * (pen * uq - dnu)  # multiplies phi_a
        coef_dn = -kq * fg.weights * uq  # multiplies dn phi_a
        yf = jnp.einsum("fq,fqa->fa", coef_v, fg.values) + jnp.einsum("fq,fqa->fa", coef_dn, fg.normal_grads)
        return jnp.zeros(ue.shape, dtype=yf.dtype).at[fg.cells].add(yf)


class NitscheDirichlet(AbstractBoundaryCondition):
    """Final. Symmetric Nitsche weak Dirichlet condition ``u = g`` on the whole boundary (kind ``"weak"``).

    Parameters
    ----------
    value : BoundaryData
        Datum ``g(x, t, params)``: facet quadrature points ``(n_bf, q, 2)`` to values ``(n_bf, q)`` (or
        ``(n_bf, q, 1)``). Static.
    gamma : float or int
        Penalty constant, ``> 0`` (static, stored as float); the penalty is ``gamma kappa p^2 / h_e``.
    kappa : float or int, optional
        Default diffusivity of ``-div(kappa grad u) = f``, ``> 0`` (static, default 1), used when ``params``
        carries no callable ``"kappa"``; otherwise ``params["kappa"]`` is evaluated at the facet quadrature points.

    Raises
    ------
    ValueError
        If ``gamma <= 0`` or ``kappa <= 0``.

    Notes
    -----
    ``R_a(u) = sum_e int_e [-kappa (dn u) phi_a - kappa (dn phi_a)(u - g) + gamma kappa p^2 / h_e (u - g) phi_a]``
    (Nitsche 1971). Measured with ``gamma = 10``: consistent at round-off and optimal orders (contract P07-C03).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.core.field import make_field
    >>> from cfdlab.meshes.simplex import structured_simplex_mesh
    >>> space = FunctionSpace(structured_simplex_mesh((1, 1), (0.0, 0.0), (1.0, 1.0)), 1)
    >>> bc = NitscheDirichlet(value=lambda x, t, p: jnp.ones(x.shape[:-1]), gamma=10.0, kappa=2.0)
    >>> f = make_field(jnp.zeros((4, 1)), space, "dof", ("u",))
    >>> round(float(bc.residual(f, 0.0, None)[0]), 4)
    -24.0
    """

    kind: ClassVar[Literal["ghost", "weak", "particle"]] = "weak"
    value: BoundaryData = eqx.field(static=True)
    gamma: float = eqx.field(static=True, converter=float)
    kappa: float = eqx.field(static=True, default=1.0, converter=float)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not self.gamma > 0.0:
            raise ValueError(f"gamma={self.gamma} must be > 0")
        if not self.kappa > 0.0:
            raise ValueError(f"kappa={self.kappa} must be > 0")

    def pad(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, "..."]:
        """Not supported: the weak family has no ghost layers.

        Parameters
        ----------
        f : Field
            Unused.
        t : Scalar
            Unused.
        params : PyTree
            Unused.

        Raises
        ------
        NotImplementedError
            Always; use ``residual``.
        """
        raise NotImplementedError("NitscheDirichlet is a weak boundary condition: use residual, not pad")

    def residual(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, " ndof"]:
        """Return the Nitsche residual ``R(u) = N u + R(0)`` on every dof of the space.

        Parameters
        ----------
        f : Field
            Scalar field at ``"dof"`` on a ``FunctionSpace``, data ``(n_dofs, 1)``.
        t : Scalar
            Time passed to the datum.
        params : PyTree
            Parameters passed to the datum; an optional callable ``"kappa"`` overrides the static ``kappa``.

        Returns
        -------
        Array of shape ``(n_dofs,)``
            To be added to the Galerkin residual; dtype of ``f.data``.

        Raises
        ------
        ValueError
            If ``f`` is not at ``"dof"``, the domain is not a scalar ``FunctionSpace``, or the datum has the wrong
            size.
        """
        check_location(f, "dof")
        space = f.domain
        if not isinstance(space, FunctionSpace):
            raise ValueError(f"NitscheDirichlet needs a FunctionSpace domain, got {type(space).__name__}")
        _require_scalar(space)
        u = f.data.reshape(-1)
        fg = _facet_geometry(space)
        g = jnp.asarray(self.value(fg.x, t, params), dtype=u.dtype)
        if g.size != fg.weights.size:
            raise ValueError(f"boundary data must have shape {fg.weights.shape} (n_bf, q), got {g.shape}")
        g = g.reshape(fg.weights.shape)
        kq = _kappa(self.kappa, params, fg).astype(u.dtype)
        pen = _penalty(space, self.gamma, fg)[:, None]
        data = jnp.einsum("fq,fqa->fa", fg.weights * kq * g, fg.normal_grads) - jnp.einsum(
            "fq,fqa->fa", fg.weights * kq * pen * g, fg.values
        )
        idx = space.cells[fg.cells].reshape(-1)
        lift = jnp.zeros(space.dofmap.n_dofs, dtype=u.dtype).at[idx].add(data.reshape(-1).astype(u.dtype))
        return (self.bilinear(space).apply(u, params) + lift).astype(u.dtype)

    def bilinear(self, space: FunctionSpace) -> AbstractForm:
        """Return the u-dependent part ``N`` as a symmetric bilinear form on ``space`` (for assembly).

        Parameters
        ----------
        space : FunctionSpace
            Scalar space; trial and test.

        Returns
        -------
        AbstractForm
            ``apply(u, params) = N u``; ``pattern`` is flagged symmetric for equal free sets.

        Raises
        ------
        ValueError
            If ``space.components != 1``.
        """
        _require_scalar(space)
        return _NitscheForm(space, space, self.gamma, self.kappa)
