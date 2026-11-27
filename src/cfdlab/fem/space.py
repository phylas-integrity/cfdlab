"""Continuous Lagrange function spaces (P1, P2, Q1, Q2) on 2D Phase 01 meshes, with traced element geometry.

Discretization
    ``V_h = {v in C^0: v|_K o F_K in P_p (triangles) or Q_p (quadrilaterals)}`` with the global numbering of
    ``cfdlab.fem.dofmap.DofMap``. The cell map ``F_K`` is affine (triangles) or bilinear (quadrilaterals) through
    the P1 / Q1 shape functions; P2 and Q2 are subparametric (straight edges). At the quadrature points ``xi_q``
    of the reference rule: ``x_q = sum_v N_v(xi_q) X_v``, ``J_q = sum_v X_v grad N_v(xi_q)^T``, weights
    ``w_q det J_q``, physical gradients ``grad phi_a = J_q^{-T} grad_xi phi_a``. Default rule ``n = p + 2`` points
    per direction (conical product on triangles, tensor Gauss on quadrilaterals, exact to degree ``2p + 3``);
    error norms use ``n = p + 3``. Vector spaces of ``d`` components interleave flat coefficients as ``d a + i``.
Design order
    Interpolation is exact on P_p (triangles) and on Q_p for parallelograms (Q_p with a bilinear map reproduces
    linear fields on general quadrilaterals); ``||u - I_h u||_L2 = O(h^{p+1})``, ``|u - I_h u|_H1 = O(h^p)`` on
    shape-regular meshes (Brenner and Scott 2008, ch. 4).
AD modes
    ``geometry``, ``measure``, ``coordinates``, ``interpolate``, ``evaluate`` and ``error_norms`` are pure ``jnp``
    in ``mesh.nodes`` and the coefficients: ``jvp``, reverse mode and ``vmap``. Node coordinates are a
    differentiable leaf (shape derivatives): the geometry is recomputed from ``mesh.nodes`` in every call. The dof
    map, connectivity and the reference rule are setup-time constants (not differentiated).
Invariants
    ``sum_a int phi_a = |Omega|`` (partition of unity); ``measure("dof") >= 0`` with the P2 triangle vertex entries
    set to their exact value 0 (``int lambda_i (2 lambda_i - 1) = 0``); ``sum_a grad phi_a = 0``;
    ``coordinates("dof")`` equals ``dofmap.dof_coordinates`` for unchanged nodes.
Limitations
    2D only (``# PHASE2:`` tetrahedra and hexahedra); degrees 1 and 2; straight-sided cells; orientation is
    assumed positive (``det J > 0``, as checked by the Phase 01 mesh validators). ``nodes`` and the DofMap
    coordinates are setup-time copies; geometry-dependent methods read ``mesh.nodes``.

References
----------
- T. J. R. Hughes, The Finite Element Method: Linear Static and Dynamic Finite Element Analysis, Dover, 2000,
  ch. 3 (ISBN 978-0-486-41181-1, no DOI).
- S. C. Brenner, L. R. Scott, The Mathematical Theory of Finite Element Methods, 3rd ed., Springer, 2008,
  doi:10.1007/978-0-387-75934-0.
- A. Ern, J.-L. Guermond, Theory and Practice of Finite Elements, Springer, 2004, doi:10.1007/978-1-4757-4355-5.
"""

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, Scalar

from cfdlab.core.interfaces import AbstractMesh, Location
from cfdlab.fem.dofmap import DofMap
from cfdlab.fem.elements import LagrangeElement
from cfdlab.fem.quadrature import QuadratureRule, quadrilateral_rule, triangle_rule
from cfdlab.meshes.quad import QuadMesh
from cfdlab.meshes.simplex import SimplexMesh

__all__ = ["ElementGeometry", "FunctionSpace"]


class ElementGeometry(eqx.Module):
    """Final, plain. Element geometry at the quadrature points of every cell.

    Parameters
    ----------
    x : Array of shape ``(n_cells, q, 2)``
        Physical quadrature points ``F_K(xi_q)``.
    weights : Array of shape ``(n_cells, q)``
        ``w_q det J_q``.
    grads : Array of shape ``(n_cells, q, n_loc, 2)``
        Physical basis gradients ``J_q^{-T} grad_xi phi_a(xi_q)``.
    values : Array of shape ``(q, n_loc)``
        Reference basis values ``phi_a(xi_q)`` (the same on every cell).
    """

    x: Float[Array, "n_cells q 2"]
    weights: Float[Array, "n_cells q"]
    grads: Float[Array, "n_cells q n_loc 2"]
    values: Float[Array, "q n_loc"]


def _location_error(location: str) -> ValueError:
    return ValueError(f"FunctionSpace supports location 'dof' or 'node' (and 'cell' for measure), got {location!r}")


class FunctionSpace(AbstractMesh):
    """Final. Continuous Lagrange space of degree 1 or 2 on a 2D ``SimplexMesh`` or ``QuadMesh``.

    Parameters
    ----------
    mesh : SimplexMesh or QuadMesh
        Phase 01 mesh with ``ndim = 2`` and concrete connectivity.
    degree : int
        Polynomial degree, 1 or 2.
    components : int, optional
        Number of field components (``>= 1``); flat vectors interleave them as ``d a + i``.
    quadrature_n : int or None, optional
        Points per direction of the form rule (``>= 1``); default ``degree + 2``.

    Attributes
    ----------
    nodes : Array of shape ``(n_dofs, 2)``
        Dof coordinates (setup-time copy of ``dofmap.dof_coordinates``).
    cells : Array of shape ``(n_cells, n_loc)``
        ``dofmap.cell_dofs``.
    mesh, element, dofmap, rule
        The underlying mesh, reference element, dof map and form quadrature rule.
    components, ndim : int
        Static; ``ndim = 2``.

    Raises
    ------
    ValueError
        If ``components < 1``, ``quadrature_n < 1``, the degree is not 1 or 2, or the mesh is not a 2D mesh with
        concrete arrays (raised by ``LagrangeElement`` and ``DofMap``).

    Notes
    -----
    A ``Field`` on the space is ``Field(data=(n_dofs, ncomp), domain=space, location="dof")``.

    Examples
    --------
    >>> from cfdlab.meshes.simplex import structured_simplex_mesh
    >>> space = FunctionSpace(structured_simplex_mesh((2, 2), (0.0, 0.0), (1.0, 1.0)), 1)
    >>> round(float(space.measure("dof").sum()), 12)
    1.0
    """

    nodes: Float[Array, "n_dofs ndim"]
    cells: Int[Array, "n_cells n_vert"]
    mesh: SimplexMesh | QuadMesh
    element: LagrangeElement
    dofmap: DofMap
    rule: QuadratureRule
    components: int = eqx.field(static=True)
    ndim: int = eqx.field(static=True)

    def __init__(
        self, mesh: SimplexMesh | QuadMesh, degree: int, *, components: int = 1, quadrature_n: int | None = None
    ) -> None:
        components = int(components)
        if components < 1:
            raise ValueError(f"components={components} must be at least 1")
        n = int(degree) + 2 if quadrature_n is None else int(quadrature_n)
        if n < 1:
            raise ValueError(f"quadrature_n={quadrature_n} must be at least 1")
        cell = "triangle" if isinstance(mesh, SimplexMesh) else "quadrilateral"
        element = LagrangeElement(cell, int(degree))
        dofmap = DofMap(mesh, element)
        self.nodes = dofmap.dof_coordinates
        self.cells = dofmap.cell_dofs
        self.mesh = mesh
        self.element = element
        self.dofmap = dofmap
        self.rule = self._rule(n)
        self.components = components
        self.ndim = 2

    def _rule(self, n: int) -> QuadratureRule:
        return triangle_rule(n) if self.element.cell == "triangle" else quadrilateral_rule(n)

    def _geometry(self, rule: QuadratureRule) -> ElementGeometry:
        """Geometry at the points of ``rule``, recomputed from ``mesh.nodes`` (affine or bilinear map)."""
        nodes = self.mesh.nodes
        xi = rule.points.astype(nodes.dtype)
        w = rule.weights.astype(nodes.dtype)
        geo = LagrangeElement(self.element.cell, 1)
        xv = nodes[self.mesh.cells]  # (n_cells, n_vert, 2)
        x = jnp.einsum("qv,cvd->cqd", geo.basis(xi), xv)
        jac = jnp.einsum("qvk,cvd->cqdk", geo.grad_basis(xi), xv)  # J[d, k] = d x_d / d xi_k
        det = jac[..., 0, 0] * jac[..., 1, 1] - jac[..., 0, 1] * jac[..., 1, 0]
        row0 = jnp.stack([jac[..., 1, 1], -jac[..., 0, 1]], axis=-1)
        row1 = jnp.stack([-jac[..., 1, 0], jac[..., 0, 0]], axis=-1)
        inv = jnp.stack([row0, row1], axis=-2) / det[..., None, None]  # inv[k, d] = d xi_k / d x_d
        grads = jnp.einsum("qak,cqkd->cqad", self.element.grad_basis(xi), inv)
        return ElementGeometry(x=x, weights=w[None, :] * det, grads=grads, values=self.element.basis(xi))

    def geometry(self) -> ElementGeometry:
        """Return the element geometry at the form rule's points (traced from ``mesh.nodes``).

        Returns
        -------
        ElementGeometry
            ``x_q``, ``w_q det J_q``, physical gradients and reference values, in the dtype of ``mesh.nodes``.
        """
        return self._geometry(self.rule)

    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]:
        """Return the dof coordinates, recomputed from ``mesh.nodes``.

        Parameters
        ----------
        location : Location
            ``"dof"`` or ``"node"`` (both mean the dof coordinates).

        Returns
        -------
        Array of shape ``(n_dofs, 2)``
            Vertices, edge midpoints ``(X_i + X_j) / 2`` and (Q2) the vertex means, in DofMap order.

        Raises
        ------
        ValueError
            For any other location.
        """
        if location not in ("dof", "node"):
            raise _location_error(location)
        nodes = self.mesh.nodes
        parts = [nodes]
        if self.element.degree == 2:
            f = self.mesh.facets
            parts.append(0.5 * (nodes[f[:, 0]] + nodes[f[:, 1]]))
            if self.element.cell == "quadrilateral":
                xv = nodes[self.mesh.cells]
                parts.append((((xv[:, 0] + xv[:, 1]) + xv[:, 2]) + xv[:, 3]) / 4)
        return jnp.concatenate(parts, axis=0)

    def measure(self, location: Location) -> Float[Array, "*pts"]:
        """Return ``int phi_a`` per dof (consistent-mass row sums) or the cell areas.

        Parameters
        ----------
        location : Location
            ``"dof"`` (or ``"node"``) for ``int_Omega phi_a``; ``"cell"`` for ``sum_q w_q det J_q`` per cell.

        Returns
        -------
        Array of shape ``(n_dofs,)`` or ``(n_cells,)``
            Non-negative; the dof entries sum to the area. P2 triangle vertex entries are exactly 0.0.

        Raises
        ------
        ValueError
            For any other location.

        Notes
        -----
        The assembled P2 vertex sums are round-off of either sign (exact value 0), so they are replaced by 0.0.
        """
        if location not in ("dof", "node", "cell"):
            raise _location_error(location)
        geo = self.geometry()
        if location == "cell":
            return jnp.sum(geo.weights, axis=1)
        local = jnp.einsum("cq,qa->ca", geo.weights, geo.values)
        m = jnp.zeros(self.dofmap.n_dofs, dtype=local.dtype).at[self.cells.reshape(-1)].add(local.reshape(-1))
        if self.element.cell == "triangle" and self.element.degree == 2:
            m = m.at[: self.mesh.nodes.shape[0]].set(0.0)
        return m

    def interpolate(self, fn: Callable[[Float[Array, "*pts 2"]], Float[Array, "*pts"]]) -> Float[Array, " n"]:
        """Return the Lagrange interpolant's coefficients ``u_a = fn(x_a)`` (flat, interleaved components).

        Parameters
        ----------
        fn : callable
            Maps points ``(n_dofs, 2)`` to values ``(n_dofs,)`` (scalar space) or ``(n_dofs, components)``.

        Returns
        -------
        Array of shape ``(n_dofs * components,)``
            Entry ``components a + i`` is component ``i`` at dof ``a``.

        Raises
        ------
        ValueError
            If ``fn`` returns an array of the wrong shape.
        """
        v = fn(self.coordinates("dof"))
        want = (self.dofmap.n_dofs,) if self.components == 1 else (self.dofmap.n_dofs, self.components)
        if tuple(v.shape) != want:
            raise ValueError(f"fn returned shape {tuple(v.shape)}, expected {want}")
        return v.reshape(-1)

    def _evaluate(
        self, u: Float[Array, " n"], geo: ElementGeometry
    ) -> tuple[Float[Array, "n_cells q *c"], Float[Array, "n_cells q *c 2"]]:
        n = self.dofmap.n_dofs * self.components
        if u.shape != (n,):
            raise ValueError(f"coefficient vector has shape {u.shape}, expected length {n} (n_dofs * components)")
        if self.components == 1:
            ue = u[self.cells]
            return jnp.einsum("qa,ca->cq", geo.values, ue), jnp.einsum("cqad,ca->cqd", geo.grads, ue)
        ue = u.reshape(self.dofmap.n_dofs, self.components)[self.cells]  # (n_cells, n_loc, c)
        return jnp.einsum("qa,cai->cqi", geo.values, ue), jnp.einsum("cqad,cai->cqid", geo.grads, ue)

    def evaluate(self, u: Float[Array, " n"]) -> tuple[Float[Array, "n_cells q *c"], Float[Array, "n_cells q *c 2"]]:
        """Evaluate a coefficient vector and its physical gradient at the form rule's points.

        Parameters
        ----------
        u : Array of shape ``(n_dofs * components,)``
            Flat coefficients (interleaved components).

        Returns
        -------
        values : Array of shape ``(n_cells, q)`` or ``(n_cells, q, components)``
            ``u_h(x_q) = sum_a u_a phi_a(xi_q)``.
        grads : Array of shape ``(n_cells, q, 2)`` or ``(n_cells, q, components, 2)``
            ``grad u_h(x_q) = sum_a u_a J_q^{-T} grad_xi phi_a(xi_q)``.

        Raises
        ------
        ValueError
            If ``u`` does not have length ``n_dofs * components``.
        """
        return self._evaluate(u, self.geometry())

    def error_norms(
        self, u: Float[Array, " n"], exact: Callable[..., Any], grad_exact: Callable[..., Any]
    ) -> tuple[Scalar, Scalar]:
        """Return ``(||u_h - u||_L2, |u_h - u|_H1)`` with the error rule ``n = degree + 3``.

        Parameters
        ----------
        u : Array of shape ``(n_dofs * components,)``
            Flat coefficients.
        exact, grad_exact : callable
            Map points ``(n_cells, q, 2)`` to the exact values ``(n_cells, q[, components])`` and gradients
            ``(n_cells, q[, components], 2)``; their results are cast to the space's dtype.

        Returns
        -------
        tuple of Scalar
            L2 norm and H1 seminorm of the error.

        Notes
        -----
        ``||e||_L2^2 = sum_K sum_q w_q det J_q |e(x_q)|^2``, ``|e|_H1^2 = sum_K sum_q w_q det J_q |grad e(x_q)|^2``
        (components summed); the rule is exact to degree ``2 degree + 5``.
        """
        geo = self._geometry(self._rule(self.element.degree + 3))
        vals, grads = self._evaluate(u, geo)
        e = vals - jnp.asarray(exact(geo.x), dtype=vals.dtype)
        ge = grads - jnp.asarray(grad_exact(geo.x), dtype=grads.dtype)
        e2 = (e * e).reshape(*geo.weights.shape, -1).sum(axis=-1)
        ge2 = (ge * ge).reshape(*geo.weights.shape, -1).sum(axis=-1)
        return jnp.sqrt(jnp.sum(geo.weights * e2)), jnp.sqrt(jnp.sum(geo.weights * ge2))
