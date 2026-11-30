"""2D arbitrary Lagrangian-Eulerian finite-volume transport on a moving quadrilateral mesh (Phase 7F, P7F-C06).

Discretization: cell-centred finite volumes for a scalar ``phi`` transported with a constant velocity ``a`` on a
mesh whose nodes move from ``x^n`` to ``x^{n+1}`` over a step, linearly in time with node velocity
``w = (x^{n+1} - x^n) / dt``. The semi-discrete ALE form of cell ``K`` with faces ``f`` is

``d/dt (|K| phi_K) + sum_f (a . N_f - w_f . N_f) phi_f = 0``,

with ``N_f = |f| n_f`` the outward face normal times length (edge ``p -> q`` of a counterclockwise cell gives
``N_f = (y_q - y_p, -(x_q - x_p))``), ``w_f`` the mean of the two node velocities and the central face value
``phi_f = (phi_K + phi_L) / 2``. Geometry is evaluated at the midpoint configuration ``x^{n+1/2} = (x^n +
x^{n+1}) / 2``. Implicit midpoint in time:

``|K|^{n+1} phi^{n+1} - |K|^n phi^n + sum_f (dt a . N_f - dV_f) phi_f^{n+1/2} = 0``,

``phi^{n+1/2} = (phi^n + phi^{n+1}) / 2``, with the swept volume ``dV_f = dt w_f . N_f = (x^{n+1} - x^n)_f .
N_f``. The step is linear in ``phi^{n+1}`` and is solved matrix-free by restarted GMRES (``rtol = 1e-13``,
``atol = 1e-15`` times the mean ``|phi^n|``, both floored at ten machine epsilons of the dtype; solver settings).
Boundary faces carry zero flux: the operator is meant for meshes whose boundary nodes slide along straight walls
(``w . n = 0``) with ``a . n = 0`` there.

Design order: 2 in space on smooth meshes (central fluxes) and 2 in time (implicit midpoint); the operator is
used here for its geometric identities, not for accuracy studies.

AD modes: ``quad_areas`` and ``swept_volumes`` are polynomials of the node coordinates (forward and reverse mode).
``step`` declares no AD mode in this phase (an iterative solve inside; lineax would give implicit derivatives,
not tested).

Invariants: the discrete geometric conservation law (DGCL) ``|K|^{n+1} - |K|^n = sum_f dV_f`` holds per cell to
round-off, because the shoelace area is quadratic in ``t`` for linear node motion, its rate is linear in ``t``
and equals ``sum_f w_f . N_f(t)``, and the midpoint rule integrates a linear rate exactly (Thomas and Lombard
1979; Farhat, Geuzaine and Grandmont 2001). Consequences: a uniform ``phi`` is preserved for ``a = 0``, and
``sum_K |K| phi_K`` is conserved (fluxes are antisymmetric across shared faces). ``negative_control=True``
(tests only) evaluates the geometry at ``x^n`` instead, which breaks the DGCL by ``O(dx^2)``.

Limitations: scalar transport with constant velocity, central (non-dissipative, non-monotone) fluxes, no inflow
or outflow boundaries (``# PHASE2:`` upwind fluxes and boundary conditions); 2D straight-edged quadrilaterals.

References
----------
- Thomas, P. D. and Lombard, C. K. (1979). Geometric conservation law and its application to flow computations
  on moving grids. AIAA J. 17. doi:10.2514/3.61273
- Farhat, C., Geuzaine, P. and Grandmont, C. (2001). The discrete geometric conservation law and the nonlinear
  stability of ALE schemes for the solution of flow problems on moving grids. J. Comput. Phys. 174.
  doi:10.1006/jcph.2001.6932
- Saad, Y. and Schultz, M. H. (1986). GMRES: a generalized minimal residual algorithm for solving nonsymmetric
  linear systems. SIAM J. Sci. Stat. Comput. 7. doi:10.1137/0907058
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Float, Int, ScalarLike

from cfdlab.linalg.krylov import GMRES
from cfdlab.meshes.quad import QuadMesh

__all__ = ["ALETransport2D", "quad_areas"]

_GMRES_RTOL = 1.0e-13
_GMRES_ATOL = 1.0e-15
_GMRES_MAX_STEPS = 64
_EPS_FLOOR = 10.0


def quad_areas(nodes: Float[Array, "n_nodes 2"], cells: Int[Array, "n_cells 4"]) -> Float[Array, " n_cells"]:
    """Return the signed shoelace areas of counterclockwise quadrilaterals.

    Parameters
    ----------
    nodes : Array of shape (n_nodes, 2)
        Node coordinates.
    cells : Array of shape (n_cells, 4)
        Counterclockwise node indices per cell.

    Returns
    -------
    Array of shape (n_cells,)
        ``|K| = (1/2) sum_k (x_k y_{k+1} - x_{k+1} y_k)`` (positive for counterclockwise cells), in the dtype of
        ``nodes``.

    Notes
    -----
    Shapes are checked by the jaxtyping annotations. Exact for straight-edged quadrilaterals; equals the
    bilinear-map area ``sum_q det J`` of ``QuadMesh``.
    """
    p = nodes[cells]
    q = jnp.roll(p, -1, axis=1)
    return 0.5 * jnp.sum(p[..., 0] * q[..., 1] - q[..., 0] * p[..., 1], axis=1)


class ALETransport2D(eqx.Module):
    """Final. ALE finite-volume transport operator with midpoint geometry (P7F-C06), not a partition.

    Parameters
    ----------
    mesh : QuadMesh
        2D reference mesh (connectivity and facet adjacency); moving node sets are passed per step.
    velocity : tuple of float
        Constant transport velocity ``a = (a_x, a_y)``, finite (static, coerced to float; ``(0, 0)`` allowed).
    negative_control : bool, optional
        Static, tests only: evaluate the face geometry at ``x^n`` instead of ``x^{n+1/2}`` (breaks the DGCL).

    Raises
    ------
    ValueError
        If the mesh is not 2D, ``velocity`` does not have two components or a component is not finite.

    Notes
    -----
    Local faces of cell ``K`` are the edges ``(0,1), (1,2), (2,3), (3,0)`` of ``mesh.cells``; the neighbour
    across each is read from ``mesh.cell_facets`` and ``mesh.facet_cells`` at construction (``-1`` on the
    boundary, where the flux is zero).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.meshes.quad import structured_quad_mesh
    >>> mesh = structured_quad_mesh((2, 1), (0.0, 0.0), (2.0, 1.0))
    >>> out = ALETransport2D(mesh, (1.0, 0.0)).step(jnp.asarray([1.0, 3.0]), mesh.nodes, mesh.nodes, 0.5)
    >>> [round(float(v), 12) for v in out]
    [0.0, 4.0]
    """

    mesh: QuadMesh
    velocity: tuple[float, float] = eqx.field(static=True)
    negative_control: bool = eqx.field(static=True)
    _neighbors: Int[Array, "n_cells 4"]

    def __init__(self, mesh: QuadMesh, velocity: tuple[float | int, ...], negative_control: bool = False) -> None:
        if mesh.ndim != 2:
            raise ValueError(f"ALETransport2D needs a 2D QuadMesh, got ndim = {mesh.ndim}")
        if len(velocity) != 2:
            raise ValueError(f"velocity must have 2 components, got {len(velocity)}")
        a = (float(velocity[0]), float(velocity[1]))
        if not all(math.isfinite(v) for v in a):
            raise ValueError(f"velocity must be finite, got {a}")
        cf = np.asarray(mesh.cell_facets)
        fc = np.asarray(mesh.facet_cells)
        own = np.arange(cf.shape[0])[:, None]
        pair = fc[cf]  # (n_cells, 4, 2)
        nb = np.where(pair[..., 0] == own, pair[..., 1], pair[..., 0])
        self.mesh = mesh
        self.velocity = a
        self.negative_control = bool(negative_control)
        self._neighbors = jnp.asarray(nb, dtype=mesh.cells.dtype)

    def _check_nodes(self, nodes0: Float[Array, "n_nodes 2"], nodes1: Float[Array, "n_nodes 2"]) -> None:
        want = tuple(self.mesh.nodes.shape)
        for name, x in (("nodes0", nodes0), ("nodes1", nodes1)):
            if tuple(x.shape) != want:
                raise ValueError(f"{name} shape {tuple(x.shape)} differs from the mesh nodes {want}")

    def _face_normals(
        self, nodes0: Float[Array, "n_nodes 2"], nodes1: Float[Array, "n_nodes 2"]
    ) -> Float[Array, "n_cells 4 2"]:
        """``N_f = (dy, -dx)`` of each local edge at the midpoint (or old, for the negative control) nodes."""
        geo = nodes0 if self.negative_control else 0.5 * (nodes0 + nodes1)
        p = geo[self.mesh.cells]
        e = jnp.roll(p, -1, axis=1) - p
        return jnp.stack([e[..., 1], -e[..., 0]], axis=-1)

    def swept_volumes(
        self, nodes0: Float[Array, "n_nodes 2"], nodes1: Float[Array, "n_nodes 2"]
    ) -> Float[Array, "n_cells n_faces"]:
        """Return the volumes ``dV_f = dt w_f . N_f`` swept by every local face over the step.

        Parameters
        ----------
        nodes0, nodes1 : Array of shape (n_nodes, 2)
            Node coordinates at ``t^n`` and ``t^{n+1}``.

        Returns
        -------
        Array of shape (n_cells, 4)
            ``((x^{n+1} - x^n)_p + (x^{n+1} - x^n)_q) / 2 . N_f`` for local face ``p -> q``, with ``N_f`` at the
            midpoint configuration (``x^n`` for the negative control). Their row sums equal the area changes
            (DGCL); boundary faces of sliding walls sweep zero.

        Raises
        ------
        ValueError
            If a node array does not have the shape of the mesh nodes.
        """
        self._check_nodes(nodes0, nodes1)
        d = (nodes1 - nodes0)[self.mesh.cells]
        dm = 0.5 * (d + jnp.roll(d, -1, axis=1))
        return jnp.sum(dm * self._face_normals(nodes0, nodes1), axis=-1)

    def _face_coefficients(
        self, nodes0: Float[Array, "n_nodes 2"], nodes1: Float[Array, "n_nodes 2"], dt: ScalarLike
    ) -> Float[Array, "n_cells 4"]:
        """``c_f = dt a . N_f - dV_f`` on interior faces, zero on boundary faces."""
        normals = self._face_normals(nodes0, nodes1)
        a = jnp.asarray(self.velocity, dtype=normals.dtype)
        c = jnp.asarray(dt, dtype=normals.dtype) * (normals @ a) - self.swept_volumes(nodes0, nodes1)
        return jnp.where(self._neighbors >= 0, c, jnp.zeros_like(c))

    @eqx.filter_jit
    def step(
        self,
        phi: Float[Array, " n_cells"],
        nodes0: Float[Array, "n_nodes 2"],
        nodes1: Float[Array, "n_nodes 2"],
        dt: ScalarLike,
    ) -> Float[Array, " n_cells"]:
        """Advance ``phi`` by one implicit-midpoint ALE step while the nodes move from ``nodes0`` to ``nodes1``.

        Parameters
        ----------
        phi : Array of shape (n_cells,)
            Cell averages at ``t^n``.
        nodes0, nodes1 : Array of shape (n_nodes, 2)
            Node coordinates at ``t^n`` and ``t^{n+1}``.
        dt : ScalarLike
            Step size.

        Returns
        -------
        Array of shape (n_cells,)
            Cell averages at ``t^{n+1}``, in the dtype of ``phi``.

        Raises
        ------
        ValueError
            If ``phi`` does not have one entry per cell or a node array does not match the mesh nodes.

        Notes
        -----
        Solves ``(|K|^{n+1} + C / 2) phi^{n+1} = (|K|^n - C / 2) phi^n`` with ``(C phi)_K = sum_f c_f (phi_K +
        phi_L) / 2`` and ``c_f = dt a . N_f - dV_f`` (zero on boundary faces), by GMRES on the system scaled by
        ``s = mean |phi^n|`` (so the absolute tolerance is relative to ``s``).
        """
        n_cells = int(self.mesh.cells.shape[0])
        if tuple(phi.shape) != (n_cells,):
            raise ValueError(f"phi shape {tuple(phi.shape)} differs from ({n_cells},)")
        self._check_nodes(nodes0, nodes1)
        dtype = phi.dtype
        x0, x1 = nodes0.astype(dtype), nodes1.astype(dtype)
        coef = self._face_coefficients(x0, x1, dt)
        a0 = quad_areas(x0, self.mesh.cells)
        a1 = quad_areas(x1, self.mesh.cells)
        safe = jnp.where(self._neighbors >= 0, self._neighbors, 0)

        def flux(u: Float[Array, " n_cells"]) -> Float[Array, " n_cells"]:
            return jnp.sum(coef * 0.5 * (u[:, None] + u[safe]), axis=1)

        def matvec(u: Float[Array, " n_cells"]) -> Float[Array, " n_cells"]:
            return a1 * u + 0.5 * flux(u)

        s = jax.lax.stop_gradient(jnp.mean(jnp.abs(phi)))
        s = jnp.where(s > 0, s, jnp.ones_like(s))
        rhs = (a0 * phi - 0.5 * flux(phi)) / s
        floor = _EPS_FLOOR * float(jnp.finfo(dtype).eps)
        solver = GMRES(
            rtol=max(_GMRES_RTOL, floor),
            atol=max(_GMRES_ATOL, floor),
            max_steps=_GMRES_MAX_STEPS,
            throw=False,
        )
        op = lx.FunctionLinearOperator(matvec, jax.ShapeDtypeStruct((n_cells,), dtype))
        return s * solver.solve(op, rhs, x0=phi / s).value
