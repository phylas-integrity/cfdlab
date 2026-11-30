"""St. Venant-Kirchhoff plane-strain Q2 structure partition, total Lagrangian (Phase 7F).

Discretization: continuous Q2 displacement ``u`` (two components) on the reference configuration
(``cfdlab.fem.space.FunctionSpace``, tensor Gauss rule of the space). Deformation gradient ``F = I + grad u``,
Green-Lagrange strain ``E = (F^T F - I) / 2``, second Piola-Kirchhoff stress ``S = lambda tr(E) I + 2 mu E``,
first Piola-Kirchhoff stress ``P = F S``, stored energy ``W = lambda tr(E)^2 / 2 + mu E : E``. The nodal residual
of a test function ``v`` is ``int P : grad v - int rho_s b . v - sum_wet L . v``: the interface load ``L`` is a
nodal force at each wet node (the consistent load vector, already integrated, as returned by the fluid
partitions), so the work rate is the plain dot product ``L . v^{n+1/2}`` of the section 2.2 convention. Clamped
dofs carry ``u = 0`` (their residual row is replaced by the unknown itself).

Static problem (``static_solve``): Newton on ``R(u) = R_int(u) - f_ext = 0`` with the injected
``AbstractNonlinearSolver`` (Phase 02 ``NewtonSolver``: Jacobian by forward-mode AD of the assembled residual,
linear solves by its dense or Krylov solver). Dynamics (``solve``): implicit midpoint on ``(u, v)``,
``u^{n+1} - u^n = dt v^{n+1/2}``, ``M (v^{n+1} - v^n) = dt (-R_int(u^{n+1/2}) + f_ext + L)`` with the consistent
mass ``M``; the unknown is the half increment ``d = u^{n+1/2} - u^n`` with
``4 M d / dt^2 - 2 M v^n / dt + R_int(u^n + d) - f_ext = 0``, then ``u^{n+1} = u^n + 2 d``,
``v^{n+1} = 4 d / dt - v^n``. Body force ``b`` (per unit mass) is the ``static_solve`` argument, and
``params["body_force"]`` (shape ``(2,)``) in ``solve`` when ``params`` is a mapping with that key (zero otherwise).

Design order: Q2 in space (``O(h^3)`` in L2, ``O(h^2)`` in H1 for smooth solutions); 2 in ``dt`` (implicit
midpoint).

AD modes: ``static_solve`` and ``solve`` differentiate through the injected Newton solver by
``optimistix.ImplicitAdjoint`` (forward and reverse mode with respect to the load, the body force in ``params`` and
the state); the residual, the energy and ``tip_displacement`` are plain ``jnp`` (all modes, ``vmap``).

Invariants: frame indifference (a rigid rotation has ``E = 0``, ``W = 0``, ``R_int = 0``); the residual is the
gradient of the stored energy; the kinetic-energy change of the midpoint step is exactly the work of the
midpoint force, so the only energy error is the midpoint quadrature of the line integral of ``grad W``
(third order in ``|u^{n+1} - u^n|``, so ``O(dt^3)`` per step and ``O(dt^2)`` over a fixed time; zero for a
quadratic energy; the exact energy identity is claimed for linear partitions only, docs/design/phase-7F.md
section 3.11).

Limitations: homogeneous (zero) clamped values only; straight-sided cells (subparametric Q2); dense Newton
Jacobian (problem sizes of the Turek-Hron flag); ``tip_displacement`` and the index checks need a concrete mesh
and concrete index arrays (setup time, outside ``jit``). SVK is not polyconvex: large compressions may lose
the Newton root.

References
----------
- Holzapfel, G. A. (2000). Nonlinear Solid Mechanics: A Continuum Approach for Engineering. Wiley
  (ISBN 978-0-471-82319-3, no DOI).
- Turek, S. and Hron, J. (2006). Proposal for numerical benchmarking of fluid-structure interaction between an
  elastic object and laminar incompressible flow. doi:10.1007/3-540-34596-5_15
- Simo, J. C. and Tarnow, N. (1992). The discrete energy-momentum method. Conserving algorithms for nonlinear
  elastodynamics. doi:10.1007/BF00913408
"""

from collections.abc import Mapping

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractNonlinearSolver, Params, PyTree
from cfdlab.fem.space import FunctionSpace
from cfdlab.fsi.base import AbstractStructurePartition, InterfaceVector, Load

__all__ = ["SaintVenantKirchhoff2D"]

_INVERSE_MAP_ITERS = 30


def _concrete(name: str, a: Array) -> np.ndarray:
    try:
        return np.asarray(a)
    except jax.errors.TracerArrayConversionError as err:
        raise ValueError(f"SaintVenantKirchhoff2D needs concrete {name} (build it outside jit)") from err


def _static_residual(y: Float[Array, " m"], args: PyTree) -> Float[Array, " m"]:
    svk, load, body, _ = args
    u = y.reshape(-1, 2)
    r = svk._internal_force(u) - svk._external_force(load, body)
    return jnp.where(svk._clamped_mask(), u, r).reshape(-1)


def _midpoint_residual(y: Float[Array, " m"], args: PyTree) -> Float[Array, " m"]:
    """Half-increment residual scaled by ``dt^2 / 4``: ``M d - (dt / 2) M v^n + (dt^2 / 4) (R_int - f_ext)``."""
    svk, u0, v0, load, body, dt = args
    d = y.reshape(-1, 2)
    h = dt / 2
    r = svk._mass_apply(d - h * v0) + (h * h) * (svk._internal_force(u0 + d) - svk._external_force(load, body))
    return jnp.where(svk._clamped_mask(), d, r).reshape(-1)


class SaintVenantKirchhoff2D(AbstractStructurePartition):
    """Final. St. Venant-Kirchhoff plane-strain solid on a two-component Q2 space, total Lagrangian.

    The state is the tuple ``(u, v)`` of nodal displacement and velocity, each of shape ``(n, 2)`` with ``n`` the
    number of Q2 nodes; the interface vector is ``u`` at ``wet_nodes``, flattened with interleaved components
    (``x[2 k + i] = u[wet_nodes[k], i]``), and the load ``L`` the nodal force in the same layout.

    Parameters
    ----------
    space : FunctionSpace
        Q2 quadrilateral space with ``components = 2`` on the reference configuration.
    rho_s : float
        Reference density ``rho_s > 0``.
    lame_mu : float
        Shear modulus ``mu > 0``.
    lame_lambda : float
        First Lame parameter, with ``lambda + mu > 0`` (positive plane-strain bulk modulus).
    clamped_dofs : Array of shape (nc,), int
        Flat interleaved dof indices ``2 a + i`` held at zero displacement.
    wet_nodes : Array of shape (n_wet,), int
        Distinct node indices of the fluid-structure interface.
    newton : AbstractNonlinearSolver
        Injected root solver (Phase 02 ``NewtonSolver`` with ``ImplicitAdjoint``).

    Raises
    ------
    ValueError
        If ``rho_s <= 0``, ``mu <= 0``, ``lambda + mu <= 0``, the space is not a two-component Q2 quadrilateral
        space, or an index is out of range (or a wet node repeats).
    """

    space: FunctionSpace
    rho_s: float = eqx.field(static=True, converter=float)
    lame_mu: float = eqx.field(static=True, converter=float)
    lame_lambda: float = eqx.field(static=True, converter=float)
    clamped_dofs: Int[Array, " nc"]
    wet_nodes: Int[Array, " n_wet"]
    newton: AbstractNonlinearSolver

    def __check_init__(self) -> None:
        """Raise ValueError on out-of-range configuration."""
        if not self.rho_s > 0.0:
            raise ValueError(f"SaintVenantKirchhoff2D.rho_s must be > 0, got {self.rho_s}")
        if not self.lame_mu > 0.0:
            raise ValueError(f"SaintVenantKirchhoff2D.lame_mu must be > 0, got {self.lame_mu}")
        if not self.lame_lambda + self.lame_mu > 0.0:
            raise ValueError(
                f"SaintVenantKirchhoff2D.lame_lambda + lame_mu must be > 0, got {self.lame_lambda} + {self.lame_mu}"
            )
        el = self.space.element
        if el.cell != "quadrilateral" or el.degree != 2 or self.space.components != 2:
            raise ValueError(
                "SaintVenantKirchhoff2D.space must be a Q2 quadrilateral space with 2 components, got "
                f"{el.cell} degree {el.degree} with {self.space.components} components"
            )
        n = self.space.dofmap.n_dofs
        c = _concrete("clamped_dofs", self.clamped_dofs)
        if c.ndim != 1 or (c.size and (c.min() < 0 or c.max() >= 2 * n)):
            raise ValueError(f"SaintVenantKirchhoff2D.clamped_dofs must be flat indices in [0, {2 * n})")
        w = _concrete("wet_nodes", self.wet_nodes)
        if w.ndim != 1 or w.size == 0 or w.min() < 0 or w.max() >= n or np.unique(w).size != w.size:
            raise ValueError(f"SaintVenantKirchhoff2D.wet_nodes must be distinct node indices in [0, {n})")

    def _n(self) -> int:
        return self.space.dofmap.n_dofs

    def _clamped_mask(self) -> Array:
        n = self._n()
        return jnp.zeros(2 * n, dtype=bool).at[self.clamped_dofs].set(True).reshape(n, 2)

    def _geo(self, dtype: jnp.dtype) -> tuple[Array, Array, Array]:
        geo = self.space.geometry()
        return geo.weights.astype(dtype), geo.grads.astype(dtype), geo.values.astype(dtype)

    def _strain_stress(self, u: Float[Array, "n 2"]) -> tuple[Array, Array, Array]:
        """Return ``(F, E, S)`` at the quadrature points, each of shape ``(n_cells, q, 2, 2)``."""
        _, grads, _ = self._geo(u.dtype)
        g = jnp.einsum("cai,cqaj->cqij", u[self.space.cells], grads)
        eye = jnp.eye(2, dtype=u.dtype)
        f = eye + g
        e = 0.5 * (g + jnp.swapaxes(g, -1, -2) + jnp.einsum("cqki,cqkj->cqij", g, g))
        tr = e[..., 0, 0] + e[..., 1, 1]
        s = self.lame_lambda * tr[..., None, None] * eye + 2.0 * self.lame_mu * e
        return f, e, s

    def _internal_force(self, u: Float[Array, "n 2"]) -> Float[Array, "n 2"]:
        """``R_int[a, i] = int P_ij d phi_a / d X_j`` with ``P = F S``."""
        w, grads, _ = self._geo(u.dtype)
        f, _, s = self._strain_stress(u)
        p = jnp.einsum("cqik,cqkj->cqij", f, s)
        re = jnp.einsum("cq,cqij,cqaj->cai", w, p, grads)
        return jnp.zeros_like(u).at[self.space.cells].add(re)

    def _mass_apply(self, v: Float[Array, "n 2"]) -> Float[Array, "n 2"]:
        """Consistent mass ``(M v)[a, i] = rho_s int phi_a sum_b phi_b v[b, i]``."""
        w, _, vals = self._geo(v.dtype)
        vq = jnp.einsum("qb,cbi->cqi", vals, v[self.space.cells])
        me = self.rho_s * jnp.einsum("cq,qa,cqi->cai", w, vals, vq)
        return jnp.zeros_like(v).at[self.space.cells].add(me)

    def _external_force(self, load: Load, body: Float[Array, " 2"]) -> Float[Array, "n 2"]:
        """``rho_s b_i int phi_a`` plus the nodal load at the wet nodes."""
        w, _, vals = self._geo(load.dtype)
        m = jnp.zeros(self._n(), dtype=load.dtype).at[self.space.cells].add(jnp.einsum("cq,qa->ca", w, vals))
        f = self.rho_s * m[:, None] * body[None, :]
        return f.at[self.wet_nodes].add(load.reshape(-1, 2))

    def _check_load(self, load: Load) -> None:
        want = (2 * self.wet_nodes.shape[0],)
        if load.shape != want:
            raise ValueError(f"SaintVenantKirchhoff2D load must have shape {want} = (2 n_wet,), got {load.shape}")

    def _check_field(self, name: str, a: Array) -> None:
        if a.shape != (self._n(), 2):
            raise ValueError(f"SaintVenantKirchhoff2D {name} must have shape ({self._n()}, 2) = (n, 2), got {a.shape}")

    @eqx.filter_jit
    def static_solve(self, load: Load, body_force: tuple[float, float], params: Params) -> Float[Array, "n 2"]:
        """Solve the nonlinear static problem ``R_int(u) = f_ext`` by the injected Newton solver.

        Parameters
        ----------
        load : Array of shape (2 n_wet,)
            Nodal interface force (interleaved components).
        body_force : tuple of float
            Body force per unit mass ``b`` (e.g. gravity ``(0, -g)``).
        params : PyTree
            Passed to the residual (unused by it); kept for the implicit adjoint.

        Returns
        -------
        Array of shape (n, 2)
            Nodal displacement, zero on the clamped dofs.

        Raises
        ------
        ValueError
            If ``load`` does not have shape ``(2 n_wet,)``.

        Notes
        -----
        Residual ``R[a, i] = int P_ij d phi_a / d X_j - rho_s b_i int phi_a - L[a, i]`` (``L`` at the wet nodes),
        clamped rows replaced by ``u[a, i]``; Newton from ``u = 0``.
        """
        self._check_load(load)
        body = jnp.asarray(body_force, dtype=load.dtype)
        y0 = jnp.zeros(2 * self._n(), dtype=load.dtype)
        y = self.newton.root(_static_residual, y0, (self, load, body, params))
        u = y.reshape(-1, 2)
        return jnp.where(self._clamped_mask(), jnp.zeros_like(u), u)

    @eqx.filter_jit
    def solve(self, ss: PyTree, load: Load, dt: ScalarLike, params: Params) -> PyTree:
        """Advance one implicit midpoint step under the midpoint interface load.

        Parameters
        ----------
        ss : tuple of (Array of shape (n, 2), Array of shape (n, 2))
            ``(u^n, v^n)``, zero on the clamped dofs.
        load : Array of shape (2 n_wet,)
            Midpoint nodal load ``L^{n+1/2}``.
        dt : Scalar
            Time step.
        params : PyTree
            ``None`` or a mapping; ``params["body_force"]`` (shape ``(2,)``) is the body force per unit mass when
            present, zero otherwise.

        Returns
        -------
        tuple of (Array of shape (n, 2), Array of shape (n, 2))
            ``(u^{n+1}, v^{n+1})``.

        Raises
        ------
        ValueError
            If the state components do not have shape ``(n, 2)`` or the load not ``(2 n_wet,)``.

        Notes
        -----
        Unknown ``d = u^{n+1/2} - u^n`` with ``M d - (dt / 2) M v^n + (dt^2 / 4) (R_int(u^n + d) - f_ext) = 0``
        (Newton from ``d = dt v^n / 2``); ``u^{n+1} = u^n + 2 d``, ``v^{n+1} = 4 d / dt - v^n``.
        """
        u0, v0 = ss
        self._check_field("state u", u0)
        self._check_field("state v", v0)
        self._check_load(load)
        dt = jnp.asarray(dt, dtype=u0.dtype)
        if isinstance(params, Mapping) and "body_force" in params:
            body = jnp.asarray(params["body_force"], dtype=u0.dtype)
        else:
            body = jnp.zeros(2, dtype=u0.dtype)
        d0 = (0.5 * dt * v0).reshape(-1)
        d = self.newton.root(_midpoint_residual, d0, (self, u0, v0, load, body, dt)).reshape(-1, 2)
        mask = self._clamped_mask()
        d = jnp.where(mask, jnp.zeros_like(d), d)
        u1 = u0 + 2.0 * d
        v1 = jnp.where(mask, jnp.zeros_like(d), 4.0 * d / dt - v0)
        return (u1, v1)

    def interface_displacement(self, ss: PyTree) -> InterfaceVector:
        """Return ``u`` at the wet nodes, flattened with interleaved components.

        Parameters
        ----------
        ss : tuple of (Array of shape (n, 2), Array of shape (n, 2))
            ``(u, v)``.

        Returns
        -------
        Array of shape (2 n_wet,)
            ``x[2 k + i] = u[wet_nodes[k], i]``.
        """
        return ss[0][self.wet_nodes].reshape(-1)

    @eqx.filter_jit
    def predict(self, ss: PyTree, dt: ScalarLike) -> InterfaceVector:
        """Return the first coupling iterate ``x^n + dt v^n`` at the wet nodes.

        Parameters
        ----------
        ss : tuple of (Array of shape (n, 2), Array of shape (n, 2))
            ``(u^n, v^n)``.
        dt : Scalar
            Time step.

        Returns
        -------
        Array of shape (2 n_wet,)
            Predicted interface displacement at ``t^{n+1}``.
        """
        u, v = ss
        dt = jnp.asarray(dt, dtype=u.dtype)
        return (u[self.wet_nodes] + dt * v[self.wet_nodes]).reshape(-1)

    @eqx.filter_jit
    def energy(self, ss: PyTree, params: Params) -> Scalar:
        """Return the kinetic plus stored elastic energy.

        Parameters
        ----------
        ss : tuple of (Array of shape (n, 2), Array of shape (n, 2))
            ``(u, v)``.
        params : PyTree
            Unused (the body-force potential is not included).

        Returns
        -------
        Scalar
            ``E = v^T M v / 2 + int (lambda tr(E)^2 / 2 + mu E : E)``.
        """
        u, v = ss
        w, _, _ = self._geo(u.dtype)
        _, e, _ = self._strain_stress(u)
        tr = e[..., 0, 0] + e[..., 1, 1]
        dens = 0.5 * self.lame_lambda * tr * tr + self.lame_mu * jnp.sum(e * e, axis=(-2, -1))
        return 0.5 * jnp.vdot(v, self._mass_apply(v)) + jnp.sum(w * dens)

    def tip_displacement(self, u: Float[Array, "n 2"], point: tuple[float, float]) -> Float[Array, " 2"]:
        """Evaluate the Q2 displacement at a reference-configuration point by the reference-element map.

        Parameters
        ----------
        u : Array of shape (n, 2)
            Nodal displacement.
        point : tuple of float
            Point ``X`` inside the (closed) reference mesh, e.g. point A of Turek and Hron.

        Returns
        -------
        Array of shape (2,)
            ``u_h(X) = sum_a u_a phi_a(xi)`` with ``F_K(xi) = X`` on the first cell containing ``X``.

        Raises
        ------
        ValueError
            If ``u`` has the wrong shape, ``point`` lies outside the mesh, or the mesh is traced.

        Notes
        -----
        The cell and ``xi`` are found in NumPy on the concrete mesh (Newton on the bilinear map ``F_K``, exact for
        parallelograms); the evaluation is ``jnp`` in ``u`` (differentiable in all modes).
        """
        self._check_field("u", u)
        nodes = _concrete("mesh nodes", self.space.mesh.nodes)
        verts = np.asarray(nodes)[_concrete("mesh cells", self.space.mesh.cells)]  # (c, 4, 2)
        xp = np.asarray(point, dtype=np.float64)
        sx = np.array([-1.0, 1.0, 1.0, -1.0])
        sy = np.array([-1.0, -1.0, 1.0, 1.0])
        xi = np.zeros((verts.shape[0], 2))
        with np.errstate(all="ignore"):
            for _ in range(_INVERSE_MAP_ITERS):
                nx_ = (1.0 + sx[None, :] * xi[:, :1]) * (1.0 + sy[None, :] * xi[:, 1:]) / 4.0
                dnx = sx[None, :] * (1.0 + sy[None, :] * xi[:, 1:]) / 4.0
                dny = sy[None, :] * (1.0 + sx[None, :] * xi[:, :1]) / 4.0
                res = np.einsum("cv,cvd->cd", nx_, verts) - xp
                jac = np.stack([np.einsum("cv,cvd->cd", dnx, verts), np.einsum("cv,cvd->cd", dny, verts)], axis=-1)
                xi = xi - np.linalg.solve(jac, res[..., None])[..., 0]
        slack = 1.0 + 64.0 * np.finfo(np.float64).eps
        inside = np.flatnonzero(np.all(np.isfinite(xi), axis=1) & np.all(np.abs(xi) <= slack, axis=1))
        if inside.size == 0:
            raise ValueError(f"SaintVenantKirchhoff2D.tip_displacement: point {tuple(point)} is outside the mesh")
        c = int(inside[0])
        phi = self.space.element.basis(jnp.asarray(xi[c : c + 1], dtype=u.dtype))[0]
        return phi @ u[self.space.cells[c]]

    def ops_per_solve(self) -> int:
        """Return the operation count of one Newton step of ``solve`` times the Newton step limit.

        Returns
        -------
        int
            ``max_steps (m (r + 1) + 2 m^3 / 3)`` with ``m = 2 n`` unknowns and ``r`` the residual cost
            ``n_cells q (32 n_loc + 40)`` (Jacobian by ``m`` forward-mode residual evaluations, dense LU).
        """
        n_cells, n_loc = self.space.cells.shape
        q = int(self.space.rule.weights.shape[0])
        r = n_cells * q * (32 * n_loc + 40)
        m = 2 * self._n()
        steps = int(getattr(self.newton, "max_steps", 1))
        return steps * (m * (r + 1) + (2 * m**3) // 3)
