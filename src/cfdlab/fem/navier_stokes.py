"""Steady incompressible Navier-Stokes with SUPG/PSPG stabilization on equal-order P1-P1 triangles.

Discretization
    ``(u . grad) u - nu Lap u + grad p = f``, ``div u = 0`` on a 2D triangle mesh, P1 velocity (interleaved,
    ``2 a + i``) and P1 pressure, unknowns ordered velocity then pressure (Tezduyar 1991). Momentum residual
    ``nu (grad u, grad v) + (u . grad u - f, v) - (p, div v) + sum_K tau_K (u . grad v, r_m)_K`` and continuity
    residual ``(div u, q) + sum_K tau_K (grad q, r_m)_K`` with the strong residual ``r_m = u . grad u + grad p - f``
    (``Lap u_h = 0`` elementwise for P1) and ``tau_K = ((2 |u|_K / h_K)^2 + (4 nu / h_K^2)^2)^{-1/2}``, ``|u|_K`` the
    mean of ``|u_h|`` over the quadrature points, ``h_K = sqrt(2 |K|)``. PSPG (Hughes, Franca and Balestra 1986)
    is the ``(grad q, r_m)`` term; SUPG (Brooks and Hughes 1982) the ``(u . grad v, r_m)`` term. Dirichlet
    velocity on every boundary dof (``params["g"]``, default 0) and the pressure gauge (pressure dof 0 pinned to 0,
    the returned pressure shifted to zero mean) are imposed by elimination.
Design order
    Not asserted in Phase 07 (contract open question 6: no Kovasznay study). The method is consistent: an exact
    solution with ``r_m = 0`` in the discrete spaces satisfies every interior momentum row and every continuity
    row (unit test ``test_supg_pspg_consistency``).
AD modes
    ``tau`` and ``residual`` are pure ``jnp`` (``jvp`` and reverse mode in ``u``, ``p`` and ``mesh.nodes``;
    ``|u|`` uses a safe square root with derivative 0 at ``u = 0``). ``solve`` is not claimed for AD (contract
    section 6, open question 3).
Invariants
    Consistency on exact solutions in ``V_h x Q_h`` with ``r_m = 0``; the returned pressure has zero mean; dtype
    follows ``mesh.nodes`` (float32 stays float32).
Limitations
    P1-P1 triangles only (``Lap u_h = 0``; ``# PHASE2:`` P2 velocity with the Hessian term); Dirichlet velocity on
    the whole boundary; no convergence study (open question 6). ``solve`` takes the Newton iterations of the
    injected nonlinear solver, then one further Newton step with the injected linear solver; a ``SparseDirect``
    linear solver is re-valued with the Jacobian's CSR values at the iterate (its pattern must be the problem's).

References
----------
- T. E. Tezduyar, Stabilized finite element formulations for incompressible flow computations, Adv. Appl. Mech.
  28 (1991) 1-44, doi:10.1016/S0065-2156(08)70153-4.
- T. J. R. Hughes, L. P. Franca, M. Balestra, A new finite element formulation for computational fluid dynamics:
  V. Circumventing the Babuska-Brezzi condition, Comput. Methods Appl. Mech. Engrg. 59 (1986) 85-99,
  doi:10.1016/0045-7825(86)90025-3.
- A. N. Brooks, T. J. R. Hughes, Streamline upwind/Petrov-Galerkin formulations for convection dominated flows,
  Comput. Methods Appl. Mech. Engrg. 32 (1982) 199-259, doi:10.1016/0045-7825(82)90071-8.
"""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Float, Int

from cfdlab.core.interfaces import AbstractLinearSolver, AbstractNonlinearSolver, Params
from cfdlab.fem.constraints import DirichletConstraint, no_slip_dofs
from cfdlab.fem.space import FunctionSpace
from cfdlab.fem.stokes import StokesSolution
from cfdlab.linalg.sparse_direct import SparseDirect, SparsePattern

__all__ = ["StabilizedNavierStokes"]


def _safe_norm(v: Float[Array, "*b 2"]) -> Float[Array, "*b"]:
    """``|v|`` with derivative 0 at ``v = 0`` (double ``where``)."""
    s = jnp.sum(v * v, axis=-1)
    pos = s > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, s, 1.0)), 0.0)


def _cell_terms(
    we: Float[Array, " m"],
    w: Float[Array, " q"],
    phi: Float[Array, "q 3"],
    dphi: Float[Array, "q 3 2"],
    f: Float[Array, "q 2"],
    nu: float,
) -> Float[Array, "t q m"]:
    """Per-quadrature-point contributions of each residual term on one cell (local order ``u_a,i`` then ``p_a``).

    Terms: viscous, convective, ``-f``, pressure ``-(p, div v)``, SUPG times each of the three pieces of ``r_m``,
    ``(div u, q)``, PSPG times each piece of ``r_m``. Their sum over terms and points is the element residual.
    """
    ue, pe = we[:6].reshape(3, 2), we[6:]
    uq = phi @ ue
    gu = jnp.einsum("qad,ai->qid", dphi, ue)
    gp = jnp.einsum("qad,a->qd", dphi, pe)
    pq = phi @ pe
    conv = jnp.einsum("qd,qid->qi", uq, gu)
    area = jnp.sum(w)
    h = jnp.sqrt(2.0 * area)
    speed = jnp.mean(_safe_norm(uq))
    tau = ((2.0 * speed / h) ** 2 + (4.0 * nu / h**2) ** 2) ** -0.5
    adv = jnp.einsum("qd,qad->qa", uq, dphi)  # u . grad phi_a
    zero_p = jnp.zeros((w.shape[0], 3), dtype=we.dtype)
    zero_u = jnp.zeros((w.shape[0], 6), dtype=we.dtype)

    def mom(t: Float[Array, "q 3 2"]) -> Float[Array, "q m"]:
        return jnp.concatenate([t.reshape(w.shape[0], 6), zero_p], axis=1)

    def cont(t: Float[Array, "q 3"]) -> Float[Array, "q m"]:
        return jnp.concatenate([zero_u, t], axis=1)

    pieces = (conv, gp, -f)
    terms = [
        mom(nu * w[:, None, None] * jnp.einsum("qid,qad->qai", gu, dphi)),
        mom(w[:, None, None] * phi[:, :, None] * conv[:, None, :]),
        mom(-w[:, None, None] * phi[:, :, None] * f[:, None, :]),
        mom(-w[:, None, None] * pq[:, None, None] * dphi),
    ]
    terms += [mom(tau * w[:, None, None] * adv[:, :, None] * r[:, None, :]) for r in pieces]
    terms.append(cont(w[:, None] * phi * (gu[:, 0, 0] + gu[:, 1, 1])[:, None]))
    terms += [cont(tau * w[:, None] * jnp.einsum("qad,qd->qa", dphi, r)) for r in pieces]
    return jnp.stack(terms)


class StabilizedNavierStokes(eqx.Module):
    """Final, plain. SUPG/PSPG steady Navier-Stokes on P1-P1 triangles (Tezduyar 1991).

    Parameters
    ----------
    velocity : FunctionSpace
        Degree 1 on a triangle mesh, ``components = 2``.
    pressure : FunctionSpace
        Degree 1, ``components = 1``, on the same mesh.
    nu : float or int
        Kinematic viscosity, ``> 0`` (static, stored as float).

    Raises
    ------
    ValueError
        If ``nu <= 0``, the velocity space is not P1 on triangles with 2 components, the pressure space is not P1
        with 1 component, or the spaces do not share the mesh.

    Notes
    -----
    ``params`` maps ``"f"`` (body force, points ``(..., 2)`` to ``(..., 2)``) and optionally ``"g"`` (Dirichlet
    velocity, default 0) to callables. Momentum
    ``nu (grad u, grad v) + (u . grad u - f, v) - (p, div v) + sum_K tau_K (u . grad v, r_m)_K``, continuity
    ``(div u, q) + sum_K tau_K (grad q, r_m)_K``, ``r_m = u . grad u + grad p - f``,
    ``tau_K = ((2 |u|_K / h_K)^2 + (4 nu / h_K^2)^2)^{-1/2}``, ``h_K = sqrt(2 |K|)``.

    References
    ----------
    - Tezduyar (1991), doi:10.1016/S0065-2156(08)70153-4.
    - Hughes, Franca and Balestra (1986), doi:10.1016/0045-7825(86)90025-3.
    """

    velocity: FunctionSpace
    pressure: FunctionSpace
    nu: float = eqx.field(static=True)
    _constraint: DirichletConstraint
    _pattern: SparsePattern
    _idx: Int[Array, "n_cells 9"]

    def __init__(self, velocity: FunctionSpace, pressure: FunctionSpace, nu: float | int) -> None:
        if float(nu) <= 0.0:
            raise ValueError(f"nu={nu} must be > 0")
        if velocity.element.degree != 1 or velocity.components != 2 or velocity.mesh.cells.shape[1] != 3:
            raise ValueError("StabilizedNavierStokes needs a P1 triangle velocity space with components = 2")
        if pressure.element.degree != 1 or pressure.components != 1:
            raise ValueError("StabilizedNavierStokes needs a P1 pressure space with components = 1")
        mv, cv = np.asarray(velocity.mesh.nodes), np.asarray(velocity.mesh.cells)
        mp, cp = np.asarray(pressure.mesh.nodes), np.asarray(pressure.mesh.cells)
        if velocity.mesh is not pressure.mesh and not (
            mv.shape == mp.shape and cv.shape == cp.shape and np.array_equal(mv, mp) and np.array_equal(cv, cp)
        ):
            raise ValueError("velocity and pressure spaces must share the same mesh")
        self.velocity, self.pressure, self.nu = velocity, pressure, float(nu)
        n_u2 = velocity.dofmap.n_dofs * 2
        n = n_u2 + pressure.dofmap.n_dofs
        wall = np.asarray(no_slip_dofs(velocity))
        dofs = np.concatenate([wall, [n_u2]]).astype(wall.dtype)
        self._constraint = DirichletConstraint(jnp.asarray(dofs), n)
        cells = velocity.cells
        flat_u = (cells[:, :, None] * 2 + jnp.arange(2, dtype=cells.dtype)).reshape(cells.shape[0], -1)
        idx = jnp.concatenate([flat_u, n_u2 + pressure.cells], axis=1)
        m = idx.shape[1]
        rows = jnp.broadcast_to(idx[:, :, None], (idx.shape[0], m, m))
        cols = jnp.broadcast_to(idx[:, None, :], (idx.shape[0], m, m))
        self._pattern = SparsePattern(rows, cols, self._constraint.free(), (n, n), symmetric=False)
        self._idx = idx

    @property
    def _n_u2(self) -> int:
        return self.velocity.dofmap.n_dofs * 2

    def tau(self, u: Float[Array, " n_u2"]) -> Float[Array, " n_cells"]:
        """Return ``tau_K = ((2 |u|_K / h_K)^2 + (4 nu / h_K^2)^2)^{-1/2}`` per cell.

        Parameters
        ----------
        u : Array of shape ``(2 n_u,)``
            Interleaved velocity coefficients.

        Returns
        -------
        Array of shape ``(n_cells,)``
            Stabilization parameter in the dtype of ``mesh.nodes``.
        """
        geo = self.velocity.geometry()
        ue = u.astype(geo.weights.dtype).reshape(-1, 2)[self.velocity.cells]
        uq = jnp.einsum("qa,cai->cqi", geo.values, ue)
        speed = jnp.mean(_safe_norm(uq), axis=1)
        h = jnp.sqrt(2.0 * jnp.sum(geo.weights, axis=1))
        return ((2.0 * speed / h) ** 2 + (4.0 * self.nu / h**2) ** 2) ** -0.5

    def _cells(self, params: Params) -> tuple[Any, ...]:
        geo = self.velocity.geometry()
        f = jnp.asarray(params["f"](geo.x), dtype=geo.weights.dtype)
        return geo.weights, geo.values.astype(geo.weights.dtype), geo.grads, f

    def _element_terms(self, w: Float[Array, " n"], params: Params) -> Float[Array, "t n_cells q 9"]:
        """Per term, cell and quadrature point: the contributions whose sum is the element residual."""
        wq, phi, dphi, f = self._cells(params)
        we = w.astype(wq.dtype)[self._idx]
        out = jax.vmap(lambda a, b, c, d: _cell_terms(a, b, phi, c, d, self.nu))(we, wq, dphi, f)
        return jnp.moveaxis(out, 1, 0)

    def _assemble(self, e: Float[Array, "n_cells 9"]) -> Float[Array, " n"]:
        n = self._constraint.n
        return jnp.zeros(n, dtype=e.dtype).at[self._idx.reshape(-1)].add(e.reshape(-1))

    def _element_jacobians(self, w: Float[Array, " n"], params: Params) -> Float[Array, "n_cells 9 9"]:
        wq, phi, dphi, f = self._cells(params)
        we = w.astype(wq.dtype)[self._idx]

        def local(a: Any, b: Any, c: Any, d: Any) -> Any:
            return jax.jacfwd(lambda z: jnp.sum(_cell_terms(z, b, phi, c, d, self.nu), axis=(0, 1)))(a)

        return jax.vmap(local)(we, wq, dphi, f)

    def residual(self, u: Float[Array, " n_u2"], p: Float[Array, " n_p"], params: Params) -> tuple[Any, Any]:
        """Return the unconstrained momentum and continuity residuals.

        Parameters
        ----------
        u : Array of shape ``(2 n_u,)``
            Interleaved velocity coefficients.
        p : Array of shape ``(n_p,)``
            Pressure coefficients.
        params : dict
            ``"f"`` callable (``"g"`` is not used here).

        Returns
        -------
        tuple of Array
            Momentum residual ``(2 n_u,)`` and continuity residual ``(n_p,)``.
        """
        w = jnp.concatenate([u, p.astype(u.dtype)])
        r = self._assemble(jnp.sum(self._element_terms(w, params), axis=(0, 2)))
        return r[: self._n_u2], r[self._n_u2 :]

    def _values(self, params: Params, dtype: Any) -> Float[Array, " nc"]:
        """Prescribed values: ``g`` at the wall dofs (default 0), then 0 for the pinned pressure dof."""
        nc = self._constraint.dofs.shape[0]
        if "g" not in params:
            return jnp.zeros(nc, dtype=dtype)
        g = jnp.asarray(self.velocity.interpolate(params["g"]), dtype=dtype)
        return jnp.concatenate([g[self._constraint.dofs[:-1]], jnp.zeros(1, dtype=dtype)])

    def _full(self, y: Float[Array, " nf"], params: Params) -> Float[Array, " n"]:
        return self._constraint.extend(y, self._values(params, y.dtype))

    def _free_residual(self, y: Float[Array, " nf"], params: Params) -> Float[Array, " nf"]:
        """Return the residual on the free rows at the full vector ``extend(y, g)`` (the Newton function)."""
        w = self._full(y, params)
        r = self._assemble(jnp.sum(self._element_terms(w, params), axis=(0, 2)))
        return r[self._constraint.free()]

    def solve(self, params: Params, nonlinear: AbstractNonlinearSolver, linear: AbstractLinearSolver) -> StokesSolution:
        """Solve the stabilized steady Navier-Stokes system from a zero start.

        Parameters
        ----------
        params : dict
            ``"f"`` and optionally ``"g"`` (Dirichlet velocity on the whole boundary) callables.
        nonlinear : AbstractNonlinearSolver
            Newton-type root solver (Phase 02 ``NewtonSolver`` or ``JFNK``) applied to the free-row residual.
        linear : AbstractLinearSolver
            Solver of the one further Newton step taken after ``nonlinear`` returns; a ``SparseDirect`` is
            re-valued with the CSR values of the Jacobian at the returned iterate (its pattern must be the
            problem's).

        Returns
        -------
        StokesSolution
            Velocity ``(n_u, 2)``, zero-mean pressure and the ``LinearSolution`` of the final Newton step.

        Notes
        -----
        Stopping rule: the nonlinear solver iterates until its own termination test passes (optimistix Cauchy
        test in ``NewtonSolver``); then ``y <- y - J(y)^{-1} R(y)`` once, so the returned iterate is one Newton
        step past the converged one (an exactly zero update leaves it unchanged).
        """
        dtype = self.velocity.mesh.nodes.dtype
        y0 = jnp.zeros(self._constraint.free().shape, dtype=dtype)

        def fn(y: Any, args: Any) -> Any:
            prob, prm = args
            return prob._free_residual(y, prm)

        y = nonlinear.root(fn, y0, (self, params))
        r = self._free_residual(y, params)
        op = lx.FunctionLinearOperator(
            lambda v: jax.jvp(lambda z: self._free_residual(z, params), (y,), (v,))[1],
            jax.ShapeDtypeStruct(y.shape, y.dtype),
        )
        if isinstance(linear, SparseDirect):
            jac = self._element_jacobians(self._full(y, params), params)
            linear = SparseDirect(linear.pattern, linear.pattern.values(jac))
        step = linear.solve(op, -r)
        w = self._full(y + step.value, params)
        p = w[self._n_u2 :]
        m = self.pressure.measure("dof")
        p = p - jnp.sum(m * p) / jnp.sum(m)
        return StokesSolution(velocity=w[: self._n_u2].reshape(-1, 2), pressure=p, solve=step)
