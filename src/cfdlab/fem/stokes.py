"""Steady variable-viscosity Stokes: Taylor-Hood P2-P1, PSPG P1-P1, and the discrete inf-sup diagnostic.

Discretization
    ``-div(2 eta eps(u)) + grad p = f``, ``div u = 0`` on a 2D mesh with walls by elimination (free slip: the
    normal velocity component; no slip: both components; homogeneous data) and the pressure gauge (pressure dof
    0 pinned to 0, the returned pressure shifted to zero mean ``p - (int p) / |Omega|``). Unknowns are ordered
    velocity (interleaved, ``2 a + i``) then pressure. Galerkin saddle system ``[[A, B^T], [B, -C]]`` with
    ``A`` the ``ViscousForm`` (``params["eta"]``), ``B`` the ``DivergenceForm`` (``-int q div u``) and the load
    ``LoadForm`` of ``params["f"]``. Taylor-Hood (Taylor and Hood 1973): P2 velocity, P1 pressure, ``C = 0``.
    PSPG (Hughes, Franca and Balestra 1986): equal-order P1-P1 with the pressure block ``-C``,
    ``C_cd = sum_K tau_K int_K grad psi_c . grad psi_d`` and the continuity load ``-sum_K tau_K int_K grad psi_c
    . f`` (``div(2 eta eps(u_h)) = 0`` elementwise for P1), ``tau_K = delta h_K^2 / eta_K``, ``h_K =
    sqrt(2 |K|)``, ``eta_K`` the mean of ``eta`` at the quadrature points (``tau_K = delta h_K^2`` for unit
    viscosity, as in the contract). ``discrete_inf_sup``: generalized eigenvalues of ``S q = lam M_p q`` with
    ``S = B A^-1 B^T`` (plus ``C`` for PSPG) by ``scipy.sparse.linalg.splu`` and ``scipy.linalg.eigh`` (Malkus
    1981; Chapelle and Bathe 1993).
Design order
    Taylor-Hood: ``||u - u_h||_L2 = O(h^3)``, ``|u - u_h|_H1 = O(h^2)``, ``||p - p_h||_L2 = O(h^2)`` for smooth
    solutions (Brezzi 1974; Boffi, Brezzi and Fortin 2013). PSPG P1-P1: ``O(h^2)`` velocity L2 (measured 1.943,
    contract section 9), pressure ``O(h^{3/2})`` measured 1.46 (not asserted).
AD modes
    ``blocks``, ``residual``, ``operator`` and the element matrices are pure ``jnp`` (``jvp``, reverse mode in
    ``u``, ``p``, coefficients and ``mesh.nodes``). ``solve`` is not claimed for AD (contract section 6, open
    question 3); ``discrete_inf_sup`` is forward-only NumPy / SciPy (never traced).
Invariants
    The constrained saddle operator is symmetric (``lineax.symmetric_tag``); Taylor-Hood has exactly one pressure
    null mode (the constants) and a mesh-independent inf-sup constant, P1-P1 has spurious modes and ``beta_h ~ h``,
    PSPG restores the single mode (contract P07-C05); the returned pressure has zero mean; consistency
    (Galerkin orthogonality) on polynomial solutions in the discrete spaces.
Limitations
    Homogeneous wall data on a box ``[lower, upper]`` (``# PHASE2:`` inhomogeneous and curved walls); 2D only;
    PSPG assumes P1 velocity (no viscous term in the strong residual) and is exact only for constant ``eta`` in
    the stabilization. ``spsolve`` has no batching rule (``cfdlab.linalg.sparse_direct``).

References
----------
- C. Taylor, P. Hood, A numerical solution of the Navier-Stokes equations using the finite element technique,
  Comput. Fluids 1 (1973) 73-100, doi:10.1016/0045-7930(73)90027-3.
- F. Brezzi, On the existence, uniqueness and approximation of saddle-point problems arising from Lagrangian
  multipliers, RAIRO Anal. Numer. 8 (1974) 129-151, doi:10.1051/m2an/197408R201291.
- T. J. R. Hughes, L. P. Franca, M. Balestra, A new finite element formulation for computational fluid dynamics:
  V. Circumventing the Babuska-Brezzi condition, Comput. Methods Appl. Mech. Engrg. 59 (1986) 85-99,
  doi:10.1016/0045-7825(86)90025-3.
- D. S. Malkus, Eigenproblems associated with the discrete LBB condition for incompressible finite elements,
  Int. J. Eng. Sci. 19 (1981) 1299-1310, doi:10.1016/0020-7225(81)90013-6.
- D. Chapelle, K. J. Bathe, The inf-sup test, Comput. Struct. 47 (1993) 537-545,
  doi:10.1016/0045-7949(93)90340-J.
- D. Boffi, F. Brezzi, M. Fortin, Mixed Finite Element Methods and Applications, Springer, 2013,
  doi:10.1007/978-3-642-36519-5.
"""

from collections.abc import Callable
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from jax.experimental import sparse as jsparse
from jaxtyping import Array, Float, Int, Scalar

from cfdlab.core.interfaces import AbstractLinearSolver, LinearSolution, Params
from cfdlab.fem.constraints import DirichletConstraint, free_slip_dofs, no_slip_dofs
from cfdlab.fem.forms import AbstractForm, DivergenceForm, LoadForm, ViscousForm
from cfdlab.fem.space import FunctionSpace
from cfdlab.linalg.sparse_direct import SparseDirect, SparsePattern

__all__ = ["PSPGStokes", "StokesSolution", "TaylorHoodStokes", "discrete_inf_sup"]


def _floats(t: tuple[float | int, ...]) -> tuple[float, ...]:
    return tuple(float(v) for v in t)


class StokesSolution(eqx.Module):
    """Final, plain. Velocity, zero-mean pressure and the linear-solve record.

    Parameters
    ----------
    velocity : Array of shape ``(n_u, 2)``
        Velocity at the velocity dofs.
    pressure : Array of shape ``(n_p,)``
        Pressure coefficients with ``int p_h = 0``.
    solve : LinearSolution
        Record of the constrained saddle solve.
    """

    velocity: Float[Array, "n_u 2"]
    pressure: Float[Array, " n_p"]
    solve: LinearSolution


class _PSPGPressureForm(AbstractForm):
    """Final, private. ``C p``: ``y_c = tau_K sum_q w_q grad psi_qc . grad p_h``, ``tau_K = delta h_K^2 / eta_K``."""

    trial: FunctionSpace
    test: FunctionSpace
    delta: float = eqx.field(static=True)

    def element_apply(self, ue: Float[Array, "n_cells m_trial"], params: Params) -> Float[Array, "n_cells m_test"]:
        """Return the PSPG pressure-Laplacian action per cell."""
        geo = self.trial.geometry()
        tau = _pspg_tau(self.trial, self.delta, params)
        grad = jnp.einsum("cqbd,cb->cqd", geo.grads, ue)
        return tau[:, None] * jnp.einsum("cq,cqad,cqd->ca", geo.weights, geo.grads, grad)


def _pspg_tau(pressure: FunctionSpace, delta: float, params: Params) -> Float[Array, " n_cells"]:
    geo = pressure.geometry()
    area = jnp.sum(geo.weights, axis=1)
    eta = jnp.mean(jnp.broadcast_to(jnp.asarray(params["eta"](geo.x), dtype=area.dtype), geo.weights.shape), axis=1)
    return delta * 2.0 * area / eta


def _flat(space: FunctionSpace) -> Int[Array, "n_cells m"]:
    cells = space.cells
    d = space.components
    if d == 1:
        return cells
    return (cells[:, :, None] * d + jnp.arange(d, dtype=cells.dtype)).reshape(cells.shape[0], -1)


class _SaddleSystem(eqx.Module):
    """Final, private. The constrained saddle system shared by Taylor-Hood and PSPG (``delta = 0``: no PSPG)."""

    velocity: FunctionSpace
    pressure: FunctionSpace
    constraint: DirichletConstraint
    pattern: SparsePattern
    delta: float = eqx.field(static=True)

    def __init__(
        self,
        velocity: FunctionSpace,
        pressure: FunctionSpace,
        walls: str,
        lower: tuple[float, float],
        upper: tuple[float, float],
        delta: float,
    ) -> None:
        mv, cv, mp, cp = (
            np.asarray(a) for a in (velocity.mesh.nodes, velocity.mesh.cells, pressure.mesh.nodes, pressure.mesh.cells)
        )
        if velocity.mesh is not pressure.mesh and not (
            mv.shape == mp.shape and cv.shape == cp.shape and np.array_equal(mv, mp) and np.array_equal(cv, cp)
        ):
            raise ValueError("velocity and pressure spaces must share the same mesh")
        self.velocity, self.pressure, self.delta = velocity, pressure, float(delta)
        wall = free_slip_dofs(velocity, lower, upper) if walls == "free_slip" else no_slip_dofs(velocity)
        n_u = velocity.dofmap.n_dofs * 2
        n = n_u + pressure.dofmap.n_dofs
        dofs = np.concatenate([np.asarray(wall), [n_u]]).astype(np.asarray(wall).dtype)
        self.constraint = DirichletConstraint(jnp.asarray(dofs), n)
        idx = jnp.concatenate([_flat(velocity), n_u + pressure.cells], axis=1)
        m = idx.shape[1]
        rows = jnp.broadcast_to(idx[:, :, None], (idx.shape[0], m, m))
        cols = jnp.broadcast_to(idx[:, None, :], (idx.shape[0], m, m))
        free = self.constraint.free()
        self.pattern = SparsePattern(rows, cols, free, (n, n), symmetric=True)

    @property
    def n_u2(self) -> int:
        return self.velocity.dofmap.n_dofs * 2

    def blocks(self) -> tuple[AbstractForm, AbstractForm]:
        return ViscousForm(self.velocity), DivergenceForm(self.velocity, self.pressure)

    def _c_form(self) -> _PSPGPressureForm:
        return _PSPGPressureForm(self.pressure, self.pressure, self.delta)

    def linear(self, params: Params) -> Callable[[Float[Array, " n"]], Float[Array, " n"]]:
        """``w = (u, p) -> (A u + B^T p, B u - C p)`` on the full (unconstrained) vector."""
        visc, div = self.blocks()
        n_u2 = self.n_u2

        def mv(w: Float[Array, " n"]) -> Float[Array, " n"]:
            u, p = w[:n_u2], w[n_u2:]
            bt = jax.linear_transpose(lambda v: div.apply(v, params), u)(p)[0]
            cont = div.apply(u, params)
            if self.delta > 0.0:
                cont = cont - self._c_form().apply(p, params)
            return jnp.concatenate([visc.apply(u, params) + bt, cont])

        return mv

    def load(self, params: Params) -> Float[Array, " n"]:
        """``b = (f_u, -l_p)`` with ``l_p = sum_K tau_K int grad psi . f`` (PSPG; 0 for Taylor-Hood)."""
        fu = LoadForm(self.velocity)(params)
        lp = jnp.zeros(self.pressure.dofmap.n_dofs, dtype=fu.dtype)
        if self.delta > 0.0:
            geo = self.pressure.geometry()
            f = jnp.asarray(params["f"](geo.x), dtype=fu.dtype)
            tau = _pspg_tau(self.pressure, self.delta, params)
            le = tau[:, None] * jnp.einsum("cq,cqad,cqd->ca", geo.weights, geo.grads, f)
            lp = lp.at[self.pressure.cells.reshape(-1)].add(le.reshape(-1))
        return jnp.concatenate([fu, -lp])

    def residual(self, u: Float[Array, " n_u2"], p: Float[Array, " n_p"], params: Params) -> tuple[Any, Any]:
        r = self.linear(params)(jnp.concatenate([u, p])) - self.load(params)
        return r[: self.n_u2], r[self.n_u2 :]

    def operator(self, params: Params) -> lx.FunctionLinearOperator:
        zeros = jnp.zeros(self.constraint.dofs.shape, dtype=self.velocity.mesh.nodes.dtype)
        base, _ = self.constraint.restrict(self.linear(params), zeros)
        return lx.FunctionLinearOperator(base.mv, base.in_structure(), lx.symmetric_tag)

    def element_matrices(self, params: Params) -> Float[Array, "n_cells m m"]:
        visc, div = self.blocks()
        a, b = visc.element_matrices(params), div.element_matrices(params)
        c = (
            -self._c_form().element_matrices(params)
            if self.delta > 0.0
            else jnp.zeros((b.shape[0], b.shape[1], b.shape[1]), dtype=b.dtype)
        )
        top = jnp.concatenate([a, jnp.swapaxes(b, 1, 2)], axis=2)
        return jnp.concatenate([top, jnp.concatenate([b, c], axis=2)], axis=1)

    def sparse_direct(self, params: Params) -> SparseDirect:
        return SparseDirect(self.pattern, self.pattern.values(self.element_matrices(params)))

    def solve(self, params: Params, solver: AbstractLinearSolver) -> StokesSolution:
        zeros = jnp.zeros(self.constraint.dofs.shape, dtype=self.velocity.mesh.nodes.dtype)
        base, rhs = self.constraint.restrict(self.linear(params), zeros)
        op = lx.FunctionLinearOperator(base.mv, base.in_structure(), lx.symmetric_tag)
        sol = solver.solve(op, rhs(self.load(params)))
        w = self.constraint.extend(sol.value, zeros)
        p = w[self.n_u2 :]
        m = self.pressure.measure("dof")
        p = p - jnp.sum(m * p) / jnp.sum(m)
        return StokesSolution(velocity=w[: self.n_u2].reshape(-1, 2), pressure=p, solve=sol)

    def error_norms(self, sol: StokesSolution, exact: Callable[..., Any]) -> tuple[Scalar, Scalar, Scalar]:
        u_l2, u_h1 = self.velocity.error_norms(sol.velocity.reshape(-1), lambda x: exact(x)[0], lambda x: exact(x)[1])
        geo = self.pressure.geometry()
        p_ex = jnp.asarray(exact(geo.x)[2], dtype=geo.weights.dtype)
        mean = jnp.sum(geo.weights * p_ex) / jnp.sum(geo.weights)
        p_l2, _ = self.pressure.error_norms(
            sol.pressure, lambda x: exact(x)[2] - mean, lambda x: jnp.zeros((*x.shape[:-1], 2), dtype=x.dtype)
        )
        return u_l2, u_h1, p_l2


class TaylorHoodStokes(eqx.Module):
    """Final, plain. Taylor-Hood P2-P1 Stokes ``-div(2 eta eps(u)) + grad p = f``, ``div u = 0``.

    Parameters
    ----------
    velocity : FunctionSpace
        Degree 2, ``components = 2``.
    pressure : FunctionSpace
        Degree 1, ``components = 1``, on the same mesh.
    walls : {"free_slip", "no_slip"}
        Homogeneous wall condition on the box ``[lower, upper]`` (static).
    lower, upper : tuple of float or int, optional
        Box corners (static, default the unit square).

    Raises
    ------
    ValueError
        If the velocity degree is not 2 (or components not 2), the pressure degree is not 1 (or components not
        1), or the spaces do not share the mesh.

    Notes
    -----
    ``params`` maps ``"eta"`` and ``"f"`` to callables of the quadrature points. ``residual`` is the
    unconstrained ``(A u + B^T p - f_u, B u)``; ``operator`` the constrained (walls, pressure dof 0 pinned)
    symmetric saddle block; ``error_norms(sol, exact)`` takes ``exact(x) = (u (..., 2), grad u (..., 2, 2) with
    [i, d] = d u_i / d x_d, p (...))``.
    """

    velocity: FunctionSpace
    pressure: FunctionSpace
    walls: Literal["free_slip", "no_slip"] = eqx.field(static=True)
    lower: tuple[float, float] = eqx.field(static=True)
    upper: tuple[float, float] = eqx.field(static=True)
    _system: _SaddleSystem

    def __init__(
        self,
        velocity: FunctionSpace,
        pressure: FunctionSpace,
        walls: Literal["free_slip", "no_slip"],
        lower: tuple[float | int, float | int] = (0.0, 0.0),
        upper: tuple[float | int, float | int] = (1.0, 1.0),
    ) -> None:
        if velocity.element.degree != 2 or velocity.components != 2:
            raise ValueError("TaylorHoodStokes needs a velocity space of degree 2 with components = 2")
        if pressure.element.degree != 1 or pressure.components != 1:
            raise ValueError("TaylorHoodStokes needs a pressure space of degree 1 with components = 1")
        self.velocity, self.pressure, self.walls = velocity, pressure, walls
        lo, hi = _floats(lower), _floats(upper)
        self.lower, self.upper = (lo[0], lo[1]), (hi[0], hi[1])
        self._system = _SaddleSystem(velocity, pressure, walls, self.lower, self.upper, 0.0)

    @property
    def _constraint(self) -> DirichletConstraint:
        return self._system.constraint

    def _load(self, params: Params) -> Float[Array, " n"]:
        return self._system.load(params)

    def blocks(self, params: Params) -> tuple[AbstractForm, AbstractForm]:
        """Return ``(ViscousForm, DivergenceForm)`` (``params`` is accepted for a uniform signature)."""
        del params
        return self._system.blocks()

    def residual(self, u: Float[Array, " n_u2"], p: Float[Array, " n_p"], params: Params) -> tuple[Any, Any]:
        """Return the unconstrained momentum and continuity residuals ``(A u + B^T p - f, B u)``."""
        return self._system.residual(u, p, params)

    def operator(self, params: Params) -> lx.FunctionLinearOperator:
        """Return the constrained symmetric saddle operator on the free dofs."""
        return self._system.operator(params)

    def sparse_direct(self, params: Params) -> SparseDirect:
        """Return a ``SparseDirect`` solver with the CSR values of the constrained saddle block."""
        return self._system.sparse_direct(params)

    def solve(self, params: Params, solver: AbstractLinearSolver) -> StokesSolution:
        """Solve the constrained saddle system; the returned pressure has zero mean."""
        return self._system.solve(params, solver)

    def error_norms(self, sol: StokesSolution, exact: Callable[..., Any]) -> tuple[Scalar, Scalar, Scalar]:
        """Return ``(u L2, u H1 seminorm, p L2)`` errors with the pressure means removed."""
        return self._system.error_norms(sol, exact)


class PSPGStokes(eqx.Module):
    """Final, plain. Equal-order P1-P1 Stokes with PSPG ``-sum_K tau_K (grad q, grad p - f)_K``.

    Parameters
    ----------
    velocity : FunctionSpace
        Degree 1, ``components = 2``.
    pressure : FunctionSpace
        Degree 1, ``components = 1``, on the same mesh.
    delta : float or int, optional
        ``tau_K = delta h_K^2 / eta_K``, ``h_K = sqrt(2 |K|)``; ``> 0`` (static, default 1/3).
    walls : {"free_slip", "no_slip"}, optional
        Default "no_slip".
    lower, upper : tuple of float or int, optional
        Box corners (static, default the unit square).

    Raises
    ------
    ValueError
        If a degree is not 1 (or the component counts are not 2 and 1), ``delta <= 0``, or the spaces do not
        share the mesh.

    Notes
    -----
    Same methods as ``TaylorHoodStokes``; the continuity residual is ``B u - C p + l_p``.
    """

    velocity: FunctionSpace
    pressure: FunctionSpace
    delta: float = eqx.field(static=True)
    walls: Literal["free_slip", "no_slip"] = eqx.field(static=True)
    lower: tuple[float, float] = eqx.field(static=True)
    upper: tuple[float, float] = eqx.field(static=True)
    _system: _SaddleSystem

    def __init__(
        self,
        velocity: FunctionSpace,
        pressure: FunctionSpace,
        delta: float | int = 1 / 3,
        walls: Literal["free_slip", "no_slip"] = "no_slip",
        lower: tuple[float | int, float | int] = (0.0, 0.0),
        upper: tuple[float | int, float | int] = (1.0, 1.0),
    ) -> None:
        if velocity.element.degree != 1 or velocity.components != 2:
            raise ValueError("PSPGStokes needs a velocity space of degree 1 with components = 2")
        if pressure.element.degree != 1 or pressure.components != 1:
            raise ValueError("PSPGStokes needs a pressure space of degree 1 with components = 1")
        delta = float(delta)
        if not delta > 0.0:
            raise ValueError(f"delta={delta} must be > 0")
        self.velocity, self.pressure, self.delta, self.walls = velocity, pressure, delta, walls
        lo, hi = _floats(lower), _floats(upper)
        self.lower, self.upper = (lo[0], lo[1]), (hi[0], hi[1])
        self._system = _SaddleSystem(velocity, pressure, walls, self.lower, self.upper, delta)

    @property
    def _constraint(self) -> DirichletConstraint:
        return self._system.constraint

    def _load(self, params: Params) -> Float[Array, " n"]:
        return self._system.load(params)

    def blocks(self, params: Params) -> tuple[AbstractForm, AbstractForm]:
        """Return ``(ViscousForm, DivergenceForm)`` (``params`` is accepted for a uniform signature)."""
        del params
        return self._system.blocks()

    def residual(self, u: Float[Array, " n_u2"], p: Float[Array, " n_p"], params: Params) -> tuple[Any, Any]:
        """Return the unconstrained residuals ``(A u + B^T p - f, B u - C p + l_p)``."""
        return self._system.residual(u, p, params)

    def operator(self, params: Params) -> lx.FunctionLinearOperator:
        """Return the constrained symmetric saddle operator on the free dofs."""
        return self._system.operator(params)

    def sparse_direct(self, params: Params) -> SparseDirect:
        """Return a ``SparseDirect`` solver with the CSR values of the constrained saddle block."""
        return self._system.sparse_direct(params)

    def solve(self, params: Params, solver: AbstractLinearSolver) -> StokesSolution:
        """Solve the constrained saddle system; the returned pressure has zero mean."""
        return self._system.solve(params, solver)

    def error_norms(self, sol: StokesSolution, exact: Callable[..., Any]) -> tuple[Scalar, Scalar, Scalar]:
        """Return ``(u L2, u H1 seminorm, p L2)`` errors with the pressure means removed."""
        return self._system.error_norms(sol, exact)


def _to_scipy(m: Any) -> sps.csr_matrix:
    if isinstance(m, jsparse.BCOO):
        idx = np.asarray(m.indices)
        return sps.csr_matrix((np.asarray(m.data, dtype=np.float64), (idx[:, 0], idx[:, 1])), shape=m.shape)
    return sps.csr_matrix(np.asarray(m, dtype=np.float64))


def discrete_inf_sup(
    a: Float[Array, "nu nu"] | Any,
    b: Float[Array, "np nu"] | Any,
    m_p: Float[Array, "np np"] | Any,
    *,
    n_eigs: int = 4,
    c: Float[Array, "np np"] | Any = None,
) -> tuple[np.ndarray, int]:
    """Return the smallest generalized eigenvalues of ``(B A^-1 B^T + C) q = lam M_p q`` and the zero count.

    Parameters
    ----------
    a : Array or BCOO of shape ``(nu, nu)``
        Velocity block on the free velocity dofs (symmetric positive definite).
    b : Array or BCOO of shape ``(np, nu)``
        Divergence block (free velocity columns, all pressure rows).
    m_p : Array or BCOO of shape ``(np, np)``
        Pressure mass matrix.
    n_eigs : int, optional
        Number of eigenvalues returned (``>= 2``; clipped to ``np``).
    c : Array or BCOO of shape ``(np, np)``, optional
        Stabilization block added to the Schur complement (PSPG ``C``); default none.

    Returns
    -------
    eigs : numpy.ndarray of shape ``(min(n_eigs, np),)``
        Ascending float64 eigenvalues; ``beta_h = sqrt(eigs[zeros])`` is the inf-sup constant.
    zeros : int
        Number of eigenvalues ``<= 1e3 np eps lam_max`` (pressure modes with ``b(v, q) = 0`` for all ``v``).

    Raises
    ------
    ValueError
        If ``n_eigs < 2``.

    Notes
    -----
    Forward-only float64 SciPy (never traced): ``S = B A^-1 B^T`` by sparse LU, symmetrized ``(S + S^T) / 2``,
    then dense ``scipy.linalg.eigh(S, M_p)`` (Malkus 1981; Chapelle and Bathe 1993).

    Examples
    --------
    >>> import numpy as np
    >>> eigs, zeros = discrete_inf_sup(np.eye(2), np.array([[1.0, 0.0], [0.0, 0.0]]), np.eye(2), n_eigs=2)
    >>> eigs.tolist(), zeros
    ([0.0, 1.0], 1)
    """
    if n_eigs < 2:
        raise ValueError(f"n_eigs={n_eigs} must be at least 2")
    a_s, b_s, m_s = _to_scipy(a), _to_scipy(b), _to_scipy(m_p)
    lu = spla.splu(a_s.tocsc())
    s = b_s @ lu.solve(np.ascontiguousarray(b_s.T.toarray()))
    s = 0.5 * (s + s.T)
    if c is not None:
        c_d = _to_scipy(c).toarray()
        s = s + 0.5 * (c_d + c_d.T)
    lam = np.asarray(sla.eigh(s, m_s.toarray(), eigvals_only=True), dtype=np.float64)
    n_p = lam.size
    tol = 1e3 * n_p * float(np.finfo(np.float64).eps) * float(np.max(np.abs(lam)))
    return lam[: min(n_eigs, n_p)], int(np.sum(lam <= tol))
