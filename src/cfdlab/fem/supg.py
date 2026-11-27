"""SUPG-stabilized steady advection-diffusion ``-kappa Lap u + beta . grad u = f`` on P1 / P2 triangles.

Discretization
    Continuous Lagrange P1 or P2 on a ``SimplexMesh`` (``cfdlab.fem.space.FunctionSpace``), strong Dirichlet
    data ``u = g`` on every boundary dof (elimination, ``cfdlab.fem.constraints``). Streamline-upwind
    Petrov-Galerkin form (Brooks and Hughes 1982):
    ``kappa (grad u, grad v) + (beta . grad u, v) + sum_K tau_K (beta . grad v, beta . grad u - kappa Lap u)_K
    = (f, v) + sum_K tau_K (beta . grad v, f)_K``, with ``Lap u_h`` from ``LagrangeElement.hessian_basis``
    (zero for P1). ``tau_K = h_K / (2 |beta|_K p) (coth Pe_K - 1/Pe_K)``, ``Pe_K = |beta|_K h_K / (2 kappa p)``,
    ``|beta|_K`` the mean of ``|beta(x_q)|`` and ``h_K`` the mean over the quadrature points of the element
    length in the flow direction ``2 |beta| / sum_a |beta . grad phi_a|`` (Tezduyar and Park 1986);
    ``coth Pe - 1/Pe`` is ``1/tanh(Pe) - 1/Pe`` for ``Pe > 1e-3`` and ``Pe/3`` below (series, no cancellation).
    ``stabilized = False`` is plain Galerkin. ``params`` holds the callables ``"beta"`` (points ``(..., 2)`` to
    ``(..., 2)``), ``"f"`` (to ``(...)``) and ``"g"`` (boundary dof coordinates ``(n_bnd, 2)`` to ``(n_bnd,)``).
Design order
    ``O(h^{p+1})`` in L2 and ``O(h^p)`` in H1 for diffusion-dominated cells; the streamline-diffusion norm error
    is ``O(h^{p+1/2})`` for advection-dominated cells (Brooks and Hughes 1982; Ern and Guermond 2004, ch. 5).
    With the optimal tau, P1 on a problem reducible to 1D is nodally exact (Christie, Griffiths, Mitchell and
    Zienkiewicz 1976).
AD modes
    ``tau``, ``residual`` and ``operator`` are pure ``jnp``: ``jvp``, reverse mode and ``vmap`` with respect to
    ``u``, arrays closed over by the coefficient callables and ``mesh.nodes``. ``solve`` with ``SparseDirect`` is
    differentiable by ``jvp`` and ``vjp_implicit`` (``custom_linear_solve`` with the transposed CSR); no
    ``vmap``, ``jacfwd`` or ``hessian`` through ``spsolve`` (``cfdlab.linalg.sparse_direct``).
Invariants
    Galerkin orthogonality (consistency): the residual of a solution in ``V_h`` vanishes for every ``kappa``;
    ``tau >= 0`` and ``tau = 0`` where ``beta = 0``; the stabilization adds the nonnegative streamline-diffusion
    term ``tau (beta . grad v, beta . grad u)``; the CSR pattern is the nonsymmetric free-free block.
Limitations
    Triangles only (``# PHASE2:`` quadrilateral SUPG raises ValueError); straight cells (affine map, so the
    physical Hessian is ``J^-T H J^-1``); homogeneous ``kappa``; Dirichlet data on the whole boundary. P2 is
    consistent but not oscillation-free: with the same tau its maximum exceeds the exact maximum by up to 0.455
    on boundary layers (contract section 8, P07-C04; open question 4).

References
----------
- A. N. Brooks, T. J. R. Hughes, Streamline upwind/Petrov-Galerkin formulations for convection dominated flows,
  Comput. Methods Appl. Mech. Engrg. 32 (1982) 199-259, doi:10.1016/0045-7825(82)90071-8.
- T. E. Tezduyar, Y. J. Park, Discontinuity-capturing finite element formulations for nonlinear
  convection-diffusion-reaction equations, Comput. Methods Appl. Mech. Engrg. 59 (1986) 307-325,
  doi:10.1016/0045-7825(86)90003-4.
- I. Christie, D. F. Griffiths, A. R. Mitchell, O. C. Zienkiewicz, Finite element methods for second order
  differential equations with significant first derivatives, Int. J. Numer. Methods Eng. 10 (1976) 1389-1396,
  doi:10.1002/nme.1620100617.
- A. Ern, J.-L. Guermond, Theory and Practice of Finite Elements, Springer, 2004, doi:10.1007/978-1-4757-4355-5.
"""

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float

from cfdlab.core.interfaces import AbstractLinearSolver, Params
from cfdlab.fem.constraints import DirichletConstraint
from cfdlab.fem.forms import AbstractForm, LoadForm
from cfdlab.fem.space import FunctionSpace
from cfdlab.linalg.sparse_direct import SparseDirect, SparsePattern

__all__ = ["AdvectionDiffusionSUPG"]

_PE_SERIES = 1e-3  # below this cell Peclet number coth(Pe) - 1/Pe is evaluated by its series Pe/3


def _safe_div(num: Float[Array, "..."], den: Float[Array, "..."]) -> Float[Array, "..."]:
    """``num / den`` where ``den > 0`` and 0 elsewhere, with finite derivatives (double ``where``)."""
    pos = den > 0
    return jnp.where(pos, num / jnp.where(pos, den, 1.0), 0.0)


def _norm(v: Float[Array, "... 2"]) -> Float[Array, "..."]:
    """Euclidean norm with a finite derivative at 0."""
    s = jnp.sum(v * v, axis=-1)
    pos = s > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, s, 1.0)), 0.0)


def _laplacians(space: FunctionSpace) -> Float[Array, "n_cells q n_loc"]:
    """Physical Laplacians ``Lap phi_a = tr(J^-T H_a J^-1)`` at the form rule's points (affine triangles)."""
    nodes = space.mesh.nodes
    xi = space.rule.points.astype(nodes.dtype)
    xv = nodes[space.mesh.cells]
    jac = jnp.stack([xv[:, 1] - xv[:, 0], xv[:, 2] - xv[:, 0]], axis=-1)  # J[d, k] = d x_d / d xi_k
    det = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
    row0 = jnp.stack([jac[:, 1, 1], -jac[:, 0, 1]], axis=-1)
    row1 = jnp.stack([-jac[:, 1, 0], jac[:, 0, 0]], axis=-1)
    inv = jnp.stack([row0, row1], axis=-2) / det[:, None, None]  # inv[k, d] = d xi_k / d x_d
    metric = jnp.einsum("ckd,cld->ckl", inv, inv)
    return jnp.einsum("qakl,ckl->cqa", space.element.hessian_basis(xi), metric)


def _tau(space: FunctionSpace, kappa: float, params: Params) -> Float[Array, " n_cells"]:
    """Optimal tau per cell (Tezduyar and Park 1986 element length, Christie et al. 1976 upwind function)."""
    geo = space.geometry()
    beta = jnp.asarray(params["beta"](geo.x), dtype=geo.weights.dtype)
    bnorm = _norm(beta)
    den = jnp.sum(jnp.abs(jnp.einsum("cqd,cqad->cqa", beta, geo.grads)), axis=-1)
    h = jnp.mean(_safe_div(2.0 * bnorm, den), axis=1)
    b = jnp.mean(bnorm, axis=1)
    p = float(space.element.degree)
    pe = b * h / (2.0 * kappa * p)
    big = pe > _PE_SERIES
    pe_safe = jnp.where(big, pe, 1.0)
    xi = jnp.where(big, 1.0 / jnp.tanh(pe_safe) - 1.0 / pe_safe, pe / 3.0)
    return _safe_div(h * xi, 2.0 * p * b)


class _SUPGForm(AbstractForm):
    """Final, private. The (stabilized) advection-diffusion bilinear form on one scalar P1 / P2 space."""

    trial: FunctionSpace
    test: FunctionSpace
    kappa: float = eqx.field(static=True)
    stabilized: bool = eqx.field(static=True)

    def element_apply(self, ue: Float[Array, "n_cells m_trial"], params: Params) -> Float[Array, "n_cells m_test"]:
        """Return ``kappa (G_a, G u) + (phi_a, beta . G u) + tau (beta . G_a, beta . G u - kappa Lap u)`` per cell."""
        space = self.trial
        geo = space.geometry()
        beta = jnp.asarray(params["beta"](geo.x), dtype=geo.weights.dtype)
        gu = jnp.einsum("cqbd,cb->cqd", geo.grads, ue)
        bgu = jnp.sum(beta * gu, axis=-1)
        y = self.kappa * jnp.einsum("cq,cqad,cqd->ca", geo.weights, geo.grads, gu)
        y = y + jnp.einsum("cq,qa,cq->ca", geo.weights, geo.values, bgu)
        if not self.stabilized:
            return y
        strong = bgu
        if space.element.degree == 2:
            strong = strong - self.kappa * jnp.einsum("cqb,cb->cq", _laplacians(space), ue)
        bg = jnp.einsum("cqd,cqad->cqa", beta, geo.grads)
        tau = _tau(space, self.kappa, params)
        return y + jnp.einsum("c,cq,cqa,cq->ca", tau, geo.weights, bg, strong)


class AdvectionDiffusionSUPG(eqx.Module):
    """Final, plain. SUPG advection-diffusion ``-kappa Lap u + beta . grad u = f`` with ``u = g`` on the boundary.

    Parameters
    ----------
    space : FunctionSpace
        Scalar P1 or P2 space on a ``SimplexMesh``.
    kappa : float or int
        Diffusivity, ``> 0`` (static, stored as float).
    stabilized : bool, optional
        Add the SUPG terms (default True); False is plain Galerkin.

    Raises
    ------
    ValueError
        If ``kappa <= 0``, the space is not on triangles (``# PHASE2:`` quadrilateral SUPG) or
        ``space.components != 1``.

    Notes
    -----
    ``params`` maps ``"beta"``, ``"f"`` and ``"g"`` to callables (module docstring). The free-free system is
    ``A_FF u_F = b_F - A_FC g`` over the non-boundary dofs; ``residual`` is the unconstrained ``A u - b``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.meshes.simplex import structured_simplex_mesh
    >>> space = FunctionSpace(structured_simplex_mesh((1, 1), (0.0, 0.0), (1.0, 1.0)), 1)
    >>> beta = lambda x: jnp.stack([1.0 + 0.0 * x[..., 0], 0.0 * x[..., 0]], axis=-1)
    >>> [round(float(t), 6) for t in AdvectionDiffusionSUPG(space, 0.5).tau({"beta": beta})]
    [0.156518, 0.156518]
    """

    space: FunctionSpace
    kappa: float = eqx.field(static=True)
    stabilized: bool = eqx.field(static=True)
    _constraint: DirichletConstraint
    _pattern: SparsePattern

    def __init__(self, space: FunctionSpace, kappa: float | int, stabilized: bool = True) -> None:
        kappa = float(kappa)
        if not kappa > 0.0:
            raise ValueError(f"kappa={kappa} must be > 0")
        if space.element.cell != "triangle":
            raise ValueError("AdvectionDiffusionSUPG needs a triangle space (quadrilateral SUPG is PHASE2)")
        if space.components != 1:
            raise ValueError(f"AdvectionDiffusionSUPG needs a scalar space, got components = {space.components}")
        self.space = space
        self.kappa = kappa
        self.stabilized = bool(stabilized)
        self._constraint = DirichletConstraint(space.dofmap.boundary_dofs, space.dofmap.n_dofs)
        free = self._constraint.free()
        self._pattern = self._form().pattern(free, free)

    def _form(self) -> _SUPGForm:
        return _SUPGForm(self.space, self.space, self.kappa, self.stabilized)

    def _load(self, params: Params) -> Float[Array, " n"]:
        """``b_a = sum_K sum_q w_q f(x_q) (phi_a + tau_K beta . grad phi_a)`` (the SUPG term when stabilized)."""
        if not self.stabilized:
            return LoadForm(self.space)(params)
        space = self.space
        geo = space.geometry()
        f = jnp.broadcast_to(jnp.asarray(params["f"](geo.x), dtype=geo.weights.dtype), geo.weights.shape)
        beta = jnp.asarray(params["beta"](geo.x), dtype=geo.weights.dtype)
        test = geo.values[None] + _tau(space, self.kappa, params)[:, None, None] * jnp.einsum(
            "cqd,cqad->cqa", beta, geo.grads
        )
        be = jnp.einsum("cq,cqa,cq->ca", geo.weights, test, f)
        return jnp.zeros(space.dofmap.n_dofs, dtype=be.dtype).at[space.cells.reshape(-1)].add(be.reshape(-1))

    def _boundary_values(self, params: Params) -> Float[Array, " nc"]:
        x = self.space.coordinates("dof")[self._constraint.dofs]
        return jnp.asarray(params["g"](x), dtype=x.dtype).reshape(-1)

    def tau(self, params: Params) -> Float[Array, " n_cells"]:
        """Return the stabilization parameter per cell.

        Parameters
        ----------
        params : Params
            Mapping with the callable ``"beta"``.

        Returns
        -------
        Array of shape ``(n_cells,)``
            ``tau_K = h_K / (2 |beta|_K p) (coth Pe_K - 1/Pe_K) >= 0`` (0 where ``beta = 0``), dtype of
            ``mesh.nodes``.
        """
        return _tau(self.space, self.kappa, params)

    def residual(self, u: Float[Array, " n"], params: Params) -> Float[Array, " n"]:
        """Return the unconstrained residual ``A u - b`` (SUPG terms included when ``stabilized``).

        Parameters
        ----------
        u : Array of shape ``(n_dofs,)``
            Coefficients.
        params : Params
            Mapping with ``"beta"`` and ``"f"``.

        Returns
        -------
        Array of shape ``(n_dofs,)``
            Residual in the dtype of the element action.
        """
        return self._form().apply(u, params) - self._load(params)

    def operator(self, params: Params) -> lx.FunctionLinearOperator:
        """Return the free-free block ``A_FF`` (matrix-free, nonsymmetric, no lineax tags).

        Parameters
        ----------
        params : Params
            Mapping with ``"beta"``.

        Returns
        -------
        lineax.FunctionLinearOperator
            ``v -> (A E_F v)_F`` on the non-boundary dofs.
        """
        op, _ = self._restrict(params, jnp.zeros(self._constraint.dofs.shape, dtype=self.space.mesh.nodes.dtype))
        return op

    def _restrict(
        self, params: Params, g: Float[Array, " nc"]
    ) -> tuple[lx.FunctionLinearOperator, Callable[[Float[Array, " n"]], Float[Array, " nf"]]]:
        form = self._form()

        def apply(u: Float[Array, " n"]) -> Any:
            return form.apply(u, params)

        return self._constraint.restrict(apply, g)

    def sparse_direct(self, params: Params) -> SparseDirect:
        """Return a ``SparseDirect`` solver holding the CSR values of ``A_FF`` (nonsymmetric pattern).

        Parameters
        ----------
        params : Params
            Mapping with ``"beta"``.

        Returns
        -------
        SparseDirect
            ``pattern.values(form.element_matrices(params))`` on the static free-free pattern.
        """
        return SparseDirect(self._pattern, self._pattern.values(self._form().element_matrices(params)))

    def solve(self, params: Params, solver: AbstractLinearSolver) -> Float[Array, " n"]:
        """Solve the constrained system and return the full coefficient vector.

        Parameters
        ----------
        params : Params
            Mapping with ``"beta"``, ``"f"`` and ``"g"``.
        solver : AbstractLinearSolver
            Injected solver (``sparse_direct(params)``, Phase 02 ``DenseLU`` or a Krylov solver).

        Returns
        -------
        Array of shape ``(n_dofs,)``
            ``u = E_F u_F + E_C g``.
        """
        g = self._boundary_values(params)
        op, load = self._restrict(params, g)
        u_free = solver.solve(op, load(self._load(params))).value
        return self._constraint.extend(u_free, g)
