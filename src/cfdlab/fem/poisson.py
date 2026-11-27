"""Galerkin Poisson problem ``-div(kappa grad u) = f`` with strong or Nitsche Dirichlet data on Lagrange spaces.

Discretization
    Continuous Lagrange P1 / P2 (triangles) or Q1 / Q2 (quadrilaterals) on ``cfdlab.fem.space.FunctionSpace``:
    ``a(u, v) = (kappa grad u, grad v)`` (``cfdlab.fem.forms.DiffusionForm``) and ``(f, v)``
    (``cfdlab.fem.forms.LoadForm``). ``boundary = "dirichlet"``: ``u = g`` at every boundary dof by nodal
    interpolation and elimination (``cfdlab.fem.constraints.DirichletConstraint``), ``A_FF u_F = b_F - A_FC g``.
    ``boundary = "nitsche"``: every dof is free and the symmetric Nitsche residual
    (``cfdlab.fem.nitsche.NitscheDirichlet``, penalty ``gamma p^2 / h_e``) is added, ``(K + N) u = b - R_N(0)``.
    ``params`` holds the callables ``"kappa"`` (optional, default 1), ``"f"`` and ``"g"`` of physical points
    ``(..., 2)`` to ``(...)``.
Design order
    ``O(h^{p+1})`` in L2 and ``O(h^p)`` in H1 for smooth solutions (Brenner and Scott 2008, ch. 5; Nitsche 1971
    for the weak condition with ``gamma`` above the inverse-estimate constant). Contract P07-C03 measures 1.991 /
    3.002 (P1 / P2 structured, strong) and 1.957 / 2.964 (Nitsche, ``gamma = 10``).
AD modes
    ``residual`` and ``operator`` are pure ``jnp``: ``jvp``, reverse mode and ``vmap`` with respect to ``u``,
    arrays closed over by the coefficient callables and ``mesh.nodes``. ``solve`` with ``SparseDirect`` is
    differentiable by ``jvp`` and ``vjp_implicit`` (``custom_linear_solve``, symmetric pattern); no ``vmap``,
    ``jacfwd`` or ``hessian`` through ``spsolve`` (``cfdlab.linalg.sparse_direct``).
Invariants
    Galerkin orthogonality: a solution in ``V_h`` is reproduced to round-off (patch test, Taylor, Simo,
    Zienkiewicz and Chan 1986); the free-free operator is symmetric positive semidefinite (definite with a
    nonempty Dirichlet set or a coercive Nitsche penalty) and carries the lineax tags; the CSR pattern is the
    symmetric free-free block.
Limitations
    2D straight cells (``# PHASE2:`` 3D); scalar spaces; Dirichlet data on the whole boundary. The Nitsche
    boundary terms evaluate ``params["kappa"]`` at the facet quadrature points (default 1 when absent, as in
    ``DiffusionForm``), so ``"nitsche"`` is consistent for variable ``kappa`` (contract amendment 8).

References
----------
- J. Nitsche, Ueber ein Variationsprinzip zur Loesung von Dirichlet-Problemen bei Verwendung von Teilraeumen,
  die keinen Randbedingungen unterworfen sind, Abh. Math. Sem. Univ. Hamburg 36 (1971) 9-15,
  doi:10.1007/BF02995904.
- S. C. Brenner, L. R. Scott, The Mathematical Theory of Finite Element Methods, 3rd ed., Springer, 2008,
  doi:10.1007/978-0-387-75934-0.
- R. L. Taylor, J. C. Simo, O. C. Zienkiewicz, A. C. H. Chan, The patch test: a condition for assessing FEM
  convergence, Int. J. Numer. Methods Eng. 22 (1986) 39-62, doi:10.1002/nme.1620220105.
"""

from collections.abc import Callable
from typing import Any, Literal

import equinox as eqx
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Float, ScalarLike

from cfdlab.core.field import make_field
from cfdlab.core.interfaces import AbstractLinearSolver, Params
from cfdlab.fem.constraints import DirichletConstraint
from cfdlab.fem.forms import DiffusionForm, LoadForm
from cfdlab.fem.nitsche import NitscheDirichlet
from cfdlab.fem.space import FunctionSpace
from cfdlab.linalg.sparse_direct import SparseDirect, SparsePattern

__all__ = ["PoissonProblem"]

_TAGS = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})


def _boundary_datum(x: Float[Array, "n_bf q 2"], t: ScalarLike, params: Params) -> Float[Array, "n_bf q"]:
    """Nitsche datum ``g(x)`` from ``params["g"]`` (time-independent)."""
    del t
    return params["g"](x)  # pyright: ignore[reportUnknownVariableType]  # why: params is a PyTree


class PoissonProblem(eqx.Module):
    """Final, plain. Poisson ``-div(kappa grad u) = f`` with ``u = g`` on the whole boundary.

    Parameters
    ----------
    space : FunctionSpace
        Scalar Lagrange space (P1, P2, Q1 or Q2).
    boundary : {"dirichlet", "nitsche"}, optional
        Strong elimination of the boundary dofs (default) or the symmetric Nitsche condition (static).
    gamma : float or int, optional
        Nitsche penalty constant (default 10, static, stored as float); unused for ``"dirichlet"``.

    Raises
    ------
    ValueError
        If ``space.components != 1``, or ``gamma <= 0`` with ``boundary = "nitsche"``.

    Notes
    -----
    Dirichlet: ``A_FF u_F = b_F - A_FC g`` over the non-boundary dofs ``F``, ``g = params["g"]`` at the boundary
    dof coordinates. Nitsche: ``(K + N) u = b - R_N(0)`` over every dof, with
    ``R_N(u) = N u + R_N(0)`` of ``NitscheDirichlet(gamma)`` with ``params["kappa"]`` (default 1) on the
    facets. ``residual`` is the unconstrained ``K u - b`` (plus ``R_N(u)`` for Nitsche).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.meshes.simplex import structured_simplex_mesh
    >>> prob = PoissonProblem(FunctionSpace(structured_simplex_mesh((2, 2), (0.0, 0.0), (1.0, 1.0)), 1))
    >>> params = {"f": lambda x: 1.0 + 0.0 * x[..., 0], "g": lambda x: 0.0 * x[..., 0]}
    >>> round(float(jnp.max(prob.solve(params, prob.sparse_direct(params)))), 6)
    0.0625
    """

    space: FunctionSpace
    boundary: Literal["dirichlet", "nitsche"] = eqx.field(static=True)
    gamma: float = eqx.field(static=True)
    _constraint: DirichletConstraint
    _pattern: SparsePattern
    _nitsche: NitscheDirichlet | None

    def __init__(
        self, space: FunctionSpace, boundary: Literal["dirichlet", "nitsche"] = "dirichlet", gamma: float | int = 10.0
    ) -> None:
        gamma = float(gamma)
        if space.components != 1:
            raise ValueError(f"PoissonProblem needs a scalar space, got components = {space.components}")
        self.space = space
        self.boundary = boundary
        self.gamma = gamma
        n = space.dofmap.n_dofs
        bnd = space.dofmap.boundary_dofs
        if boundary == "nitsche":
            self._nitsche = NitscheDirichlet(value=_boundary_datum, gamma=gamma, kappa=1.0)
            self._constraint = DirichletConstraint(jnp.asarray(np.zeros(0, dtype=np.int64), dtype=bnd.dtype), n)
        else:
            self._nitsche = None
            self._constraint = DirichletConstraint(bnd, n)
        free = self._constraint.free()
        self._pattern = DiffusionForm(space).pattern(free, free)

    def _apply(self, u: Float[Array, " n"], params: Params) -> Float[Array, " n"]:
        """Full linear action ``K u`` (plus ``N u`` for Nitsche)."""
        y = DiffusionForm(self.space).apply(u, params)
        if self._nitsche is not None:
            y = y + self._nitsche.bilinear(self.space).apply(u, params)
        return y

    def _element_matrices(self, params: Params) -> Float[Array, "n_cells m m"]:
        """Element matrices of ``K`` (plus ``N`` for Nitsche, on the cells owning boundary facets)."""
        em = DiffusionForm(self.space).element_matrices(params)
        if self._nitsche is not None:
            em = em + self._nitsche.bilinear(self.space).element_matrices(params)
        return em

    def _rhs(self, params: Params) -> Float[Array, " n"]:
        """Full right-hand side ``b`` (minus ``R_N(0)`` for Nitsche)."""
        b = LoadForm(self.space)(params)
        if self._nitsche is not None:
            b = b - self._nitsche_residual(jnp.zeros_like(b), params)
        return b

    def _nitsche_residual(self, u: Float[Array, " n"], params: Params) -> Float[Array, " n"]:
        assert self._nitsche is not None  # why: only called in Nitsche mode
        field = make_field(u.reshape(-1, 1), self.space, "dof", ("u",))
        return self._nitsche.residual(field, 0.0, params)

    def _boundary_values(self, params: Params) -> Float[Array, " nc"]:
        x = self.space.coordinates("dof")[self._constraint.dofs]
        if self._nitsche is not None:
            return jnp.zeros(self._constraint.dofs.shape, dtype=x.dtype)
        return jnp.asarray(params["g"](x), dtype=x.dtype).reshape(-1)

    def _restrict(
        self, params: Params, g: Float[Array, " nc"]
    ) -> tuple[lx.FunctionLinearOperator, Callable[[Float[Array, " n"]], Float[Array, " nf"]]]:
        def apply(u: Float[Array, " n"]) -> Any:
            return self._apply(u, params)

        op, load = self._constraint.restrict(apply, g)
        return lx.FunctionLinearOperator(op.fn, op.in_structure(), tags=_TAGS), load

    def residual(self, u: Float[Array, " n"], params: Params) -> Float[Array, " n"]:
        """Return the unconstrained residual ``K u - b`` (plus the Nitsche residual ``R_N(u)``).

        Parameters
        ----------
        u : Array of shape ``(n_dofs,)``
            Coefficients.
        params : Params
            Mapping with ``"f"``, optionally ``"kappa"``, and ``"g"`` for Nitsche.

        Returns
        -------
        Array of shape ``(n_dofs,)``
            Residual in the dtype of the element action.
        """
        r = DiffusionForm(self.space).apply(u, params) - LoadForm(self.space)(params)
        if self._nitsche is not None:
            r = r + self._nitsche_residual(u, params)
        return r

    def operator(self, params: Params) -> lx.FunctionLinearOperator:
        """Return the free-free block ``A_FF`` (matrix-free, tagged symmetric and positive semidefinite).

        Parameters
        ----------
        params : Params
            Mapping with the optional ``"kappa"``.

        Returns
        -------
        lineax.FunctionLinearOperator
            ``v -> (A E_F v)_F`` (``A = K`` or ``K + N``) with ``symmetric_tag`` and ``positive_semidefinite_tag``.
        """
        op, _ = self._restrict(params, jnp.zeros(self._constraint.dofs.shape, dtype=self.space.mesh.nodes.dtype))
        return op

    def sparse_direct(self, params: Params) -> SparseDirect:
        """Return a ``SparseDirect`` solver holding the CSR values of ``A_FF`` (symmetric pattern).

        Parameters
        ----------
        params : Params
            Mapping with the optional ``"kappa"``.

        Returns
        -------
        SparseDirect
            ``pattern.values`` of the summed element matrices on the static free-free pattern.
        """
        return SparseDirect(self._pattern, self._pattern.values(self._element_matrices(params)))

    def solve(self, params: Params, solver: AbstractLinearSolver) -> Float[Array, " n"]:
        """Solve the constrained (or Nitsche) system and return the full coefficient vector.

        Parameters
        ----------
        params : Params
            Mapping with ``"f"``, ``"g"`` and the optional ``"kappa"``.
        solver : AbstractLinearSolver
            Injected solver (``sparse_direct(params)``, Phase 02 ``DenseLU`` or a Krylov solver).

        Returns
        -------
        Array of shape ``(n_dofs,)``
            ``u = E_F u_F + E_C g`` (every dof free for Nitsche).
        """
        g = self._boundary_values(params)
        op, load = self._restrict(params, g)
        u_free = solver.solve(op, load(self._rhs(params))).value
        return self._constraint.extend(u_free, g)
