"""Inviscid incompressible channel with an elastic wall, the added-mass fluid partition (Phase 7F).

Discretization: the fluid at rest in ``[0, L] x [0, H]`` is linear and incompressible, so the pressure solves
``-lap p = 0`` with ``p = 0`` at ``x = 0, L``, ``dp/dn = 0`` on ``y = 0`` and ``dp/dy = -rho_f a`` on the elastic
wall ``y = H`` (Causin, Gerbeau and Nobile 2005). Continuous Q1 Galerkin on a structured ``QuadMesh``
(``cfdlab.fem.forms.DiffusionForm``), the Dirichlet ends eliminated (``cfdlab.fem.constraints.DirichletConstraint``)
and the Neumann datum integrated with the lumped (row-sum) boundary mass ``w_i = (x_{i+1} - x_{i-1}) / 2`` of the
wall nodes:

``K_FF p_F = -rho_f E W a``, ``L^{n+1/2} = E^T p_F = -rho_f M_A a``, ``M_A = E^T K_FF^{-1} E W``,

with ``E`` the injection of the ``n_if = nx - 1`` wall nodes strictly inside ``0 < x < L`` (sorted by ``x``) into
the free dofs. The midpoint acceleration is implied by the coupling iterate,
``a^{n+1/2} = (v^{n+1} - v^n) / dt = 2 ((x^{n+1} - x^n) / dt - v^n) / dt`` with
``v^{n+1} = 2 (x^{n+1} - x^n) / dt - v^n``; the fluid state is the wall velocity ``v``. The interface load is the
wall pressure (outward normal ``+y`` of the fluid domain), ``interface_work = L^{n+1/2} . (x^{n+1} - x^n)``.

Design order: 2 in ``h`` for the operator ``M_A`` (Q1 energy norm squared, lumped boundary mass); the eigenvalues
of ``M_A`` converge to the separation-of-variables values ``(L / (m pi)) coth(m pi H / L)``. No time
discretization error of its own (the fluid is quasi-static; the midpoint rule enters through ``a``).

AD modes: ``solve``, ``interface_work`` and ``added_mass_operator`` are ``eqx.filter_jit`` API boundaries
(one compile per shape). The step is linear in ``(v^n, x^n, x^{n+1})`` and smooth in ``dt``; forward and reverse
mode through the injected linear solver (``DenseLU``: lineax implicit differentiation). The mesh is fixed
(small-displacement model), so there is no shape derivative.

Invariants: ``M_A`` is symmetric positive definite for a uniform wall spacing (``W = h I``); then the discrete
added-mass energy ``E_f = rho_f v^T M_A v / 2`` obeys ``E_f^{n+1} - E_f^n = -interface_work`` exactly up to
round-off.

Limitations: linear model problem (fluid at rest, small wall displacement, fixed mesh); Q1 on quadrilaterals
only; the wall is the whole top boundary between the Dirichlet ends; ``M_A`` is symmetric only for uniform wall
spacing (``W``-self-adjoint otherwise); ``added_mass_operator`` is a dense float64 test utility; ``params`` is
unused (``rho_f`` is static configuration).

References
----------
- Causin, P., Gerbeau, J.-F. and Nobile, F. (2005). Added-mass effect in the design of partitioned algorithms
  for fluid-structure problems. Comput. Methods Appl. Mech. Engrg. 194. doi:10.1016/j.cma.2004.12.005
- Brenner, S. C. and Scott, L. R. (2008). The Mathematical Theory of Finite Element Methods, 3rd ed. Springer.
  doi:10.1007/978-0-387-75934-0
"""

import equinox as eqx
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Float, Int, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractLinearSolver, Params, PyTree
from cfdlab.fem.constraints import DirichletConstraint
from cfdlab.fem.forms import DiffusionForm
from cfdlab.fem.space import FunctionSpace
from cfdlab.fsi.base import AbstractFluidPartition, InterfaceVector, Load
from cfdlab.meshes.quad import QuadMesh

__all__ = ["PotentialChannel"]

_TAGS = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})


class PotentialChannel(AbstractFluidPartition):
    """Final. Inviscid incompressible channel ``[0, L] x [0, H]`` with an elastic wall at ``y = H``.

    The fluid state is the wall velocity ``v`` of shape ``(n_if,)``; the interface vector is the wall-normal
    displacement of the ``n_if`` wall nodes strictly inside ``0 < x < L``, sorted by ``x``.

    Parameters
    ----------
    space : FunctionSpace
        Scalar Q1 space on a structured ``QuadMesh`` of the channel (concrete nodes).
    rho_f : float
        Fluid density ``rho_f > 0`` (static).
    solver : AbstractLinearSolver
        Injected solver of the free-free pressure system (``DenseLU`` in the tests).

    Raises
    ------
    ValueError
        If ``rho_f <= 0``, the space is not scalar, not on quadrilaterals or not of degree 1, or the wall has
        no node strictly inside ``0 < x < L``.
    """

    space: FunctionSpace
    rho_f: float = eqx.field(static=True)
    solver: AbstractLinearSolver
    _constraint: DirichletConstraint
    _wall: Int[Array, " n_if"]
    _weights: Float[Array, " n_if"]
    _n_free: int = eqx.field(static=True)

    def __init__(self, space: FunctionSpace, rho_f: float | int, solver: AbstractLinearSolver) -> None:
        rho_f = float(rho_f)
        if not rho_f > 0.0:
            raise ValueError(f"PotentialChannel.rho_f must be > 0, got {rho_f}")
        if space.components != 1:
            raise ValueError(f"PotentialChannel needs a scalar space, got components = {space.components}")
        if not isinstance(space.mesh, QuadMesh) or space.element.cell != "quadrilateral":
            raise ValueError(f"PotentialChannel needs a quadrilateral mesh, got cell {space.element.cell!r}")
        if space.element.degree != 1:
            raise ValueError(f"PotentialChannel needs Q1 (degree 1), got degree {space.element.degree}")
        nodes = np.asarray(space.nodes)
        x, y = nodes[:, 0], nodes[:, 1]
        ends = (x == x.min()) | (x == x.max())
        top = np.flatnonzero(y == y.max())
        top = top[np.argsort(x[top], kind="stable")]
        if top.size < 3:
            raise ValueError(f"PotentialChannel needs a wall node inside 0 < x < L, got {top.size} top nodes")
        dirichlet = np.flatnonzero(ends)
        idx = jnp.asarray(space.dofmap.boundary_dofs).dtype
        constraint = DirichletConstraint(jnp.asarray(dirichlet, dtype=idx), int(nodes.shape[0]))
        free = np.asarray(constraint.free())
        wall = top[1:-1]
        xt = x[top]
        self.space = space
        self.rho_f = rho_f
        self.solver = solver
        self._constraint = constraint
        self._wall = jnp.asarray(np.searchsorted(free, wall), dtype=idx)
        self._weights = jnp.asarray((xt[2:] - xt[:-2]) / 2, dtype=space.mesh.nodes.dtype)
        self._n_free = int(free.size)

    def _n_if(self) -> int:
        return int(self._wall.shape[0])

    def _check(self, *vectors: Array) -> None:
        n = self._n_if()
        for vec in vectors:
            if vec.shape != (n,):
                raise ValueError(f"PotentialChannel vectors must have shape ({n},) = (n_if,), got {vec.shape}")

    def _operator(self, dtype: jnp.dtype) -> lx.FunctionLinearOperator:
        """Free-free Q1 Laplacian ``K_FF`` (matrix-free, symmetric positive definite) in ``dtype``."""
        form = DiffusionForm(self.space)

        def apply(u: Float[Array, " n"]) -> Float[Array, " n"]:
            return form.apply(u, None).astype(u.dtype)

        zero = jnp.zeros(self._constraint.dofs.shape, dtype=dtype)
        op, _ = self._constraint.restrict(apply, zero)
        return lx.FunctionLinearOperator(op.fn, op.in_structure(), tags=_TAGS)

    def _wall_pressure(self, a: Float[Array, " n_if"]) -> Load:
        """Return ``-rho_f M_A a``: solve ``K_FF p_F = -rho_f E W a`` and restrict to the wall."""
        rhs = -self.rho_f * (self._weights.astype(a.dtype) * a)
        b = jnp.zeros((self._n_free,), dtype=a.dtype).at[self._wall].set(rhs, unique_indices=True)
        p = self.solver.solve(self._operator(a.dtype), b).value
        return p[self._wall]

    @staticmethod
    def _acceleration(fs: Float[Array, " n_if"], fs1: Float[Array, " n_if"], dt: Scalar) -> Float[Array, " n_if"]:
        return (fs1 - fs) / dt

    @eqx.filter_jit
    def solve(
        self, fs: PyTree, x0: InterfaceVector, x1: InterfaceVector, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, Load]:
        """Solve the pressure problem for the wall motion ``x0 -> x1`` over one midpoint step.

        Parameters
        ----------
        fs : Array of shape (n_if,)
            Wall velocity ``v^n``.
        x0 : Array of shape (n_if,)
            Wall displacement at ``t^n``.
        x1 : Array of shape (n_if,)
            Wall displacement at ``t^{n+1}`` (the coupling iterate).
        dt : Scalar
            Time step.
        params : PyTree
            Unused (``rho_f`` is static).

        Returns
        -------
        tuple of (Array of shape (n_if,), Array of shape (n_if,))
            ``v^{n+1}`` and the midpoint load ``L^{n+1/2} = -rho_f M_A a^{n+1/2}``.

        Raises
        ------
        ValueError
            If ``fs``, ``x0`` or ``x1`` does not have shape ``(n_if,)``.

        Notes
        -----
        ``v^{n+1} = 2 (x^{n+1} - x^n) / dt - v^n`` and ``a^{n+1/2} = 2 ((x^{n+1} - x^n) / dt - v^n) / dt``
        (divide before multiply; the same value as ``(v^{n+1} - v^n) / dt`` without the cancellation).
        """
        del params
        self._check(fs, x0, x1)
        dt = jnp.asarray(dt, dtype=x0.dtype)
        rate = (x1 - x0) / dt - fs
        v1 = fs + 2 * rate
        a = 2 * rate / dt
        return v1, self._wall_pressure(a)

    @eqx.filter_jit
    def interface_work(
        self, fs: PyTree, fs1: PyTree, x0: InterfaceVector, x1: InterfaceVector, dt: ScalarLike, params: Params
    ) -> Scalar:
        """Return the work ``L^{n+1/2} . (x^{n+1} - x^n)`` of the fluid on the wall, from the fluid states.

        Parameters
        ----------
        fs : Array of shape (n_if,)
            Wall velocity ``v^n``.
        fs1 : Array of shape (n_if,)
            Wall velocity ``v^{n+1}``.
        x0 : Array of shape (n_if,)
            Wall displacement at ``t^n``.
        x1 : Array of shape (n_if,)
            Wall displacement at ``t^{n+1}``.
        dt : Scalar
            Time step.
        params : PyTree
            Unused.

        Returns
        -------
        Scalar
            ``W = L^{n+1/2} . (x^{n+1} - x^n)`` with ``L^{n+1/2} = -rho_f M_A (v^{n+1} - v^n) / dt``.

        Raises
        ------
        ValueError
            If an argument does not have shape ``(n_if,)``.
        """
        del params
        self._check(fs, fs1, x0, x1)
        load = self._wall_pressure((fs1 - fs) / jnp.asarray(dt, dtype=x0.dtype))
        return jnp.vdot(load, x1 - x0)

    @eqx.filter_jit
    def added_mass_operator(self) -> Float[Array, "n_if n_if"]:
        """Return the dense added-mass operator ``M_A = E^T K_FF^{-1} E W`` (float64 test utility).

        Returns
        -------
        Array of shape (n_if, n_if)
            ``M_A`` in the dtype of the mesh nodes, so that ``L^{n+1/2} = -rho_f M_A a^{n+1/2}``; symmetric
            positive definite for a uniform wall spacing.

        Notes
        -----
        ``K_FF`` is materialized and solved densely by ``jnp.linalg.solve`` (``O(n_free^3)``), independent of
        the injected solver; meant for the float64 stability analysis of the tests (contract section 8, C05).
        """
        dtype = self.space.mesh.nodes.dtype
        k = self._operator(dtype).as_matrix()
        n_if = self._n_if()
        rhs = jnp.zeros((self._n_free, n_if), dtype=dtype).at[self._wall, jnp.arange(n_if)].set(self._weights)
        return jnp.linalg.solve(k, rhs)[self._wall]

    def ops_per_solve(self) -> int:
        """Return the operation count of one ``solve``: a dense LU of ``K_FF`` plus the wall updates.

        Returns
        -------
        int
            ``2 n_free^3 / 3 + 2 n_free^2 + 8 n_if`` (LU factorization, two triangular solves, the kinematic
            and load updates); the direct-solve count, used as the ``n_ops`` of round-off bounds.
        """
        n = self._n_free
        return 2 * n**3 // 3 + 2 * n**2 + 8 * self._n_if()
