"""Harmonic extension of boundary displacements to the interior of a reference QuadMesh (Phase 7F).

Discretization: each displacement component ``u_d`` (``d = 0, 1``) solves the Laplace problem

``-div grad u_d = 0`` in the reference domain, ``u_d = g_d`` at the boundary dofs ``C``,

by continuous Q1 Galerkin on the reference ``QuadMesh`` (Phase 07 ``DiffusionForm``) with strong elimination of
the constrained dofs (Phase 07 ``DirichletConstraint``): ``K_FF u_F = -K_FC g``, ``u_C = g``. The free block is
symmetric positive definite for a nonempty ``C`` that touches every connected component; the injected solver (CG
or ``DenseLU``) solves it. For Q1 the dofs are the mesh nodes, so the result is a nodal displacement field.

Design order: not applicable as a mesh-motion rule (the extension is a smoothing operator, not an approximation
of a target field); as a Laplace solver it is the Q1 Galerkin method, ``O(h^2)`` in L2.

AD modes: the map ``g -> u`` is linear; forward and reverse mode through ``lineax.linear_solve`` (implicit
differentiation of the solve) and plain array operations; ``vmap`` over the data.

Invariants: bilinear data (harmonic and in Q1) is reproduced exactly up to round-off (Galerkin orthogonality);
the free rows of ``K u`` vanish (discrete harmonicity); the boundary dofs carry the data bit for bit; the map is
linear in the data. The extension of data that is tangential on a straight wall is not itself constrained to be
tangential there unless those wall nodes are among the constrained dofs with tangential data.

Limitations: scalar Q1 on a 2D quadrilateral mesh only; uniform (unit) diffusivity, so strongly graded meshes can
fold under large boundary motion (``# PHASE2:`` mesh stiffening by cell size, Stein, Tezduyar and Benney 2003);
the reference geometry is fixed (the extension is not re-solved on the deformed mesh).

References
----------
- Stein, K., Tezduyar, T. and Benney, R. (2003). Mesh moving techniques for fluid-structure interactions with
  large displacements. J. Appl. Mech. 70. doi:10.1115/1.1530635
- Donea, J., Giuliani, S. and Halleux, J. P. (1982). An arbitrary Lagrangian-Eulerian finite element method for
  transient dynamic fluid-structure interactions. Comput. Methods Appl. Mech. Engrg. 33.
  doi:10.1016/0045-7825(82)90128-1
- Brenner, S. C. and Scott, L. R. (2008). The Mathematical Theory of Finite Element Methods, 3rd ed. Springer.
  doi:10.1007/978-0-387-75934-0
"""

import equinox as eqx
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float, Int

from cfdlab.core.interfaces import AbstractLinearSolver
from cfdlab.fem.constraints import DirichletConstraint
from cfdlab.fem.forms import DiffusionForm
from cfdlab.fem.space import FunctionSpace
from cfdlab.meshes.quad import QuadMesh

__all__ = ["HarmonicExtension"]

_TAGS = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})


class HarmonicExtension(eqx.Module):
    """Final. Q1 harmonic extension of a boundary displacement to every node of the reference mesh.

    Parameters
    ----------
    space : FunctionSpace
        Scalar Q1 space on the reference ``QuadMesh`` (``components = 1``, degree 1).
    boundary_dofs : Array of shape (nb,)
        Constrained node indices, unique, in ``[0, n_nodes)``, nonempty, concrete. Row ``k`` of the boundary
        displacement belongs to ``boundary_dofs[k]``.
    solver : AbstractLinearSolver
        Injected solver of the symmetric positive definite free block (CG with an absolute tolerance, or
        ``DenseLU``); the operator carries the lineax symmetric and positive-semidefinite tags.

    Raises
    ------
    ValueError
        If the space is not scalar, not degree 1, not on a ``QuadMesh``, ``boundary_dofs`` is empty, or
        ``boundary_dofs`` has an index out of range or a repeated entry (``DirichletConstraint``).

    Notes
    -----
    Per component ``d``: ``K_FF u_F = -(K E_C g_d)_F`` and ``u = E_F u_F + E_C g_d`` with ``K`` the Q1 stiffness
    matrix ``K_ij = (grad phi_j, grad phi_i)``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.linalg.dense import DenseLU
    >>> from cfdlab.meshes.quad import structured_quad_mesh
    >>> space = FunctionSpace(structured_quad_mesh((2, 2), (0.0, 0.0), (1.0, 1.0)), 1)
    >>> ext = HarmonicExtension(space, space.dofmap.boundary_dofs, DenseLU(throw=True))
    >>> u = ext(jnp.ones((8, 2)))
    >>> [round(float(v), 12) for v in u[4]]
    [1.0, 1.0]
    """

    space: FunctionSpace
    boundary_dofs: Int[Array, " nb"]
    solver: AbstractLinearSolver
    _constraint: DirichletConstraint

    def __init__(self, space: FunctionSpace, boundary_dofs: Int[Array, " nb"], solver: AbstractLinearSolver) -> None:
        if space.components != 1:
            raise ValueError(f"HarmonicExtension needs a scalar space, got components = {space.components}")
        if space.element.degree != 1:
            raise ValueError(f"HarmonicExtension needs a Q1 space, got degree = {space.element.degree}")
        if not isinstance(space.mesh, QuadMesh):
            raise ValueError(f"HarmonicExtension needs a QuadMesh, got {type(space.mesh).__name__}")
        if int(boundary_dofs.size) == 0:
            raise ValueError("boundary_dofs is empty: the Laplace problem would be singular")
        self._constraint = DirichletConstraint(boundary_dofs, space.dofmap.n_dofs)
        self.space = space
        self.boundary_dofs = self._constraint.dofs
        self.solver = solver

    def _component(self, g: Float[Array, " nb"]) -> Float[Array, " n_nodes"]:
        form = DiffusionForm(self.space)
        dtype = g.dtype

        def apply(u: Float[Array, " n"]) -> Float[Array, " n"]:
            return form.apply(u, None).astype(dtype)

        op, load = self._constraint.restrict(apply, g)
        op = lx.FunctionLinearOperator(op.fn, op.in_structure(), tags=_TAGS)
        u_free = self.solver.solve(op, load(jnp.zeros(self.space.dofmap.n_dofs, dtype=dtype))).value
        return self._constraint.extend(u_free, g)

    @eqx.filter_jit
    def __call__(self, boundary_displacement: Float[Array, "nb 2"]) -> Float[Array, "n_nodes 2"]:
        """Return the nodal displacement field whose boundary values are ``boundary_displacement``.

        Parameters
        ----------
        boundary_displacement : Array of shape (nb, 2)
            Displacement of the nodes ``boundary_dofs`` (row order of ``boundary_dofs``).

        Returns
        -------
        Array of shape (n_nodes, 2)
            Harmonic extension, in the dtype of ``boundary_displacement``.

        Raises
        ------
        ValueError
            If ``boundary_displacement`` does not have shape ``(nb, 2)``.
        """
        want = (int(self.boundary_dofs.shape[0]), 2)
        if tuple(boundary_displacement.shape) != want:
            raise ValueError(f"boundary_displacement shape {tuple(boundary_displacement.shape)} differs from {want}")
        cols = [self._component(boundary_displacement[:, d]) for d in range(2)]
        return jnp.stack(cols, axis=1)
