"""Weak (penalty / SAT) Dirichlet boundary condition and boundary node selection.

Discretization: boundary conditions enter as a residual contribution on the boundary nodes of a
``"node"`` field instead of ghost values. For prescribed data ``g`` the penalty (simultaneous
approximation term) residual is ``r = tau (u_b - g(x_b, t, params))`` on every boundary node
``b``, flattened row-major over (boundary node, component). Boundary nodes are the nodes on a
wall face of a ``UniformGrid``, ``StretchedGrid``, ``StaggeredGrid`` or ``ChebyshevGrid``
(non-periodic axes only: the first and last node index of the axis) and the nodes on boundary
facets of a ``SimplexMesh`` or ``QuadMesh``.

Design order: not applicable; the term is point-wise and exact. The consistency requirement is
``r = 0`` when ``u_b = g``; accuracy and stability of the surrounding scheme depend on the
caller's choice of ``tau`` (Carpenter, Gottlieb and Abarbanel 1994, doi:10.1006/jcph.1994.1057;
Nitsche 1971, doi:10.1007/BF02995904, for the finite-element form used in Phase 07).

AD modes: ``residual`` is an affine function of ``f.data`` and a composition of ``jnp``
primitives with the user callable, so ``jax.jvp``, ``jax.vjp`` and ``jax.grad`` work with respect
to the field data, ``t`` and any array in ``params`` that the callable differentiates. Boundary
indices are static NumPy integers, so ``jit`` and ``vmap`` over field data work.

Invariants: the residual vanishes on exact boundary data; it is linear in ``u_b`` with slope
``tau``; the output has size ``n_bnd * ncomp`` and the dtype of the field data.

Limitations: only the Dirichlet penalty is implemented (``# PHASE2:`` Neumann/Robin penalties and
skew-symmetric SBP forms). Boundary indices for meshes are read from concrete connectivity, so a
mesh must be closed over (not passed as a traced argument) inside ``jit``; mesh connectivity is
static by construction. ``pad`` raises ``NotImplementedError`` by design (weak family).
"""

from typing import ClassVar, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int, ScalarLike

from cfdlab.bc.ghost import BoundaryData
from cfdlab.core.field import check_location
from cfdlab.core.interfaces import (
    AbstractBoundaryCondition,
    AbstractDomain,
    AbstractGrid,
    Field,
    Params,
)
from cfdlab.meshes.quad import QuadMesh
from cfdlab.meshes.simplex import SimplexMesh

__all__ = ["BoundaryData", "PenaltyDirichlet", "boundary_node_indices"]


class PenaltyDirichlet(AbstractBoundaryCondition):
    """Final. Penalty (SAT) Dirichlet condition applied as a residual on boundary nodes.

    Parameters
    ----------
    value : callable
        Boundary datum ``g(x_b, t, params)`` receiving the boundary node coordinates of shape
        ``(n_bnd, ndim)`` and returning an array of shape ``(n_bnd, ncomp)``. Static.
    tau : float
        Penalty weight, strictly positive. Static.

    Raises
    ------
    ValueError
        If ``tau`` is not strictly positive (the message names the value).

    Notes
    -----
    The residual is ``r = tau (u_b - g(x_b, t, params))``, flattened row-major over
    (boundary node, component).

    References
    ----------
    - Carpenter, Gottlieb and Abarbanel (1994), doi:10.1006/jcph.1994.1057.
    - Nitsche (1971), doi:10.1007/BF02995904.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> bc = PenaltyDirichlet(value=lambda x, t, p: jnp.zeros_like(x), tau=2.0)
    >>> bc.kind
    'weak'
    """

    kind: ClassVar[Literal["ghost", "weak", "particle"]] = "weak"
    value: BoundaryData = eqx.field(static=True)
    tau: float = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not self.tau > 0.0:
            raise ValueError(f"tau must be > 0, got {self.tau}")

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
        raise NotImplementedError("PenaltyDirichlet is a weak boundary condition: use residual, not pad")

    def residual(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, " ndof"]:
        """Return the penalty residual ``tau (u_b - g(x_b, t, params))`` on the boundary nodes.

        Parameters
        ----------
        f : Field
            Field at location ``"node"`` on a grid or mesh.
        t : Scalar
            Time passed to the datum.
        params : PyTree
            Parameters passed to the datum.

        Returns
        -------
        Array of shape ``(n_bnd * ncomp,)``
            Residual in the dtype of ``f.data``, ordered by boundary node then component.

        Raises
        ------
        ValueError
            If ``f`` is not at ``"node"``, the domain is unsupported, or the datum has the wrong
            shape.
        """
        check_location(f, "node")
        domain = f.domain
        idx = boundary_node_indices(domain)
        ncomp = f.data.shape[-1]
        u_b = f.data.reshape(-1, ncomp)[idx]
        x_b = domain.coordinates("node").reshape(-1, domain.ndim)[idx]
        g = jnp.asarray(self.value(x_b, t, params))
        if g.shape != u_b.shape:
            raise ValueError(f"boundary data must have shape {u_b.shape} (n_bnd, ncomp), got shape {g.shape}")
        return (self.tau * (u_b - g)).astype(u_b.dtype).reshape(-1)


def boundary_node_indices(domain: AbstractDomain) -> Int[Array, " n_bnd"]:
    """Return the flat indices of the boundary nodes of a grid or mesh.

    Parameters
    ----------
    domain : AbstractDomain
        A structured grid (indices into the row-major flattening of the ``"node"`` point array;
        periodic axes of a ``StaggeredGrid`` contribute no boundary) or a ``SimplexMesh`` or
        ``QuadMesh`` (node ids of boundary facets).

    Returns
    -------
    Array of shape ``(n_bnd,)``
        Sorted, unique integer indices (empty when every axis is periodic).

    Raises
    ------
    ValueError
        If the domain type is not supported (for example a particle set).
    """
    if isinstance(domain, SimplexMesh | QuadMesh):
        # Same selection as domain.boundary_nodes(), read through NumPy so a mesh closed over
        # inside jit stays concrete (jnp slicing of constants would be traced).
        owner = np.asarray(domain.facet_cells)[:, 1]
        ids = np.unique(np.asarray(domain.facets)[owner < 0])
        return jnp.asarray(ids, dtype=domain.cells.dtype)
    if isinstance(domain, AbstractGrid):
        periodic: tuple[bool, ...] = getattr(domain, "periodic", (False,) * domain.ndim)
        counts = tuple(n if p else n + 1 for n, p in zip(domain.shape, periodic, strict=True))
        mask = np.zeros(counts, dtype=bool)
        axes = np.indices(counts)
        for d, (n, p) in enumerate(zip(counts, periodic, strict=True)):
            if not p:
                mask |= (axes[d] == 0) | (axes[d] == n - 1)
        return jnp.asarray(np.flatnonzero(mask.reshape(-1)))
    raise ValueError(f"boundary nodes are not defined for domain type {type(domain).__name__}")
