"""Field-level derivative operator: an injected finite-difference stencil plus a ghost boundary condition.

Discretization
    ``Derivative`` implements ``AbstractOperator`` (Field in, Field out) by composition. The boundary
    condition pads ``u.data`` with ``grid.halo`` ghost layers on every axis (``GhostBC.pad``) and the
    stencil (``CentralDifference``, ``UpwindDifference``) differentiates the padded data along its axis,
    returning the interior. A ``CompactDifference`` needs no ghost data: its implicit relation is solved
    on the periodic axis directly (``apply_periodic``), so it requires ``Periodic`` rules on its axis.
    Component ``name`` becomes ``d{name}/dx{axis}`` (first derivative) or ``d2{name}/dx{axis}2`` (second).

Design order
    ``order`` is the design order of the injected stencil and ``stencil_width`` its number of explicit
    (right-hand side) points: ``p + 1`` for central order ``p``, the number of offsets for upwind, and the
    right-hand-side offsets for compact (2 for order 4, 4 for order 6). Both are static ``int | None``
    fields implementing the ``AbstractVar`` declarations of ``AbstractOperator`` (contract IC-1). The
    ghost closure order is the boundary condition's own ``order`` (rows next to a Dirichlet wall are one
    order lower, see ``cfdlab.bc.ghost``).

AD modes
    The map is affine in the field data (linear when the boundary data vanish): ``jvp``, reverse mode
    (``vjp_unrolled``) and ``vmap`` are exact, gradients flow into boundary-data parameters, and the
    inherited ``linearize`` (``lineax.JacobianLinearOperator``) is exact.

Invariants
    Periodic ``Derivative`` equals the stencil's ``apply_periodic`` bitwise on the same grid; shift
    invariance on periodic grids; corner ghosts are never read (axis-aligned stencils).

Limitations
    ``UniformGrid``, ``StretchedGrid`` (location ``cell``) and ``StaggeredGrid`` (periodic rules only, as
    for ``GhostBC.pad``); Chebyshev grids and meshes are rejected through the same allowlist, without
    importing their modules. Upwind stencils are not accepted on a ``StaggeredGrid``, compact stencils
    not on a ``StretchedGrid``, and second derivatives not on a ``StretchedGrid``.
"""

from typing import TypeAlias

import equinox as eqx
from jaxtyping import ScalarLike

from cfdlab.bc.ghost import Periodic
from cfdlab.core.field import make_field
from cfdlab.core.interfaces import AbstractBoundaryCondition, AbstractOperator, Field, Params
from cfdlab.fd.central import CentralDifference
from cfdlab.fd.compact import CompactDifference
from cfdlab.fd.upwind import UpwindDifference
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid

__all__ = ["Derivative", "Stencil"]

Stencil: TypeAlias = CentralDifference | CompactDifference | UpwindDifference
"""Union of the Phase 01 stencil classes accepted by ``Derivative``."""


def _stencil_width(stencil: Stencil) -> int:
    """Return the number of explicit (right-hand side) stencil points."""
    if isinstance(stencil, CompactDifference):
        return len(stencil.rhs_offsets)
    return len(stencil.offsets)


class Derivative(AbstractOperator):
    """Final. Finite-difference derivative of a ``Field`` along one axis (dependency-injected stencil and BC).

    Parameters
    ----------
    stencil : CentralDifference, CompactDifference or UpwindDifference
        Stencil carrying the axis, the order and the exact weights.
    bc : AbstractBoundaryCondition
        Ghost-family boundary condition (``kind == "ghost"``) that pads the data.

    Attributes
    ----------
    order : int or None
        Design order of ``stencil`` (static).
    stencil_width : int or None
        Number of explicit stencil points of ``stencil`` (static).

    Raises
    ------
    ValueError
        From ``__call__`` (static checks): the domain is not a ``UniformGrid``, ``StretchedGrid`` or
        ``StaggeredGrid`` (the allowlist of ``GhostBC.pad``), ``bc.kind`` is not ``"ghost"``,
        ``u.domain.halo`` is below the stencil halo, a compact stencil is used without ``Periodic`` rules
        on its axis, on a non-cell location of a Uniform grid or on a ``StretchedGrid``, an upwind
        stencil is used on a ``StaggeredGrid``, or the stencil axis is not a grid axis. Stencil-level
        errors (second derivative on a stretched grid, shape mismatches) propagate unchanged.

    Notes
    -----
    ``D u = S(pad_bc(u))`` with ``S`` the stencil's ``apply_padded``. For periodic rules the padded
    values coincide with the wrapped values, so ``D u`` equals ``S.apply_periodic(u)``.

    References
    ----------
    - Fornberg, B. (1988). doi:10.1090/S0025-5718-1988-0935077-0
    - Lele, S. K. (1992). doi:10.1016/0021-9991(92)90324-R

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.bc.ghost import GhostBC, Periodic
    >>> from cfdlab.core.field import make_field
    >>> g = UniformGrid(shape=(4,), lower=(0.0,), upper=(4.0,), halo=1)
    >>> d = Derivative(CentralDifference(order=2, axis=0), GhostBC(rules=((Periodic(), Periodic()),), order=2))
    >>> f = make_field(jnp.array([[0.0], [1.0], [0.0], [-1.0]]), g, "cell", ("u",))
    >>> d(f, 0.0, None).names
    ('du/dx0',)
    """

    stencil: Stencil
    bc: AbstractBoundaryCondition
    order: int | None = eqx.field(static=True)
    stencil_width: int | None = eqx.field(static=True)

    def __init__(self, stencil: Stencil, bc: AbstractBoundaryCondition) -> None:
        self.stencil = stencil
        self.bc = bc
        self.order = int(stencil.order)
        self.stencil_width = _stencil_width(stencil)

    def _check(self, u: Field) -> None:
        """Run the static checks of ``__call__``."""
        grid = u.domain
        if not isinstance(grid, UniformGrid | StretchedGrid | StaggeredGrid):
            raise ValueError(
                f"Derivative supports UniformGrid, StretchedGrid and StaggeredGrid, got {type(grid).__name__}"
            )
        if self.bc.kind != "ghost":
            raise ValueError(f"Derivative needs a ghost-family boundary condition, got kind {self.bc.kind!r}")
        s = self.stencil
        if s.axis >= grid.ndim:
            raise ValueError(f"stencil axis {s.axis} is not an axis of the {grid.ndim}D grid")
        if grid.halo < s.halo:
            raise ValueError(f"grid.halo={grid.halo} is smaller than the stencil halo {s.halo}")
        if isinstance(s, UpwindDifference) and isinstance(grid, StaggeredGrid):
            raise ValueError("UpwindDifference is not provided on a StaggeredGrid")
        if isinstance(s, CompactDifference):
            if isinstance(grid, StretchedGrid):
                raise ValueError("CompactDifference needs uniform spacing, got a StretchedGrid")
            if not isinstance(grid, StaggeredGrid) and u.location != "cell":
                raise ValueError(f"CompactDifference needs location 'cell' on this grid, got {u.location!r}")
            rules = getattr(self.bc, "rules", None)  # any ghost-kind bc that exposes per-axis rule pairs
            if rules is None or len(rules) != grid.ndim or not isinstance(rules[s.axis][0], Periodic):
                raise ValueError(f"CompactDifference needs Periodic rules on axis {s.axis} of a GhostBC")

    def __call__(self, u: Field, t: ScalarLike, params: Params) -> Field:
        """Differentiate ``u`` along the stencil axis.

        Parameters
        ----------
        u : Field
            Input field on a Uniform, Stretched or Staggered grid.
        t : Scalar
            Time passed to boundary data callables.
        params : PyTree
            Parameters passed to boundary data callables.

        Returns
        -------
        Field
            Derivative on the same domain and location with names ``d{name}/dx{axis}`` (or
            ``d2{name}/dx{axis}2`` for a second derivative).

        Raises
        ------
        ValueError
            See the class docstring.
        """
        self._check(u)
        s = self.stencil
        grid = u.domain
        assert isinstance(grid, UniformGrid | StretchedGrid | StaggeredGrid)  # why: _check ran above
        if isinstance(s, CompactDifference):
            assert isinstance(grid, UniformGrid | StaggeredGrid)  # why: _check rejected StretchedGrid
            out = s.apply_periodic(u.data, grid)
        elif isinstance(s, UpwindDifference):
            assert isinstance(grid, UniformGrid | StretchedGrid)  # why: _check rejected StaggeredGrid
            out = s.apply_padded(self.bc.pad(u, t, params), grid)
        else:
            out = s.apply_padded(self.bc.pad(u, t, params), grid)
        second = isinstance(s, CentralDifference) and s.derivative == 2
        names = tuple(f"d2{n}/dx{s.axis}2" if second else f"d{n}/dx{s.axis}" for n in u.names)
        return make_field(out, grid, u.location, names)
