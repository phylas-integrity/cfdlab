"""Central finite differences of design order 2, 4 and 6 for first and second derivatives.

Discretization: the symmetric stencil on integer offsets ``-p/2 .. p/2`` with exact rational
weights from ``cfdlab.fd.weights.central_weights`` (Fornberg 1988), converted to Python floats
at apply time so the data dtype is preserved. First derivatives use the paired antisymmetric form
``sum_{j>=1} w_j (u_{i+j} - u_{i-j}) / h`` (the zero center weight is never multiplied), so
``D 1 = 0`` and ``D^T = -D`` hold exactly on periodic grids; second derivatives use
``w_0 u_i + sum_{j>=1} w_j (u_{i+j} + u_{i-j})`` over ``h^2``. On a ``StretchedGrid`` the first
derivative is taken in the computational coordinate ``xi`` with spacing ``1 / n_d`` and divided
by the analytic Jacobian ``dx/dxi`` at the cell centers (chain rule). On a ``StaggeredGrid`` the
stencil acts at integer offsets with the grid spacing, at whatever location the data lives; the
half-offset (cell to face) operators belong to the MAC module.

Design order: ``p`` (truncation error ``O(h^p)``); exact for polynomials of degree ``<= p``
(first derivative) and ``<= p + 1`` (second derivative, by symmetry).

AD modes: the map is linear in the data, so forward and reverse mode are exact; the stencil has
no array leaves.

Invariants: constants are annihilated bitwise by the first derivative; the periodic first
derivative is skew-adjoint; translation invariance on periodic grids; corner ghosts are never read.

Limitations: second derivatives are not provided on ``StretchedGrid`` in Phase 01; orders are 2, 4
and 6 only; ``apply_padded`` expects data padded by ``grid.halo`` on every grid axis.
"""

import functools
from collections.abc import Callable
from fractions import Fraction

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.fd.weights import central_weights
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid

__all__ = ["CentralDifference"]

_ORDERS = (2, 4, 6)


@functools.cache
def _stencil(order: int, derivative: int) -> tuple[tuple[int, ...], tuple[Fraction, ...]]:
    """Cache the exact stencil (pure function of static configuration)."""
    return central_weights(order, derivative)


class CentralDifference(eqx.Module):
    """Final. Central difference stencil of design order ``order`` along one axis.

    Parameters
    ----------
    order : int
        Design order ``p``, one of 2, 4, 6.
    axis : int
        Grid axis the derivative is taken along (non-negative).
    derivative : int, optional
        1 (default) or 2.

    Raises
    ------
    ValueError
        If ``order``, ``axis`` or ``derivative`` is invalid (the message names the value).

    Notes
    -----
    ``u'(x_i) ~ sum_j w_j u_{i+j} / h`` with Fornberg weights ``[-1, 0, 1]/2``,
    ``[1, -8, 0, 8, -1]/12``, ``[-1, 9, -45, 0, 45, -9, 1]/60``; second derivative
    ``[1, -2, 1]``, ``[-1, 16, -30, 16, -1]/12``, ``[2, -27, 270, -490, 270, -27, 2]/180`` over
    ``h^2``. On a stretched grid ``du/dx = (1 / x_xi) du/dxi``.

    References
    ----------
    Fornberg, B. (1988). Math. Comp. 51, 699-706. doi:10.1090/S0025-5718-1988-0935077-0

    Examples
    --------
    >>> g = UniformGrid(shape=(8,), lower=(0.0,), upper=(8.0,), halo=1)
    >>> CentralDifference(order=2, axis=0).apply_periodic(jnp.arange(8.0), g).shape
    (8,)
    """

    order: int = eqx.field(static=True)
    axis: int = eqx.field(static=True)
    derivative: int = eqx.field(static=True, default=1)

    def __check_init__(self) -> None:
        """Validate static configuration."""
        if self.order not in _ORDERS:
            raise ValueError(f"order must be one of {_ORDERS}, got {self.order}")
        if self.axis < 0:
            raise ValueError(f"axis must be non-negative, got {self.axis}")
        if self.derivative not in (1, 2):
            raise ValueError(f"derivative must be 1 or 2, got {self.derivative}")

    @property
    def halo(self) -> int:
        """Ghost layers needed on each side of the stencil axis (``order // 2``)."""
        return self.order // 2

    @property
    def offsets(self) -> tuple[int, ...]:
        """Integer stencil offsets ``-p/2 .. p/2``."""
        return _stencil(self.order, self.derivative)[0]

    @property
    def weights(self) -> tuple[Fraction, ...]:
        """Exact rational weights for unit spacing."""
        return _stencil(self.order, self.derivative)[1]

    def _check_grid(self, grid: UniformGrid | StretchedGrid | StaggeredGrid, ndim_data: int) -> None:
        """Check static preconditions shared by both entry points."""
        if self.axis >= grid.ndim:
            raise ValueError(f"axis {self.axis} is not a grid axis of a {grid.ndim}D grid")
        if ndim_data < grid.ndim:
            raise ValueError(f"data has {ndim_data} axes, fewer than the {grid.ndim} grid axes")
        if isinstance(grid, StretchedGrid) and self.derivative == 2:
            raise ValueError("derivative=2 is not provided on a StretchedGrid in Phase 01")

    def _combine(
        self,
        take: Callable[[int], Float[Array, "..."]],
        grid: UniformGrid | StretchedGrid | StaggeredGrid,
    ) -> Float[Array, "..."]:
        """Apply the stencil given an accessor ``take(o) = u_{i+o}`` and divide by the metric."""
        m = self.halo
        w = [float(x) for x in self.weights]
        if self.derivative == 1:
            acc = w[m + 1] * (take(1) - take(-1))
            for j in range(2, m + 1):
                acc = acc + w[m + j] * (take(j) - take(-j))
        else:
            acc = w[m] * take(0)
            for j in range(1, m + 1):
                acc = acc + w[m + j] * (take(j) + take(-j))
        if isinstance(grid, StretchedGrid):
            h = float(grid.computational_spacing[self.axis])
            acc = acc / h
            jac = grid.jacobian("cell")[..., self.axis].astype(acc.dtype)
            return acc / jac.reshape(jac.shape + (1,) * (acc.ndim - grid.ndim))
        h = float(grid.spacing[self.axis])
        return acc / h**self.derivative

    def apply_padded(
        self, padded: Float[Array, "..."], grid: UniformGrid | StretchedGrid | StaggeredGrid
    ) -> Float[Array, "..."]:
        """Differentiate data already extended by ``grid.halo`` ghost layers on every grid axis.

        Parameters
        ----------
        padded : Array
            Leading ``grid.ndim`` axes are the grid axes, each of size ``n_d + 2 * grid.halo`` where
            ``n_d`` is the number of points of the data's location; trailing axes are components.
        grid : UniformGrid, StretchedGrid or StaggeredGrid
            Supplies the spacing (and the Jacobian on a stretched grid).

        Returns
        -------
        Array
            The interior derivative, shape ``(n_0, ..., n_{D-1}, *trailing)``, same dtype as ``padded``.

        Raises
        ------
        ValueError
            If ``axis`` is not a grid axis, ``grid.halo`` is below ``order // 2``, the interior is empty,
            the derivative is 2 on a stretched grid, the interior shape differs from ``grid.shape`` on a
            uniform or stretched grid (the pad is not exactly ``grid.halo`` on every axis), or on a staggered
            grid the interior exceeds ``grid.shape`` by anything other than 0 or 1 on some axis.

        Notes
        -----
        Strict padding contract: the pad must be exactly ``grid.halo`` on every grid axis, because
        the slice offsets are computed from ``grid.halo``. A pad of any other width would read at the
        wrong offset and return the wrong shape, so it is rejected. This differs deliberately from
        ``UpwindDifference.apply_padded``, which accepts any symmetric even pad of at least its own
        stencil halo (per axis) and trims it, deriving the pad from the padded extent minus
        ``grid.shape``. On a ``StaggeredGrid`` the face or node point count is ``n_d + 1`` on a wall
        axis, so an interior that exceeds ``grid.shape[d]`` by 1 is accepted.
        """
        self._check_grid(grid, padded.ndim)
        if grid.halo < self.halo:
            raise ValueError(f"grid.halo={grid.halo} is smaller than the stencil halo {self.halo}")
        hh = grid.halo
        interior = tuple(padded.shape[d] - 2 * hh for d in range(grid.ndim))
        if min(interior) < 1:
            raise ValueError(f"padded shape {padded.shape} has no interior for grid.halo={hh}")
        if isinstance(grid, StaggeredGrid):
            extra = tuple(i - n for i, n in zip(interior, grid.shape, strict=True))
            if any(e not in (0, 1) for e in extra):
                raise ValueError(
                    f"padded interior shape {interior} must equal the grid shape {grid.shape} plus 0 (cell, "
                    f"transverse or periodic axes) or 1 (wall-normal face or node axes) per axis, i.e. padding "
                    f"of exactly grid.halo={hh} on every axis; got extra {extra}"
                )
        elif interior != grid.shape:
            raise ValueError(
                f"padded interior shape {interior} differs from the grid shape {grid.shape}: padding must be "
                f"exactly grid.halo={hh} on every grid axis (padded shape {padded.shape[: grid.ndim]})"
            )

        def take(o: int) -> Float[Array, "..."]:
            idx = tuple(
                slice(hh + o, hh + o + interior[d]) if d == self.axis else slice(hh, hh + interior[d])
                for d in range(grid.ndim)
            )
            return padded[idx]

        return self._combine(take, grid)

    def apply_periodic(
        self, u: Float[Array, "*shape"], grid: UniformGrid | StretchedGrid | StaggeredGrid
    ) -> Float[Array, "*shape"]:
        """Differentiate periodic data by wrapping with ``jnp.roll`` (the grid halo is irrelevant).

        Parameters
        ----------
        u : Array
            Leading ``grid.ndim`` axes are the grid axes (one entry per periodic point); trailing axes
            are components.
        grid : UniformGrid, StretchedGrid or StaggeredGrid
            Supplies the spacing (and the Jacobian on a stretched grid).

        Returns
        -------
        Array
            Derivative with the shape and dtype of ``u``.

        Raises
        ------
        ValueError
            If ``axis`` is not a grid axis, ``u`` has fewer axes than the grid, the derivative is 2 on a
            stretched grid, or a stretched ``u`` has leading shape other than ``grid.shape``.
        """
        self._check_grid(grid, u.ndim)
        if isinstance(grid, StretchedGrid) and u.shape[: grid.ndim] != grid.shape:
            raise ValueError(f"data shape {u.shape[: grid.ndim]} differs from the grid shape {grid.shape}")

        def take(o: int) -> Float[Array, "*shape"]:
            return u if o == 0 else jnp.roll(u, -o, axis=self.axis)

        return self._combine(take, grid)
