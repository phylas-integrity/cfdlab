"""Upwind-biased first-derivative stencils of order 1 and 3 on uniform and stretched grids.

Discretization
    One-sided finite differences along one axis from point values at cell centers. With wind
    direction ``+1`` (information travels toward ``+x``) the stencil is biased to lower indices:
    order 1 is ``(u_i - u_{i-1}) / h`` and order 3 is ``(u_{i-2} - 6 u_{i-1} + 3 u_i + 2 u_{i+1}) / (6 h)``.
    Direction ``-1`` uses the mirrored weights ``w'_j = -w_{-j}``. Weights are exact rationals
    from ``cfdlab.fd.weights.upwind_weights`` (Fornberg 1988, doi:10.1090/S0025-5718-1988-0935077-0)
    and are converted to Python floats at apply time, so the array dtype is preserved. On a
    ``StretchedGrid`` the difference is taken in the computational coordinate ``xi`` with spacing
    ``1 / n_d`` and divided by the analytic ``jacobian("cell")[..., axis]`` (chain rule), as for
    the central stencils.

Design order
    ``order`` (1 or 3): exact for polynomials of degree ``<= order``; truncation error ``O(h^order)``
    for a smooth function (``O(h^order)`` in ``xi`` on stretched grids).

AD modes
    The stencil is linear in the data and built from static slices, so ``jvp``, ``vjp`` and
    ``vmap`` hold and ``jax.test_util.check_grads`` passes to order 2.

Invariants
    ``sum_j w_j = 0`` (constants are annihilated); the mirror law ``D_{-d} u = -R D_d R u`` with
    ``R`` the index reversal holds to round-off on periodic data.

Limitations
    Constant wind direction per stencil object; space-varying wind and flux splitting belong to
    Phase 03. Only first derivatives. Chebyshev and staggered grids are not accepted.
"""

from fractions import Fraction

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.fd.weights import upwind_weights
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid

__all__ = ["UpwindDifference"]

_ORDERS = (1, 3)


class UpwindDifference(eqx.Module):
    """Final. Upwind-biased first-derivative stencil along one axis.

    Parameters
    ----------
    order : int
        Design order, 1 or 3.
    axis : int
        Grid axis the derivative is taken along (non-negative).
    direction : int
        ``+1``: wind toward ``+x`` (stencil biased to lower indices); ``-1``: mirrored.

    Raises
    ------
    ValueError
        If ``order`` is not 1 or 3, ``direction`` is not +1 or -1, or ``axis`` is negative.

    Notes
    -----
    For direction ``+1`` the weights are the Fornberg weights on offsets ``-2..1`` (order 3,
    ``[1/6, -1, 1/2, 1/3]``) or ``-1..0`` (order 1, ``[-1, 1]``). On a stretched grid
    ``du/dx = (1 / x_xi) du/dxi`` with ``du/dxi`` the stencil applied with spacing ``1 / n_d``.

    References
    ----------
    Fornberg, B. (1988). Generation of finite difference formulas on arbitrarily spaced grids.
    Math. Comp. 51, 699-706. doi:10.1090/S0025-5718-1988-0935077-0

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> g = UniformGrid(shape=(4,), lower=(0.0,), upper=(2.0,), halo=1)
    >>> s = UpwindDifference(order=1, axis=0, direction=1)
    >>> [float(v) for v in s.apply_padded(jnp.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]), g)]
    [2.0, 2.0, 2.0, 2.0]
    """

    order: int = eqx.field(static=True)
    axis: int = eqx.field(static=True)
    direction: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if self.order not in _ORDERS:
            raise ValueError(f"upwind order must be one of {_ORDERS}, got {self.order}")
        if self.direction not in (1, -1):
            raise ValueError(f"upwind direction must be +1 or -1, got {self.direction}")
        if self.axis < 0:
            raise ValueError(f"axis must be >= 0, got {self.axis}")

    @property
    def halo(self) -> int:
        """Largest absolute stencil offset (1 for order 1, 2 for order 3)."""
        return max(abs(o) for o in self.offsets)

    @property
    def offsets(self) -> tuple[int, ...]:
        """Integer stencil offsets, increasing."""
        return upwind_weights(self.order, self.direction)[0]

    @property
    def weights(self) -> tuple[Fraction, ...]:
        """Exact weights for unit spacing, aligned with ``offsets``."""
        return upwind_weights(self.order, self.direction)[1]

    def _check_grid(self, u: Float[Array, "..."], grid: UniformGrid | StretchedGrid) -> None:
        if self.axis >= grid.ndim:
            raise ValueError(f"axis {self.axis} out of range for a grid with ndim={grid.ndim}")
        if u.ndim < grid.ndim:
            raise ValueError(f"data rank {u.ndim} is below the grid ndim={grid.ndim}")

    def _scale(self, grid: UniformGrid | StretchedGrid, dtype: jnp.dtype, ndim: int) -> Float[Array, "..."] | float:
        """Return the factor ``1 / h`` (uniform) or ``n / J`` (stretched), broadcastable to the data."""
        if isinstance(grid, StretchedGrid):
            n = grid.shape[self.axis]
            jac = grid.jacobian("cell")[..., self.axis].astype(dtype)
            return (n / jac).reshape(jac.shape + (1,) * (ndim - grid.ndim))
        return 1.0 / grid.spacing[self.axis]

    def apply_padded(self, padded: Float[Array, "..."], grid: UniformGrid | StretchedGrid) -> Float[Array, "..."]:
        """Apply the stencil to data extended by ghost cells and return the interior.

        Parameters
        ----------
        padded : Array
            Leading axes are the grid axes, extended symmetrically by ``p_d >= 0`` cells per
            axis (``p_axis >= halo`` on the stencil axis); trailing axes are components.
        grid : UniformGrid or StretchedGrid
            Provides the interior shape and the spacing or Jacobian.

        Returns
        -------
        Array
            Derivative on the interior cells, shape ``(*grid.shape, *components)``.

        Raises
        ------
        ValueError
            If ``axis`` is out of range, the rank is too small, the extension is odd, negative or
            smaller than the stencil halo, or the interior shape differs from the grid.
        """
        self._check_grid(padded, grid)
        pads: list[int] = []
        for d in range(grid.ndim):
            extra = padded.shape[d] - grid.shape[d]
            if extra < 0 or extra % 2:
                raise ValueError(
                    f"padded extent {padded.shape[d]} on axis {d} must exceed the interior {grid.shape[d]} "
                    "by an even ghost-cell pad"
                )
            pads.append(extra // 2)
        if pads[self.axis] < self.halo:
            raise ValueError(f"halo pad {pads[self.axis]} on axis {self.axis} is below the stencil halo {self.halo}")
        n = grid.shape[self.axis]
        trimmed = padded[
            tuple(slice(p, p + grid.shape[d]) if d != self.axis else slice(None) for d, p in enumerate(pads))
        ]
        p = pads[self.axis]
        total = None
        for o, w in zip(self.offsets, self.weights, strict=True):
            sl = [slice(None)] * padded.ndim
            sl[self.axis] = slice(p + o, p + o + n)
            term = float(w) * trimmed[tuple(sl)]
            total = term if total is None else total + term
        assert total is not None  # why: offsets is never empty for orders 1 and 3
        return total * self._scale(grid, padded.dtype, padded.ndim)

    def apply_periodic(self, u: Float[Array, "*shape"], grid: UniformGrid | StretchedGrid) -> Float[Array, "*shape"]:
        """Apply the stencil with periodic wrap (``jnp.roll``); the grid halo is irrelevant.

        Parameters
        ----------
        u : Array
            Cell-centered data, leading axes equal to ``grid.shape``, trailing axes components.
        grid : UniformGrid or StretchedGrid
            Provides the spacing or Jacobian.

        Returns
        -------
        Array
            Derivative with the shape and dtype of ``u``.

        Raises
        ------
        ValueError
            If ``axis`` is out of range, the rank is too small, or the leading shape differs
            from ``grid.shape``.
        """
        self._check_grid(u, grid)
        if tuple(u.shape[: grid.ndim]) != grid.shape:
            raise ValueError(f"leading shape {tuple(u.shape[: grid.ndim])} must equal grid shape {grid.shape}")
        total = None
        for o, w in zip(self.offsets, self.weights, strict=True):
            term = float(w) * jnp.roll(u, -o, axis=self.axis)
            total = term if total is None else total + term
        assert total is not None  # why: offsets is never empty for orders 1 and 3
        return total * self._scale(grid, u.dtype, u.ndim)
