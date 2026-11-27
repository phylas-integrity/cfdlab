"""Uniform Cartesian grid (finite-volume cells, nodes and faces) for 1D, 2D and 3D domains.

Discretization: a box ``prod_d [lower_d, upper_d]`` split into ``n_d`` equal cells per axis,
``h_d = (upper_d - lower_d) / n_d``. Cell centers are ``lower_d + (i + 1/2) h_d``, nodes
``lower_d + i h_d``; faces of family ``face{d}`` sit at nodes along ``d`` and at centers along
the other axes. All coordinates and measures are computed on demand from static configuration.

Design order: not applicable (geometry only; values are exact up to round-off).

AD modes: the grid has no array leaves, so there is nothing to differentiate with respect to;
a ``Field`` on the grid flattens to one leaf and works with ``jit``, ``vmap`` and ``grad``.

Invariants: cell volumes sum to the domain volume; face areas close each cell
(``sum_f A_f n_f = 0``) and satisfy the discrete divergence theorem for linear fields.

Limitations: wall-type axes only (``n_d + 1`` nodes and faces per axis); the periodic point
counts belong to the staggered grid. ``ndim`` is limited to 1..3.
"""

import math

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.core.interfaces import AbstractGrid, Location
from cfdlab.grids._tensor import tensor_coordinates, tensor_measure

__all__ = ["UniformGrid"]


class UniformGrid(AbstractGrid):
    """Final. Uniform Cartesian grid.

    Parameters
    ----------
    shape : tuple of int
        Number of cells per axis, ``1 <= len(shape) <= 3``, every entry at least 1.
    lower, upper : tuple of float
        Domain bounds per axis with ``upper_d > lower_d``.
    halo : int
        Ghost-layer width used by boundary conditions and stencils (non-negative).

    Raises
    ------
    ValueError
        If any configuration rule above is violated; the message names the offending value.

    Notes
    -----
    Cell centers ``x_i = lower + (i + 1/2) h``, nodes ``lower + i h``, ``h = (upper - lower) / n``.

    Examples
    --------
    >>> g = UniformGrid(shape=(4,), lower=(0.0,), upper=(2.0,), halo=1)
    >>> g.spacing
    (0.5,)
    """

    shape: tuple[int, ...] = eqx.field(static=True)
    lower: tuple[float, ...] = eqx.field(static=True)
    upper: tuple[float, ...] = eqx.field(static=True)
    halo: int = eqx.field(static=True)
    ndim: int = eqx.field(static=True)

    def __init__(
        self,
        shape: tuple[int, ...],
        lower: tuple[float | int, ...],
        upper: tuple[float | int, ...],
        halo: int,
    ) -> None:
        self.shape = tuple(int(n) for n in shape)
        self.lower = tuple(float(x) for x in lower)
        self.upper = tuple(float(x) for x in upper)
        self.halo = int(halo)
        self.ndim = len(self.shape)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not 1 <= self.ndim <= 3:
            raise ValueError(f"ndim must be 1, 2 or 3, got shape={self.shape}")
        if len(self.lower) != self.ndim or len(self.upper) != self.ndim:
            raise ValueError(f"lower={self.lower} and upper={self.upper} must have length ndim={self.ndim}")
        if any(n < 1 for n in self.shape):
            raise ValueError(f"every cell count must be >= 1, got shape={self.shape}")
        if not all(math.isfinite(x) for x in (*self.lower, *self.upper)):
            raise ValueError(f"bounds must be finite, got lower={self.lower}, upper={self.upper}")
        if any(u <= lo for lo, u in zip(self.lower, self.upper, strict=True)):
            raise ValueError(f"upper must exceed lower on every axis, got lower={self.lower}, upper={self.upper}")
        if self.halo < 0:
            raise ValueError(f"halo must be >= 0, got {self.halo}")

    @property
    def spacing(self) -> tuple[float, ...]:
        """Cell width per axis, ``h_d = (upper_d - lower_d) / n_d``."""
        return tuple((u - lo) / n for lo, u, n in zip(self.lower, self.upper, self.shape, strict=True))

    @property
    def volume(self) -> float:
        """Domain volume ``prod_d (upper_d - lower_d)``."""
        return math.prod(u - lo for lo, u in zip(self.lower, self.upper, strict=True))

    def _nodes_centers(self) -> tuple[tuple[Float[Array, " _"], ...], tuple[Float[Array, " _"], ...]]:
        """Build the 1D node and center arrays in the working precision ``jnp.result_type(float)``.

        Nodes are ``lo + i h`` and centers ``lo + (i + 1/2) h``, evaluated directly in the working
        dtype (float64 under x64, float32 otherwise) so no float64 intermediate is created; the
        last node equals ``upper`` up to one rounding of ``h``.
        """
        dt = jnp.result_type(float)
        nodes: list[Float[Array, " n1"]] = []
        centers: list[Float[Array, " n"]] = []
        for lo, h, n in zip(self.lower, self.spacing, self.shape, strict=True):
            i = jnp.arange(n + 1, dtype=dt)
            nodes.append(lo + h * i)
            centers.append(lo + h * (i[:-1] + 0.5))
        return tuple(nodes), tuple(centers)

    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]:
        """Return the point coordinates at ``location``.

        Parameters
        ----------
        location : Location
            ``"cell"``, ``"node"`` or ``"face{d}"`` with ``d < ndim``.

        Returns
        -------
        Array of shape ``(*pts, ndim)``
            Cell centers, nodes, or face centers (node along ``d``, center elsewhere).

        Raises
        ------
        ValueError
            If the location is unsupported on this grid.
        """
        nodes, centers = self._nodes_centers()
        return tensor_coordinates(nodes, centers, location, (False,) * self.ndim)

    def measure(self, location: Location) -> Float[Array, "*pts"]:
        """Return cell volumes, dual node volumes or face areas.

        Parameters
        ----------
        location : Location
            ``"cell"``, ``"node"`` or ``"face{d}"`` with ``d < ndim``.

        Returns
        -------
        Array of shape ``(*pts,)``
            Positive measures; ``"cell"`` and ``"node"`` sum to the domain volume.

        Raises
        ------
        ValueError
            If the location is unsupported on this grid.
        """
        nodes, _ = self._nodes_centers()
        return tensor_measure(nodes, location, (False,) * self.ndim)
