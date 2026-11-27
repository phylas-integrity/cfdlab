"""Staggered (marker-and-cell) Cartesian grid for 1D, 2D and 3D domains.

Discretization: the Harlow-Welch marker-and-cell layout on a uniform box
``prod_d [lower_d, upper_d]`` with ``n_d`` cells per axis and ``h_d = (upper_d - lower_d) / n_d``.
Pressure-like scalars live at cell centers (``"cell"``), velocity component ``d`` at the faces
normal to ``e_d`` (``"face{d}"``: node coordinate along ``d``, cell centers elsewhere) and the 2D
streamfunction and vorticity at cell corners (``"node"``). On a periodic axis the face and node
counts are ``n_d`` (the face at ``upper`` is the face at ``lower``); on a wall axis they are
``n_d + 1`` and the boundary faces carry the wall-normal velocity as degrees of freedom.
All coordinates and measures are computed on demand from static configuration.

Design order: not applicable (geometry only; values are exact up to round-off).

AD modes: the grid has no array leaves, so there is nothing to differentiate with respect to;
a ``Field`` on the grid flattens to one leaf and works with ``jit``, ``vmap`` and ``grad``.

Invariants: cell volumes sum to the domain volume; face areas close each cell
(``sum_f A_f n_f = 0``, with the periodic seam wrapping the last face to the first) and the
family ``face{d}`` sums to ``(n_d + 1) V / L_d`` on wall axes or ``n_d V / L_d`` on periodic axes.

Limitations: uniform spacing only; ``ndim`` is limited to 1..3 and every axis needs at least two
cells so the periodic wrap is not degenerate.

References
----------
Harlow, F. H. and Welch, J. E. (1965). Numerical calculation of time-dependent viscous
incompressible flow of fluid with free surface. Physics of Fluids 8, 2182.
doi:10.1063/1.1761178
"""

import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from cfdlab.core.interfaces import AbstractGrid, Location
from cfdlab.grids._tensor import tensor_coordinates, tensor_measure

__all__ = ["StaggeredGrid"]


class StaggeredGrid(AbstractGrid):
    """Final. Uniform marker-and-cell grid with optional periodic axes.

    Parameters
    ----------
    shape : tuple of int
        Number of cells per axis, ``1 <= len(shape) <= 3``, every entry at least 2.
    lower, upper : tuple of float
        Domain bounds per axis with ``upper_d > lower_d``.
    periodic : tuple of bool
        Per axis, whether the axis is periodic (``len(periodic) == ndim``).
    halo : int
        Ghost-layer width used by boundary conditions and stencils (non-negative).

    Raises
    ------
    ValueError
        If any configuration rule above is violated; the message names the offending value.

    Notes
    -----
    Cell centers ``x_i = lower + (i + 1/2) h`` and nodes ``lower + i h``. Point counts per axis:
    ``"cell"`` ``n_d``; ``"node"`` and the normal axis of ``"face{d}"`` ``n_d`` if periodic and
    ``n_d + 1`` otherwise; transverse axes of ``"face{d}"`` ``n_d``.

    Examples
    --------
    >>> g = StaggeredGrid(shape=(4, 3), lower=(0.0, 0.0), upper=(2.0, 1.0), periodic=(True, False), halo=1)
    >>> g.measure("face0").shape, g.measure("face1").shape
    ((4, 3), (4, 4))
    """

    shape: tuple[int, ...] = eqx.field(static=True)
    lower: tuple[float, ...] = eqx.field(static=True)
    upper: tuple[float, ...] = eqx.field(static=True)
    periodic: tuple[bool, ...] = eqx.field(static=True)
    halo: int = eqx.field(static=True)
    ndim: int = eqx.field(static=True)

    def __init__(
        self,
        shape: tuple[int, ...],
        lower: tuple[float | int, ...],
        upper: tuple[float | int, ...],
        periodic: tuple[bool, ...],
        halo: int,
    ) -> None:
        self.shape = tuple(int(n) for n in shape)
        self.lower = tuple(float(x) for x in lower)
        self.upper = tuple(float(x) for x in upper)
        self.periodic = tuple(bool(p) for p in periodic)
        self.halo = int(halo)
        self.ndim = len(self.shape)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not 1 <= self.ndim <= 3:
            raise ValueError(f"ndim must be 1, 2 or 3, got shape={self.shape}")
        if len(self.lower) != self.ndim or len(self.upper) != self.ndim:
            raise ValueError(f"lower={self.lower} and upper={self.upper} must have length ndim={self.ndim}")
        if len(self.periodic) != self.ndim:
            raise ValueError(f"periodic={self.periodic} must have length ndim={self.ndim}")
        if any(n < 2 for n in self.shape):
            raise ValueError(f"every cell count must be >= 2, got shape={self.shape}")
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

    def _nodes_centers(self) -> tuple[tuple[Float[Array, " _"], ...], tuple[Float[Array, " _"], ...]]:
        """Build the 1D node and center arrays in float64 NumPy, cast to the JAX default float."""
        nodes: list[Float[Array, " n1"]] = []
        centers: list[Float[Array, " n"]] = []
        for lo, h, n in zip(self.lower, self.spacing, self.shape, strict=True):
            i = np.arange(n + 1, dtype=np.float64)
            nodes.append(jnp.asarray(lo + i * h))
            centers.append(jnp.asarray(lo + (i[:-1] + 0.5) * h))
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
            Cell centers, nodes, or face centers; periodic axes drop the duplicated upper point.

        Raises
        ------
        ValueError
            If the location is unsupported on this grid.
        """
        nodes, centers = self._nodes_centers()
        return tensor_coordinates(nodes, centers, location, self.periodic)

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
        return tensor_measure(nodes, location, self.periodic)
