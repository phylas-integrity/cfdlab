"""Stretched tensor-product grid with analytic per-axis maps (uniform, tanh, sinh).

Discretization: a box ``prod_d [lower_d, upper_d]`` with ``n_d`` cells per axis, obtained from a
uniform computational grid ``xi_i = i / n_d`` in ``[0, 1]`` through a smooth monotone map
``x = lower + (upper - lower) s(xi)`` (Vinokur 1983; Thompson, Warsi and Mastin 1985). Nodes are
``x(i / n_d)``; cell centers are the images of the computational centers, ``x((i + 1/2) / n_d)``,
not physical midpoints, so finite differences in ``xi`` act on a smooth function and keep their
order. Cell volumes are node differences and therefore telescope to the domain volume. The
analytic Jacobian ``dx/dxi`` supports the chain rule ``du/dx = u_xi / x_xi``.

Design order: not applicable (geometry only; values are exact up to round-off). Node differences
over ``1/n`` approximate the Jacobian at centers with order 2.

AD modes: the grid has no array leaves, so there is nothing to differentiate with respect to;
``map`` is a pure function of ``xi`` and works with ``jit``, ``vmap``, ``grad`` and ``jvp``.

Invariants: Jacobian and cell volumes are strictly positive for ``0 < beta <= 10``; cell volumes
sum to the domain volume; face areas close each cell; the divergence theorem holds for linear
fields to round-off; ``"uniform"`` maps reproduce ``UniformGrid`` to round-off.

Limitations: wall-type axes only (``n_d + 1`` nodes and faces per axis); ``ndim`` is 1..3;
``beta <= 5`` is the intended range for order claims (the smallest Jacobian is 9.1e-4 L there,
8.2e-8 L at ``beta = 10``, allowed only for positivity); second derivatives on stretched grids
are not provided.

Validation: ``maps`` is typed ``Literal``, so under the jaxtyping/beartype test hook an unknown
map name fails first with a ``TypeCheckError``; the ``ValueError`` in ``__check_init__`` is the
equivalent check for use without the hook and is covered by calling ``__check_init__`` on an
instance built with validation bypassed.
"""

import math
from typing import Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from cfdlab.core.interfaces import AbstractGrid, Location
from cfdlab.grids._tensor import check_location, tensor_coordinates, tensor_measure

__all__ = ["StretchMap", "StretchedGrid"]

StretchMap: TypeAlias = Literal["uniform", "tanh", "sinh"]

_MAPS = ("uniform", "tanh", "sinh")
_BETA_MAX = 10.0


class StretchedGrid(AbstractGrid):
    """Final. Tensor-product grid with a stretching map per axis.

    Parameters
    ----------
    shape : tuple of int
        Number of cells per axis, ``1 <= len(shape) <= 3``, every entry at least 1.
    lower, upper : tuple of float
        Domain bounds per axis with ``upper_d > lower_d``.
    maps : tuple of {"uniform", "tanh", "sinh"}
        Stretching map per axis.
    betas : tuple of float
        Stretching strength per axis: ``0 < beta <= 10`` for ``"tanh"`` and ``"sinh"``, exactly
        ``0.0`` for ``"uniform"``.
    halo : int
        Ghost-layer width used by boundary conditions and stencils (non-negative).

    Raises
    ------
    ValueError
        If any configuration rule is violated; the message names the offending value.

    Notes
    -----
    With ``L = upper - lower`` and ``xi in [0, 1]``::

        uniform: s = xi
        tanh:    s = (1 + tanh(beta (2 xi - 1)) / tanh(beta)) / 2     (clusters at both ends)
        sinh:    s = (1 + sinh(beta (2 xi - 1)) / sinh(beta)) / 2     (clusters at the center)

    and the Jacobians are ``L beta sech^2(beta (2 xi - 1)) / tanh(beta)`` and
    ``L beta cosh(beta (2 xi - 1)) / sinh(beta)``.

    References
    ----------
    - M. Vinokur, "On one-dimensional stretching functions for finite-difference
      calculations", J. Comput. Phys. 50 (1983) 215-234, doi:10.1016/0021-9991(83)90065-7.
    - J. F. Thompson, Z. U. A. Warsi, C. W. Mastin, Numerical Grid Generation, 1985.

    Examples
    --------
    >>> g = StretchedGrid((4,), (0.0,), (1.0,), ("uniform",), (0.0,), halo=1)
    >>> g.computational_spacing
    (0.25,)
    """

    shape: tuple[int, ...] = eqx.field(static=True)
    lower: tuple[float, ...] = eqx.field(static=True)
    upper: tuple[float, ...] = eqx.field(static=True)
    maps: tuple[StretchMap, ...] = eqx.field(static=True)
    betas: tuple[float, ...] = eqx.field(static=True)
    halo: int = eqx.field(static=True)
    ndim: int = eqx.field(static=True)

    def __init__(
        self,
        shape: tuple[int, ...],
        lower: tuple[float | int, ...],
        upper: tuple[float | int, ...],
        maps: tuple[StretchMap, ...],
        betas: tuple[float | int, ...],
        halo: int,
    ) -> None:
        self.shape = tuple(int(n) for n in shape)
        self.lower = tuple(float(x) for x in lower)
        self.upper = tuple(float(x) for x in upper)
        self.maps = tuple(maps)
        self.betas = tuple(float(b) for b in betas)
        self.halo = int(halo)
        self.ndim = len(self.shape)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not 1 <= self.ndim <= 3:
            raise ValueError(f"ndim must be 1, 2 or 3, got shape={self.shape}")
        if len(self.lower) != self.ndim or len(self.upper) != self.ndim:
            raise ValueError(f"lower={self.lower} and upper={self.upper} must have length ndim={self.ndim}")
        if len(self.maps) != self.ndim or len(self.betas) != self.ndim:
            raise ValueError(f"maps={self.maps} and betas={self.betas} must have length ndim={self.ndim}")
        if any(n < 1 for n in self.shape):
            raise ValueError(f"every cell count must be >= 1, got shape={self.shape}")
        if not all(math.isfinite(x) for x in (*self.lower, *self.upper)):
            raise ValueError(f"bounds must be finite, got lower={self.lower}, upper={self.upper}")
        if any(u <= lo for lo, u in zip(self.lower, self.upper, strict=True)):
            raise ValueError(f"upper must exceed lower on every axis, got lower={self.lower}, upper={self.upper}")
        if self.halo < 0:
            raise ValueError(f"halo must be >= 0, got {self.halo}")
        for m, b in zip(self.maps, self.betas, strict=True):
            if m not in _MAPS:
                raise ValueError(f"map must be one of {_MAPS}, got {m!r}")
            if m == "uniform":
                if b != 0.0:
                    raise ValueError(f"beta must be 0.0 for the 'uniform' map, got {b}")
            elif not 0.0 < b <= _BETA_MAX:
                raise ValueError(f"beta must satisfy 0 < beta <= {_BETA_MAX} for the {m!r} map, got {b}")

    @property
    def computational_spacing(self) -> tuple[float, ...]:
        """Computational cell width per axis, ``1 / n_d``."""
        return tuple(1.0 / n for n in self.shape)

    def _check_axis(self, axis: int) -> None:
        """Raise ``ValueError`` if ``axis`` is not a valid axis index."""
        if not 0 <= axis < self.ndim:
            raise ValueError(f"axis must satisfy 0 <= axis < {self.ndim}, got {axis}")

    def map(self, xi: Float[Array, " n"], axis: int) -> Float[Array, " n"]:
        """Map computational coordinates to physical coordinates along ``axis``.

        Parameters
        ----------
        xi : Array of shape ``(n,)``
            Computational coordinates; points outside ``[0, 1]`` are allowed (ghost cells).
        axis : int
            Axis index, ``0 <= axis < ndim``.

        Returns
        -------
        Array of shape ``(n,)``
            ``x = lower + (upper - lower) s(xi)``, same dtype as ``xi``.

        Raises
        ------
        ValueError
            If ``axis`` is out of range.
        """
        self._check_axis(axis)
        lo, length = self.lower[axis], self.upper[axis] - self.lower[axis]
        kind, beta = self.maps[axis], self.betas[axis]
        if kind == "uniform":
            s = xi
        elif kind == "tanh":
            s = 0.5 * (1.0 + jnp.tanh(beta * (2.0 * xi - 1.0)) / math.tanh(beta))
        else:
            s = 0.5 * (1.0 + jnp.sinh(beta * (2.0 * xi - 1.0)) / math.sinh(beta))
        return lo + length * s

    def _jacobian_1d(self, xi: Float[Array, " n"], axis: int) -> Float[Array, " n"]:
        """Analytic ``dx/dxi`` along ``axis`` at the computational points ``xi``."""
        length = self.upper[axis] - self.lower[axis]
        kind, beta = self.maps[axis], self.betas[axis]
        if kind == "uniform":
            return jnp.full_like(xi, length)
        t = beta * (2.0 * xi - 1.0)
        if kind == "tanh":
            return (length * beta / math.tanh(beta)) / jnp.cosh(t) ** 2
        return (length * beta / math.sinh(beta)) * jnp.cosh(t)

    def _xi(self, axis: int, node: bool) -> Float[Array, " _"]:
        """Return computational node or center coordinates along ``axis`` (float64 NumPy, then default float)."""
        n = self.shape[axis]
        i = np.arange(n + 1 if node else n, dtype=np.float64)
        return jnp.asarray((i if node else i + 0.5) / n)

    def jacobian(self, location: Location) -> Float[Array, "*pts ndim"]:
        """Return ``dx_d / dxi_d`` at the points of ``location``.

        Parameters
        ----------
        location : Location
            ``"cell"``, ``"node"`` or ``"face{d}"`` with ``d < ndim``.

        Returns
        -------
        Array of shape ``(*pts, ndim)``
            Component ``d`` is the analytic derivative of axis ``d``'s map at the point's
            computational coordinate; strictly positive for ``beta > 0``.

        Raises
        ------
        ValueError
            If the location is unsupported on this grid.
        """
        face = check_location(location, self.ndim)
        axes = [self._jacobian_1d(self._xi(d, location == "node" or face == d), d) for d in range(self.ndim)]
        return jnp.stack(jnp.meshgrid(*axes, indexing="ij"), axis=-1)

    def _nodes_centers(self) -> tuple[tuple[Float[Array, " _"], ...], tuple[Float[Array, " _"], ...]]:
        """Build the 1D physical node and center arrays from the maps."""
        nodes = tuple(self.map(self._xi(d, True), d) for d in range(self.ndim))
        centers = tuple(self.map(self._xi(d, False), d) for d in range(self.ndim))
        return nodes, centers

    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]:
        """Return the point coordinates at ``location``.

        Parameters
        ----------
        location : Location
            ``"cell"`` (images of computational centers), ``"node"`` or ``"face{d}"``.

        Returns
        -------
        Array of shape ``(*pts, ndim)``
            Physical coordinates.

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
            Positive measures built from node differences; ``"cell"`` and ``"node"`` sum to the
            domain volume.

        Raises
        ------
        ValueError
            If the location is unsupported on this grid.
        """
        nodes, _ = self._nodes_centers()
        return tensor_measure(nodes, location, (False,) * self.ndim)
