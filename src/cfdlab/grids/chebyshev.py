"""Chebyshev Gauss-Lobatto tensor grid with Clenshaw-Curtis node measures.

Discretization: per axis, ``N_d + 1`` Chebyshev Gauss-Lobatto nodes in ascending order, computed
in the symmetric sine form ``x_j = sin(pi (2 j - N) / (2 N))``, ``j = 0..N``, on ``[-1, 1]`` and
mapped affinely to ``[lower_d, upper_d]`` (Trefethen, Spectral Methods in MATLAB, SIAM 2000,
doi:10.1137/1.9780898719598, ch. 6). The sine form makes the nodes exactly antisymmetric and the
endpoints exact. ``"cell"`` points are midpoints of node intervals with volumes equal to node
differences; ``"face{d}"`` points use nodes along ``d`` and midpoints elsewhere, with areas equal
to the product of cell widths over the other axes. ``measure("node")`` is the tensor product of
Clenshaw-Curtis weights (Clenshaw and Curtis 1960, doi:10.1007/BF01386223; explicit formula of
Waldvogel 2006, doi:10.1007/s10543-006-0045-4).

Design order: not applicable (geometry only). The quadrature integrates polynomials of degree
``N`` exactly (degree ``N + 1`` for even ``N``).

AD modes: the grid has no array leaves (all arrays are computed on demand from static
configuration), so a ``Field`` on it flattens to one leaf and works with ``jit``, ``vmap`` and
``grad``.

Invariants: nodes exactly antisymmetric on symmetric bounds, endpoints exact; Clenshaw-Curtis
weights positive and summing to the domain volume; cell volumes sum to the domain volume; face
areas close each cell.

Limitations: wall-type axes only, ``halo == 0``, at least two intervals per axis, ``ndim`` 1..3.
Differentiation matrices, transforms and mixed Fourier-Chebyshev grids belong to Phase 06.
"""

import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from cfdlab.core.interfaces import AbstractGrid, Location
from cfdlab.grids._tensor import check_location, tensor_coordinates, tensor_measure

__all__ = ["ChebyshevGrid"]


def _gauss_lobatto_nodes(n: int, lower: float, upper: float) -> np.ndarray:
    """Return the ascending ``n + 1`` Gauss-Lobatto nodes on ``[lower, upper]`` (float64)."""
    j = np.arange(n + 1)
    x = np.sin(np.pi * (2 * j - n) / (2 * n))  # exactly antisymmetric, endpoints -1 and 1
    t = 0.5 * (x + 1.0)  # exactly 0 and 1 at the ends
    return lower * (1.0 - t) + upper * t


def _clenshaw_curtis_weights(n: int) -> np.ndarray:
    """Return the ``n + 1`` Clenshaw-Curtis weights on ``[-1, 1]`` (Waldvogel 2006), float64."""
    k = np.arange(n + 1)
    c = np.where((k == 0) | (k == n), 1.0, 2.0)
    s = np.zeros(n + 1)
    for j in range(1, n // 2 + 1):
        b = 1.0 if 2 * j == n else 2.0
        s += b / (4.0 * j * j - 1.0) * np.cos(2.0 * j * k * np.pi / n)
    w = c / n * (1.0 - s)
    return 0.5 * (w + w[::-1])  # enforce exact symmetry


class ChebyshevGrid(AbstractGrid):
    """Final. Tensor-product Chebyshev Gauss-Lobatto grid.

    Parameters
    ----------
    shape : tuple of int
        Number of intervals ``N_d`` per axis (``N_d + 1`` nodes), ``1 <= len(shape) <= 3``,
        every entry at least 2.
    lower, upper : tuple of float
        Domain bounds per axis with ``upper_d > lower_d``.

    Raises
    ------
    ValueError
        If any configuration rule is violated; the message names the offending value.

    Notes
    -----
    Nodes ``x_j = sin(pi (2 j - N) / (2 N))`` on ``[-1, 1]`` mapped by
    ``lower (1 - t) + upper t``, ``t = (x + 1) / 2``. Clenshaw-Curtis weights (Waldvogel 2006)::

        w_k = c_k / N (1 - sum_{j=1}^{N/2} b_j / (4 j^2 - 1) cos(2 j k pi / N)),

    with ``c_k = 1`` at the ends and 2 inside, ``b_j = 1`` for ``j = N / 2`` and 2 otherwise,
    scaled by ``(upper - lower) / 2`` on a mapped interval.

    References
    ----------
    - L. N. Trefethen, Spectral Methods in MATLAB, SIAM, 2000, doi:10.1137/1.9780898719598.
    - C. W. Clenshaw, A. R. Curtis, Numer. Math. 2, 197-205, 1960, doi:10.1007/BF01386223.
    - J. Waldvogel, BIT Numer. Math. 46, 195-202, 2006, doi:10.1007/s10543-006-0045-4.

    Examples
    --------
    >>> g = ChebyshevGrid(shape=(2,), lower=(-1.0,), upper=(1.0,))
    >>> [round(float(w), 6) for w in g.measure("node")]
    [0.333333, 1.333333, 0.333333]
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
    ) -> None:
        self.shape = tuple(int(n) for n in shape)
        self.lower = tuple(float(x) for x in lower)
        self.upper = tuple(float(x) for x in upper)
        self.halo = 0
        self.ndim = len(self.shape)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not 1 <= self.ndim <= 3:
            raise ValueError(f"ndim must be 1, 2 or 3, got shape={self.shape}")
        if len(self.lower) != self.ndim or len(self.upper) != self.ndim:
            raise ValueError(f"lower={self.lower} and upper={self.upper} must have length ndim={self.ndim}")
        if any(n < 2 for n in self.shape):
            raise ValueError(f"every interval count must be >= 2, got shape={self.shape}")
        if not all(math.isfinite(x) for x in (*self.lower, *self.upper)):
            raise ValueError(f"bounds must be finite, got lower={self.lower}, upper={self.upper}")
        if any(u <= lo for lo, u in zip(self.lower, self.upper, strict=True)):
            raise ValueError(f"upper must exceed lower on every axis, got lower={self.lower}, upper={self.upper}")
        if self.halo != 0:
            raise ValueError(f"halo must be 0, got {self.halo}")

    def _nodes_centers(self) -> tuple[tuple[Float[Array, " _"], ...], tuple[Float[Array, " _"], ...]]:
        """Build the 1D node and midpoint arrays in float64 NumPy, cast to the JAX default float."""
        nodes: list[Float[Array, " n1"]] = []
        centers: list[Float[Array, " n"]] = []
        for lo, up, n in zip(self.lower, self.upper, self.shape, strict=True):
            x = _gauss_lobatto_nodes(n, lo, up)
            nodes.append(jnp.asarray(x))
            centers.append(jnp.asarray(0.5 * (x[:-1] + x[1:])))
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
            Interval midpoints, Gauss-Lobatto nodes, or face points (node along ``d``,
            midpoint elsewhere).

        Raises
        ------
        ValueError
            If the location is unsupported on this grid.
        """
        nodes, centers = self._nodes_centers()
        return tensor_coordinates(nodes, centers, location, (False,) * self.ndim)

    def measure(self, location: Location) -> Float[Array, "*pts"]:
        """Return cell volumes, Clenshaw-Curtis node weights or face areas.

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
        check_location(location, self.ndim)
        if location != "node":
            return tensor_measure(nodes, location, (False,) * self.ndim)
        result = jnp.ones((1,) * self.ndim, dtype=nodes[0].dtype)
        for d, (lo, up, n) in enumerate(zip(self.lower, self.upper, self.shape, strict=True)):
            w = jnp.asarray(0.5 * (up - lo) * _clenshaw_curtis_weights(n))
            shp = [1] * self.ndim
            shp[d] = n + 1
            result = result * w.reshape(shp)
        return jnp.broadcast_to(result, tuple(n + 1 for n in self.shape))
