"""Spectral element mesh: a box of line (1D) or quadrilateral (2D) elements with GLL points of order p.

Discretization
    The box ``prod_d [lower_d, upper_d]`` is split into ``E_d`` equal elements per axis of widths
    ``h_d = (upper_d - lower_d) / E_d``. Each element carries the tensor product of the ``p + 1``
    Gauss-Lobatto-Legendre (GLL) points of ``cfdlab.sem.gll``, mapped affinely
    ``x = lower + h (e + (xi + 1) / 2)``. Points on shared element faces are one global degree of
    freedom (C0 continuity). Global dofs form the tensor grid of ``E_d p + 1`` points per axis,
    numbered in C order (axis 0 slowest); elements are numbered in C order; the local points of an
    element are numbered in C order of their GLL indices, so ``cells[e]`` is the gather map from
    global dofs to the ``(p + 1)^d`` local points of element ``e``.
Design order
    Not applicable (geometry and quadrature only). The assembled diagonal GLL mass integrates
    polynomials of degree ``2p - 1`` per axis on every element exactly.
AD modes
    Not claimed: nodes, connectivity and weights are setup-time NumPy constants of the static
    configuration (forward-only). Functionals of fields such as ``sum(measure * f)`` are linear in
    ``f`` and differentiate with ``jax``; transforms over the mesh use ``eqx.filter_jit``.
Invariants
    Every global dof belongs to at least one element; the measure is positive and sums to the box
    volume; element-face dofs are shared exactly (one index); boundary dofs are those with a global
    tensor index ``0`` or ``E_d p`` on some axis.
Limitations
    Uniform, axis-aligned boxes in one or two dimensions only (no curved or deformed elements).

References
----------
- A. T. Patera, J. Comput. Phys. 54, 468-488, 1984, doi:10.1016/0021-9991(84)90128-1.
- M. O. Deville, P. F. Fischer, E. H. Mund, High-Order Methods for Incompressible Fluid Flow,
  Cambridge University Press, 2002, doi:10.1017/CBO9780511546792.
- G. E. Karniadakis, S. J. Sherwin, Spectral/hp Element Methods for Computational Fluid Dynamics,
  2nd ed., Oxford University Press, 2005, doi:10.1093/acprof:oso/9780198528692.001.0001.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int

from cfdlab.core.interfaces import AbstractMesh, Location
from cfdlab.sem.gll import gll_nodes_weights

__all__ = ["SEMMesh"]


def _axis_coordinates(n_el: int, p: int, lower: float, upper: float, xi: np.ndarray) -> np.ndarray:
    """Global 1D dof coordinates ``lower + L (e + (xi_i + 1) / 2) / E`` at index ``e p + i``, exact ends."""
    t = (np.arange(n_el)[:, None] + 0.5 * (xi[None, :] + 1.0)) / n_el
    x = np.empty(n_el * p + 1)
    x[(np.arange(n_el)[:, None] * p + np.arange(p + 1)[None, :]).ravel()] = (lower + (upper - lower) * t).ravel()
    x[0], x[-1] = lower, upper
    return x


def _gll_np(p: int) -> tuple[np.ndarray, np.ndarray]:
    """GLL nodes and weights as float64 NumPy constants, also when called under a JAX trace."""
    with jax.ensure_compile_time_eval():
        x, w = gll_nodes_weights(p)
        return np.asarray(x, dtype=np.float64), np.asarray(w, dtype=np.float64)


def _axis_gather(n_el: int, p: int) -> np.ndarray:
    """Global 1D index ``e p + i`` of local point ``i`` of element ``e``, shape ``(E, p + 1)``."""
    return np.arange(n_el)[:, None] * p + np.arange(p + 1)[None, :]


class SEMMesh(AbstractMesh):
    """Final. Box of ``E_0 (x) ... (x) E_{d-1}`` spectral elements of order ``p``, ``d`` in {1, 2}.

    Parameters
    ----------
    elements : tuple of int
        Element counts ``E_d >= 1`` per axis; ``len(elements)`` is ``ndim`` (1 or 2).
    order : int
        GLL polynomial order ``p >= 1``.
    lower, upper : tuple of float
        Box bounds, ``upper_d > lower_d``.

    Attributes
    ----------
    nodes : Array of shape ``(n_nodes, ndim)``
        Global dof coordinates, ``n_nodes = prod_d (E_d p + 1)``.
    cells : Array of shape ``(n_cells, (p + 1)^ndim)``
        Global dof index of every local GLL point of every element.

    Raises
    ------
    ValueError
        If ``ndim`` is not 1 or 2, the bound lengths differ from ``ndim``, some ``E_d < 1``,
        ``order < 1`` or some ``upper_d <= lower_d``.

    Notes
    -----
    In 2D the global index of tensor dof ``(I, J)`` is ``I (E_1 p + 1) + J`` and local point
    ``(i, j)`` of element ``(e_0, e_1)`` (row ``e_0 E_1 + e_1`` of ``cells``, column
    ``i (p + 1) + j``) is dof ``(e_0 p + i, e_1 p + j)``. The ``"dof"`` measure is the assembled
    diagonal mass ``M_I = sum_{e, i -> I} prod_d (h_d / 2) w_{i_d}`` (Deville, Fischer and Mund 2002,
    section 4.1).

    References
    ----------
    - A. T. Patera, J. Comput. Phys. 54, 1984, doi:10.1016/0021-9991(84)90128-1.

    Examples
    --------
    >>> mesh = SEMMesh(elements=(2,), order=2, lower=(0.0,), upper=(2.0,))
    >>> [float(v) for v in mesh.nodes[:, 0]]
    [0.0, 0.5, 1.0, 1.5, 2.0]
    >>> mesh.cells.tolist()
    [[0, 1, 2], [2, 3, 4]]
    """

    nodes: Float[Array, "n_nodes ndim"]
    cells: Int[Array, "n_cells n_vert"]
    ndim: int = eqx.field(static=True)
    elements: tuple[int, ...] = eqx.field(static=True)
    order: int = eqx.field(static=True)
    lower: tuple[float, ...] = eqx.field(static=True)
    upper: tuple[float, ...] = eqx.field(static=True)

    def __init__(
        self, elements: tuple[int, ...], order: int, lower: tuple[float | int, ...], upper: tuple[float | int, ...]
    ) -> None:
        self.elements = tuple(int(e) for e in elements)
        self.order = int(order)
        self.lower = tuple(float(x) for x in lower)
        self.upper = tuple(float(x) for x in upper)
        self.ndim = len(self.elements)
        _validate(self.elements, self.order, self.lower, self.upper)
        p = self.order
        xi = _gll_np(p)[0]
        axes = [
            _axis_coordinates(e, p, lo, up, xi) for e, lo, up in zip(self.elements, self.lower, self.upper, strict=True)
        ]
        self.nodes = jnp.asarray(np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, self.ndim))
        self.cells = jnp.asarray(_gather(self.elements, p))

    def _dof_shape(self) -> tuple[int, ...]:
        return tuple(e * self.order + 1 for e in self.elements)

    def _check_dof(self, location: Location) -> None:
        if location != "dof":
            raise ValueError(f"SEMMesh holds 'dof' points only, got location {location!r}")

    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]:
        """Return the global dof coordinates.

        Parameters
        ----------
        location : Location
            Must be ``"dof"``.

        Returns
        -------
        Array of shape ``(n_nodes, ndim)``
            Equal to ``nodes``.

        Raises
        ------
        ValueError
            If ``location`` is not ``"dof"``.
        """
        self._check_dof(location)
        return self.nodes

    def measure(self, location: Location) -> Float[Array, "*pts"]:
        """Return the assembled diagonal GLL mass at the global dofs.

        Parameters
        ----------
        location : Location
            Must be ``"dof"``.

        Returns
        -------
        Array of shape ``(n_nodes,)``
            Positive weights ``M_I`` in the dtype of ``nodes``; they sum to the box volume.

        Raises
        ------
        ValueError
            If ``location`` is not ``"dof"``.
        """
        self._check_dof(location)
        p = self.order
        w = _gll_np(p)[1]
        axis_mass = []
        for e, lo, up in zip(self.elements, self.lower, self.upper, strict=True):
            m = np.zeros(e * p + 1)
            np.add.at(m, _axis_gather(e, p), np.broadcast_to(0.5 * (up - lo) / e * w, (e, p + 1)))
            axis_mass.append(m)
        total = axis_mass[0] if self.ndim == 1 else np.multiply.outer(axis_mass[0], axis_mass[1]).ravel()
        return jnp.asarray(total, dtype=self.nodes.dtype)

    def boundary_mask(self) -> Bool[Array, " n_nodes"]:
        """Return the mask of dofs on the boundary of the box.

        Returns
        -------
        Bool array of shape ``(n_nodes,)``
            True where some global tensor index is ``0`` or ``E_d p``.
        """
        shape = self._dof_shape()
        idx = np.indices(shape).reshape(self.ndim, -1)
        on = np.zeros(idx.shape[1], dtype=bool)
        for d, n in enumerate(shape):
            on |= (idx[d] == 0) | (idx[d] == n - 1)
        return jnp.asarray(on)


def _validate(elements: tuple[int, ...], order: int, lower: tuple[float, ...], upper: tuple[float, ...]) -> None:
    ndim = len(elements)
    if ndim not in (1, 2):
        raise ValueError(f"ndim must be 1 or 2, got elements={elements}")
    if len(lower) != ndim:
        raise ValueError(f"lower={lower} must have length ndim={ndim}")
    if len(upper) != ndim:
        raise ValueError(f"upper={upper} must have length ndim={ndim}")
    if any(e < 1 for e in elements):
        raise ValueError(f"every element count must be >= 1, got elements={elements}")
    if order < 1:
        raise ValueError(f"order={order} must be >= 1")
    if not all(math.isfinite(x) for x in (*lower, *upper)) or any(
        up <= lo for lo, up in zip(lower, upper, strict=True)
    ):
        raise ValueError(f"upper must exceed lower (finite) on every axis, got lower={lower}, upper={upper}")


def _gather(elements: tuple[int, ...], p: int) -> np.ndarray:
    """Global dof index of each local GLL point, shape ``(n_cells, (p + 1)^ndim)`` (C order throughout)."""
    g0 = _axis_gather(elements[0], p)
    if len(elements) == 1:
        return g0
    g1 = _axis_gather(elements[1], p)
    n1 = elements[1] * p + 1
    full = g0[:, None, :, None] * n1 + g1[None, :, None, :]  # (E0, E1, p+1, p+1)
    return full.reshape(elements[0] * elements[1], (p + 1) ** 2)
