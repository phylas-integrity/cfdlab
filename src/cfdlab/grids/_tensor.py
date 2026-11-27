"""Private tensor-product helpers shared by the cfdlab grids.

Discretization: a logically rectangular grid is the Cartesian product of one-dimensional node
sets. Cell centers, nodes and face points are tensor products of the 1D node arrays (length
``n_d + 1``) and 1D center arrays (length ``n_d``); the measures are tensor products of 1D
weights (cell widths, dual widths or unity).

Design order: not applicable (geometry only; values are exact up to round-off).

AD modes: node and center arrays are ordinary arrays, so ``jax.jvp`` and ``jax.vjp`` through
them work; the location and periodicity arguments are static Python values.

Invariants: cell measures sum to the domain volume; node (dual) measures sum to the domain
volume; the face family ``face{d}`` has measure equal to the product of cell widths along
``e != d`` (face area), so its sum is ``(n_d + 1) V / L_d`` on wall axes and ``n_d V / L_d`` on
periodic axes for uniform spacing.

Limitations: private API without stability guarantees; the Chebyshev node measure
(Clenshaw-Curtis weights) is supplied by ``grids/chebyshev.py``, not by this module; periodic
axes drop the duplicated last node, so node and face points on such axes number ``n_d``.
"""

import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.core.interfaces import Location

__all__ = ["check_location", "tensor_coordinates", "tensor_measure"]


def check_location(location: Location, ndim: int) -> int | None:
    """Validate a staggering location for a grid of dimension ``ndim``.

    Parameters
    ----------
    location : Location
        One of ``"cell"``, ``"node"`` or ``"face{d}"`` with ``d < ndim``.
    ndim : int
        Spatial dimension of the grid.

    Returns
    -------
    int or None
        The face normal axis ``d`` for ``"face{d}"``, otherwise ``None``.

    Raises
    ------
    ValueError
        If the location is not supported on a grid of dimension ``ndim`` (for example
        ``"particle"``, ``"dof"`` or ``"face2"`` in 2D).
    """
    if location in ("cell", "node"):
        return None
    if location in ("face0", "face1", "face2"):
        d = int(location[-1])
        if d < ndim:
            return d
    raise ValueError(f"location {location!r} is not supported on a grid with ndim={ndim}")


def _on_nodes(location: Location, face: int | None, d: int) -> bool:
    """Return whether axis ``d`` carries node points at ``location``."""
    return location == "node" or face == d


def tensor_coordinates(
    nodes_1d: tuple[Float[Array, " _"], ...],
    centers_1d: tuple[Float[Array, " _"], ...],
    location: Location,
    periodic: tuple[bool, ...],
) -> Float[Array, "*pts ndim"]:
    """Return the tensor-product coordinates of the points at ``location``.

    Parameters
    ----------
    nodes_1d : tuple of arrays
        Node coordinates per axis, each of length ``n_d + 1``.
    centers_1d : tuple of arrays
        Cell-center coordinates per axis, each of length ``n_d``.
    location : Location
        ``"cell"``, ``"node"`` or ``"face{d}"``.
    periodic : tuple of bool
        Per axis, whether the node set drops its duplicated last point.

    Returns
    -------
    Array of shape ``(*pts, ndim)``
        Coordinates; ``"face{d}"`` uses nodes along ``d`` and centers along the other axes.

    Raises
    ------
    ValueError
        If the location is unsupported or the tuple lengths disagree.

    Notes
    -----
    With ``x^d_i`` the 1D points, the point ``(i_0, ..., i_{D-1})`` has coordinate
    ``(x^0_{i_0}, ..., x^{D-1}_{i_{D-1}})``.
    """
    ndim = len(nodes_1d)
    if len(centers_1d) != ndim or len(periodic) != ndim:
        raise ValueError(
            f"nodes_1d, centers_1d and periodic must have equal length, got {ndim}, {len(centers_1d)}, {len(periodic)}"
        )
    face = check_location(location, ndim)
    axes: list[Float[Array, " m"]] = []
    for d in range(ndim):
        if _on_nodes(location, face, d):
            axes.append(nodes_1d[d][:-1] if periodic[d] else nodes_1d[d])
        else:
            axes.append(centers_1d[d])
    return jnp.stack(jnp.meshgrid(*axes, indexing="ij"), axis=-1)


def _weights(nodes: Float[Array, " n1"], kind: str, periodic: bool) -> Float[Array, " m"]:
    """Return the 1D weights of ``kind`` in ``"width"``, ``"dual"`` or ``"unit"``."""
    width = jnp.diff(nodes)
    if kind == "width":
        return width
    if kind == "unit":
        return jnp.ones(width.shape[0] if periodic else width.shape[0] + 1, dtype=width.dtype)
    if periodic:
        return 0.5 * (width + jnp.roll(width, 1))
    inner = 0.5 * (width[:-1] + width[1:])
    return jnp.concatenate([0.5 * width[:1], inner, 0.5 * width[-1:]])


def tensor_measure(
    nodes_1d: tuple[Float[Array, " _"], ...], location: Location, periodic: tuple[bool, ...]
) -> Float[Array, "*pts"]:
    """Return the tensor-product measure at ``location``.

    Parameters
    ----------
    nodes_1d : tuple of arrays
        Node coordinates per axis, each of length ``n_d + 1``.
    location : Location
        ``"cell"`` (cell volumes), ``"node"`` (dual volumes) or ``"face{d}"`` (face areas).
    periodic : tuple of bool
        Per axis, whether the node set drops its duplicated last point.

    Returns
    -------
    Array of shape ``(*pts,)``
        Measures; all positive and, for ``"cell"`` and ``"node"``, summing to the domain volume.

    Raises
    ------
    ValueError
        If the location is unsupported or the tuple lengths disagree.

    Notes
    -----
    With cell widths ``h_i = x_{i+1} - x_i``, the dual width is ``(h_{i-1} + h_i) / 2`` in the
    interior and ``h / 2`` at wall ends (cyclic on periodic axes). The area of ``face{d}``
    is the product of cell widths over ``e != d``.
    """
    ndim = len(nodes_1d)
    if len(periodic) != ndim:
        raise ValueError(f"nodes_1d and periodic must have equal length, got {ndim}, {len(periodic)}")
    face = check_location(location, ndim)
    result = jnp.ones((1,) * ndim, dtype=nodes_1d[0].dtype)
    for d in range(ndim):
        if location == "cell":
            kind = "width"
        elif location == "node":
            kind = "dual"
        else:
            kind = "unit" if face == d else "width"
        w = _weights(nodes_1d[d], kind, periodic[d])
        shape = [1] * ndim
        shape[d] = w.shape[0]
        result = result * w.reshape(shape)
    pts = tuple(nodes_1d[d].shape[0] - 1 + int(_on_nodes(location, face, d) and not periodic[d]) for d in range(ndim))
    return jnp.broadcast_to(result, pts)
