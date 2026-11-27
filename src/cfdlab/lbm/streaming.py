"""Periodic lattice Boltzmann streaming and its index permutation.

Discretization: the streaming half of the lattice Boltzmann update in lattice units (``dx = dt = 1``),

    f_i(x + c_i, t + 1) = f*_i(x, t),

implemented per population as ``jnp.roll(f*[..., i], shift=c_i, axis=(0, ..., d - 1))``, periodic on every grid
axis. Walls and open boundaries replace the wrapped populations afterwards (``cfdlab.lbm.boundaries``). The grid
axes come first and the population axis is last (``(*grid, q)``).

Design order: exact. Streaming moves values without arithmetic, so it is bitwise reproducible in any dtype; the
second-order accuracy of the lattice Boltzmann scheme comes from the collision (Kruger et al. 2017, chapter 3).

AD modes: ``stream`` is linear (a permutation of the entries), pure ``jnp``, differentiable in forward and reverse
mode; its transpose is streaming with the opposite velocities. ``stream_index_map`` is setup-time NumPy with no AD
claim.

Invariants: streaming is a permutation of the ``prod(shape) q`` entries; ``stream_index_map(lat, shape)`` is the
image of ``stream`` on the flat label array ``arange(prod(shape) q)`` (each entry is the flat index of the source
entry), so it is a permutation of ``arange``. Per-population totals, mass and momentum are conserved exactly. The
dtype of the input is kept.

Limitations: periodic on every axis (no pull or push variants with ghost layers, no in-place AA or esoteric twist
streaming); the grid shape is static.

References
----------
- Qian, Y. H., d'Humieres, D. and Lallemand, P. (1992). Lattice BGK models for Navier-Stokes equation. Europhys.
  Lett. 17, 479-484. doi:10.1209/0295-5075/17/6/001
- Kruger, T., Kusumaatmaja, H., Kuzmin, A., Shardt, O., Silva, G. and Viggen, E. M. (2017). The Lattice Boltzmann
  Method: Principles and Practice. Springer. doi:10.1007/978-3-319-44649-3
"""

import math

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from cfdlab.lbm.lattices import Lattice

__all__ = ["stream", "stream_index_map"]

Pop = Float[Array, "*grid q"]
IntPop = Int[Array, "*grid q"]


def _check_shape(lat: Lattice, shape: tuple[int, ...], what: str) -> None:
    if len(shape) != lat.d:
        raise ValueError(f"{what}: expected {lat.d} grid axes for {lat.name}, got shape {shape}")
    if any(n < 1 for n in shape):
        raise ValueError(f"{what}: grid extents must be >= 1, got shape {shape}")


def stream(lat: Lattice, f: Pop | IntPop) -> Pop | IntPop:
    """Stream the populations one node along their velocities, periodic on every axis.

    Parameters
    ----------
    lat : Lattice
        Velocity set.
    f : Array of shape ``(*grid, q)``
        Post-collision populations ``f*`` with ``d`` grid axes; float or integer (labels).

    Returns
    -------
    Array of shape ``(*grid, q)``
        ``g`` with ``g[(x + c_i) mod shape, i] = f[x, i]``, same dtype as ``f``.

    Raises
    ------
    ValueError
        If ``f`` does not have ``d + 1`` axes or its last axis is not ``q``.

    Notes
    -----
    ``f_i(x + c_i, t + 1) = f*_i(x, t)``, one ``jnp.roll`` per population with ``shift = c_i`` on the axes
    ``0 .. d - 1``. The rest population is copied unchanged.
    """
    if f.ndim != lat.d + 1 or f.shape[-1] != lat.q:
        raise ValueError(f"f: expected shape (*grid, {lat.q}) with {lat.d} grid axes for {lat.name}, got {f.shape}")
    axes = tuple(range(lat.d))
    cols = [f[..., i] if not any(c) else jnp.roll(f[..., i], shift=c, axis=axes) for i, c in enumerate(lat.velocities)]
    return jnp.stack(cols, axis=-1)


def stream_index_map(lat: Lattice, shape: tuple[int, ...]) -> np.ndarray:
    """Source flat index of every entry after streaming: the NumPy image of ``stream`` on ``arange``.

    Parameters
    ----------
    lat : Lattice
        Velocity set.
    shape : tuple of int
        Grid shape, ``d`` entries, each ``>= 1``.

    Returns
    -------
    numpy.ndarray of int64, shape ``(*shape, q)``
        ``m[y, i]`` is the flat index ``ravel_multi_index((y - c_i) mod shape, i)`` of the entry that streams to
        ``(y, i)``.

    Raises
    ------
    ValueError
        If ``shape`` does not have ``d`` entries or an entry is below 1.

    Notes
    -----
    ``stream(lat, arange(prod(shape) q).reshape(*shape, q))`` equals this map bitwise, and ``sort(m.ravel())``
    equals ``arange``: streaming is a permutation.
    """
    _check_shape(lat, shape, "shape")
    labels = np.arange(math.prod(shape) * lat.q, dtype=np.int64).reshape(*shape, lat.q)
    axes = tuple(range(lat.d))
    out = np.empty_like(labels)
    for i, c in enumerate(lat.velocities):
        out[..., i] = np.roll(labels[..., i], shift=c, axis=axes)
    return out
