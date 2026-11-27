"""Fixed-capacity cell lists and neighbour lists in periodic or bounded boxes (P09-C02).

Discretization: the box ``[lower, upper]`` is split into ``n_a = floor((upper_a - lower_a) / rc)`` cells
per axis of width ``w_a = (upper_a - lower_a) / n_a >= rc``; a particle at ``x`` lies in cell
``floor((x_a - lower_a) / w_a)`` (wrapped on periodic axes, clamped on bounded ones, so a position on a
cell boundary belongs to the upper cell and ``x = upper`` to the last cell). Cells are flattened in
row-major order. A stable ``argsort`` by cell id and an exclusive cumulative count fill the
``(n_cells, max_per_cell)`` slot table. Each particle scans the ``3^ndim`` stencil of cells around its
own, keeps candidates ``j != i`` with ``r_ij^2 < rc^2`` and returns them in ascending id order, padded
with the sentinel ``cap``. Pair vectors use the minimum image ``x_ij = d - L round(d / L)`` on periodic
axes.

Design order: not applicable (exact integer search; the result equals the ``O(cap^2)`` brute-force
search, which evaluates the identical ``pair_vectors`` and ``r^2 < rc^2`` expression).

AD modes: the integer outputs carry no tangent and are not differentiated. ``pair_vectors`` and
``wrap_positions`` are piecewise affine and differentiable (forward and reverse) away from the
image-switch points; consumers differentiate through ``pair_vectors`` of gathered positions.
Everything is ``jit``- and ``vmap``-safe with static shapes.

Invariants: the neighbour relation is symmetric; inactive slots have empty rows and appear in no row;
rows are strictly increasing; the lists are invariant under shifts by whole periods.

Limitations: capacities ``max_per_cell`` and ``max_neighbours`` are static; particles beyond them are
dropped and the sticky ``overflow`` flag is set, to be checked outside ``jit`` by ``check_overflow``.
A periodic axis needs at least three cells (``L >= 3 rc``) so the stencil holds no duplicate cell.
Active positions outside a bounded box are an ``eqx.error_if`` runtime error. Memory is
``O(cap 3^ndim max_per_cell)`` per neighbour build. ``ndim`` is 1 to 3.

References
----------
- Verlet, L. (1967). Computer "experiments" on classical fluids. I. Thermodynamical properties of
  Lennard-Jones molecules. Phys. Rev. 159, 98-103. doi:10.1103/PhysRev.159.98
- Allen, M. P. and Tildesley, D. J. (2017). Computer Simulation of Liquids, 2nd ed. Oxford University
  Press, section 5.3 (cell structures and linked lists). doi:10.1093/oso/9780198803195.001.0001
"""

import itertools

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int

from cfdlab.particles.container import ParticleContainer

__all__ = [
    "CellList",
    "CellListSpec",
    "NeighbourList",
    "brute_force_neighbours",
    "build_cell_list",
    "check_overflow",
    "neighbour_list",
    "pair_vectors",
    "wrap_positions",
]


def _floats(t: tuple[float | int, ...]) -> tuple[float, ...]:
    return tuple(float(v) for v in t)


def _bools(t: tuple[bool, ...]) -> tuple[bool, ...]:
    return tuple(bool(v) for v in t)


class CellListSpec(eqx.Module):
    """Plain, final. Static description of the box, cutoff and capacities of a cell list.

    Parameters
    ----------
    lower, upper : tuple of float
        Box corners, one entry per axis, ``upper > lower``.
    periodic : tuple of bool
        Periodicity per axis.
    cutoff : float
        Neighbour cutoff ``rc > 0``; pairs with ``r^2 < rc^2`` are neighbours.
    max_per_cell : int
        Slot capacity of one cell, at least 1.
    max_neighbours : int
        Neighbour slots ``k`` per particle, at least 1.
    ndim : int
        Spatial dimension, 1 to 3.

    Raises
    ------
    ValueError
        If ``ndim`` is outside 1..3, a tuple length differs from ``ndim``, ``cutoff <= 0``,
        ``max_per_cell < 1``, ``max_neighbours < 1``, ``upper <= lower`` on an axis, or a periodic
        axis is shorter than ``3 cutoff``.

    Examples
    --------
    >>> CellListSpec((0.0, 0.0), (1.0, 1.0), (True, False), 0.25, 8, 16, 2).n_cells()
    (4, 4)
    """

    lower: tuple[float | int, ...] = eqx.field(static=True, converter=_floats)
    upper: tuple[float | int, ...] = eqx.field(static=True, converter=_floats)
    periodic: tuple[bool, ...] = eqx.field(static=True, converter=_bools)
    cutoff: float | int = eqx.field(static=True, converter=float)
    max_per_cell: int = eqx.field(static=True)
    max_neighbours: int = eqx.field(static=True)
    ndim: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the section 2.2 rules."""
        if not 1 <= self.ndim <= 3:
            raise ValueError(f"ndim must be 1, 2 or 3, got {self.ndim}")
        lens = (len(self.lower), len(self.upper), len(self.periodic))
        if any(n != self.ndim for n in lens):
            raise ValueError(f"len(lower), len(upper), len(periodic) must equal ndim={self.ndim}, got {lens}")
        if not self.cutoff > 0:
            raise ValueError(f"cutoff must be > 0, got {self.cutoff}")
        if self.max_per_cell < 1:
            raise ValueError(f"max_per_cell must be >= 1, got {self.max_per_cell}")
        if self.max_neighbours < 1:
            raise ValueError(f"max_neighbours must be >= 1, got {self.max_neighbours}")
        for a, (lo, up, per) in enumerate(zip(self.lower, self.upper, self.periodic, strict=True)):
            if not up > lo:
                raise ValueError(f"upper must exceed lower on axis {a}, got lower={lo}, upper={up}")
            if per and up - lo < 3 * self.cutoff:
                raise ValueError(f"periodic axis {a} of length {up - lo} is shorter than 3 cutoff = {3 * self.cutoff}")

    def n_cells(self) -> tuple[int, ...]:
        """Return the cell counts ``floor((upper - lower) / cutoff)`` per axis (at least 1).

        Returns
        -------
        tuple of int
            Cells per axis; at least 3 on periodic axes by the construction rule.
        """
        return tuple(
            max(1, int(np.floor((up - lo) / self.cutoff))) for lo, up in zip(self.lower, self.upper, strict=True)
        )


class CellList(eqx.Module):
    """Plain, final. Particle ids binned into the cells of a ``CellListSpec``.

    Parameters
    ----------
    cell_of : Array of shape ``(cap,)``, int
        Flat (row-major) cell index of each slot; ``-1`` for inactive slots.
    slots : Array of shape ``(n_cells, max_per_cell)``, int
        Particle ids per cell in ascending order, padded with ``cap``.
    counts : Array of shape ``(n_cells,)``, int
        Number of active particles in each cell (including any that did not fit).
    overflow : Array of shape ``()``, bool
        True if some cell held more than ``max_per_cell`` particles.
    """

    cell_of: Int[Array, " cap"]
    slots: Int[Array, "n_cells max_per_cell"]
    counts: Int[Array, " n_cells"]
    overflow: Bool[Array, ""]


class NeighbourList(eqx.Module):
    """Plain, final. Fixed-width neighbour rows, ascending ids, padded with the sentinel ``cap``.

    Parameters
    ----------
    idx : Array of shape ``(cap, k)``, int
        Neighbour ids; padding entries equal ``cap`` (gather from positions with an appended row).
    mask : Array of shape ``(cap, k)``, bool
        True on real neighbour entries.
    overflow : Array of shape ``()``, bool
        True on cell overflow or when a particle had more than ``max_neighbours`` neighbours.
    """

    idx: Int[Array, "cap k"]
    mask: Bool[Array, "cap k"]
    overflow: Bool[Array, ""]


def _box(spec: CellListSpec, dtype: jnp.dtype) -> tuple[Array, Array, Array]:
    lo = jnp.asarray(spec.lower, dtype)
    length = jnp.asarray(spec.upper, dtype) - lo
    return lo, length, jnp.asarray(spec.periodic, bool)


def wrap_positions(x: Float[Array, "cap ndim"], spec: CellListSpec) -> Float[Array, "cap ndim"]:
    """Map positions into the box on periodic axes; bounded axes are returned unchanged.

    Parameters
    ----------
    x : Array of shape ``(cap, ndim)``
        Positions, possibly unwrapped.
    spec : CellListSpec
        Box description.

    Returns
    -------
    Array of shape ``(cap, ndim)``
        Same dtype as ``x``.

    Notes
    -----
    On a periodic axis of length ``L``: ``x <- x - L floor((x - lower) / L)``.
    """
    lo, length, per = _box(spec, x.dtype)
    return jnp.where(per, x - length * jnp.floor((x - lo) / length), x)


def pair_vectors(
    xi: Float[Array, "... ndim"], xj: Float[Array, "... ndim"], spec: CellListSpec
) -> Float[Array, "... ndim"]:
    """Return ``x_ij = x_i - x_j`` with the minimum image on periodic axes.

    Parameters
    ----------
    xi, xj : Array of shape ``(..., ndim)``
        Positions; broadcast against each other.
    spec : CellListSpec
        Box description.

    Returns
    -------
    Array of shape ``(..., ndim)``
        Pair vectors, dtype of the inputs.

    Notes
    -----
    With ``d = x_i - x_j``: ``x_ij = d - L round(d / L)`` on a periodic axis of length ``L``, ``d``
    on a bounded axis.
    """
    d = xi - xj
    _, length, per = _box(spec, d.dtype)
    return jnp.where(per, d - length * jnp.round(d / length), d)


def _prepare(c: ParticleContainer, spec: CellListSpec) -> Float[Array, "cap ndim"]:
    """Wrap positions and raise (eqx.error_if) if an active particle is outside a bounded box."""
    if c.ndim != spec.ndim:
        raise ValueError(f"container ndim={c.ndim} differs from spec ndim={spec.ndim}")
    x = wrap_positions(c.positions, spec)
    lo = jnp.asarray(spec.lower, x.dtype)
    up = jnp.asarray(spec.upper, x.dtype)
    per = jnp.asarray(spec.periodic, bool)
    outside = jnp.logical_and(jnp.logical_not(per), jnp.logical_or(x < lo, x > up))
    bad = jnp.any(jnp.logical_and(c.active, jnp.any(outside, axis=-1)))
    return eqx.error_if(x, bad, "an active particle lies outside the bounded box")


def _cell_coords(x: Float[Array, "cap ndim"], spec: CellListSpec) -> Int[Array, "cap ndim"]:
    """Per-axis cell indices: floor((x - lower) / w), wrapped (periodic) or clamped (bounded)."""
    n = jnp.asarray(spec.n_cells(), jnp.int32)
    lo, length, per = _box(spec, x.dtype)
    s = jnp.floor((x - lo) / (length / n.astype(x.dtype))).astype(jnp.int32)
    clamped = jnp.where(s < 0, 0, jnp.where(s > n - 1, n - 1, s))
    return jnp.where(per, jnp.mod(s, n), clamped)


def _strides(spec: CellListSpec) -> Int[Array, " ndim"]:
    n = spec.n_cells()
    return jnp.asarray([int(np.prod(n[a + 1 :])) for a in range(spec.ndim)], jnp.int32)


def _bin(x: Float[Array, "cap ndim"], active: Bool[Array, " cap"], spec: CellListSpec) -> CellList:
    cap = x.shape[0]
    nc = int(np.prod(spec.n_cells()))
    mpc = spec.max_per_cell
    flat = jnp.sum(_cell_coords(x, spec) * _strides(spec), axis=-1)
    key = jnp.where(active, flat, nc)
    order = jnp.argsort(key, stable=True).astype(jnp.int32)
    counts = jnp.zeros((nc,), jnp.int32).at[flat].add(active.astype(jnp.int32))
    starts = jnp.cumsum(counts) - counts
    sk = key[order]
    rank = jnp.arange(cap, dtype=jnp.int32) - starts[jnp.where(sk < nc, sk, 0)]
    fits = jnp.logical_and(sk < nc, rank < mpc)
    row = jnp.where(fits, sk, nc)  # out of range: dropped
    col = jnp.where(fits, rank, mpc)
    slots = jnp.full((nc, mpc), cap, jnp.int32).at[row, col].set(order, mode="drop")
    return CellList(
        cell_of=jnp.where(active, flat, -1),
        slots=slots,
        counts=counts,
        overflow=jnp.any(counts > mpc),
    )


def build_cell_list(c: ParticleContainer, spec: CellListSpec) -> CellList:
    """Bin the active particles of ``c`` into the cells of ``spec``.

    Parameters
    ----------
    c : ParticleContainer
        Particles; positions may be unwrapped on periodic axes.
    spec : CellListSpec
        Box, cutoff and capacities.

    Returns
    -------
    CellList
        Cell index per slot, ascending slot table per cell, counts and the overflow flag.

    Raises
    ------
    ValueError
        If ``c.ndim != spec.ndim``.
    EquinoxRuntimeError
        If an active particle lies outside a bounded axis of the box.

    Notes
    -----
    Cell of ``x``: ``floor((x_a - lower_a) / w_a)`` with ``w_a = (upper_a - lower_a) / n_a``, flattened
    row-major. A stable ``argsort`` by cell id gives ascending ids per cell; the rank of sorted entry
    ``p`` in its cell is ``p - start(cell)`` with ``start`` the exclusive cumulative count.
    """
    return _bin(_prepare(c, spec), c.active, spec)


def _pack(
    keep: Bool[Array, "cap w"], cand: Int[Array, "cap w"], spec: CellListSpec
) -> tuple[Int[Array, "cap k"], Bool[Array, "cap k"], Bool[Array, ""]]:
    """Pack kept candidate ids into k ascending slots (sorted ids: the rank is the position)."""
    cap, width = cand.shape
    k = spec.max_neighbours
    ids = jnp.sort(jnp.where(keep, cand, cap), axis=1)
    if width < k:
        ids = jnp.pad(ids, ((0, 0), (0, k - width)), constant_values=cap)
    idx = ids[:, :k]
    over = jnp.any(jnp.sum(keep, axis=1) > k)
    return idx, idx < cap, over


def _candidates_keep(
    x: Float[Array, "cap ndim"], active: Bool[Array, " cap"], cand: Int[Array, "cap w"], spec: CellListSpec
) -> Bool[Array, "cap w"]:
    """Apply the shared neighbour test: real candidate, j != i, r^2 < rc^2 by pair_vectors, active i."""
    cap = x.shape[0]
    xp = jnp.concatenate([x, jnp.zeros((1, x.shape[1]), x.dtype)])  # sentinel row of zeros
    d = pair_vectors(x[:, None, :], xp[cand], spec)
    r2 = jnp.sum(d * d, axis=-1)
    rc2 = jnp.asarray(spec.cutoff * spec.cutoff, x.dtype)
    i = jnp.arange(cap, dtype=jnp.int32)[:, None]
    real = jnp.logical_and(cand < cap, cand != i)
    return jnp.logical_and(jnp.logical_and(real, r2 < rc2), active[:, None])


def neighbour_list(c: ParticleContainer, spec: CellListSpec) -> NeighbourList:
    """Build the neighbour list of ``c`` from a cell list (``3^ndim`` stencil per particle).

    Parameters
    ----------
    c : ParticleContainer
        Particles; positions may be unwrapped on periodic axes.
    spec : CellListSpec
        Box, cutoff and capacities.

    Returns
    -------
    NeighbourList
        Rows of ``k = max_neighbours`` ascending neighbour ids with ``r_ij^2 < rc^2``, ``j != i``,
        both active; ``overflow`` is the cell-list flag OR a row with more than ``k`` neighbours.

    Raises
    ------
    ValueError
        If ``c.ndim != spec.ndim``.
    EquinoxRuntimeError
        If an active particle lies outside a bounded axis of the box.

    Notes
    -----
    Since ``w_a >= rc``, every neighbour of ``i`` lies in one of the ``3^ndim`` cells around the cell
    of ``i``; periodic axes wrap the stencil (``n_a >= 3`` keeps it duplicate-free), bounded axes
    skip cells outside the box. The ``3^ndim max_per_cell`` candidates are tested by the same
    expression as ``brute_force_neighbours`` and sorted, so the kept ids come first in ascending
    order and the first ``k`` entries are the packed row.
    """
    x = _prepare(c, spec)
    cap = x.shape[0]
    cl = _bin(x, c.active, spec)
    n = jnp.asarray(spec.n_cells(), jnp.int32)
    per = jnp.asarray(spec.periodic, bool)
    offsets = jnp.asarray(list(itertools.product((-1, 0, 1), repeat=spec.ndim)), jnp.int32)
    nb = _cell_coords(x, spec)[:, None, :] + offsets[None, :, :]
    valid = jnp.all(jnp.logical_or(per, jnp.logical_and(nb >= 0, nb < n)), axis=-1)
    flat = jnp.sum(jnp.where(per, jnp.mod(nb, n), nb) * _strides(spec), axis=-1)
    flat = jnp.where(valid, flat, 0)
    cand = jnp.where(valid[:, :, None], cl.slots[flat], cap).reshape(cap, -1)
    idx, mask, over = _pack(_candidates_keep(x, c.active, cand, spec), cand, spec)
    return NeighbourList(idx=idx, mask=mask, overflow=jnp.logical_or(cl.overflow, over))


def brute_force_neighbours(c: ParticleContainer, spec: CellListSpec) -> NeighbourList:
    """Search neighbours by the reference ``O(cap^2)`` loop with the same pair test as ``neighbour_list``.

    Parameters
    ----------
    c : ParticleContainer
        Particles; positions may be unwrapped on periodic axes.
    spec : CellListSpec
        Box, cutoff and ``max_neighbours`` (``max_per_cell`` is unused).

    Returns
    -------
    NeighbourList
        Same layout as ``neighbour_list``; ``overflow`` flags a row with more than ``k`` neighbours.

    Raises
    ------
    ValueError
        If ``c.ndim != spec.ndim``.
    EquinoxRuntimeError
        If an active particle lies outside a bounded axis of the box.
    """
    x = _prepare(c, spec)
    cap = x.shape[0]
    j = jnp.where(c.active, jnp.arange(cap, dtype=jnp.int32), cap)
    cand = jnp.broadcast_to(j[None, :], (cap, cap))
    idx, mask, over = _pack(_candidates_keep(x, c.active, cand, spec), cand, spec)
    return NeighbourList(idx=idx, mask=mask, overflow=over)


def check_overflow(nl: NeighbourList | CellList) -> None:
    """Raise if a neighbour or cell list overflowed; call outside ``jit``.

    Parameters
    ----------
    nl : NeighbourList or CellList
        List with concrete (non-traced) leaves.

    Raises
    ------
    RuntimeError
        If ``nl.overflow`` is set; the message names the exceeded capacity.
    """
    if not bool(nl.overflow):
        return
    if isinstance(nl, CellList):
        raise RuntimeError(f"cell list overflow: a cell held more than max_per_cell={nl.slots.shape[1]} particles")
    raise RuntimeError(
        f"neighbour list overflow: a particle had more than max_neighbours={nl.idx.shape[1]} neighbours "
        "within the cutoff, or a cell held more than max_per_cell particles"
    )
