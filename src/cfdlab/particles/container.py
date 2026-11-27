"""Fixed-capacity particle container with an active mask and a sticky overflow flag.

Discretization: a particle set is ``cap`` slots, each holding a position, a velocity and a
volume; slot ``p`` is live when ``active[p]`` is true. No mesh or neighbour structure is built
here (cell lists belong to Phase 09). The particle measure used by ``Field`` inner products is
``volumes * active``, so inactive slots never contribute.

Design order: not applicable (data management only; every operation moves or masks values
exactly, with no arithmetic on them).

AD modes: ``add_particles``, ``remove_particles`` and ``compact`` are gathers, scatters and
selects on the float leaves, so ``jax.grad``, ``jax.jvp`` and ``jax.vjp`` work with respect to
``positions``, ``velocities`` and ``volumes``. The boolean leaves (``active``, ``overflow``)
carry no tangent; a container as a whole therefore needs ``eqx.filter_grad`` and
``eqx.filter_vmap``. Shapes never change, so everything is ``jit``- and ``vmap``-safe.

Invariants: ``n_active(c) <= cap``; ``add_particles`` fills free slots in ascending index order
and never touches active slots; ``compact`` is stable (active slots first, relative order kept)
and preserves ``overflow``; ``overflow`` is sticky and only set, never cleared, by the
operations here.

Limitations: capacity is fixed at construction. Overflow is recorded in a traced flag and must
be checked outside ``jit`` with ``check_overflow``; particles that did not fit are dropped.
Data in inactive slots is unspecified (kept, never zeroed) and masked through ``measure``.
``ndim`` is limited to 1..3.

Validation: the jaxtyping/beartype annotations on the fields and on ``add_particles`` are the
enforced contract under the test hook and fail first with a ``TypeCheckError``; the explicit
``ValueError`` raises are the equivalent checks for use without the hook and are covered by tests
that call the undecorated function (``inspect.unwrap``) or ``__check_init__`` on an instance built
with validation bypassed.
"""

from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from cfdlab.core.interfaces import AbstractParticles, Location

__all__ = [
    "ParticleContainer",
    "add_particles",
    "check_overflow",
    "compact",
    "empty_container",
    "n_active",
    "remove_particles",
]


class ParticleContainer(AbstractParticles):
    """Final. Fixed-capacity particle set with an active mask and an overflow flag.

    Parameters
    ----------
    positions : Array of shape ``(cap, ndim)``
        Particle positions.
    velocities : Array of shape ``(cap, ndim)``
        Particle velocities.
    volumes : Array of shape ``(cap,)``
        Particle volumes (the measure of an active particle).
    active : Array of shape ``(cap,)``, bool
        Slot occupancy.
    overflow : Array of shape ``()``, bool
        True once an ``add_particles`` call dropped particles.
    ndim : int
        Spatial dimension (static), 1 to 3.

    Raises
    ------
    ValueError
        If ``ndim`` is outside 1..3 or any leaf shape or dtype is inconsistent with ``cap``
        and ``ndim``.

    Examples
    --------
    >>> c = empty_container(4, 2, jnp.float32)
    >>> int(n_active(c))
    0
    """

    positions: Float[Array, "cap ndim"]
    velocities: Float[Array, "cap ndim"]
    volumes: Float[Array, " cap"]
    active: Bool[Array, " cap"]
    overflow: Bool[Array, ""]
    ndim: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate ndim, capacity consistency and dtypes."""
        if not 1 <= self.ndim <= 3:
            raise ValueError(f"ndim must be 1, 2 or 3, got {self.ndim}")
        if self.positions.ndim != 2 or self.positions.shape[1] != self.ndim:
            raise ValueError(f"positions must have shape (cap, {self.ndim}), got {self.positions.shape}")
        cap = self.positions.shape[0]
        if self.velocities.shape != (cap, self.ndim):
            raise ValueError(f"velocities must have shape {(cap, self.ndim)}, got {self.velocities.shape}")
        if self.volumes.shape != (cap,):
            raise ValueError(f"volumes must have shape {(cap,)}, got {self.volumes.shape}")
        if self.active.shape != (cap,) or self.active.dtype != jnp.bool_:
            raise ValueError(f"active must be bool of shape {(cap,)}, got {self.active.dtype} {self.active.shape}")
        if self.overflow.shape != () or self.overflow.dtype != jnp.bool_:
            raise ValueError(f"overflow must be a bool scalar, got {self.overflow.dtype} {self.overflow.shape}")

    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]:
        """Return the particle positions.

        Parameters
        ----------
        location : Location
            Must be ``"particle"``.

        Returns
        -------
        Array of shape ``(cap, ndim)``
            Positions of every slot, active or not.

        Raises
        ------
        ValueError
            If ``location`` is not ``"particle"``.
        """
        if location != "particle":
            raise ValueError(f"ParticleContainer supports only location 'particle', got {location!r}")
        return self.positions

    def measure(self, location: Location) -> Float[Array, "*pts"]:
        """Return the particle volumes masked by ``active``.

        Parameters
        ----------
        location : Location
            Must be ``"particle"``.

        Returns
        -------
        Array of shape ``(cap,)``
            ``volumes * active``; zero in inactive slots.

        Raises
        ------
        ValueError
            If ``location`` is not ``"particle"``.
        """
        if location != "particle":
            raise ValueError(f"ParticleContainer supports only location 'particle', got {location!r}")
        return jnp.where(self.active, self.volumes, jnp.zeros_like(self.volumes))


def empty_container(cap: int, ndim: int, dtype: Any) -> ParticleContainer:
    """Create a container with no active particles.

    Parameters
    ----------
    cap : int
        Number of slots, at least 1.
    ndim : int
        Spatial dimension, 1 to 3.
    dtype : dtype-like
        Floating dtype of positions, velocities and volumes.

    Returns
    -------
    ParticleContainer
        All-zero data, ``active`` all false, ``overflow`` false.

    Raises
    ------
    ValueError
        If ``cap < 1``, ``ndim`` is outside 1..3 or ``dtype`` is not a floating dtype.
    """
    if cap < 1:
        raise ValueError(f"cap must be >= 1, got {cap}")
    if not 1 <= ndim <= 3:
        raise ValueError(f"ndim must be 1, 2 or 3, got {ndim}")
    dt = jnp.dtype(dtype)
    if not jnp.issubdtype(dt, jnp.floating):
        raise ValueError(f"dtype must be floating, got {dt}")
    return ParticleContainer(
        positions=jnp.zeros((cap, ndim), dt),
        velocities=jnp.zeros((cap, ndim), dt),
        volumes=jnp.zeros((cap,), dt),
        active=jnp.zeros((cap,), jnp.bool_),
        overflow=jnp.zeros((), jnp.bool_),
        ndim=ndim,
    )


def add_particles(
    c: ParticleContainer,
    positions: Float[Array, "m ndim"],
    velocities: Float[Array, "m ndim"],
    volumes: Float[Array, " m"],
    mask: Bool[Array, " m"],
) -> ParticleContainer:
    """Insert the masked particles into the first free slots, dropping any that do not fit.

    Parameters
    ----------
    c : ParticleContainer
        Target container.
    positions, velocities : Array of shape ``(m, ndim)``
        Candidate particles; cast to the container dtype.
    volumes : Array of shape ``(m,)``
        Candidate volumes.
    mask : Array of shape ``(m,)``, bool
        Which candidates to insert.

    Returns
    -------
    ParticleContainer
        Same shapes as ``c``. The ``k``-th selected candidate (in index order) goes to the
        ``k``-th free slot (in index order); candidates beyond the free count are dropped and
        ``overflow`` is set.

    Raises
    ------
    ValueError
        If the candidate shapes disagree with ``c.ndim`` or with each other.

    Notes
    -----
    With ``r_i = sum_{j<=i} mask_j - 1`` the rank of candidate ``i`` and ``s_k`` the ``k``-th
    free slot, candidate ``i`` lands in ``s_{r_i}`` if ``r_i < n_free``; the free-slot list is
    built by ``jnp.nonzero`` with static size ``cap``, so no shape depends on data.
    """
    m = positions.shape[0]
    if positions.shape != (m, c.ndim) or velocities.shape != (m, c.ndim) or volumes.shape != (m,):
        raise ValueError(
            f"candidates need shapes ({m}, {c.ndim}), ({m}, {c.ndim}), ({m},); "
            f"got {positions.shape}, {velocities.shape}, {volumes.shape}"
        )
    if mask.shape != (m,):
        raise ValueError(f"mask must have shape ({m},), got {mask.shape}")
    cap = c.active.shape[0]
    free = jnp.logical_not(c.active)
    n_free = jnp.sum(free)
    free_slots = jnp.nonzero(free, size=cap, fill_value=cap)[0]
    rank = jnp.cumsum(mask) - 1
    fits = jnp.logical_and(mask, rank < n_free)
    dest = jnp.where(fits, free_slots[jnp.clip(rank, 0, cap - 1)], cap)  # cap is out of range: dropped
    n_sel = jnp.sum(mask)
    dt = c.positions.dtype
    return ParticleContainer(
        positions=c.positions.at[dest].set(positions.astype(dt), mode="drop"),
        velocities=c.velocities.at[dest].set(velocities.astype(dt), mode="drop"),
        volumes=c.volumes.at[dest].set(volumes.astype(dt), mode="drop"),
        active=c.active.at[dest].set(True, mode="drop"),
        overflow=jnp.logical_or(c.overflow, n_sel > n_free),
        ndim=c.ndim,
    )


def remove_particles(c: ParticleContainer, mask: Bool[Array, " cap"]) -> ParticleContainer:
    """Deactivate the slots selected by ``mask``.

    Parameters
    ----------
    c : ParticleContainer
        Container to update.
    mask : Array of shape ``(cap,)``, bool
        Slots to deactivate; entries for inactive slots are ignored.

    Returns
    -------
    ParticleContainer
        ``active`` becomes ``active & ~mask``; all other leaves are unchanged.

    Raises
    ------
    ValueError
        If ``mask`` does not have shape ``(cap,)``.
    """
    if mask.shape != c.active.shape:
        raise ValueError(f"mask must have shape {c.active.shape}, got {mask.shape}")
    return eqx.tree_at(lambda t: t.active, c, jnp.logical_and(c.active, jnp.logical_not(mask)))


def compact(c: ParticleContainer) -> ParticleContainer:
    """Move active slots to the front, keeping their relative order.

    Parameters
    ----------
    c : ParticleContainer
        Container to reorder.

    Returns
    -------
    ParticleContainer
        A stable permutation of the slots with active ones first; ``overflow`` is preserved.
    """
    order = jnp.argsort(jnp.logical_not(c.active), stable=True)
    return ParticleContainer(
        positions=c.positions[order],
        velocities=c.velocities[order],
        volumes=c.volumes[order],
        active=c.active[order],
        overflow=c.overflow,
        ndim=c.ndim,
    )


def n_active(c: ParticleContainer) -> Int[Array, ""]:
    """Return the number of active particles.

    Parameters
    ----------
    c : ParticleContainer
        Container to count.

    Returns
    -------
    Array of shape ``()``, integer
        ``sum(active)``.
    """
    return jnp.sum(c.active)


def check_overflow(c: ParticleContainer) -> None:
    """Raise if the container has dropped particles; call outside ``jit``.

    Parameters
    ----------
    c : ParticleContainer
        Container with concrete (non-traced) leaves.

    Raises
    ------
    RuntimeError
        If ``c.overflow`` is set.
    """
    if bool(c.overflow):
        raise RuntimeError(f"particle container overflow: capacity {c.active.shape[0]} exceeded, particles dropped")
