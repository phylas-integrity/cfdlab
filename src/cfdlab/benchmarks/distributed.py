"""Distributed periodic heat equation: ``shard_map`` with ``lax.ppermute`` halo exchange (Phase 13).

Discretization: 1D periodic heat equation ``u_t = nu u_xx``, explicit Euler, 3-point stencil
``u_i <- u_i + r (u_{i-1} - 2 u_i + u_{i+1})`` with ``r = nu dt / h^2``. The ring of ``n`` cells is split into
equal shards over a one-axis device mesh; each step every shard sends its edge cells to its two neighbours with
two ``ppermute`` calls (one-cell halos) and applies the stencil locally. Design order: 2 in space, 1 in time.
AD modes: reverse and forward through ``shard_map``; the transpose of a ppermute is the opposite ppermute, so the
gradient w.r.t. the initial state is the exact discrete adjoint and equals the single-device gradient to
round-off. Claimed invariants: the sharded rollout equals the single-device rollout; total ``sum u`` is
conserved. Known limitations: one model, a 1D mesh, explicit stepping (``r <= 1/2``); ``n`` must divide by the
device count. This is the only distributed code in cfdlab (Phase 13 scope).
"""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import Mesh, PartitionSpec

__all__ = ["halo_exchange", "make_mesh", "sharded_objective", "sharded_rollout", "single_objective", "single_rollout"]

AXIS = "x"


def make_mesh(n_devices: int) -> Mesh:
    """Return a 1D mesh over the first ``n_devices`` devices with axis name ``"x"``.

    Parameters
    ----------
    n_devices : int
        Number of devices; must not exceed ``jax.device_count()``.

    Returns
    -------
    jax.sharding.Mesh
        The mesh.

    Raises
    ------
    ValueError
        If fewer than ``n_devices`` devices exist.
    """
    devs = jax.devices()
    if len(devs) < n_devices:
        raise ValueError(f"need {n_devices} devices, have {len(devs)} (set XLA_FLAGS before importing jax)")
    return Mesh(np.array(devs[:n_devices]), (AXIS,))


def halo_exchange(u: Any, n_shards: int) -> tuple[Any, Any]:
    """Return ``(left, right)``: the neighbouring shards' adjacent edge cells, via two ``ppermute`` calls.

    Must be called inside ``shard_map`` over the axis ``"x"``.

    Parameters
    ----------
    u : array, shape (m,)
        This shard's cells.
    n_shards : int
        Size of the mesh axis.

    Returns
    -------
    tuple of arrays, shape (1,)
        ``left`` is the last cell of the previous shard, ``right`` the first cell of the next (periodic).
    """
    to_right = [(i, (i + 1) % n_shards) for i in range(n_shards)]
    to_left = [(i, (i - 1) % n_shards) for i in range(n_shards)]
    left = lax.ppermute(u[-1:], AXIS, to_right)
    right = lax.ppermute(u[:1], AXIS, to_left)
    return left, right


def _step_local(u: Any, r: Any, n_shards: int) -> Any:
    left, right = halo_exchange(u, n_shards)
    ext = jnp.concatenate([left, u, right])
    return u + r * (ext[:-2] - 2.0 * u + ext[2:])


def sharded_rollout(u0: Any, r: Any, n_steps: int, mesh: Mesh) -> Any:
    """Advance the periodic heat equation ``n_steps`` steps with the ring sharded over ``mesh``.

    Parameters
    ----------
    u0 : array, shape (n,)
        Initial cells; ``n`` divisible by the mesh size.
    r : scalar
        ``nu dt / h^2``.
    n_steps : int
        Number of explicit Euler steps.
    mesh : jax.sharding.Mesh
        Mesh from ``make_mesh``.

    Returns
    -------
    array, shape (n,)
        Final state, assembled from the shards.

    Raises
    ------
    ValueError
        If ``n`` is not divisible by the mesh size.
    """
    n_shards = mesh.shape[AXIS]
    if u0.shape[0] % n_shards:
        raise ValueError(f"n = {u0.shape[0]} not divisible by {n_shards} shards")
    spec = PartitionSpec(AXIS)

    @partial(jax.shard_map, mesh=mesh, in_specs=(spec, PartitionSpec()), out_specs=spec)
    def run(u: Any, rr: Any) -> Any:
        def body(c: Any, _: None) -> tuple[Any, None]:
            return _step_local(c, rr, n_shards), None

        out, _ = lax.scan(body, u, None, length=n_steps)
        return out

    return run(jnp.asarray(u0), jnp.asarray(r, dtype=jnp.asarray(u0).dtype))


def single_rollout(u0: Any, r: Any, n_steps: int) -> Any:
    """Single-device reference of ``sharded_rollout`` (``jnp.roll`` periodic stencil).

    Parameters
    ----------
    u0 : array, shape (n,)
        Initial cells.
    r : scalar
        ``nu dt / h^2``.
    n_steps : int
        Number of explicit Euler steps.

    Returns
    -------
    array, shape (n,)
        Final state.
    """

    def body(c: Any, _: None) -> tuple[Any, None]:
        return c + r * (jnp.roll(c, 1) - 2.0 * c + jnp.roll(c, -1)), None

    out, _ = lax.scan(body, jnp.asarray(u0), None, length=n_steps)
    return out


def sharded_objective(u0: Any, r: Any, n_steps: int, mesh: Mesh) -> Any:
    """Return ``0.5 sum(u_n^2)`` of the sharded rollout (scalar QoI for gradient tests)."""
    return 0.5 * jnp.sum(sharded_rollout(u0, r, n_steps, mesh) ** 2)


def single_objective(u0: Any, r: Any, n_steps: int) -> Any:
    """Return ``0.5 sum(u_n^2)`` of the single-device rollout."""
    return 0.5 * jnp.sum(single_rollout(u0, r, n_steps) ** 2)
