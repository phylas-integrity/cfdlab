r"""Resolved CFD-DEM exchange operators: sphere markers, rigid marker velocities and particle loads.

Discretization: each active sphere ``p`` (centre ``x_p``, radius ``r_p``) carries
``n_p = ceil(4 pi r_p^2 / h^2)`` Lagrangian markers on a Fibonacci (golden-spiral) lattice,

.. math::

    z_k = 1 - \frac{2k + 1}{n_p}, \quad \varphi_k = k \pi (3 - \sqrt{5}), \quad
    X_k = x_p + r_p \big(\sqrt{1 - z_k^2} \cos\varphi_k, \sqrt{1 - z_k^2} \sin\varphi_k, z_k\big),

``k = 0, ..., n_p - 1``. By Archimedes' hat-box theorem the latitude bands of equal height ``2 r_p / n_p`` centred
on ``z_k`` have equal area, so every marker represents the area ``4 pi r_p^2 / n_p`` and gets the weight
``Delta V_k = 4 pi r_p^2 h / n_p`` (area times ``h``, as ``cfdlab.ibm.transfer.circle_body`` in 2D; Uhlmann 2005).
Markers of one sphere are contiguous, spheres in ascending slot order; ``sphere_marker_owner`` returns the owning
particle slot of every marker. The coupling of Uhlmann (2005) then uses the Phase 05 operators unchanged: the
marker velocity is the rigid-body motion ``U_k = v_p + omega_p x (X_k - x_p)``, the marker force density ``F_k``
comes from ``cfdlab.ibm.direct_forcing.DirectForcingSSPRK3.marker_force``, the fluid receives ``S F`` through
``cfdlab.ibm.transfer.spread`` (one component per face set) and the particle the reaction

.. math::

    F_p = -\sum_{k \in p} F_k \Delta V_k, \qquad T_p = -\sum_{k \in p} (X_k - x_p) \times F_k \Delta V_k.

Design order: not applicable (exchange operators; the marker spacing is ``O(h)``, the stencil accuracy is that of
the Phase 05 kernels).

AD modes: ``rigid_marker_velocity`` and ``particle_load`` are bilinear ``jnp`` maps, so forward and reverse mode,
``jit`` and ``vmap`` are exact; the owner indices are integer gathers and segment sums (no tangent).
``sphere_markers`` and ``sphere_marker_owner`` are setup functions: the marker counts depend on the concrete
``radius``, ``h`` and active mask (NumPy), the positions are ``jnp`` in the dtype of the particle positions.

Invariants: exact exchange (P09-C10). With the kernel partition of unity and zero first moment,
``sum_faces S F_d h^3 = sum_k F_{k,d} Delta V_k`` and the spread torque about ``x_p`` of the markers of ``p`` is
``sum_k (X_k - x_p) x F_k Delta V_k``, so the fluid force plus ``sum_p F_p`` and each fluid torque plus ``T_p``
vanish to round-off. ``J`` is exact on linear fields, so a rigid motion sampled on the faces interpolates to
``rigid_marker_velocity``. Inactive marker slots (zero weight, owner 0) contribute nothing.

Limitations: exchange operators only (conductor ruling 2026-11-24, open question 8); a moving-particle resolved
simulation (marker update, inner-fluid inertia correction of Uhlmann 2005, particle stepping) and its settling
validation are ``# PHASE2:``. Marker positions are not wrapped (the transfer operators wrap periodic indices),
lever arms are plain differences ``X_k - x_p``. Spheres in 3D only. The weight ``area times h`` is the thin-shell
weight; Uhlmann's ``Delta V ~ h^3`` sizing is reached by the marker count ``n_p`` (spacing ``~ h``).

References
----------
- Uhlmann, M. (2005). An immersed boundary method with direct forcing for the simulation of particulate
  flows. J. Comput. Phys. 209, 448-476. doi:10.1016/j.jcp.2005.03.017
- Peskin, C. S. (2002). The immersed boundary method. Acta Numerica 11, 479-517.
  doi:10.1017/S0962492902000077
- Gonzalez, A. (2010). Measurement of areas on a sphere using Fibonacci and latitude-longitude lattices.
  Math. Geosci. 42, 49-64. doi:10.1007/s11004-009-9257-x
"""

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from cfdlab.ibm.transfer import LagrangianBody
from cfdlab.particles.container import ParticleContainer

__all__ = ["particle_load", "rigid_marker_velocity", "sphere_marker_owner", "sphere_markers"]

_GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


def _layout(particles: ParticleContainer, radius: Any, h: float | int, capacity: int) -> tuple[Any, Any]:
    """Return per-slot marker counts ``n_p`` and radii (NumPy) after the value-range checks."""
    if particles.ndim != 3:
        raise ValueError(f"resolved CFD-DEM needs 3D spheres, got particles with ndim={particles.ndim}")
    if not float(h) > 0.0:
        raise ValueError(f"h must be > 0, got {h}")
    cap = particles.positions.shape[0]
    r = np.asarray(radius, dtype=float)
    if r.ndim == 0:
        r = np.full((cap,), float(r))
    if r.shape != (cap,):
        raise ValueError(f"radius must be a scalar or have shape {(cap,)}, got {r.shape}")
    active = np.asarray(particles.active, dtype=bool)
    if np.any(active & ~(r > 0.0)):
        raise ValueError("radius must be > 0 for every active sphere")
    counts = np.where(active, np.ceil(4.0 * np.pi * np.where(active, r, 0.0) ** 2 / float(h) ** 2), 0.0).astype(int)
    total = int(counts.sum())
    if capacity < total:
        raise ValueError(f"capacity={capacity} is smaller than the number of markers {total}")
    return counts, r


def _owner_np(counts: Any, capacity: int) -> Any:
    """Owner slot of every marker slot (0 for inactive slots)."""
    owner = np.zeros((capacity,), dtype=np.int32)
    owned = np.repeat(np.arange(counts.shape[0], dtype=np.int32), counts)
    owner[: owned.shape[0]] = owned
    return owner


def sphere_markers(
    particles: ParticleContainer, radius: float | int | Float[Array, " cap"], h: float | int, capacity: int
) -> LagrangianBody:
    r"""Return equal-area Fibonacci markers on every active sphere, with weights ``4 pi r_p^2 h / n_p``.

    Parameters
    ----------
    particles : ParticleContainer
        Sphere centres ``x_p`` (``ndim = 3``) and active mask; inactive slots get no markers.
    radius : float or Array of shape ``(cap,)``
        Sphere radii, ``> 0`` on active slots (a scalar applies to every slot). Must be concrete.
    h : float
        Grid spacing, ``> 0``; ``n_p = ceil(4 pi r_p^2 / h^2)`` so the marker spacing is about ``h``.
    capacity : int
        Marker slots, ``>= sum_p n_p``; the remaining slots are inactive with zero weight.

    Returns
    -------
    LagrangianBody
        Markers (positions in the dtype of ``particles.positions``, ``volumes`` equal to the weights), weights
        ``Delta V_k`` and zero velocity (set it with ``rigid_marker_velocity``).

    Raises
    ------
    ValueError
        If ``particles.ndim != 3``, ``h <= 0``, ``radius`` has the wrong shape or is ``<= 0`` on an active slot,
        or ``capacity < sum_p n_p``.

    Notes
    -----
    .. math::

        X_k = x_p + r_p \big(\sqrt{1 - z_k^2}\cos(k \varphi_g), \sqrt{1 - z_k^2}\sin(k \varphi_g), z_k\big), \quad
        z_k = 1 - \frac{2k + 1}{n_p}, \quad \varphi_g = \pi (3 - \sqrt{5}).

    The bands of height ``2 r_p / n_p`` about ``z_k`` have equal area (Archimedes), hence equal weights.

    References
    ----------
    - Gonzalez, A. (2010). doi:10.1007/s11004-009-9257-x
    - Uhlmann, M. (2005). doi:10.1016/j.jcp.2005.03.017

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.particles.container import add_particles, empty_container
    >>> pc = add_particles(empty_container(2, 3, jnp.float64), jnp.full((1, 3), 0.5), jnp.zeros((1, 3)),
    ...                    jnp.ones(1), jnp.ones(1, bool))
    >>> int(sphere_markers(pc, 0.1, 1.0 / 16, 40).markers.active.sum())
    33
    """
    counts, r = _layout(particles, radius, h, capacity)
    owner = _owner_np(counts, capacity)
    n_total = int(counts.sum())
    k = np.concatenate([np.arange(n, dtype=float) for n in counts] + [np.zeros(capacity - n_total)])
    n_of = np.concatenate([np.full(n, float(n)) for n in counts] + [np.ones(capacity - n_total)])
    active_np = np.arange(capacity) < n_total
    r_m = np.where(active_np, r[owner], 0.0)
    z = 1.0 - (2.0 * k + 1.0) / n_of
    rho = np.sqrt(np.maximum(1.0 - z**2, 0.0))
    phi = _GOLDEN_ANGLE * k
    unit = np.stack([rho * np.cos(phi), rho * np.sin(phi), z], axis=-1)
    dtype = particles.positions.dtype
    active = jnp.asarray(active_np)
    centre = particles.positions[jnp.asarray(owner)]
    pos = jnp.where(active[:, None], centre + jnp.asarray(r_m[:, None] * unit, dtype), jnp.zeros((), dtype))
    weights = jnp.asarray(np.where(active_np, 4.0 * np.pi * r_m**2 * float(h) / n_of, 0.0), dtype)
    zeros = jnp.zeros((capacity, 3), dtype)
    markers = ParticleContainer(
        positions=pos, velocities=zeros, volumes=weights, active=active, overflow=jnp.asarray(False), ndim=3
    )
    return LagrangianBody(markers=markers, weights=weights, velocity=zeros)


def sphere_marker_owner(
    particles: ParticleContainer, radius: float | int | Float[Array, " cap"], h: float | int, capacity: int
) -> Int[Array, " m"]:
    """Return the owning particle slot of every marker slot of ``sphere_markers`` (0 on inactive slots).

    Parameters
    ----------
    particles, radius, h, capacity
        As for ``sphere_markers`` (the same layout is recomputed).

    Returns
    -------
    Array of shape ``(capacity,)``
        ``int32`` slot index ``p`` of the sphere that marker ``k`` lies on.

    Raises
    ------
    ValueError
        As for ``sphere_markers``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.particles.container import add_particles, empty_container
    >>> pc = add_particles(empty_container(2, 3, jnp.float64), jnp.zeros((2, 3)), jnp.zeros((2, 3)),
    ...                    jnp.ones(2), jnp.ones(2, bool))
    >>> sphere_marker_owner(pc, 0.5, 1.0, 8).tolist()
    [0, 0, 0, 0, 1, 1, 1, 1]
    """
    counts, _ = _layout(particles, radius, h, capacity)
    return jnp.asarray(_owner_np(counts, capacity))


def rigid_marker_velocity(
    body: LagrangianBody,
    owner: Int[Array, " m"],
    v: Float[Array, "cap 3"],
    omega: Float[Array, "cap 3"],
    x: Float[Array, "cap 3"],
) -> Float[Array, "m 3"]:
    r"""Return the rigid-body velocity ``U_k = v_p + omega_p x (X_k - x_p)`` of every marker, ``p = owner[k]``.

    Parameters
    ----------
    body : LagrangianBody
        Markers (for example from ``sphere_markers``); inactive slots return zero.
    owner : Array of shape ``(m,)``
        Owning particle slot of each marker (``sphere_marker_owner``).
    v, omega : Array of shape ``(cap, 3)``
        Particle translational and angular velocities.
    x : Array of shape ``(cap, 3)``
        Particle centres.

    Returns
    -------
    Array of shape ``(m, 3)``
        Marker velocities (the prescribed ``U_b`` of direct forcing), dtype of the inputs.

    Notes
    -----
    .. math::

        U_k = v_{p(k)} + \omega_{p(k)} \times (X_k - x_{p(k)}).

    References
    ----------
    - Uhlmann, M. (2005). doi:10.1016/j.jcp.2005.03.017

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.particles.container import add_particles, empty_container
    >>> pc = add_particles(empty_container(1, 3, jnp.float64), jnp.zeros((1, 3)), jnp.zeros((1, 3)),
    ...                    jnp.ones(1), jnp.ones(1, bool))
    >>> body = sphere_markers(pc, 0.5, 1.0, 4)
    >>> u = rigid_marker_velocity(body, sphere_marker_owner(pc, 0.5, 1.0, 4), jnp.ones((1, 3)), jnp.zeros((1, 3)),
    ...                           pc.positions)
    >>> u.tolist()[0]
    [1.0, 1.0, 1.0]
    """
    act = body.markers.active
    o = jnp.where(act, owner, 0)
    lever = body.markers.positions - x[o]
    u = v[o] + jnp.cross(omega[o], lever)
    return jnp.where(act[:, None], u, jnp.zeros((), u.dtype))


def particle_load(
    marker_force: Float[Array, "m 3"],
    body: LagrangianBody,
    owner: Int[Array, " m"],
    x: Float[Array, "cap 3"],
    n_particles: int,
) -> tuple[Float[Array, "cap 3"], Float[Array, "cap 3"]]:
    r"""Return the force and torque on each particle, the reaction of the marker forces of its markers.

    Parameters
    ----------
    marker_force : Array of shape ``(m, 3)``
        Marker force densities ``F_k`` (``DirectForcingSSPRK3.marker_force``); inactive slots are ignored.
    body : LagrangianBody
        Markers and weights ``Delta V_k``.
    owner : Array of shape ``(m,)``
        Owning particle slot of each marker (``sphere_marker_owner``).
    x : Array of shape ``(cap, 3)``
        Particle centres (torque reference points).
    n_particles : int
        Number of particle slots ``cap``, static; must equal ``x.shape[0]``.

    Returns
    -------
    tuple of Array of shape ``(cap, 3)``
        Force ``F_p`` and torque ``T_p`` (zero on slots that own no marker), dtype of ``marker_force``.

    Raises
    ------
    ValueError
        If ``n_particles < 1`` or ``n_particles != x.shape[0]``.

    Notes
    -----
    .. math::

        F_p = -\sum_{k: p(k) = p} F_k \Delta V_k, \qquad
        T_p = -\sum_{k: p(k) = p} (X_k - x_p) \times F_k \Delta V_k,

    the negative of the force ``sum_x S F h^3`` and torque spread to the fluid (exact exchange).

    References
    ----------
    - Uhlmann, M. (2005). doi:10.1016/j.jcp.2005.03.017

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.particles.container import add_particles, empty_container
    >>> pc = add_particles(empty_container(1, 3, jnp.float64), jnp.zeros((1, 3)), jnp.zeros((1, 3)),
    ...                    jnp.ones(1), jnp.ones(1, bool))
    >>> body = sphere_markers(pc, 0.5, 1.0, 4)
    >>> f, t = particle_load(jnp.ones((4, 3)), body, sphere_marker_owner(pc, 0.5, 1.0, 4), pc.positions, 1)
    >>> round(float(f[0, 0]), 12) == round(-float(body.weights.sum()), 12)
    True
    """
    if n_particles < 1 or n_particles != x.shape[0]:
        raise ValueError(f"n_particles must be >= 1 and equal x.shape[0]={x.shape[0]}, got {n_particles}")
    act = body.markers.active
    o = jnp.where(act, owner, 0)
    w = body.weights.astype(marker_force.dtype)
    fdv = jnp.where(act[:, None], marker_force * w[:, None], jnp.zeros((), marker_force.dtype))
    lever = jnp.where(act[:, None], body.markers.positions - x[o], jnp.zeros((), x.dtype))
    force = -jax.ops.segment_sum(fdv, o, num_segments=n_particles)
    torque = -jax.ops.segment_sum(jnp.cross(lever, fdv), o, num_segments=n_particles)
    return force, torque
