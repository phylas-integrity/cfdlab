"""Moving-marker immersed-boundary fluid partition around the Phase 05 option b stepper (Phase 7F, section 3.8).

Discretization: the fluid is a Phase 05 MAC projection model advanced by one ``DirectForcingSSPRK3`` step with
option b forcing (exact solve of ``(J P S) F = (U_b - J P u~)/(b dt)`` by the injected ``force_solver``, Taira
and Colonius 2007; markers retracted by the circular-Couette calibration ``r_d / h = 0.42``, Phase 05 amendments
26 to 29). Markers move, so the forcing operator is applied matrix-free (no assembled ``forcing_matrix``). For a
coupling iterate ``x1`` the kinematics place the markers at the midpoint configuration ``x^{n+1/2} = (x0 + x1)/2``
with velocity ``v^{n+1/2} = (x1 - x0)/dt`` (``AbstractBodyKinematics.markers``); the marker set enters the stepper
by ``eqx.tree_at`` and the step runs once (no Phase 05 edit). The load on the structure is the moving-body force
of Uhlmann (2005), per marker

``ell_k = rho_f (-F_k dV_k + V_k (J u^{n+1} - J u^n)_k / dt)``,

with ``F_k`` the step force of the stepper, ``dV_k`` the marker weights and ``V_k`` the inner-fluid volume carried
by marker ``k``; the kinematics map ``ell`` to the interface layout (``interface_load``). The second term is the
inertia of the fluid inside the body, ``rho_f d/dt int_{V_b} u dV``: for a rigid body ``V_k = V_b / n_moving`` gives
the rigid-body form ``rho_f V_b (U^{n+1} - U^n) / dt`` with ``U`` the fluid velocity at the markers (equal to the
prescribed marker velocity at the end of each step, to the forcing-solve tolerance).

Design order: 1 at the interface (diffuse interface of the regularized delta, Phase 05); 1 in time for the load
(the fluid at ``t^n`` carries the marker velocity of the previous step, so the load is centered at ``t^n``).

AD modes: none declared in this phase (contract section 6; moving-marker gradients are ``# PHASE2:``). The
kinematics are affine in ``(x0, x1)`` and differentiable in forward and reverse mode.

Invariants: with ``x0 = x1 = 0`` the fluid step is the Phase 05 option b step on the reference body; on a periodic
box ``-rho_f sum_k F_k dV_k`` equals the fluid momentum loss rate ``-rho_f (P^{n+1} - P^n)/dt`` (momentum
conservation of the Phase 05 step); ``interface_work = L . (x1 - x0)``.

Limitations: diffuse interface (first order at the interface); markers whose stencil crosses a wall raise (Phase
05); the partition is autonomous: the fluid step is taken at ``t = 0`` (time-independent boundary data only;
``# PHASE2:`` time-dependent inflow); the inner-fluid volumes are fixed per marker (``# PHASE2:`` exact
inner-volume integral of the deforming flag polygon); ``interface_work`` re-runs the step; translation only for
rigid bodies (no rotation).

References
----------
- Uhlmann, M. (2005). An immersed boundary method with direct forcing for the simulation of particulate
  flows. J. Comput. Phys. 209, 448-476. doi:10.1016/j.jcp.2005.03.017
- Taira, K. and Colonius, T. (2007). The immersed boundary method: a projection approach. J. Comput. Phys. 225,
  2118-2137. doi:10.1016/j.jcp.2007.03.005
- Breugem, W.-P. (2012). A second-order accurate immersed boundary method for fully resolved simulations of
  particle-laden flows. J. Comput. Phys. 231, 4469-4498. doi:10.1016/j.jcp.2012.02.026
"""

import abc
import math
from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import Params, PyTree
from cfdlab.fsi.base import AbstractFluidPartition, InterfaceVector, Load
from cfdlab.ibm.direct_forcing import DirectForcingSSPRK3
from cfdlab.ibm.transfer import LagrangianBody, circle_body
from cfdlab.incompressible.base import AbstractProjectionModel
from cfdlab.particles.container import ParticleContainer

__all__ = [
    "RETRACTION_OVER_H",
    "AbstractBodyKinematics",
    "IBMFluid",
    "RigidKinematics",
    "SurfaceKinematics",
    "join_bodies",
    "moving_body_load",
    "ring_body",
]

RETRACTION_OVER_H = 0.42  # option b marker retraction r_d / h: finest-level circular-Couette zero (P05 amendment 27)


def _with_markers(
    body: LagrangianBody, positions: Float[Array, "cap ndim"], velocity: Float[Array, "cap ndim"]
) -> LagrangianBody:
    """``body`` with new marker positions and velocities (container velocities kept in step)."""
    markers = eqx.tree_at(lambda c: (c.positions, c.velocities), body.markers, (positions, velocity))
    return LagrangianBody(markers=markers, weights=body.weights, velocity=velocity)


class AbstractBodyKinematics(eqx.Module):
    """Map from the interface displacement to the moving marker set and back from marker loads to the interface."""

    @abc.abstractmethod
    def markers(self, x0: InterfaceVector, x1: InterfaceVector, dt: ScalarLike) -> LagrangianBody:
        """Return the marker set of the step with the interface moving from ``x0`` to ``x1``.

        Parameters
        ----------
        x0 : Array of shape (n_if,)
            Interface displacement at ``t^n``.
        x1 : Array of shape (n_if,)
            Interface displacement at ``t^{n+1}`` (the coupling iterate).
        dt : Scalar
            Time step.

        Returns
        -------
        LagrangianBody
            Markers at the midpoint configuration ``(x0 + x1)/2`` with velocity ``(x1 - x0)/dt``; markers that do
            not belong to the structure keep their reference position and velocity.
        """

    @abc.abstractmethod
    def interface_load(self, marker_load: Float[Array, "cap ndim"]) -> Load:
        """Return the interface load of per-marker loads ``ell_k``.

        Parameters
        ----------
        marker_load : Array of shape (cap, ndim)
            Load on the structure carried by each marker slot.

        Returns
        -------
        Array of shape (n_if,)
            Load in the interface layout (the transpose of the marker motion map).
        """

    @abc.abstractmethod
    def inner_volumes(self) -> Float[Array, " cap"]:
        """Return the inner-fluid volume ``V_k`` carried by each marker slot (zero off the structure).

        Returns
        -------
        Array of shape (cap,)
            Volumes whose sum is the fluid volume enclosed by the structure.
        """


class RigidKinematics(AbstractBodyKinematics):
    """Final. Rigid translation: the interface vector is the body displacement ``x = (X, Y)``.

    Parameters
    ----------
    body : LagrangianBody
        Reference marker set (retracted, Phase 05), possibly joined with fixed markers.
    moving : Array of shape (cap,), bool
        Slots that belong to the translating body; the other slots stay fixed.
    inner_volume : float
        Fluid volume ``V_b >= 0`` enclosed by the body (``pi R^2`` for a cylinder), spread evenly over the active
        moving slots.

    Raises
    ------
    ValueError
        If ``moving`` does not have shape ``(cap,)`` or ``inner_volume < 0``.

    Notes
    -----
    ``X_k = X_k^ref + (x0 + x1)/2`` and ``U_k = (x1 - x0)/dt`` on moving slots; ``L = sum_{k moving} ell_k``.
    """

    body: LagrangianBody
    moving: Bool[Array, " cap"]
    inner_volume: float = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Raise ValueError on inconsistent shapes or a negative volume."""
        cap = self.body.weights.shape[0]
        if self.moving.shape != (cap,):
            raise ValueError(f"RigidKinematics.moving must have shape {(cap,)}, got {self.moving.shape}")
        if not self.inner_volume >= 0.0:
            raise ValueError(f"RigidKinematics.inner_volume must be >= 0, got {self.inner_volume}")

    def _mask(self) -> Bool[Array, " cap"]:
        return jnp.logical_and(self.moving, self.body.markers.active)

    def markers(self, x0: InterfaceVector, x1: InterfaceVector, dt: ScalarLike) -> LagrangianBody:
        """Return the translated marker set (see ``AbstractBodyKinematics.markers``).

        Parameters
        ----------
        x0, x1 : Array of shape (ndim,)
            Body displacement at ``t^n`` and ``t^{n+1}``.
        dt : Scalar
            Time step.

        Returns
        -------
        LagrangianBody
            Moving slots shifted by ``(x0 + x1)/2`` with velocity ``(x1 - x0)/dt``; other slots unchanged.
        """
        ref = self.body
        dtype = ref.velocity.dtype
        dt_a = jnp.asarray(dt, dtype)
        mask = self._mask()[:, None]
        shift = (x0.astype(dtype) + x1.astype(dtype)) / 2
        vel = (x1.astype(dtype) - x0.astype(dtype)) / dt_a
        positions = ref.markers.positions + jnp.where(mask, shift, jnp.zeros_like(shift))
        velocity = jnp.where(mask, vel, ref.velocity)
        return _with_markers(ref, positions, velocity)

    def interface_load(self, marker_load: Float[Array, "cap ndim"]) -> Load:
        """Return ``sum_{k moving} ell_k``, shape ``(ndim,)``.

        Parameters
        ----------
        marker_load : Array of shape (cap, ndim)
            Per-marker loads.

        Returns
        -------
        Array of shape (ndim,)
            Total load on the body.
        """
        return jnp.sum(jnp.where(self._mask()[:, None], marker_load, jnp.zeros_like(marker_load)), axis=0)

    def inner_volumes(self) -> Float[Array, " cap"]:
        """Return ``V_b / n_moving`` on the active moving slots and zero elsewhere.

        Returns
        -------
        Array of shape (cap,)
            Inner-fluid volume per slot.
        """
        mask = self._mask()
        n = jnp.maximum(jnp.sum(mask), 1).astype(self.body.weights.dtype)
        return jnp.where(mask, self.inner_volume / n, jnp.zeros_like(self.body.weights))


class SurfaceKinematics(AbstractBodyKinematics):
    """Final. Deforming surface: the interface vector is the flattened boundary-node displacement ``(n_nodes, ndim)``.

    Parameters
    ----------
    body : LagrangianBody
        Reference marker set (markers at the reference boundary, possibly joined with fixed markers).
    interp : Array of shape (cap, n_nodes)
        Marker motion map ``W``: marker displacement ``W X`` of the nodal displacements ``X`` (rows of fixed or
        inactive slots are zero; for markers on the boundary edges, the linear interpolation weights).
    inner_volume : Array of shape (cap,)
        Inner-fluid volume carried by each marker slot (cell volumes inside the polygon lumped to the markers).

    Raises
    ------
    ValueError
        If ``interp`` does not have ``cap`` rows or ``inner_volume`` does not have shape ``(cap,)``.

    Notes
    -----
    ``X_k = X_k^ref + (W (x0 + x1)/2)_k``, ``U_k = U_k^ref + (W (x1 - x0)/dt)_k``, nodal load ``L = W^T ell``
    (flattened), so ``L . (x1 - x0) = sum_k ell_k . (W (x1 - x0))_k``, the marker work.
    """

    body: LagrangianBody
    interp: Float[Array, "cap n_nodes"]
    inner_volume: Float[Array, " cap"]

    def __check_init__(self) -> None:
        """Raise ValueError on shapes inconsistent with the marker capacity."""
        cap = self.body.weights.shape[0]
        if self.interp.ndim != 2 or self.interp.shape[0] != cap:
            raise ValueError(f"SurfaceKinematics.interp must have shape ({cap}, n_nodes), got {self.interp.shape}")
        if self.inner_volume.shape != (cap,):
            raise ValueError(f"SurfaceKinematics.inner_volume must have shape {(cap,)}, got {self.inner_volume.shape}")

    def markers(self, x0: InterfaceVector, x1: InterfaceVector, dt: ScalarLike) -> LagrangianBody:
        """Return the deformed marker set (see ``AbstractBodyKinematics.markers``).

        Parameters
        ----------
        x0, x1 : Array of shape (n_nodes * ndim,)
            Nodal displacements at ``t^n`` and ``t^{n+1}``, node-major.
        dt : Scalar
            Time step.

        Returns
        -------
        LagrangianBody
            Markers at ``X^ref + W (x0 + x1)/2`` with velocity ``U^ref + W (x1 - x0)/dt``.
        """
        ref = self.body
        dtype = ref.velocity.dtype
        ndim = ref.velocity.shape[1]
        w = self.interp.astype(dtype)
        dt_a = jnp.asarray(dt, dtype)
        mid = ((x0.astype(dtype) + x1.astype(dtype)) / 2).reshape(-1, ndim)
        vel = ((x1.astype(dtype) - x0.astype(dtype)) / dt_a).reshape(-1, ndim)
        return _with_markers(ref, ref.markers.positions + w @ mid, ref.velocity + w @ vel)

    def interface_load(self, marker_load: Float[Array, "cap ndim"]) -> Load:
        """Return the nodal load ``W^T ell`` flattened node-major, shape ``(n_nodes * ndim,)``.

        Parameters
        ----------
        marker_load : Array of shape (cap, ndim)
            Per-marker loads.

        Returns
        -------
        Array of shape (n_nodes * ndim,)
            Nodal forces.
        """
        return (self.interp.astype(marker_load.dtype).T @ marker_load).reshape(-1)

    def inner_volumes(self) -> Float[Array, " cap"]:
        """Return the per-slot inner-fluid volumes.

        Returns
        -------
        Array of shape (cap,)
            ``inner_volume``.
        """
        return self.inner_volume


def _marker_loads(
    force: Float[Array, "cap ndim"],
    weights: Float[Array, " cap"],
    inner: Float[Array, " cap"],
    ju0: Float[Array, "cap ndim"],
    ju1: Float[Array, "cap ndim"],
    dt: Scalar,
    rho_f: float,
) -> Float[Array, "cap ndim"]:
    """Per-marker moving-body loads ``rho_f (-F_k dV_k + V_k (J u^{n+1} - J u^n)_k / dt)``."""
    dtype = force.dtype
    surface = -weights.astype(dtype)[:, None] * force
    inertia = inner.astype(dtype)[:, None] * ((ju1 - ju0) / dt)
    return rho_f * (surface + inertia)


def _advance(
    stepper: DirectForcingSSPRK3, model: AbstractProjectionModel[Any], s: PyTree, dt: Scalar, params: Params
) -> tuple[PyTree, Float[Array, "cap ndim"], Float[Array, "cap ndim"], Float[Array, "cap ndim"]]:
    """One option b step: new state, step force per marker, ``J u^n`` and ``J u^{n+1}`` at the markers."""
    # why: one Phase 05 step yields both the state and the step force (step and marker_force each re-run it)
    s1, force = stepper._advance(model, s, 0.0, dt, params)
    ju0 = stepper._interp(model, model.velocity(s))
    ju1 = stepper._interp(model, model.velocity(s1))
    return s1, force, ju0, ju1


def moving_body_load(
    stepper: DirectForcingSSPRK3,
    model: AbstractProjectionModel[Any],
    s: PyTree,
    s1: PyTree,
    body: LagrangianBody,
    dt: ScalarLike,
    rho_f: float,
    inner_volume: Float[Array, " cap"],
    *,
    params: Params,
    t: ScalarLike = 0.0,
) -> Float[Array, " ndim"]:
    r"""Return the moving-body force of Uhlmann (2005) on the markers of ``body`` over the step ``s -> s1``.

    Parameters
    ----------
    stepper : DirectForcingSSPRK3
        The option b stepper with the marker set of the step (moved markers).
    model : AbstractProjectionModel
        The fluid model.
    s, s1 : PyTree
        Fluid states at ``t^n`` and ``t^{n+1}`` (``s1`` the step of ``stepper`` from ``s``).
    body : LagrangianBody
        Marker set of the structure: its active slots select the markers summed over, its weights are ``dV_k``;
        same capacity as ``stepper.body``.
    dt : Scalar
        Time step.
    rho_f : float
        Fluid density.
    inner_volume : Array of shape (cap,)
        Inner-fluid volume ``V_k`` per slot (``V_b / n`` on the ``n`` markers of a rigid body).
    params : PyTree
        Physical parameters of the fluid model (the step force depends on them).
    t : Scalar, optional
        Time of ``s`` (default 0).

    Returns
    -------
    Array of shape (ndim,)
        ``L = rho_f sum_{k in body} (-F_k dV_k + V_k (J u^{n+1} - J u^n)_k / dt)``.

    Notes
    -----
    .. math::

        L = -\rho_f \sum_k F_k \Delta V_k + \rho_f \frac{d}{dt} \int_{V_b} u\, dV,

    the second term from the marker velocities of the fluid states, which for a rigid body is the rigid-body form
    ``rho_f V_b (U^{n+1} - U^n) / dt``. ``F_k`` is recomputed by ``stepper.marker_force`` (one more step).

    References
    ----------
    - Uhlmann, M. (2005). doi:10.1016/j.jcp.2005.03.017
    """
    force = stepper.marker_force(model, s, t, dt, params)
    # why: the Phase 05 J per face set (private helper; no Phase 05 edit)
    dtype = force.dtype
    dt_a = jnp.asarray(dt, dtype)
    ju0 = stepper._interp(model, model.velocity(s))
    ju1 = stepper._interp(model, model.velocity(s1))
    weights = jnp.where(body.markers.active, body.weights.astype(dtype), jnp.zeros((), dtype))
    inner = jnp.where(body.markers.active, inner_volume.astype(dtype), jnp.zeros((), dtype))
    ell = _marker_loads(force, weights, inner, ju0, ju1, dt_a, float(rho_f))
    return jnp.sum(ell, axis=0)


class IBMFluid(AbstractFluidPartition):
    """Final. Moving-marker IBM fluid partition: one Phase 05 option b step per coupling iterate.

    The fluid state is the state of ``model`` (a MAC state); the interface layout is that of ``kinematics``.

    Parameters
    ----------
    model : AbstractProjectionModel
        Phase 05 MAC projection model.
    stepper : DirectForcingSSPRK3
        Option b stepper: ``force_solver`` set (exact forcing solve, e.g. ``cfdlab.linalg.krylov.CG``),
        ``forcing_matrix`` None (markers move).
    body : LagrangianBody
        Reference marker set (retracted by ``r_d = RETRACTION_OVER_H h``, Phase 05), the set the kinematics move.
    kinematics : AbstractBodyKinematics
        Map from the interface displacement to marker positions and velocities, and from marker loads back.
    rho_f : float
        Fluid density ``> 0`` (the Phase 05 model is kinematic: forces per unit mass).

    Raises
    ------
    ValueError
        If ``rho_f <= 0``, ``stepper.force_solver`` is None, ``stepper.forcing_matrix`` is set, or the stepper,
        body and kinematics marker capacities differ.

    Notes
    -----
    ``solve`` builds ``kinematics.markers(x0, x1, dt)``, sets it with ``eqx.tree_at`` and takes one step, then
    returns ``kinematics.interface_load(ell)`` with ``ell_k = rho_f (-F_k dV_k + V_k (J u^{n+1} - J u^n)_k / dt)``
    (Uhlmann 2005). See the module docstring.

    References
    ----------
    - Uhlmann, M. (2005). doi:10.1016/j.jcp.2005.03.017
    - Taira, K. and Colonius, T. (2007). doi:10.1016/j.jcp.2007.03.005
    """

    model: AbstractProjectionModel[Any]
    stepper: DirectForcingSSPRK3
    body: LagrangianBody
    kinematics: AbstractBodyKinematics
    rho_f: float = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Raise ValueError on a non-option-b stepper, a non-positive density or mismatched capacities."""
        if not self.rho_f > 0.0:
            raise ValueError(f"IBMFluid.rho_f must be > 0, got {self.rho_f}")
        if self.stepper.force_solver is None:
            raise ValueError("IBMFluid requires the option b stepper: force_solver must be set")
        if self.stepper.forcing_matrix is not None:
            raise ValueError("IBMFluid markers move: the stepper must not carry an assembled forcing_matrix")
        cap = self.body.weights.shape[0]
        caps = (self.stepper.body.weights.shape[0], self.kinematics.inner_volumes().shape[0])
        if any(c != cap for c in caps):
            raise ValueError(f"IBMFluid marker capacity mismatch: body {cap}, stepper and kinematics {caps}")

    def _step(
        self, fs: PyTree, x0: InterfaceVector, x1: InterfaceVector, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, Load]:
        dtype = jnp.result_type(*self.model.velocity(fs))
        dt_a = jnp.asarray(dt, dtype)
        moved = self.kinematics.markers(x0, x1, dt_a)
        stepper = eqx.tree_at(lambda st: st.body, self.stepper, moved)
        fs1, force, ju0, ju1 = _advance(stepper, self.model, fs, dt_a, params)
        ell = _marker_loads(force, moved.weights, self.kinematics.inner_volumes(), ju0, ju1, dt_a, self.rho_f)
        return fs1, self.kinematics.interface_load(ell)

    @eqx.filter_jit
    def solve(
        self, fs: PyTree, x0: InterfaceVector, x1: InterfaceVector, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, Load]:
        """Take one option b step with the markers moving ``x0 -> x1`` and return the midpoint load.

        Parameters
        ----------
        fs : PyTree
            Fluid state at ``t^n``.
        x0, x1 : Array of shape (n_if,)
            Interface displacement at ``t^n`` and the coupling iterate at ``t^{n+1}``.
        dt : Scalar
            Time step.
        params : PyTree
            Fluid parameters (``{"nu": ...}``).

        Returns
        -------
        tuple of (PyTree, Array of shape (n_if,))
            Fluid state at ``t^{n+1}`` and the load on the structure.
        """
        return self._step(fs, x0, x1, dt, params)

    @eqx.filter_jit
    def interface_work(
        self, fs: PyTree, fs1: PyTree, x0: InterfaceVector, x1: InterfaceVector, dt: ScalarLike, params: Params
    ) -> Scalar:
        """Return ``L . (x1 - x0)`` with ``L`` recomputed from the fluid step (``fs1`` is not needed).

        Parameters
        ----------
        fs : PyTree
            Fluid state at ``t^n``.
        fs1 : PyTree
            Fluid state at ``t^{n+1}`` (unused: the load is recomputed from ``fs``).
        x0, x1 : Array of shape (n_if,)
            Interface displacement at ``t^n`` and ``t^{n+1}``.
        dt : Scalar
            Time step.
        params : PyTree
            Fluid parameters.

        Returns
        -------
        Scalar
            Work of the fluid on the interface over the step.
        """
        _, load = self._step(fs, x0, x1, dt, params)
        return jnp.vdot(load, x1 - x0)

    def ops_per_solve(self) -> int:
        """Return the dependent-chain count of one step (Phase 05 convention, one forcing solve per stage).

        Returns
        -------
        int
            ``3 (ops_per_step / 4 + 2 support^ndim + 4 ceil(log2 N_cells) + 8)``.
        """
        grid = self.model.grid
        ndim = len(grid.shape)
        n_solve = 4 * math.ceil(math.log2(math.prod(grid.shape))) + 8
        return 3 * (self.model.ops_per_step() // 4 + 2 * self.stepper.kernel.support**ndim + n_solve)


def ring_body(
    center: tuple[float, float], radius: float, h: float, capacity: int, dtype: Any, *, retraction: float
) -> LagrangianBody:
    """Return a fixed ring of markers retracted outward (fluid inside the ring), built on Phase 05 ``circle_body``.

    Parameters
    ----------
    center : tuple of float
        Ring centre.
    radius : float
        Nominal wall radius ``R_o > 0``.
    h : float
        Grid spacing ``> 0``.
    capacity : int
        Marker slots, at least ``ceil(2 pi (R_o + r_d) / h)``.
    dtype : dtype-like
        Floating dtype.
    retraction : float
        Outward retraction ``r_d >= 0`` (``RETRACTION_OVER_H h`` for option b).

    Returns
    -------
    LagrangianBody
        ``circle_body(center, R_o + 2 r_d, h, capacity, dtype, retraction=r_d)``: markers on radius ``R_o + r_d``,
        ``n = ceil(2 pi (R_o + r_d) / h)``, weights ``2 pi (R_o + r_d) h / n``, velocity zero (contract section 8
        C03; no Phase 05 edit).

    Raises
    ------
    ValueError
        If ``retraction < 0``, or from ``circle_body`` (``radius``, ``h``, ``capacity``).

    References
    ----------
    - Breugem, W.-P. (2012). doi:10.1016/j.jcp.2012.02.026
    """
    if not retraction >= 0.0:
        raise ValueError(f"ring_body retraction must be >= 0, got {retraction}")
    return circle_body(center, radius + 2.0 * retraction, h, capacity, dtype, retraction=retraction)


def join_bodies(*bodies: LagrangianBody) -> LagrangianBody:
    """Return one marker set holding the slots of ``bodies`` in order (e.g. a moving cylinder and a fixed ring).

    Parameters
    ----------
    *bodies : LagrangianBody
        Marker sets of equal dimension and dtype.

    Returns
    -------
    LagrangianBody
        Capacity ``sum cap_i``; positions, container velocities, volumes, active masks, weights and prescribed
        velocities concatenated; overflow if any input overflowed.

    Raises
    ------
    ValueError
        If no body is given or the dimensions differ.
    """
    if not bodies:
        raise ValueError("join_bodies needs at least one body")
    ndims = {b.markers.ndim for b in bodies}
    if len(ndims) != 1:
        raise ValueError(f"join_bodies needs bodies of one dimension, got {sorted(ndims)}")
    ms = [b.markers for b in bodies]
    markers = ParticleContainer(
        positions=jnp.concatenate([m.positions for m in ms]),
        velocities=jnp.concatenate([m.velocities for m in ms]),
        volumes=jnp.concatenate([m.volumes for m in ms]),
        active=jnp.concatenate([m.active for m in ms]),
        overflow=jnp.any(jnp.stack([m.overflow for m in ms])),
        ndim=ms[0].ndim,
    )
    return LagrangianBody(
        markers=markers,
        weights=jnp.concatenate([b.weights for b in bodies]),
        velocity=jnp.concatenate([b.velocity for b in bodies]),
    )
