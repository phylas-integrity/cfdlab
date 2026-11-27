"""Immersed-boundary transfer operators: interpolation ``J`` and spreading ``S`` with regularized deltas.

Discretization: Lagrangian markers ``X_k`` with weights ``Delta V_k`` (arc length times ``h`` in 2D) and an
Eulerian scalar field on any point set of a ``StaggeredGrid`` (``"cell"``, ``"node"``, ``"face{d}"``). With
``delta_h(x) = prod_d phi(x_d / h_d) / h_d`` and a kernel ``phi`` of ``cfdlab.ibm.kernels``:

``J u(X_k) = sum_x u(x) delta_h(x - X_k) prod_d h_d``,  ``S F(x) = sum_k F_k delta_h(x - X_k) Delta V_k``.

Each marker gathers (``J``) or scatters (``S``, ``.at[].add``) a fixed ``support^ndim`` stencil whose
first index per axis is ``floor(s - support / 2) + 1`` for the continuous index ``s = (X - x_0) / h``
of the point set, so every shape is static. Periodic axes wrap the indices; on a wall axis a stencil
that leaves the point set is an ``eqx.error_if`` runtime error. Inactive marker slots contribute zero.
``S`` is implemented independently of ``J`` (not as ``jax.linear_transpose``), so their adjointness is a
tested identity, not a construction.

Design order: not applicable (transfer operators). The kernel moments make ``J`` exact on linear fields
away from walls (second-order interpolation of smooth fields; Peskin 2002, section 6).

AD modes: linear in ``u`` and in ``F``; differentiable in the marker positions because the kernels are
``C^1`` (the stencil indices are piecewise constant and carry no tangent). Forward and reverse mode,
``jit`` and ``vmap`` are supported.

Invariants (P05-C13): ``<J u, F>_markers = <u, S F>_W`` with ``<a, b>_markers = sum_k Delta V_k a_k b_k``
and ``<u, f>_W = sum_x prod(h) u f``, i.e. ``S = W_grid^{-1} J^T W_markers``; total force
``sum_x S F prod(h) = sum_k F_k Delta V_k`` (partition of unity) and torque (zero first moment);
translation by whole cells commutes with ``S``; for one marker ``J S`` does not depend on its sub-cell
offset (constant ``sum phi^2``).

Limitations: uniform spacing (the ``StaggeredGrid`` limitation); scalar fields (one component, apply
per velocity component on its own face set); grid and markers of equal dimension 1 to 3.

References
----------
- Peskin, C. S. (2002). The immersed boundary method. Acta Numerica 11, 479-517.
  doi:10.1017/S0962492902000077
- Roma, A. M., Peskin, C. S. and Berger, M. J. (1999). An adaptive version of the immersed boundary
  method. J. Comput. Phys. 153, 509-534. doi:10.1006/jcph.1999.6293
- Uhlmann, M. (2005). An immersed boundary method with direct forcing for the simulation of particulate
  flows. J. Comput. Phys. 209, 448-476. doi:10.1016/j.jcp.2005.03.017 (marker weights)
"""

import math
from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from cfdlab.core.field import make_field
from cfdlab.core.interfaces import Field, Location
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.kernels import AbstractDeltaKernel
from cfdlab.particles.container import ParticleContainer, add_particles, empty_container

__all__ = ["LagrangianBody", "circle_body", "interpolate", "spread"]

_WALL_MSG = "an immersed-boundary marker stencil crosses a wall of a non-periodic axis"


class LagrangianBody(eqx.Module):
    """Final. Immersed-boundary markers with quadrature weights and a prescribed velocity.

    Parameters
    ----------
    markers : ParticleContainer
        Marker positions and active mask (fixed capacity ``cap``).
    weights : Array of shape ``(cap,)``
        Marker weights ``Delta V_k`` (arc length times ``h`` in 2D).
    velocity : Array of shape ``(cap, ndim)``
        Prescribed marker velocity ``U_b``.

    Raises
    ------
    ValueError
        If ``weights`` or ``velocity`` is inconsistent with the capacity and dimension of ``markers``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> body = circle_body((0.5, 0.5), 0.1, 1.0 / 32, 32, jnp.float64)
    >>> body.weights.shape, body.velocity.shape
    ((32,), (32, 2))
    """

    markers: ParticleContainer
    weights: Float[Array, " cap"]
    velocity: Float[Array, "cap ndim"]

    def __check_init__(self) -> None:
        """Validate the shapes against the marker container."""
        cap, ndim = self.markers.positions.shape
        if self.weights.shape != (cap,):
            raise ValueError(f"weights must have shape {(cap,)}, got {self.weights.shape}")
        if self.velocity.shape != (cap, ndim):
            raise ValueError(f"velocity must have shape {(cap, ndim)}, got {self.velocity.shape}")


def circle_body(
    center: tuple[float, float], radius: float, h: float, capacity: int, dtype: Any, *, retraction: float = 0.0
) -> LagrangianBody:
    """Return a stationary circle of ``n = ceil(2 pi (radius - retraction) / h)`` equally spaced markers.

    Parameters
    ----------
    center : tuple of float
        Circle centre ``(x_c, y_c)``.
    radius : float
        Circle radius, ``> 0``.
    h : float
        Grid spacing, ``> 0``; the marker spacing is ``2 pi radius / n <= h``.
    capacity : int
        Marker slots, ``>= n``; slots beyond ``n`` are inactive with zero weight.
    dtype : dtype-like
        Floating dtype of the positions, weights and velocity.
    retraction : float, optional
        Inward retraction ``r_d`` of the marker circle, ``0 <= r_d < radius`` (default 0): the markers sit on the
        circle of radius ``radius - r_d``. The regularized delta smears the interface over the kernel support, so
        a body with markers on its true surface acts as a slightly larger body (a first-order effective-diameter
        bias); Breugem (2012) retracts the markers inward to remove it. ``r_d`` is a property of the kernel and
        the force model, calibrated against a flow with an exact solution (it is not a free fit parameter).

    Returns
    -------
    LagrangianBody
        Markers ``X_k = center + (radius - r_d) (cos theta_k, sin theta_k)``, ``theta_k = 2 pi k / n``, weights
        ``Delta V_k = (2 pi (radius - r_d) / n) h`` and velocity zero.

    Raises
    ------
    ValueError
        If ``radius <= 0``, ``h <= 0``, ``retraction`` outside ``[0, radius)`` or ``capacity < n``.

    References
    ----------
    - Breugem, W.-P. (2012). A second-order accurate immersed boundary method for fully resolved simulations of
      particle-laden flows. J. Comput. Phys. 231, 4469-4498. doi:10.1016/j.jcp.2012.02.026

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> int(circle_body((0.0, 0.0), 1.0, 0.5, 20, jnp.float64).markers.active.sum())
    13
    """
    if not radius > 0.0:
        raise ValueError(f"radius must be > 0, got {radius}")
    if not h > 0.0:
        raise ValueError(f"h must be > 0, got {h}")
    if not 0.0 <= retraction < radius:
        raise ValueError(f"retraction must satisfy 0 <= retraction < radius={radius}, got {retraction}")
    radius = radius - retraction
    n = math.ceil(2.0 * math.pi * radius / h)
    if capacity < n:
        raise ValueError(f"capacity={capacity} is smaller than the number of markers n={n}")
    dt = jnp.dtype(dtype)
    theta = 2.0 * math.pi * jnp.arange(n, dtype=dt) / n
    pos = jnp.stack([center[0] + radius * jnp.cos(theta), center[1] + radius * jnp.sin(theta)], axis=-1)
    dv = jnp.full((n,), 2.0 * math.pi * radius / n * h, dt)
    markers = add_particles(empty_container(capacity, 2, dt), pos, jnp.zeros_like(pos), dv, jnp.ones((n,), bool))
    weights = jnp.where(markers.active, markers.volumes, jnp.zeros_like(markers.volumes))
    return LagrangianBody(markers=markers, weights=weights, velocity=jnp.zeros((capacity, 2), dt))


def _layout(grid: StaggeredGrid, location: Location) -> tuple[tuple[float, int], ...]:
    """Per axis ``(x_0, count)``: first point coordinate and number of points of ``location``."""
    if location == "cell":
        centred = (True,) * grid.ndim
    elif location == "node":
        centred = (False,) * grid.ndim
    elif location in ("face0", "face1", "face2") and int(location[-1]) < grid.ndim:
        d = int(location[-1])
        centred = tuple(k != d for k in range(grid.ndim))
    else:
        raise ValueError(f"location {location!r} is not a point set of a {grid.ndim}D StaggeredGrid")
    out: list[tuple[float, int]] = []
    for k, c in enumerate(centred):
        h = grid.spacing[k]
        n = grid.shape[k]
        out.append((grid.lower[k] + 0.5 * h, n) if c else (grid.lower[k], n if grid.periodic[k] else n + 1))
    return tuple(out)


def _stencil(
    body: LagrangianBody, kernel: AbstractDeltaKernel, grid: StaggeredGrid, location: Location, dtype: Any
) -> tuple[tuple[Int[Array, "cap ..."], ...], Float[Array, "cap ..."], Bool[Array, ""]]:
    """Return broadcast stencil indices, tensor-product weights ``prod_d phi(r_d)`` and the wall-crossing flag."""
    ndim = grid.ndim
    if body.markers.ndim != ndim:
        raise ValueError(f"markers have ndim={body.markers.ndim} but the grid has ndim={ndim}")
    layout = _layout(grid, location)
    width = kernel.support
    x = body.markers.positions.astype(dtype)
    cap = x.shape[0]
    offs = jnp.arange(width)
    idx: list[Int[Array, "cap ..."]] = []
    weight = jnp.where(body.markers.active, 1.0, 0.0).astype(dtype).reshape((cap,) + (1,) * ndim)
    crossing = jnp.zeros((cap,), bool)
    for k, (x0, count) in enumerate(layout):
        s = (x[:, k] - x0) / grid.spacing[k]
        base = jnp.floor(s - 0.5 * width).astype(jnp.int32) + 1
        i = base[:, None] + offs[None, :]
        w = kernel.phi(s[:, None] - i.astype(dtype))
        if grid.periodic[k]:
            i = jnp.mod(i, count)
        else:
            crossing = crossing | (base < 0) | (base + width - 1 > count - 1)
        shape = (cap, *(width if a == k else 1 for a in range(ndim)))
        idx.append(jnp.broadcast_to(i.reshape(shape), (cap,) + (width,) * ndim))
        weight = weight * w.reshape(shape)
    bad = jnp.any(crossing & body.markers.active)
    return tuple(idx), weight, bad


def _scalar_data(u: Field) -> tuple[StaggeredGrid, Float[Array, "*pts"]]:
    """Return the grid of ``u`` and its single component; raise ValueError otherwise."""
    grid = u.domain
    if not isinstance(grid, StaggeredGrid):
        raise ValueError(f"interpolate needs a field on a StaggeredGrid, got {type(grid).__name__}")
    if u.data.shape[-1] != 1:
        raise ValueError(f"interpolate needs a field with one component, got {u.data.shape[-1]} components {u.names}")
    return grid, u.data[..., 0]


def interpolate(u: Field, body: LagrangianBody, kernel: AbstractDeltaKernel) -> Float[Array, " cap"]:
    r"""Return ``J u(X_k) = sum_x u(x) delta_h(x - X_k) prod(h)`` at every marker slot.

    Parameters
    ----------
    u : Field
        Scalar field (one component) on a point set of a ``StaggeredGrid``.
    body : LagrangianBody
        Markers; inactive slots return zero.
    kernel : AbstractDeltaKernel
        One-dimensional kernel ``phi``.

    Returns
    -------
    Array of shape ``(cap,)``
        Interpolated values in the dtype of ``u.data``.

    Raises
    ------
    ValueError
        If ``u`` is not a scalar field on a ``StaggeredGrid`` or the marker and grid dimensions differ.
    EquinoxRuntimeError
        At run time if an active marker's stencil crosses a wall of a non-periodic axis.

    Notes
    -----
    .. math::

        (J u)_k = \sum_{x} u(x) \prod_d \phi\Big(\frac{x_d - X_{k,d}}{h_d}\Big)

    over the ``support^ndim`` stencil of marker ``k``.

    References
    ----------
    - Peskin, C. S. (2002). doi:10.1017/S0962492902000077

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.core.field import make_field
    >>> from cfdlab.ibm.kernels import Peskin4
    >>> g = StaggeredGrid(shape=(8, 8), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, True), halo=1)
    >>> u = make_field(jnp.ones((8, 8, 1)), g, "cell", ("u",))
    >>> body = circle_body((0.5, 0.5), 0.2, 1.0 / 8, 16, jnp.float64)
    >>> round(float(interpolate(u, body, Peskin4())[0]), 12)
    1.0
    """
    grid, data = _scalar_data(u)
    idx, weight, bad = _stencil(body, kernel, grid, u.location, data.dtype)
    axes = tuple(range(1, grid.ndim + 1))
    out = jnp.sum(data[idx] * weight, axis=axes)
    return eqx.error_if(out, bad, _WALL_MSG)


def spread(
    values: Float[Array, " cap"],
    body: LagrangianBody,
    kernel: AbstractDeltaKernel,
    grid: StaggeredGrid,
    location: Location,
) -> Field:
    r"""Return ``S F(x) = sum_k F_k delta_h(x - X_k) Delta V_k`` on the points of ``location``.

    Parameters
    ----------
    values : Array of shape ``(cap,)``
        Marker values ``F_k``; inactive slots are ignored.
    body : LagrangianBody
        Markers and weights ``Delta V_k``.
    kernel : AbstractDeltaKernel
        One-dimensional kernel ``phi``.
    grid : StaggeredGrid
        Target grid.
    location : Location
        ``"cell"``, ``"node"`` or ``"face{d}"`` with ``d < grid.ndim``.

    Returns
    -------
    Field
        One-component field named ``"f"`` at ``location``, dtype of ``values``.

    Raises
    ------
    ValueError
        If the location is not a point set of ``grid`` or the marker and grid dimensions differ.
    EquinoxRuntimeError
        At run time if an active marker's stencil crosses a wall of a non-periodic axis.

    Notes
    -----
    .. math::

        (S F)(x) = \sum_k F_k \, \Delta V_k \prod_d \frac{1}{h_d} \phi\Big(\frac{x_d - X_{k,d}}{h_d}\Big)

    scattered with ``.at[].add``; implemented independently of ``interpolate``.

    References
    ----------
    - Peskin, C. S. (2002). doi:10.1017/S0962492902000077

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.ibm.kernels import Roma3
    >>> g = StaggeredGrid(shape=(8, 8), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, True), halo=1)
    >>> body = circle_body((0.5, 0.5), 0.2, 1.0 / 8, 16, jnp.float64)
    >>> spread(jnp.ones(16), body, Roma3(), g, "face0").data.shape
    (8, 8, 1)
    """
    idx, weight, bad = _stencil(body, kernel, grid, location, values.dtype)
    shape = tuple(count for _, count in _layout(grid, location))
    scale = (values * body.weights.astype(values.dtype)) / math.prod(grid.spacing)
    contrib = scale.reshape((-1,) + (1,) * grid.ndim) * weight
    out = jnp.zeros(shape, values.dtype).at[idx].add(contrib)
    out = eqx.error_if(out, bad, _WALL_MSG)
    return make_field(out[..., None], grid, location, ("f",))
