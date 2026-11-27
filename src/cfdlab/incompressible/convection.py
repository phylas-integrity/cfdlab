"""Second-order MAC convection and viscous operators and the discrete enstrophy.

Discretization: Morinishi et al. (1998) second-order staggered forms on a ``StaggeredGrid`` (1 to 3
dimensions). With ``bar^k`` the two-point average along axis ``k`` and ``delta_k`` the two-point
difference divided by ``h_k``, component ``d`` of the convection term is

- divergence form ``C_d = sum_k delta_k(bar^d(u_k) bar^k(u_d))``,
- advective form ``C_d = sum_k bar^k(bar^d(u_k) delta_k u_d)``,
- skew-symmetric form, half their sum.

The viscous operator is the three-point Laplacian of every component,
``L u_d = sum_k (u_d[i + e_k] - 2 u_d[i] + u_d[i - e_k]) / h_k^2``. Every operator reads the padded
velocity of ``StaggeredVelocityBC.pad_velocity`` (``halo >= 1``) and returns unpadded face arrays of
shape ``point_shape(grid, "face{d}")``; on a wall axis the two boundary-face slabs of the normal
component are boundary data and their values are zero.

Design order: 2 (all forms and the viscous operator, on smooth periodic fields).

AD modes: polynomial (quadratic or linear) in the velocity, so forward and reverse mode are exact.

Invariants (periodic axes): ``<u, C_skew(u)>_W = 0`` for every ``u``; ``<u, C_div(u)>_W = 0`` and
``<u, C_adv(u)>_W = 0`` for discretely divergence-free ``u``; ``sum_W C_div(u)_d = 0`` (momentum);
``<u, L u>_W = -mac_enstrophy(u)`` (summation by parts), with ``<a, b>_W`` the face inner product of
weight ``prod_k h_k`` on the unknown faces (docs/design/phase-05.md section 2.2).

Limitations: uniform ``StaggeredGrid`` only; the energy identities are claimed for periodic axes;
on wall axes ``mac_enstrophy`` sums the differences over every interval that touches an unknown
point (no boundary-term identity is claimed there).

References
----------
- Harlow, F. H. and Welch, J. E. (1965). doi:10.1063/1.1761178
- Morinishi, Y., Lund, T. S., Vasilyev, O. V. and Moin, P. (1998). doi:10.1006/jcph.1998.5962
"""

from typing import Literal, TypeAlias

import jax.numpy as jnp
from jaxtyping import Array, Float, Scalar

from cfdlab.core.field import point_shape
from cfdlab.core.interfaces import Location
from cfdlab.grids.staggered import StaggeredGrid

__all__ = ["ConvectionForm", "mac_convection", "mac_enstrophy", "mac_viscous"]

ConvectionForm: TypeAlias = Literal["divergence", "advective", "skew"]
_MAC: TypeAlias = tuple[Float[Array, "..."], ...]


def _face(d: int) -> Location:
    return ("face0", "face1", "face2")[d]


def _check(up: tuple[Float[Array, "..."], ...], grid: StaggeredGrid) -> int:
    """Validate the padded velocity against the grid and return the halo width."""
    h = grid.halo
    if h < 1:
        raise ValueError(f"MAC operators need grid.halo >= 1, got {h}")
    if len(up) != grid.ndim:
        raise ValueError(f"expected {grid.ndim} velocity components, got {len(up)}")
    for d, a in enumerate(up):
        want = tuple(s + 2 * h for s in point_shape(grid, _face(d)))
        if a.shape != want:
            raise ValueError(f"padded component {d} must have shape {want}, got {a.shape}")
    return h


def _take(a: Float[Array, "..."], out: tuple[int, ...], h: int, off: dict[int, int]) -> Float[Array, "..."]:
    """Window of the padded array ``a`` of shape ``out`` shifted by ``off[axis]`` points."""
    idx = tuple(slice(h + off.get(ax, 0), h + off.get(ax, 0) + n) for ax, n in enumerate(out))
    return a[idx]


def _zero_boundary(c: Float[Array, "..."], d: int, grid: StaggeredGrid) -> Float[Array, "..."]:
    """Zero the boundary-data faces of component ``d`` on a wall axis."""
    if grid.periodic[d]:
        return c
    c = c.at[(slice(None),) * d + (0,)].set(0.0)
    return c.at[(slice(None),) * d + (-1,)].set(0.0)


def _component(up: _MAC, d: int, grid: StaggeredGrid, h: int, form: str) -> Float[Array, "..."]:
    """Divergence (``form == "divergence"``) or advective convection of component ``d``."""
    out = point_shape(grid, _face(d))
    sp = grid.spacing
    ud = up[d]

    total = jnp.zeros(out, ud.dtype)
    for k in range(grid.ndim):
        uk = up[k]
        if k == d:
            # bar^d u_d at cell centers c = i - 1 (lo) and c = i (hi) along d
            lo = 0.5 * (_take(ud, out, h, {d: -1}) + _take(ud, out, h, {d: 0}))
            hi = 0.5 * (_take(ud, out, h, {d: 0}) + _take(ud, out, h, {d: 1}))
            if form == "divergence":
                total = total + (hi * hi - lo * lo) / sp[d]
            else:
                dlo = (_take(ud, out, h, {d: 0}) - _take(ud, out, h, {d: -1})) / sp[d]
                dhi = (_take(ud, out, h, {d: 1}) - _take(ud, out, h, {d: 0})) / sp[d]
                total = total + 0.5 * (lo * dlo + hi * dhi)
            continue
        # edge quantities at node i along d and nodes J = i (index 0) and J = i + 1 (index 1) along k
        bar_d_uk = [0.5 * (_take(uk, out, h, {d: -1, k: j}) + _take(uk, out, h, {d: 0, k: j})) for j in (0, 1)]
        if form == "divergence":
            bar_k_ud = [0.5 * (_take(ud, out, h, {k: j - 1}) + _take(ud, out, h, {k: j})) for j in (0, 1)]
            total = total + (bar_d_uk[1] * bar_k_ud[1] - bar_d_uk[0] * bar_k_ud[0]) / sp[k]
        else:
            delta_k_ud = [(_take(ud, out, h, {k: j}) - _take(ud, out, h, {k: j - 1})) / sp[k] for j in (0, 1)]
            total = total + 0.5 * (bar_d_uk[0] * delta_k_ud[0] + bar_d_uk[1] * delta_k_ud[1])
    return _zero_boundary(total, d, grid)


def mac_convection(up: tuple[Float[Array, "..."], ...], grid: StaggeredGrid, form: ConvectionForm) -> _MAC:
    """Return the second-order MAC convection term ``C(u)`` in the requested form.

    Parameters
    ----------
    up : tuple of arrays
        Padded velocity from ``StaggeredVelocityBC.pad_velocity``: component ``d`` of shape
        ``point_shape(grid, "face{d}")`` plus ``2 grid.halo`` per axis.
    grid : StaggeredGrid
        Grid of the velocity (``halo >= 1``).
    form : {"divergence", "advective", "skew"}
        Discrete form of ``(u . grad) u``.

    Returns
    -------
    tuple of arrays
        Component ``d`` of shape ``point_shape(grid, "face{d}")``, zero on wall boundary faces.

    Raises
    ------
    ValueError
        If ``grid.halo < 1``, the number of components is not ``grid.ndim`` or a padded shape is wrong.

    Notes
    -----
    Divergence form ``C_d = sum_k delta_k(bar^d(u_k) bar^k(u_d))``, advective form
    ``C_d = sum_k bar^k(bar^d(u_k) delta_k u_d)``, skew form ``(C_div + C_adv) / 2`` (Morinishi et
    al. 1998, eqs. for the second-order staggered schemes). The skew form satisfies
    ``<u, C_skew(u)>_W = 0`` on periodic axes for every ``u``.

    References
    ----------
    - Morinishi, Y., Lund, T. S., Vasilyev, O. V. and Moin, P. (1998). doi:10.1006/jcph.1998.5962

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> g = StaggeredGrid(shape=(4, 4), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, True), halo=1)
    >>> up = (jnp.ones((6, 6)), jnp.zeros((6, 6)))
    >>> float(jnp.max(jnp.abs(mac_convection(up, g, "skew")[0])))
    0.0
    """
    h = _check(up, grid)
    if form == "skew":
        return tuple(
            0.5 * (_component(up, d, grid, h, "divergence") + _component(up, d, grid, h, "advective"))
            for d in range(grid.ndim)
        )
    return tuple(_component(up, d, grid, h, form) for d in range(grid.ndim))


def mac_viscous(up: tuple[Float[Array, "..."], ...], grid: StaggeredGrid) -> _MAC:
    """Return the three-point Laplacian ``L u`` of every MAC velocity component.

    Parameters
    ----------
    up, grid
        As in ``mac_convection``.

    Returns
    -------
    tuple of arrays
        Component ``d`` of shape ``point_shape(grid, "face{d}")``, zero on wall boundary faces.

    Raises
    ------
    ValueError
        As in ``mac_convection``.

    Notes
    -----
    ``L u_d = sum_k (u_d[i + e_k] - 2 u_d[i] + u_d[i - e_k]) / h_k^2``, second order. On periodic axes
    ``<u, L u>_W = -mac_enstrophy(u)`` by summation by parts.

    References
    ----------
    - Harlow, F. H. and Welch, J. E. (1965). doi:10.1063/1.1761178
    """
    h = _check(up, grid)
    sp = grid.spacing
    res: list[Float[Array, ...]] = []
    for d, ud in enumerate(up):
        out = point_shape(grid, _face(d))
        c = _take(ud, out, h, {})
        lap = jnp.zeros(out, ud.dtype)
        for k in range(grid.ndim):
            lap = lap + (_take(ud, out, h, {k: 1}) - 2.0 * c + _take(ud, out, h, {k: -1})) / sp[k] ** 2
        res.append(_zero_boundary(lap, d, grid))
    return tuple(res)


def mac_enstrophy(up: tuple[Float[Array, "..."], ...], grid: StaggeredGrid) -> Scalar:
    """Return the discrete enstrophy ``sum_d sum_k prod(h) |delta_k u_d|^2``.

    Parameters
    ----------
    up, grid
        As in ``mac_convection``.

    Returns
    -------
    Scalar
        Non-negative enstrophy in the dtype of the velocity.

    Raises
    ------
    ValueError
        As in ``mac_convection``.

    Notes
    -----
    For component ``d`` and axis ``k`` the sum runs over every interval ``[i, i + e_k]`` that touches
    an unknown face (all faces of periodic axes, interior faces of the normal component on a wall
    axis, cells and their ghosts for tangential components) and over the unknown faces transverse to
    ``k``. With ``delta_k u = (u[i + e_k] - u[i]) / h_k`` this is the quadratic form of ``-L`` on
    periodic axes: ``<u, L u>_W = -mac_enstrophy(u)``.

    References
    ----------
    - Morinishi, Y., Lund, T. S., Vasilyev, O. V. and Moin, P. (1998). doi:10.1006/jcph.1998.5962
    """
    h = _check(up, grid)
    sp = grid.spacing
    w = 1.0
    for s in sp:
        w *= s
    total = jnp.zeros((), up[0].dtype)
    for d, ud in enumerate(up):
        n = point_shape(grid, _face(d))
        for k in range(grid.ndim):
            idx: list[slice] = []
            for ax, m in enumerate(n):
                wall_normal = ax == d and not grid.periodic[ax]
                if ax == k:
                    # lower points of the intervals: periodic j = 0..m-1; wall normal j = 0..m-2;
                    # wall tangential j = -1..m-1
                    lo = 0 if (grid.periodic[ax] or wall_normal) else -1
                    hi = m - 1 if wall_normal else m
                    idx.append(slice(h + lo, h + hi + 1))
                elif wall_normal:
                    idx.append(slice(h + 1, h + m - 1))
                else:
                    idx.append(slice(h, h + m))
            a = ud[tuple(idx)]
            diff = jnp.diff(a, axis=k) / sp[k]
            total = total + w * jnp.sum(diff * diff)
    return total
