"""MAC mimetic operators on a ``StaggeredGrid``: gradient, divergence, 2D curl and the Laplacian.

Discretization: the Harlow-Welch marker-and-cell layout. Cell scalars live at ``"cell"``, velocity
component ``d`` at ``"face{d}"`` and the 2D streamfunction and vorticity at ``"node"``. Every
operator is a two-point difference over one cell width, so all are second order. Periodic axes wrap
(face ``i`` lies between cells ``i - 1`` and ``i``; the periodic seam closes face 0). Wall axes carry
no-penetration walls: the gradient on the boundary faces is zero (homogeneous Neumann for cell
scalars), and the wall-normal face values are degrees of freedom of the divergence. The curl
sets boundary-node vorticity on wall axes to zero (free-slip, symmetry-plane convention).

Design order: 2 (truncation error ``O(h^2)`` for smooth fields, with the wall-face gradient
exactly zero by construction).

AD modes: every operator is linear in its inputs and built from slicing, ``jnp.roll`` and
differences, so forward and reverse mode are exact; the grid carries no array leaves.

Invariants (discrete, to round-off): ``div(curl psi) = 0`` and ``curl(grad p) = 0`` in 2D;
``div(grad p)`` equals ``MACLaplacian(p)``; the Laplacian is symmetric, negative semi-definite
with the constants as its one-dimensional null space; the volume-weighted divergence of a field with
zero wall-normal wall faces sums to zero.

Limitations: the curl and its potential are 2D only (a 3D vector potential and vorticity live on
edges and ``Location`` has no edge locations; contract section 13, IC-2); uniform spacing only.

References
----------
- Harlow, F. H. and Welch, J. E. (1965). Physics of Fluids 8, 2182. doi:10.1063/1.1761178
- Lipnikov, K., Manzini, G. and Shashkov, M. (2014). Mimetic finite difference method.
  J. Comput. Phys. 257, 1163. doi:10.1016/j.jcp.2013.07.031
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, ScalarLike

from cfdlab.core.field import make_field
from cfdlab.core.interfaces import AbstractOperator, Field, Location, Params
from cfdlab.grids.staggered import StaggeredGrid

__all__ = ["MACLaplacian", "mac_curl", "mac_curl_potential", "mac_divergence", "mac_gradient"]

_FACES: tuple[Location, ...] = ("face0", "face1", "face2")


def _grid(f: Field) -> StaggeredGrid:
    g = f.domain
    if not isinstance(g, StaggeredGrid):
        raise ValueError(f"MAC operators need a StaggeredGrid, got {type(g).__name__}")
    return g


def _diff_to_upper(a: Float[Array, "..."], axis: int, periodic: bool) -> Float[Array, "..."]:
    """Return ``a[i + 1] - a[i]`` along ``axis`` (wrapped if periodic, else one point shorter)."""
    if periodic:
        return jnp.roll(a, -1, axis=axis) - a
    n = a.shape[axis]
    return jnp.take(a, jnp.arange(1, n), axis=axis) - jnp.take(a, jnp.arange(0, n - 1), axis=axis)


def _diff_to_lower(a: Float[Array, "..."], axis: int, periodic: bool) -> Float[Array, "..."]:
    """Return ``a[i] - a[i - 1]`` along ``axis`` (wrapped if periodic, else interior points only)."""
    if periodic:
        return a - jnp.roll(a, 1, axis=axis)
    return _diff_to_upper(a, axis, False)


def _zero_ends(a: Float[Array, "..."], axis: int) -> Float[Array, "..."]:
    """Pad ``a`` with one zero slab at each end of ``axis``."""
    shape = list(a.shape)
    shape[axis] = 1
    z = jnp.zeros(tuple(shape), a.dtype)
    return jnp.concatenate([z, a, z], axis=axis)


def mac_gradient(p: Field) -> tuple[Field, ...]:
    """Gradient of a cell scalar onto the faces.

    Parameters
    ----------
    p : Field
        Field at ``"cell"`` on a ``StaggeredGrid``.

    Returns
    -------
    tuple of Field
        Component ``d`` at ``"face{d}"``, ``(p_i - p_{i-1}) / h_d``, zero on wall faces.

    Raises
    ------
    ValueError
        If the domain is not a ``StaggeredGrid`` or the location is not ``"cell"``.

    Notes
    -----
    .. math:: (G_d p)_{i} = (p_i - p_{i-1}) / h_d
    """
    g = _grid(p)
    if p.location != "cell":
        raise ValueError(f"mac_gradient needs location 'cell', got {p.location!r}")
    out: list[Field] = []
    for d in range(g.ndim):
        diff = _diff_to_lower(p.data, d, g.periodic[d]) / g.spacing[d]
        if not g.periodic[d]:
            diff = _zero_ends(diff, d)
        names = tuple(f"d{n}/dx{d}" for n in p.names)
        out.append(make_field(diff, g, _FACES[d], names))
    return tuple(out)


def mac_divergence(u: tuple[Field, ...]) -> Field:
    """Divergence of face velocities onto cell centers.

    Parameters
    ----------
    u : tuple of Field
        One single-component field per axis, component ``d`` at ``"face{d}"``.

    Returns
    -------
    Field
        ``"cell"`` field named ``"div"``, ``sum_d (u_{d,i+1} - u_{d,i}) / h_d``.

    Raises
    ------
    ValueError
        If the tuple length differs from ``ndim``, a location is not ``"face{d}"``, a field has
        more than one component, or the domain is not a ``StaggeredGrid``.
    """
    if len(u) == 0:
        raise ValueError("mac_divergence needs one face field per axis, got an empty tuple")
    g = _grid(u[0])
    if len(u) != g.ndim:
        raise ValueError(f"expected {g.ndim} face fields, got {len(u)}")
    total = None
    for d, ud in enumerate(u):
        if ud.location != _FACES[d] or ud.domain != g:
            raise ValueError(f"component {d} must live at 'face{d}' on the same grid, got {ud.location!r}")
        if ud.data.shape[-1] != 1:
            raise ValueError(f"component {d} must have one component, got {ud.data.shape[-1]}")
        term = _diff_to_upper(ud.data[..., 0], d, g.periodic[d]) / g.spacing[d]
        total = term if total is None else total + term
    assert total is not None
    return make_field(total[..., None], g, "cell", ("div",))


def _require_2d(g: StaggeredGrid, what: str) -> None:
    if g.ndim != 2:
        raise ValueError(f"{what} is 2D only (a 3D potential lives on edges), got ndim={g.ndim}")


def mac_curl_potential(psi: Field) -> tuple[Field, Field]:
    """Velocity from a 2D streamfunction, ``u = dpsi/dy``, ``v = -dpsi/dx``.

    Parameters
    ----------
    psi : Field
        Single-component field at ``"node"`` on a 2D ``StaggeredGrid``.

    Returns
    -------
    tuple of Field
        ``u`` at ``"face0"`` and ``v`` at ``"face1"``; ``div`` of the pair is zero to round-off.

    Raises
    ------
    ValueError
        If ``ndim != 2``, the location is not ``"node"``, or the field has several components.
    """
    g = _grid(psi)
    _require_2d(g, "mac_curl_potential")
    if psi.location != "node" or psi.data.shape[-1] != 1:
        raise ValueError("mac_curl_potential needs a single-component field at 'node'")
    a = psi.data[..., 0]
    h0, h1 = g.spacing
    u = _diff_to_upper(a, 1, g.periodic[1]) / h1
    v = -_diff_to_upper(a, 0, g.periodic[0]) / h0
    return (
        make_field(u[..., None], g, "face0", ("u",)),
        make_field(v[..., None], g, "face1", ("v",)),
    )


def mac_curl(u: tuple[Field, Field]) -> Field:
    """Vorticity ``omega = dv/dx - du/dy`` of 2D face velocities at the nodes.

    Parameters
    ----------
    u : tuple of Field
        ``u`` at ``"face0"`` and ``v`` at ``"face1"``, single component each.

    Returns
    -------
    Field
        ``"node"`` field named ``"omega"``; boundary nodes of wall axes are set to zero.

    Raises
    ------
    ValueError
        If ``ndim != 2`` or the inputs are not the two face fields of one ``StaggeredGrid``.
    """
    g = _grid(u[0])
    _require_2d(g, "mac_curl")
    if u[0].location != "face0" or u[1].location != "face1" or u[1].domain != g:
        raise ValueError("mac_curl needs (face0, face1) fields on the same grid")
    if u[0].data.shape[-1] != 1 or u[1].data.shape[-1] != 1:
        raise ValueError("mac_curl needs single-component fields")
    h0, h1 = g.spacing
    dvdx = _diff_to_lower(u[1].data[..., 0], 0, g.periodic[0]) / h0
    dudy = _diff_to_lower(u[0].data[..., 0], 1, g.periodic[1]) / h1
    if not g.periodic[0]:
        dvdx = _zero_ends(dvdx, 0)
    if not g.periodic[1]:
        dudy = _zero_ends(dudy, 1)
    omega = dvdx - dudy
    mask = jnp.ones(omega.shape, omega.dtype)
    if not g.periodic[0]:
        mask = mask.at[0, :].set(0.0).at[-1, :].set(0.0)
    if not g.periodic[1]:
        mask = mask.at[:, 0].set(0.0).at[:, -1].set(0.0)
    return make_field((omega * mask)[..., None], g, "node", ("omega",))


class MACLaplacian(AbstractOperator):
    r"""Final. Direct 5-point (2D) or 7-point (3D) Laplacian of a cell scalar on a ``StaggeredGrid``.

    Implements ``AbstractOperator``. Periodic axes wrap; wall axes use the homogeneous Neumann
    closure ``p_{-1} = p_0`` (zero wall-face gradient), so the operator equals
    ``mac_divergence(mac_gradient(p))`` and is symmetric, negative semi-definite with the constants
    as null space.

    Raises
    ------
    ValueError
        On call, if the field is not a ``"cell"`` field on a ``StaggeredGrid``.

    Notes
    -----
    .. math:: (L p)_i = \sum_d (p_{i+e_d} - 2 p_i + p_{i-e_d}) / h_d^2
    """

    order: int | None = eqx.field(static=True, init=False, default=2)
    stencil_width: int | None = eqx.field(static=True, init=False, default=3)

    def __call__(self, u: Field, t: ScalarLike, params: Params) -> Field:
        """Apply the Laplacian; ``t`` and ``params`` are unused (the operator is constant)."""
        g = _grid(u)
        if u.location != "cell":
            raise ValueError(f"MACLaplacian needs location 'cell', got {u.location!r}")
        a = u.data
        out = jnp.zeros_like(a)
        for d in range(g.ndim):
            n = a.shape[d]
            if g.periodic[d]:
                up, dn = jnp.roll(a, -1, axis=d), jnp.roll(a, 1, axis=d)
            else:
                last, first = jnp.array([n - 1]), jnp.array([0])
                up = jnp.concatenate([jnp.take(a, jnp.arange(1, n), axis=d), jnp.take(a, last, axis=d)], axis=d)
                dn = jnp.concatenate([jnp.take(a, first, axis=d), jnp.take(a, jnp.arange(0, n - 1), axis=d)], axis=d)
            out = out + (up - 2.0 * a + dn) / g.spacing[d] ** 2
        return make_field(out, g, "cell", tuple(f"lap({n})" for n in u.names))
