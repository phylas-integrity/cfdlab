"""Ghost-cell boundary conditions: periodic, Dirichlet, Neumann, no-slip, inflow, convective outflow, extrapolate.

Discretization: ``GhostBC.pad`` extends the cell data by ``grid.halo`` ghost layers on every axis,
axis by axis (0, 1, 2). Per side, every ghost layer is one value of a single polynomial ``P(s)`` in
the local coordinate ``s`` (distance from the wall along the inward normal in units of the
computational spacing; interior centers at ``s = k + 1/2``, ghosts at ``s = -(j + 1/2)``): Dirichlet,
no-slip and inflow rules fix ``P(0)`` and use degree ``p - 1``; Neumann fixes ``P'(0) = -g h_n`` and
uses degree ``p``; convective outflow extrapolates with degree ``p`` through ``p + 1`` interior
cells; ``Extrapolate`` (the transmissive boundary of Toro 2009, chapter 6) copies the adjacent
interior cell into every ghost layer (zeroth-order extrapolation, closure weights ``w_g = 0``,
``w_0 = 1`` for every layer and order); periodic sides wrap. Weights are exact rationals
(``cfdlab.fd.weights``) converted to floats at apply time, so the data dtype is preserved. On a
``StretchedGrid`` the polynomial lives in the uniform computational coordinate and
``h_n = J_b / n_d`` with ``J_b`` the Jacobian at the wall.

Design order: ghost error ``O(h^p)`` (Dirichlet type) and ``O(h^(p+1))`` (Neumann, outflow), which
keeps the design order ``p`` of an order-``p`` second-derivative operator in solves (contract 5.2).
Direct derivatives in the boundary rows are one order lower for Dirichlet-type ghosts.

AD modes: the fill is affine in the interior data and in the boundary data; forward and reverse mode
are exact, and boundary data callables are differentiable with respect to ``params``. Rules are
static data (callables are static fields: build boundary conditions once, a new lambda retraces).

Invariants: the interior of ``pad(f)`` is ``f.data``; the fill is idempotent; periodic padding
commutes with cyclic shifts; Dirichlet-type ghosts reproduce polynomials of degree ``<= p - 1`` and
Neumann ghosts those of degree ``<= p``; a no-slip wall has zero net normal flux and a zero-flux
Neumann wall zero net diffusive flux, to round-off; corner ghosts are filled but no axis-aligned
stencil reads them.

Limitations: ``UniformGrid`` and ``StretchedGrid`` at location ``"cell"``, and ``StaggeredGrid``
with ``Periodic`` rules only (other domains use the weak family); the fill is stateless, so the
convective outflow rule extrapolates and the Orlanski tendency is provided separately by
``convective_outflow_rate``; ``residual`` raises ``NotImplementedError`` by design. ``Extrapolate``
is first order (a zeroth-order copy) whatever ``order`` is; it has no wall value or wall
derivative, so the three face helpers raise ``ValueError`` for it.

References
----------
- Orlanski, I. (1976). doi:10.1016/0021-9991(76)90023-1
- Gustafsson, B. (1975). doi:10.1090/S0025-5718-1975-0386296-7
- Svard, M. and Nordstrom, J. (2006). doi:10.1016/j.jcp.2006.02.014
- Fornberg, B. (1988). doi:10.1090/S0025-5718-1988-0935077-0
- Toro, E. F. (2009). Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed.
  doi:10.1007/b79761
"""

import functools
from collections.abc import Callable
from fractions import Fraction
from typing import Any, ClassVar, Literal, TypeAlias, cast

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, ScalarLike

from cfdlab.core.interfaces import AbstractBoundaryCondition, Field, Location, Params
from cfdlab.fd.weights import fornberg_weights, solve_rational, staggered_weights
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid

__all__ = [
    "BoundaryData",
    "ConvectiveOutflow",
    "Dirichlet",
    "Extrapolate",
    "GhostBC",
    "Inflow",
    "Neumann",
    "NoSlip",
    "Periodic",
    "SideRule",
    "boundary_face_normal_derivative",
    "boundary_face_values",
    "convective_outflow_rate",
    "interior",
]

BoundaryData: TypeAlias = Callable[[Float[Array, "*face ndim"], ScalarLike, Params], Float[Array, "*face ncomp"]]
"""Callable ``(x_face, t, params) -> values``, ``x_face`` of shape ``(*face, ndim)``, values ``(*face, ncomp)``."""

_ORDERS = (2, 4, 6)
Side: TypeAlias = Literal["low", "high"]


class Periodic(eqx.Module):
    """Final. Periodic wrap (no fields); must appear on both sides of an axis."""


class Dirichlet(eqx.Module):
    """Final. Prescribed boundary value ``u = value(x_face, t, params)``.

    Parameters
    ----------
    value : callable
        ``(x_face, t, params) -> array`` of shape ``(*face, ncomp)`` (static field).
    """

    value: BoundaryData = eqx.field(static=True)


class Neumann(eqx.Module):
    """Final. Prescribed outward normal derivative ``du/dn = flux(x_face, t, params)``.

    Parameters
    ----------
    flux : callable
        ``(x_face, t, params) -> array`` of shape ``(*face, ncomp)`` (static field).
    """

    flux: BoundaryData = eqx.field(static=True)


class NoSlip(eqx.Module):
    """Final. Wall with prescribed velocity (zeros for a fixed wall), one entry per component.

    Parameters
    ----------
    wall_velocity : tuple of float
        Wall value of each component.
    """

    wall_velocity: tuple[float, ...] = eqx.field(static=True)

    def __init__(self, wall_velocity: tuple[float | int, ...]) -> None:
        self.wall_velocity = tuple(float(v) for v in wall_velocity)


class Inflow(eqx.Module):
    """Final. Prescribed inflow state ``u = profile(x_face, t, params)``.

    Parameters
    ----------
    profile : callable
        ``(x_face, t, params) -> array`` of shape ``(*face, ncomp)`` (static field).
    """

    profile: BoundaryData = eqx.field(static=True)


class ConvectiveOutflow(eqx.Module):
    """Final. Convective outflow ``u_t + c du/dn = 0``; the ghost fill is pure extrapolation.

    Parameters
    ----------
    speed : float
        Convection speed ``c > 0`` (validated by ``GhostBC``).
    """

    speed: float = eqx.field(static=True)

    def __init__(self, speed: float | int) -> None:
        self.speed = float(speed)


class Extrapolate(eqx.Module):
    """Final. Transmissive boundary: every ghost cell copies the adjacent interior cell (no fields).

    Notes
    -----
    Zeroth-order extrapolation ``u_{-1-j} = u_0`` and ``u_{n+j} = u_{n-1}`` for every ghost layer
    ``j`` and every closure order (weights ``w_g = 0``, ``w_0 = 1``); used for the outflow
    boundaries of Riemann problems (Toro 2009, chapter 6). There is no wall datum, so
    ``boundary_face_values``, ``boundary_face_normal_derivative`` and ``convective_outflow_rate``
    raise ``ValueError`` on an ``Extrapolate`` side.

    References
    ----------
    - Toro (2009), chapter 6. doi:10.1007/b79761
    """


SideRule: TypeAlias = Periodic | Dirichlet | Neumann | NoSlip | Inflow | ConvectiveOutflow | Extrapolate


# --------------------------------------------------------------------------------------------
# exact closure weights
# --------------------------------------------------------------------------------------------


def _s_ghost(j: int) -> Fraction:
    return Fraction(-(2 * j + 1), 2)


@functools.cache
def _dirichlet_weights(p: int, j: int) -> tuple[float, tuple[float, ...]]:
    """Lagrange weights of ghost ``j`` on the nodes ``s = 0`` (datum) and ``k + 1/2``, ``k < p - 1``."""
    pts = (Fraction(0), *(Fraction(2 * k + 1, 2) for k in range(p - 1)))
    w = [float(x) for x in fornberg_weights(0, _s_ghost(j), pts)]
    return w[0], tuple(w[1:])


@functools.cache
def _outflow_weights(p: int, j: int) -> tuple[float, tuple[float, ...]]:
    """Lagrange extrapolation weights of ghost ``j`` on ``s = k + 1/2``, ``k = 0..p`` (no datum)."""
    pts = tuple(Fraction(2 * k + 1, 2) for k in range(p + 1))
    return 0.0, tuple(float(x) for x in fornberg_weights(0, _s_ghost(j), pts))


@functools.cache
def _neumann_weights(p: int, j: int) -> tuple[float, tuple[float, ...]]:
    """Weights of ghost ``j`` on ``P'(0)`` (datum) and ``u_k``, ``k < p`` (rational Hermite-type solve)."""
    n = p + 1
    rows = [tuple(Fraction(1) if m == 1 else Fraction(0) for m in range(n))]
    rows += [tuple(Fraction(2 * k + 1, 2) ** m for m in range(n)) for k in range(p)]
    a = tuple(rows)
    s = _s_ghost(j)
    out: list[float] = []
    for i in range(n):
        rhs = tuple(Fraction(1) if r == i else Fraction(0) for r in range(n))
        c = solve_rational(a, rhs)
        out.append(float(sum(cm * s**m for m, cm in enumerate(c))))
    return out[0], tuple(out[1:])


def _closure_weights(rule: SideRule, p: int, j: int) -> tuple[float, tuple[float, ...]]:
    if isinstance(rule, Extrapolate):
        return 0.0, (1.0,)
    if isinstance(rule, Neumann):
        return _neumann_weights(p, j)
    if isinstance(rule, ConvectiveOutflow):
        return _outflow_weights(p, j)
    return _dirichlet_weights(p, j)


# --------------------------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------------------------


def _wall_spacing(grid: UniformGrid | StretchedGrid, axis: int, side: Side) -> float | Float[Array, ""]:
    """Return ``h_n``: ``h`` on a uniform grid, ``J_b / n_d`` on a stretched grid."""
    if isinstance(grid, UniformGrid):
        return grid.spacing[axis]
    jac = grid.jacobian(cast(Location, f"face{axis}"))
    idx = tuple(0 if k == axis and side == "low" else -1 if k == axis else 0 for k in range(grid.ndim))
    return jac[(*idx, axis)] / grid.shape[axis]


def _centers(grid: UniformGrid | StretchedGrid, axis: int, lo: int, hi: int, dtype: Any) -> Float[Array, " _"]:
    """Cell-center coordinates for indices ``lo..hi-1`` along ``axis`` (ghost indices included)."""
    n = grid.shape[axis]
    i = jnp.arange(lo, hi, dtype=dtype)
    if isinstance(grid, UniformGrid):
        return grid.lower[axis] + grid.spacing[axis] * (i + 0.5)
    return grid.map((i + 0.5) / n, axis).astype(dtype)


def _face_coordinates(
    grid: UniformGrid | StretchedGrid, halo: int, axis: int, side: Side, dtype: Any
) -> Float[Array, "*face ndim"]:
    """Wall-face coordinates; earlier axes span the padded extent (ghost rows), later axes the interior."""
    vecs = []
    for k in range(grid.ndim):
        if k < axis:
            vecs.append(_centers(grid, k, -halo, grid.shape[k] + halo, dtype))
        elif k > axis:
            vecs.append(_centers(grid, k, 0, grid.shape[k], dtype))
    mesh = list(jnp.meshgrid(*vecs, indexing="ij")) if vecs else []
    face_shape = tuple(v.shape[0] for v in vecs)
    wall = grid.lower[axis] if side == "low" else grid.upper[axis]
    comps = [jnp.full(face_shape, wall, dtype=dtype) if k == axis else mesh.pop(0) for k in range(grid.ndim)]
    return jnp.stack(comps, axis=-1)


def _datum(
    rule: SideRule,
    grid: UniformGrid | StretchedGrid,
    halo: int,
    axis: int,
    side: Side,
    like: Float[Array, "..."],
    t: ScalarLike,
    params: Params,
) -> Float[Array, "..."]:
    """Boundary datum for the closure: wall value ``g`` (Dirichlet type) or ``P'(0) = -g h_n`` (Neumann)."""
    if isinstance(rule, NoSlip):
        return jnp.broadcast_to(jnp.asarray(rule.wall_velocity, dtype=like.dtype), like.shape)
    x = _face_coordinates(grid, halo, axis, side, like.dtype)
    if isinstance(rule, Dirichlet):
        raw = rule.value(x, t, params)
    elif isinstance(rule, Inflow):
        raw = rule.profile(x, t, params)
    else:
        assert isinstance(rule, Neumann)
        raw = -rule.flux(x, t, params) * _wall_spacing(grid, axis, side)
    return jnp.broadcast_to(jnp.asarray(raw), like.shape).astype(like.dtype)


# --------------------------------------------------------------------------------------------
# the ghost boundary condition
# --------------------------------------------------------------------------------------------


class GhostBC(AbstractBoundaryCondition):
    """Final. Ghost-cell boundary condition with one rule per side of every axis.

    Parameters
    ----------
    rules : tuple of (low, high) rule pairs
        One pair per grid axis; each rule is ``Periodic``, ``Dirichlet``, ``Neumann``, ``NoSlip``,
        ``Inflow``, ``ConvectiveOutflow`` or ``Extrapolate``.
    order : int
        Closure design order ``p``, one of 2, 4, 6.

    Raises
    ------
    ValueError
        At construction if ``order`` is not 2, 4 or 6, ``Periodic``
        appears on one side of an axis only, or a ``ConvectiveOutflow`` speed is not positive.
        From ``pad`` if the number of rule pairs differs from the grid dimension, ``grid.halo < order // 2``,
        the location or domain is unsupported, a ``NoSlip`` length differs from the component count,
        ``Periodic`` needs more cells than the axis has, or an axis is too short for the closure stencil.

    Notes
    -----
    Dirichlet-type ghost ``j``: ``P_j = w_g g + sum_k w_k u_k`` with ``P`` of degree ``p - 1``
    through ``P(0) = g`` and ``P(k + 1/2) = u_k``, ``k = 0..p-2``. Neumann: degree ``p``,
    ``P'(0) = -g h_n``, ``P(k + 1/2) = u_k``, ``k = 0..p-1``. Convective outflow: degree ``p``
    through ``u_0..u_p``. Axis ``d`` ghost slabs span the already padded extent of axes ``< d``.

    References
    ----------
    - Gustafsson, B. (1975). doi:10.1090/S0025-5718-1975-0386296-7
    - Svard, M. and Nordstrom, J. (2006). doi:10.1016/j.jcp.2006.02.014

    Examples
    --------
    >>> g = UniformGrid(shape=(4,), lower=(0.0,), upper=(1.0,), halo=1)
    >>> bc = GhostBC(rules=((Periodic(), Periodic()),), order=2)
    >>> bc.kind
    'ghost'
    """

    kind: ClassVar[Literal["ghost", "weak", "particle"]] = "ghost"
    rules: tuple[tuple[SideRule, SideRule], ...]
    order: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if self.order not in _ORDERS:
            raise ValueError(f"order must be one of {_ORDERS}, got {self.order}")
        for d, pair in enumerate(self.rules):
            low, high = pair
            if isinstance(low, Periodic) != isinstance(high, Periodic):
                raise ValueError(f"Periodic must appear on both sides of axis {d} or on neither, got {pair!r}")
            for r in pair:
                if isinstance(r, ConvectiveOutflow) and not r.speed > 0.0:
                    raise ValueError(f"ConvectiveOutflow speed must be > 0, got {r.speed}")

    def _validate(self, f: Field) -> UniformGrid | StretchedGrid | StaggeredGrid:
        """Check the static preconditions of ``pad`` and return the typed grid."""
        grid = f.domain
        if not isinstance(grid, UniformGrid | StretchedGrid | StaggeredGrid):
            raise ValueError(
                f"GhostBC supports UniformGrid, StretchedGrid and StaggeredGrid, got {type(grid).__name__} "
                "(use the weak family for other domains)"
            )
        if len(self.rules) != grid.ndim:
            raise ValueError(f"rules has {len(self.rules)} entries but the grid has {grid.ndim} axes")
        if grid.halo < self.order // 2:
            raise ValueError(f"grid.halo={grid.halo} is smaller than order // 2 = {self.order // 2}")
        if isinstance(grid, StaggeredGrid):
            if not all(isinstance(r, Periodic) for pair in self.rules for r in pair):
                raise ValueError("a StaggeredGrid supports only Periodic rules")
            for d, flag in enumerate(grid.periodic):
                if not flag:
                    raise ValueError(
                        f"Periodic rule on axis {d} but grid.periodic[{d}] is False: a wall axis cannot wrap"
                    )
                if grid.halo > grid.shape[d]:
                    raise ValueError(f"Periodic needs halo <= n_d, got halo={grid.halo}, n_{d}={grid.shape[d]}")
            return grid
        if f.location != "cell":
            raise ValueError(f"GhostBC needs location 'cell' on this grid, got {f.location!r}")
        ncomp = f.data.shape[-1]
        for d, pair in enumerate(self.rules):
            for r in pair:
                if isinstance(r, NoSlip) and len(r.wall_velocity) != ncomp:
                    raise ValueError(
                        f"wall_velocity has {len(r.wall_velocity)} entries but the field has {ncomp} components"
                    )
                if isinstance(r, Periodic) and grid.halo > grid.shape[d]:
                    raise ValueError(f"Periodic needs halo <= n_d, got halo={grid.halo}, n_{d}={grid.shape[d]}")
                need = {Neumann: self.order, ConvectiveOutflow: self.order + 1, Extrapolate: 1}.get(
                    type(r), self.order - 1
                )
                if not isinstance(r, Periodic) and grid.shape[d] < need:
                    raise ValueError(f"axis {d} needs {need} interior cells for this closure, got {grid.shape[d]}")
        return grid

    def pad(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, "..."]:
        """Return the field data extended by ``grid.halo`` ghost layers on every grid axis.

        Parameters
        ----------
        f : Field
            Interior field of shape ``(*pts, ncomp)``.
        t : Scalar
            Time passed to boundary data callables.
        params : PyTree
            Parameters passed to boundary data callables.

        Returns
        -------
        Array of shape ``(n_0 + 2 halo, ..., ncomp)``
            Padded data, same dtype as ``f.data``; the interior is ``f.data``.

        Raises
        ------
        ValueError
            See the class docstring.
        """
        grid = self._validate(f)
        halo = grid.halo
        p = self.order
        arr = f.data
        for d, (low, high) in enumerate(self.rules):
            if isinstance(low, Periodic):
                n = arr.shape[d]
                lo_slab = jnp.take(arr, jnp.arange(n - halo, n), axis=d)
                hi_slab = jnp.take(arr, jnp.arange(0, halo), axis=d)
                arr = jnp.concatenate([lo_slab, arr, hi_slab], axis=d)
                continue
            assert isinstance(grid, UniformGrid | StretchedGrid)
            n = grid.shape[d]
            slabs: list[Float[Array, ...]] = []
            sides: tuple[tuple[Side, SideRule], ...] = (("low", low), ("high", high))
            for side, rule in sides:
                nk = {Neumann: p, ConvectiveOutflow: p + 1, Extrapolate: 1}.get(type(rule), p - 1)
                pts = [jnp.take(arr, k if side == "low" else n - 1 - k, axis=d) for k in range(nk)]
                g = (
                    None
                    if isinstance(rule, ConvectiveOutflow | Extrapolate)
                    else _datum(rule, grid, halo, d, side, pts[0], t, params)
                )
                ghosts = []
                for j in range(halo):
                    wg, wu = _closure_weights(rule, p, j)
                    val = sum(w * u for w, u in zip(wu, pts, strict=True))
                    if g is not None:
                        val = val + wg * g
                    ghosts.append(val)
                slabs.append(jnp.stack(ghosts[::-1] if side == "low" else ghosts, axis=d))
            arr = jnp.concatenate([slabs[0], arr, slabs[1]], axis=d)
        return arr

    def residual(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, " ndof"]:
        """Not provided: the ghost family implements ``pad``.

        Parameters
        ----------
        f : Field
            Unused.
        t : Scalar
            Unused.
        params : PyTree
            Unused.

        Returns
        -------
        Array of shape (ndof,)
            Never returns.

        Raises
        ------
        NotImplementedError
            Always, by design (use ``cfdlab.bc.weak`` for residual-based conditions).
        """
        raise NotImplementedError("GhostBC implements pad; weak boundary residuals live in cfdlab.bc.weak")


# --------------------------------------------------------------------------------------------
# helpers on padded arrays
# --------------------------------------------------------------------------------------------


def interior(padded: Float[Array, "..."], halo: int, ndim: int) -> Float[Array, "..."]:
    """Strip ``halo`` ghost layers from each of the leading ``ndim`` axes.

    Parameters
    ----------
    padded : Array
        Padded data, trailing axes are components.
    halo : int
        Ghost width (non-negative).
    ndim : int
        Number of grid axes.

    Returns
    -------
    Array
        The interior block, shape ``(n_0, ..., n_{ndim-1}, *trailing)``.

    Raises
    ------
    ValueError
        If ``halo < 0``, ``ndim`` exceeds the array rank, or an axis has no interior.
    """
    if halo < 0:
        raise ValueError(f"halo must be >= 0, got {halo}")
    if ndim > padded.ndim:
        raise ValueError(f"ndim={ndim} exceeds the array rank {padded.ndim}")
    if any(padded.shape[d] <= 2 * halo for d in range(ndim)):
        raise ValueError(f"padded shape {padded.shape} has no interior for halo={halo}")
    return padded[tuple(slice(halo, padded.shape[d] - halo) for d in range(ndim))]


def _face_stencil(
    bc: GhostBC,
    padded: Float[Array, "..."],
    grid: UniformGrid | StretchedGrid,
    axis: int,
    side: Side,
    weights: tuple[Fraction, ...],
) -> Float[Array, "..."]:
    """Apply ``p`` staggered weights across the wall face (ghosts and interior), interior on other axes."""
    if not 0 <= axis < grid.ndim:
        raise ValueError(f"axis must satisfy 0 <= axis < {grid.ndim}, got {axis}")
    if axis < len(bc.rules) and isinstance(bc.rules[axis][0 if side == "low" else 1], Extrapolate):
        raise ValueError(f"axis {axis} side {side!r} has rule Extrapolate, which has no wall value or derivative")
    p, hh = bc.order, grid.halo
    m = p // 2
    if hh < m:
        raise ValueError(f"grid.halo={hh} is smaller than order // 2 = {m}")
    n = grid.shape[axis]
    if padded.shape[axis] != n + 2 * hh:
        raise ValueError(f"padded axis {axis} has {padded.shape[axis]} points, expected {n + 2 * hh}")
    start = hh - m if side == "low" else hh + n - m
    acc = None
    for i, w in enumerate(weights):
        idx = tuple(start + i if k == axis else slice(hh, padded.shape[k] - hh) for k in range(grid.ndim))
        term = float(w) * padded[idx]
        acc = term if acc is None else acc + term
    assert acc is not None
    return acc


def boundary_face_values(
    bc: GhostBC, padded: Float[Array, "..."], grid: UniformGrid | StretchedGrid, axis: int, side: Side
) -> Float[Array, "*face ncomp"]:
    """Wall-face values from the order-``p`` midpoint interpolant over ghosts and interior cells.

    Parameters
    ----------
    bc : GhostBC
        Supplies the design order ``p``.
    padded : Array
        Output of ``bc.pad`` for ``grid``.
    grid : UniformGrid or StretchedGrid
        The grid the data were padded for.
    axis : int
        Wall-normal axis.
    side : {"low", "high"}
        Wall side.

    Returns
    -------
    Array of shape ``(*face, ncomp)``
        Face values over the interior cells of the other axes; equal to the datum for Dirichlet-type
        walls (to round-off).

    Raises
    ------
    ValueError
        If ``axis`` or ``side`` is invalid, ``grid.halo < p // 2``, the padded extent is inconsistent or
        the rule on that side is ``Extrapolate``.
    """
    return _face_stencil(bc, padded, grid, axis, side, staggered_weights(bc.order, 0)[1])


def boundary_face_normal_derivative(
    bc: GhostBC, padded: Float[Array, "..."], grid: UniformGrid | StretchedGrid, axis: int, side: Side
) -> Float[Array, "*face ncomp"]:
    """Outward normal derivative ``du/dn`` at the wall from the order-``p`` staggered stencil.

    Parameters
    ----------
    bc, padded, grid, axis, side
        As in ``boundary_face_values``.

    Returns
    -------
    Array of shape ``(*face, ncomp)``
        ``(+-1 / h_n) sum_j w_j u_j`` (minus on the low side); equal to the Neumann flux ``g`` for
        Neumann walls (to round-off).

    Raises
    ------
    ValueError
        As in ``boundary_face_values``.
    """
    raw = _face_stencil(bc, padded, grid, axis, side, staggered_weights(bc.order, 1)[1])
    hn = jnp.asarray(_wall_spacing(grid, axis, side), dtype=raw.dtype)
    return raw / hn if side == "high" else -raw / hn


def convective_outflow_rate(
    bc: GhostBC, padded: Float[Array, "..."], grid: UniformGrid | StretchedGrid, axis: int, side: Side
) -> Float[Array, "*face ncomp"]:
    """Orlanski boundary tendency ``u_t = -c du/dn`` from the extrapolated ghosts.

    Parameters
    ----------
    bc, padded, grid, axis, side
        As in ``boundary_face_values``; the rule on that side must be ``ConvectiveOutflow``.

    Returns
    -------
    Array of shape ``(*face, ncomp)``
        ``-c * boundary_face_normal_derivative``; ``O(h^p)`` accurate for ``u = F(x - c t)``.

    Raises
    ------
    ValueError
        If the rule on that side is not ``ConvectiveOutflow`` or the arguments are invalid.
    """
    if not 0 <= axis < len(bc.rules):
        raise ValueError(f"axis must satisfy 0 <= axis < {len(bc.rules)}, got {axis}")
    rule = bc.rules[axis][0 if side == "low" else 1]
    if not isinstance(rule, ConvectiveOutflow):
        raise ValueError(f"axis {axis} side {side!r} has rule {type(rule).__name__}, expected ConvectiveOutflow")
    return -rule.speed * boundary_face_normal_derivative(bc, padded, grid, axis, side)
