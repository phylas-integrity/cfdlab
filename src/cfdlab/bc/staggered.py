"""Boundary conditions for marker-and-cell (staggered) velocity and cell scalars.

Discretization: ``StaggeredVelocityBC`` fills ``grid.halo`` ghost layers of each MAC velocity
component, axis by axis (0 first, so corner ghosts are filled but never read by axis-aligned
stencils). Per side of an axis ``k`` and component ``d``, every ghost is one value of a polynomial
``P(s)`` in the local coordinate ``s`` (distance from the wall along the inward normal in units of
``h_k``). Tangential components (``d != k``) sit at cell centers ``s = j + 1/2`` along ``k``, ghosts
at ``s = -(j + 1/2)``: ``NoSlip`` and ``Inflow`` fix ``P(0)`` (degree ``p - 1``), ``FreeSlip`` fixes
``P'(0) = 0`` (degree ``p``), ``ConvectiveOutflow`` extrapolates with degree ``p`` (the Phase 01
closures of ``cfdlab.bc.ghost``). The normal component (``d == k``) sits on faces ``s = 0, 1, ...``;
its boundary faces ``s = 0`` hold boundary data (``apply_normal``: wall-normal velocity of the wall,
the inflow datum, 0 for free slip, the degree of freedom for convective outflow) and its ghosts
``s = -(j + 1)`` are the degree ``p - 1`` extrapolation through ``s = 0..p-1``. On a
``ConvectiveOutflow`` side the boundary-face tendency is Orlanski's ``u_t = -c du/dn`` with the
order-``p`` one-sided difference on the faces ``s = 0..p`` (``outflow_tendency``).
``StaggeredScalarBC`` applies the Phase 01 ``GhostBC`` to cell scalars on ``uniform_twin(grid)``.

Design order: tangential ghosts ``O(h^p)`` (Dirichlet type) and ``O(h^(p+1))`` (free slip,
outflow); the outflow tendency is ``O(h^p)``. Order 2 reproduces wall-normal profiles of degree 1
(Couette) and order 4 profiles up to degree 3 (Poiseuille) at round-off.

AD modes: every fill is affine in the velocity and in the boundary data, so forward and reverse
mode are exact; boundary data callables are differentiable with respect to ``params``. Rules are
static data (callables are static fields: build boundary conditions once).

Invariants: ``pad_velocity(u)`` equals ``pad`` of each component of ``apply_normal(u)``; the fill
is idempotent; the order-2 homogeneous no-slip tangential ghost is ``-u_0`` (symmetric viscous
operator), the order-4 one is not; interior rows of three-point operators never read normal-axis
ghosts beyond a boundary face or corner ghosts.

Limitations: ``StaggeredGrid`` only; orders 2 and 4; ``Periodic`` exactly on the periodic axes of
the grid; ``Inflow`` profiles return one entry per velocity component; ``residual`` raises
``NotImplementedError`` by design.

References
----------
- Harlow, F. H. and Welch, J. E. (1965). doi:10.1063/1.1761178
- Orlanski, I. (1976). doi:10.1016/0021-9991(76)90023-1
- Fornberg, B. (1988). doi:10.1090/S0025-5718-1988-0935077-0
"""

import functools
from fractions import Fraction
from typing import ClassVar, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, ScalarLike

from cfdlab.bc.ghost import ConvectiveOutflow, GhostBC, Inflow, NoSlip, Periodic, SideRule
from cfdlab.core.field import point_shape
from cfdlab.core.interfaces import AbstractBoundaryCondition, AbstractDomain, Field, Location, Params
from cfdlab.fd.weights import fornberg_weights, solve_rational
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.uniform import UniformGrid

__all__ = ["FreeSlip", "StaggeredScalarBC", "StaggeredVelocityBC", "VelocitySide", "uniform_twin"]

_ORDERS = (2, 4)
_Side: TypeAlias = Literal["low", "high"]
_MAC: TypeAlias = tuple[Float[Array, "..."], ...]


class FreeSlip(eqx.Module):
    """Final. Free-slip wall: zero normal velocity, zero normal derivative of the tangential components."""


VelocitySide: TypeAlias = Periodic | NoSlip | FreeSlip | Inflow | ConvectiveOutflow


# --------------------------------------------------------------------------------------------
# exact closure weights
# --------------------------------------------------------------------------------------------


def _half(k: int) -> Fraction:
    return Fraction(2 * k + 1, 2)


def _kind(rule: VelocitySide) -> str:
    if isinstance(rule, FreeSlip):
        return "freeslip"
    if isinstance(rule, ConvectiveOutflow):
        return "outflow"
    return "dirichlet"


def _need(kind: str, p: int) -> int:
    """Interior cells the tangential closure reads (also covers the normal-axis stencils)."""
    return {"freeslip": p, "outflow": p + 1}.get(kind, p - 1)


@functools.cache
def _tangential_weights(kind: str, p: int, j: int) -> tuple[float, tuple[float, ...]]:
    """Weights of tangential ghost ``j`` on the datum and on ``u_k`` (cell centers ``s = k + 1/2``)."""
    s = -_half(j)
    if kind == "dirichlet":
        w = fornberg_weights(0, s, (Fraction(0), *(_half(k) for k in range(p - 1))))
        return float(w[0]), tuple(float(x) for x in w[1:])
    if kind == "outflow":
        return 0.0, tuple(float(x) for x in fornberg_weights(0, s, tuple(_half(k) for k in range(p + 1))))
    n = p + 1  # free slip: degree p through P'(0) = 0 and P(k + 1/2) = u_k, k < p
    rows = (tuple(Fraction(1) if m == 1 else Fraction(0) for m in range(n)),)
    rows += tuple(tuple(_half(k) ** m for m in range(n)) for k in range(p))
    out: list[float] = []
    for i in range(1, n):
        c = solve_rational(rows, tuple(Fraction(1) if r == i else Fraction(0) for r in range(n)))
        out.append(float(sum(cm * s**m for m, cm in enumerate(c))))
    return 0.0, tuple(out)


@functools.cache
def _normal_weights(p: int, j: int) -> tuple[float, ...]:
    """Degree ``p - 1`` extrapolation of normal ghost ``j`` (``s = -(j + 1)``) through faces ``s = 0..p-1``."""
    return tuple(float(x) for x in fornberg_weights(0, Fraction(-(j + 1)), tuple(Fraction(i) for i in range(p))))


@functools.cache
def _outflow_derivative_weights(p: int) -> tuple[float, ...]:
    """Order-``p`` one-sided first derivative at ``s = 0`` on the faces ``s = 0..p``."""
    return tuple(float(x) for x in fornberg_weights(1, Fraction(0), tuple(Fraction(i) for i in range(p + 1))))


# --------------------------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------------------------


def _axis_points(grid: StaggeredGrid, d: int, m: int, padded: bool, dtype: jnp.dtype) -> Float[Array, " _"]:
    """Coordinates of component ``d`` along axis ``m`` (faces on ``m == d``, centers otherwise)."""
    n = grid.shape[m]
    npts, off = ((n if grid.periodic[m] else n + 1), 0.0) if m == d else (n, 0.5)
    lo, hi = (-grid.halo, npts + grid.halo) if padded else (0, npts)
    return grid.lower[m] + grid.spacing[m] * (jnp.arange(lo, hi, dtype=dtype) + off)


def _wall_coordinates(grid: StaggeredGrid, d: int, k: int, side: _Side, dtype: jnp.dtype) -> Float[Array, "*face ndim"]:
    """Wall points of the axis-``k`` ghost slab of component ``d`` (axes ``< k`` span the padded extent)."""
    vecs = [_axis_points(grid, d, m, m < k, dtype) for m in range(grid.ndim) if m != k]
    mesh = iter(jnp.meshgrid(*vecs, indexing="ij")) if vecs else iter(())
    shape = tuple(v.shape[0] for v in vecs)
    wall = grid.lower[k] if side == "low" else grid.upper[k]
    return jnp.stack([jnp.full(shape, wall, dtype=dtype) if m == k else next(mesh) for m in range(grid.ndim)], -1)


def _side_index(side: _Side, i: int, n: int) -> int:
    return i if side == "low" else n - 1 - i


def uniform_twin(grid: StaggeredGrid) -> UniformGrid:
    """Return the ``UniformGrid`` with the cells of a staggered grid (same shape, bounds, halo).

    Parameters
    ----------
    grid : StaggeredGrid
        Staggered grid; its periodic flags are dropped.

    Returns
    -------
    UniformGrid
        ``UniformGrid(grid.shape, grid.lower, grid.upper, grid.halo)``.

    Raises
    ------
    ValueError
        If ``grid`` is not a ``StaggeredGrid``.
    """
    if not isinstance(grid, StaggeredGrid):
        raise ValueError(f"uniform_twin needs a StaggeredGrid, got {type(grid).__name__}")
    return UniformGrid(shape=grid.shape, lower=grid.lower, upper=grid.upper, halo=grid.halo)


# --------------------------------------------------------------------------------------------
# velocity boundary condition
# --------------------------------------------------------------------------------------------


def _face(d: int) -> Location:
    return ("face0", "face1", "face2")[d]


class StaggeredVelocityBC(AbstractBoundaryCondition):
    """Final. Ghost-cell boundary condition for MAC velocity, one rule pair per axis.

    Parameters
    ----------
    rules : tuple of (low, high) rule pairs
        One pair per grid axis; each rule is ``Periodic``, ``NoSlip``, ``FreeSlip``, ``Inflow`` or
        ``ConvectiveOutflow``. ``NoSlip.wall_velocity`` and ``Inflow`` profiles carry one entry
        per velocity component.
    order : int
        Tangential closure order ``p``, 2 or 4.

    Raises
    ------
    ValueError
        At construction if ``order`` is not 2 or 4, ``Periodic`` appears on one side of an axis
        only, or a ``ConvectiveOutflow`` speed is not positive. From every method if the number of
        rule pairs differs from ``grid.ndim``, a ``Periodic`` rule sits on a non-periodic grid axis
        or a non-periodic rule on a periodic axis, ``grid.halo < order // 2``, a ``NoSlip`` wall
        velocity has the wrong length, an axis is shorter than the closure stencil, the location
        is not ``face{d}`` (``pad``) or a component shape is wrong (state methods).

    Notes
    -----
    Tangential ghost ``j`` on a Dirichlet-type side: ``P_j = w_g g + sum_k w_k u_k`` with ``P`` of
    degree ``p - 1``, ``P(0) = g``, ``P(k + 1/2) = u_k``; free slip: degree ``p``, ``P'(0) = 0``;
    outflow: degree ``p`` through ``u_0..u_p``. Normal ghost ``j``: degree ``p - 1`` through the
    faces ``s = 0..p-1``. Outflow tendency: ``u_t = (c / h_n) sum_i w_i u_i`` with ``w`` the
    one-sided first-derivative weights on ``s = 0..p`` (equal to ``-c du/dn``, outward ``n``).

    References
    ----------
    - Harlow, F. H. and Welch, J. E. (1965). doi:10.1063/1.1761178
    - Orlanski, I. (1976). doi:10.1016/0021-9991(76)90023-1

    Examples
    --------
    >>> bc = StaggeredVelocityBC(rules=((Periodic(), Periodic()), (NoSlip((0.0, 0.0)), FreeSlip())), order=4)
    >>> bc.kind
    'ghost'
    """

    kind: ClassVar[Literal["ghost", "weak", "particle"]] = "ghost"
    rules: tuple[tuple[VelocitySide, VelocitySide], ...]
    order: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if self.order not in _ORDERS:
            raise ValueError(f"order must be one of {_ORDERS}, got {self.order}")
        for k, (low, high) in enumerate(self.rules):
            if isinstance(low, Periodic) != isinstance(high, Periodic):
                raise ValueError(f"Periodic must appear on both sides of axis {k} or on neither, got {(low, high)!r}")
            for r in (low, high):
                if isinstance(r, ConvectiveOutflow) and not r.speed > 0.0:
                    raise ValueError(f"ConvectiveOutflow speed must be > 0, got {r.speed}")

    def _check_grid(self, grid: AbstractDomain) -> StaggeredGrid:
        """Check the grid-dependent rules and return the typed grid."""
        if not isinstance(grid, StaggeredGrid):
            raise ValueError(f"StaggeredVelocityBC needs a StaggeredGrid, got {type(grid).__name__}")
        if len(self.rules) != grid.ndim:
            raise ValueError(f"rules has {len(self.rules)} entries but the grid has {grid.ndim} axes")
        if grid.halo < self.order // 2:
            raise ValueError(f"grid.halo={grid.halo} is smaller than order // 2 = {self.order // 2}")
        for k, pair in enumerate(self.rules):
            if isinstance(pair[0], Periodic) and not grid.periodic[k]:
                raise ValueError(f"Periodic rule on axis {k} but grid.periodic[{k}] is False")
            if not isinstance(pair[0], Periodic) and grid.periodic[k]:
                raise ValueError(f"non-periodic rule on axis {k} but grid.periodic[{k}] is True")
            n = grid.shape[k]
            if grid.periodic[k] and grid.halo > n:
                raise ValueError(f"axis {k} is shorter than the periodic halo: n={n}, halo={grid.halo}")
            for r in pair:
                if isinstance(r, NoSlip) and len(r.wall_velocity) != grid.ndim:
                    raise ValueError(f"wall_velocity has {len(r.wall_velocity)} entries, expected {grid.ndim}")
                need = _need(_kind(r), self.order)
                if not isinstance(r, Periodic) and n < need:
                    raise ValueError(f"axis {k} needs {need} cells for the order-{self.order} closure, got {n}")
        return grid

    def _check_state(self, u: _MAC, grid: AbstractDomain) -> StaggeredGrid:
        """Check the grid rules and the component count and shapes of a MAC velocity."""
        g = self._check_grid(grid)
        if len(u) != g.ndim:
            raise ValueError(f"velocity has {len(u)} components, expected {g.ndim}")
        for d, ud in enumerate(u):
            want = point_shape(g, _face(d))
            if tuple(ud.shape) != want:
                raise ValueError(f"component {d} has shape {tuple(ud.shape)}, expected {want}")
        return g

    def _set_normal(
        self, ud: Float[Array, "*f"], d: int, grid: StaggeredGrid, t: ScalarLike, params: Params
    ) -> Float[Array, "*f"]:
        """Overwrite the boundary-face slabs of component ``d`` on its own axis from the rules."""
        if grid.periodic[d]:
            return ud
        n = ud.shape[d]
        sides: tuple[tuple[_Side, VelocitySide], ...] = (("low", self.rules[d][0]), ("high", self.rules[d][1]))
        for side, rule in sides:
            if isinstance(rule, ConvectiveOutflow):
                continue
            i = _side_index(side, 0, n)
            idx = tuple(i if m == d else slice(None) for m in range(grid.ndim))
            slab = ud[idx]
            if isinstance(rule, NoSlip):
                val = jnp.full_like(slab, rule.wall_velocity[d])
            elif isinstance(rule, FreeSlip):
                val = jnp.zeros_like(slab)
            else:
                assert isinstance(rule, Inflow)
                x = jnp.take(grid.coordinates(_face(d)), i, axis=d).astype(ud.dtype)
                val = jnp.broadcast_to(rule.profile(x, t, params)[..., d], slab.shape).astype(ud.dtype)
            ud = ud.at[idx].set(val)
        return ud

    def _tangential_datum(
        self,
        rule: VelocitySide,
        grid: StaggeredGrid,
        d: int,
        k: int,
        side: _Side,
        like: Float[Array, "..."],
        t: ScalarLike,
        params: Params,
    ) -> Float[Array, "..."]:
        """Wall value ``P(0)`` of component ``d`` on the axis-``k`` side (``NoSlip`` or ``Inflow``)."""
        if isinstance(rule, NoSlip):
            return jnp.full_like(like, rule.wall_velocity[d])
        assert isinstance(rule, Inflow)
        x = _wall_coordinates(grid, d, k, side, like.dtype)
        return jnp.broadcast_to(rule.profile(x, t, params)[..., d], like.shape).astype(like.dtype)

    def _pad_component(
        self, ud: Float[Array, "*f"], d: int, grid: StaggeredGrid, t: ScalarLike, params: Params
    ) -> Float[Array, "..."]:
        """Boundary faces from the rules, then ghost layers on every axis (axis 0 first)."""
        arr = self._set_normal(ud, d, grid, t, params)
        hh, p = grid.halo, self.order
        for k, (low, high) in enumerate(self.rules):
            n = arr.shape[k]
            if isinstance(low, Periodic):
                lo_slab = jnp.take(arr, jnp.arange(n - hh, n), axis=k)
                hi_slab = jnp.take(arr, jnp.arange(0, hh), axis=k)
                arr = jnp.concatenate([lo_slab, arr, hi_slab], axis=k)
                continue
            slabs: list[Float[Array, ...]] = []
            sides: tuple[tuple[_Side, VelocitySide], ...] = (("low", low), ("high", high))
            for side, rule in sides:
                kind = "normal" if k == d else _kind(rule)
                nk = p if kind == "normal" else _need(kind, p)
                pts = [jnp.take(arr, _side_index(side, i, n), axis=k) for i in range(nk)]
                g = self._tangential_datum(rule, grid, d, k, side, pts[0], t, params) if kind == "dirichlet" else None
                ghosts: list[Float[Array, ...]] = []
                for j in range(hh):
                    wg, wu = (0.0, _normal_weights(p, j)) if kind == "normal" else _tangential_weights(kind, p, j)
                    val = sum((w * u for w, u in zip(wu, pts, strict=True)), jnp.zeros_like(pts[0]))
                    ghosts.append(val if g is None else val + wg * g)
                slabs.append(jnp.stack(ghosts[::-1] if side == "low" else ghosts, axis=k))
            arr = jnp.concatenate([slabs[0], arr, slabs[1]], axis=k)
        return arr

    def pad(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, "..."]:
        """Return one face component with its boundary faces set and ``grid.halo`` ghost layers added.

        Parameters
        ----------
        f : Field
            Component ``d`` at location ``"face{d}"`` of a ``StaggeredGrid``, shape ``(*f, ncomp)``.
        t : Scalar
            Time passed to boundary data callables.
        params : PyTree
            Parameters passed to boundary data callables.

        Returns
        -------
        Array of shape ``(*f + 2 halo, ncomp)``
            Padded data, same dtype as ``f.data``; the interior is ``apply_normal`` of the data.

        Raises
        ------
        ValueError
            See the class docstring.
        """
        grid = self._check_grid(f.domain)
        d = next((m for m in range(grid.ndim) if f.location == _face(m)), None)
        if d is None:
            raise ValueError(f"StaggeredVelocityBC.pad needs location face0..face{grid.ndim - 1}, got {f.location!r}")
        cols = [self._pad_component(f.data[..., c], d, grid, t, params) for c in range(f.data.shape[-1])]
        return jnp.stack(cols, axis=-1)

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
            Always, by design.
        """
        raise NotImplementedError("StaggeredVelocityBC implements pad; weak residuals live in cfdlab.bc.weak")

    def apply_normal(self, u: _MAC, grid: StaggeredGrid, t: ScalarLike, params: Params) -> _MAC:
        """Return the velocity with every wall-axis boundary face set from its rule.

        Parameters
        ----------
        u : tuple of arrays
            MAC velocity, component ``d`` of shape ``point_shape(grid, "face{d}")``.
        grid : StaggeredGrid
            Grid of the velocity.
        t : Scalar
            Time passed to boundary data callables.
        params : PyTree
            Parameters passed to boundary data callables.

        Returns
        -------
        tuple of arrays
            Same shapes and dtypes; ``ConvectiveOutflow`` faces and all other faces unchanged.

        Raises
        ------
        ValueError
            See the class docstring.
        """
        g = self._check_state(u, grid)
        return tuple(self._set_normal(ud, d, g, t, params) for d, ud in enumerate(u))

    def pad_velocity(
        self, u: _MAC, grid: StaggeredGrid, t: ScalarLike, params: Params
    ) -> tuple[Float[Array, "..."], ...]:
        """Return every component with boundary faces set and ``grid.halo`` ghost layers on every axis.

        Parameters
        ----------
        u, grid, t, params
            As in ``apply_normal``.

        Returns
        -------
        tuple of arrays
            Component ``d`` of shape ``point_shape(grid, "face{d}")`` plus ``2 halo`` per axis.

        Raises
        ------
        ValueError
            See the class docstring.
        """
        g = self._check_state(u, grid)
        return tuple(self._pad_component(ud, d, g, t, params) for d, ud in enumerate(u))

    def outflow_tendency(self, u: _MAC, grid: StaggeredGrid, t: ScalarLike, params: Params) -> _MAC:
        """Return the Orlanski rate ``-c du/dn`` on ``ConvectiveOutflow`` boundary faces, zero elsewhere.

        Parameters
        ----------
        u, grid, t, params
            As in ``apply_normal`` (``t`` and ``params`` are unused).

        Returns
        -------
        tuple of arrays
            Same shapes and dtypes as ``u``.

        Raises
        ------
        ValueError
            See the class docstring.
        """
        g = self._check_state(u, grid)
        w = _outflow_derivative_weights(self.order)
        out: list[Float[Array, ...]] = []
        for d, ud in enumerate(u):
            rate = jnp.zeros_like(ud)
            n = ud.shape[d]
            sides: tuple[tuple[_Side, VelocitySide], ...] = (("low", self.rules[d][0]), ("high", self.rules[d][1]))
            for side, rule in sides:
                if not isinstance(rule, ConvectiveOutflow):
                    continue
                ds = sum((wi * jnp.take(ud, _side_index(side, i, n), axis=d) for i, wi in enumerate(w)), jnp.zeros(()))
                idx = tuple(_side_index(side, 0, n) if m == d else slice(None) for m in range(g.ndim))
                rate = rate.at[idx].set((rule.speed / g.spacing[d] * ds).astype(ud.dtype))
            out.append(rate)
        return tuple(out)


# --------------------------------------------------------------------------------------------
# scalar boundary condition
# --------------------------------------------------------------------------------------------


class StaggeredScalarBC(AbstractBoundaryCondition):
    """Final. Ghost-cell boundary condition for cell scalars on a ``StaggeredGrid``.

    Parameters
    ----------
    rules : tuple of (low, high) rule pairs
        Phase 01 ``SideRule`` per side of every axis.
    order : int
        Closure order, as for ``GhostBC`` (2, 4 or 6).

    Raises
    ------
    ValueError
        The ``GhostBC`` rules (at construction and from ``pad`` on ``uniform_twin(grid)``); from
        ``pad`` also if the domain is not a ``StaggeredGrid`` or the location is not ``"cell"``.

    Notes
    -----
    ``pad(f) = GhostBC(rules, order).pad(f on uniform_twin(grid))``: the cells of a staggered grid
    and of its uniform twin coincide, so the Phase 01 closures apply unchanged.

    Examples
    --------
    >>> bc = StaggeredScalarBC(rules=((Periodic(), Periodic()),), order=2)
    >>> bc.kind
    'ghost'
    """

    kind: ClassVar[Literal["ghost", "weak", "particle"]] = "ghost"
    rules: tuple[tuple[SideRule, SideRule], ...]
    order: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the static configuration through ``GhostBC``."""
        GhostBC(rules=self.rules, order=self.order)

    def pad(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, "..."]:
        """Return the cell data extended by ``grid.halo`` ghost layers on every axis.

        Parameters
        ----------
        f : Field
            Cell scalar on a ``StaggeredGrid``, shape ``(*cells, ncomp)``.
        t : Scalar
            Time passed to boundary data callables.
        params : PyTree
            Parameters passed to boundary data callables.

        Returns
        -------
        Array of shape ``(n_0 + 2 halo, ..., ncomp)``
            Padded data, same dtype as ``f.data``.

        Raises
        ------
        ValueError
            See the class docstring.
        """
        grid = f.domain
        if not isinstance(grid, StaggeredGrid):
            raise ValueError(f"StaggeredScalarBC needs a StaggeredGrid, got {type(grid).__name__}")
        if f.location != "cell":
            raise ValueError(f"StaggeredScalarBC needs location 'cell', got {f.location!r}")
        twin = Field(f.data, uniform_twin(grid), "cell", f.names)
        return GhostBC(rules=self.rules, order=self.order).pad(twin, t, params)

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
            Always, by design.
        """
        raise NotImplementedError("StaggeredScalarBC implements pad; weak residuals live in cfdlab.bc.weak")
