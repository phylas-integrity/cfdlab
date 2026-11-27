"""Ghost-cell boundary condition for gas dynamics: periodic, transmissive, walls, prescribed state, far field.

Discretization
    ``CompressibleBC.pad`` extends conserved cell averages ``(rho, m_1..m_D, E)`` by ``g = grid.halo`` ghost
    layers on every axis, axes in order 0, 1, 2, each later axis spanning the already padded extent (corner ghosts
    exist). On side ``low`` of axis ``d`` ghost ``j`` (``j = 0`` adjacent to the wall) is built from interior cell
    ``j`` (mirror rules ``SlipWall`` and ``NoSlipWall``) or from the boundary cell (``Extrapolate``,
    ``FarField``); ``StateGhost`` evaluates a prescribed primitive state at the ghost centres; ``high`` mirrors
    ``low``. ``Periodic`` wraps. Rules that change the state act on primitive variables through
    ``conserved_to_primitive`` / ``primitive_to_conserved``; ``Periodic``, ``Extrapolate`` and ``SlipWall`` are
    index copies and sign flips of the conserved data (exact).

Design order
    ``SlipWall`` and ``NoSlipWall``: the face averages of the mirrored quantities equal the wall values to
    round-off, second order for the face gradients of the viscous flux. ``Extrapolate`` and ``FarField`` are
    zeroth-order copies of a boundary state (first order).

AD modes
    ``jvp`` and ``vjp``: index copies, sign flips, smooth algebra and ``jnp.where`` on the characteristic branches
    of ``FarField`` (kinks at branch switches).

Invariants
    The interior of ``pad`` is the input bitwise; periodic padding commutes with cyclic shifts; ``SlipWall``
    ghosts are mirror images with the wall-normal momentum negated, bitwise; for an interior state equal to the
    far state ``FarField`` returns it to round-off.

Limitations
    ``UniformGrid`` and ``StretchedGrid`` at location ``"cell"`` only; ``FarField`` is locally one dimensional
    (non-reflection of oblique waves is not claimed); an isothermal ``NoSlipWall`` ghost temperature
    ``2 T_w - T_j`` is negative if ``T_j > 2 T_w``; ``residual`` raises ``NotImplementedError`` by design.

References
----------
- Toro, E. F. (2009). Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., chapters 3 and 6.
  doi:10.1007/b79761
- Thompson, K. W. (1987). Time dependent boundary conditions for hyperbolic systems.
  doi:10.1016/0021-9991(87)90041-6
"""

from collections.abc import Callable
from typing import Any, ClassVar, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, ScalarLike

from cfdlab.bc.ghost import Extrapolate, Periodic
from cfdlab.compressible.eos import IdealGas, conserved_to_primitive, primitive_to_conserved
from cfdlab.core.interfaces import AbstractBoundaryCondition, Field, Params
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid

__all__ = [
    "CompressibleBC",
    "FarField",
    "GasSideRule",
    "NoSlipWall",
    "SlipWall",
    "Split",
    "StateGhost",
]

Side: TypeAlias = Literal["low", "high"]
StateFn: TypeAlias = Callable[[Float[Array, "*face ndim"], ScalarLike, Params], Float[Array, "*face ncomp"]]


class SlipWall(eqx.Module):
    """Final. Inviscid wall: mirror image with the wall-normal momentum negated (no fields).

    Notes
    -----
    Ghost ``j`` equals interior cell ``j`` with ``m_d -> -m_d``: zero mass and energy flux through the wall for
    any consistent, mirror-symmetric numerical flux (Toro 2009, chapter 6).

    References
    ----------
    - Toro (2009), chapter 6. doi:10.1007/b79761
    """


class NoSlipWall(eqx.Module):
    """Final. Viscous wall with prescribed velocity, isothermal or adiabatic.

    Parameters
    ----------
    velocity : tuple of float
        Wall velocity, one entry per grid axis.
    temperature : float or None
        Isothermal wall temperature (``> 0``); ``None`` for an adiabatic wall.

    Raises
    ------
    ValueError
        If ``temperature <= 0`` (at construction); if ``len(velocity)`` differs from the grid dimension (at
        ``CompressibleBC.pad``).

    Notes
    -----
    Ghost ``j`` from interior ``j``: ``v_g = 2 v_w - v_j``, ``p_g = p_j``, ``T_g = 2 T_w - T_j`` (isothermal) or
    ``T_g = T_j`` (adiabatic, ``rho_g = rho_j``), ``rho_g = p_g/(R T_g)``. The face averages of velocity and
    temperature equal the wall values.
    """

    velocity: tuple[float, ...] = eqx.field(static=True)
    temperature: float | None = eqx.field(static=True)

    def __init__(self, velocity: tuple[float | int, ...], temperature: float | int | None) -> None:
        self.velocity = tuple(float(v) for v in velocity)
        self.temperature = None if temperature is None else float(temperature)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if self.temperature is not None and not self.temperature > 0.0:
            raise ValueError(f"NoSlipWall temperature must be > 0 (or None: adiabatic), got {self.temperature}")


class StateGhost(eqx.Module):
    """Final. Prescribed exterior state (inflow, exact data).

    Parameters
    ----------
    state : callable
        ``(x_ghost, t, params) -> w`` with ``x_ghost`` of shape ``(*face, ndim)`` and the primitive state ``w`` of
        shape ``(*face, ndim + 2)`` (static field: build once, a new lambda retraces).

    Notes
    -----
    Every ghost layer holds ``state`` at its own ghost-cell centre: the boundary cell's width continued outward
    along the axis, ``x_b -+ (j + 1) h_b``; earlier axes include their ghost centres, later axes the interior.
    """

    state: StateFn = eqx.field(static=True)


class FarField(eqx.Module):
    """Final. Characteristic (Riemann-invariant) far field.

    Parameters
    ----------
    state : tuple of float
        Primitive far-field state ``(rho, v_1..v_D, p)`` with ``rho > 0`` and ``p > 0``.

    Raises
    ------
    ValueError
        If ``rho <= 0`` or ``p <= 0`` (at construction); if ``len(state)`` differs from ``D + 2`` (at ``pad``).

    Notes
    -----
    Along the outward normal, with the boundary cell ``i`` and the far state ``inf``: ``R_out = v_n,i + 2 c_i/
    (gamma - 1)``, ``R_in = v_n,inf - 2 c_inf/(gamma - 1)``, ``v_n,b = (R_out + R_in)/2``, ``c_b = (gamma - 1)
    (R_out - R_in)/4``; entropy ``s = p/rho^gamma`` and tangential velocity from ``i`` if ``v_n,b > 0``
    (outflow), else from ``inf``; ``rho_b = (c_b^2/(gamma s_b))^(1/(gamma - 1))``, ``p_b = s_b rho_b^gamma``.
    Supersonic outflow (``v_n,i >= c_i``) copies ``i``; supersonic inflow (``v_n,inf <= -c_inf``) uses ``inf``.
    Every ghost layer holds the boundary state (Thompson 1987; invariants of Toro 2009, chapter 3).

    References
    ----------
    - Thompson (1987). doi:10.1016/0021-9991(87)90041-6
    - Toro (2009), chapter 3. doi:10.1007/b79761
    """

    state: tuple[float, ...] = eqx.field(static=True)

    def __init__(self, state: tuple[float | int, ...]) -> None:
        self.state = tuple(float(x) for x in state)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if len(self.state) < 3:
            raise ValueError(f"FarField state must be (rho, v_1..v_D, p), got {self.state}")
        if not self.state[0] > 0.0:
            raise ValueError(f"FarField state needs rho > 0, got rho={self.state[0]}")
        if not self.state[-1] > 0.0:
            raise ValueError(f"FarField state needs p > 0, got p={self.state[-1]}")


class Split(eqx.Module):
    """Final. Two rules on one side, chosen by the cell-centre coordinate along another axis.

    Parameters
    ----------
    axis : int
        Tangential axis whose cell-centre coordinate selects the rule (not the axis the side belongs to).
    at : float
        Cells with centre coordinate ``< at`` take ``below``, the others ``above``.
    below, above : GasSideRule
        The two rules (any side rule except ``Periodic``; ``Split`` may nest).

    Raises
    ------
    ValueError
        At ``CompressibleBC`` construction, if ``axis`` equals the axis the rule is used on or lies outside the
        grid, or if ``below`` or ``above`` is ``Periodic``.
    """

    axis: int = eqx.field(static=True)
    at: float = eqx.field(static=True)
    below: "GasSideRule"
    above: "GasSideRule"

    def __init__(self, axis: int, at: float | int, below: "GasSideRule", above: "GasSideRule") -> None:
        self.axis = int(axis)
        self.at = float(at)
        self.below = below
        self.above = above


GasSideRule: TypeAlias = Periodic | Extrapolate | SlipWall | NoSlipWall | StateGhost | FarField | Split
"""Side rule of ``CompressibleBC``."""


def _leaves(rule: GasSideRule) -> list[GasSideRule]:
    """Return the non-``Split`` rules reachable from ``rule``, with the ``Split`` rules themselves."""
    if isinstance(rule, Split):
        return [rule, *_leaves(rule.below), *_leaves(rule.above)]
    return [rule]


def _centres(grid: UniformGrid | StretchedGrid, axis: int, halo: int, dtype: Any) -> Float[Array, " _"]:
    """Cell centres along ``axis`` for indices ``-halo..n+halo-1``; ghosts continue the boundary cell width."""
    pick = tuple(slice(None) if k == axis else 0 for k in range(grid.ndim))
    c = grid.coordinates("cell")[(*pick, axis)].astype(dtype)
    x = grid.coordinates("node")[(*pick, axis)].astype(dtype)
    if halo == 0:
        return c
    steps = jnp.arange(1, halo + 1, dtype=dtype)
    lo = c[0] - steps[::-1] * (x[1] - x[0])
    hi = c[-1] + steps * (x[-1] - x[-2])
    return jnp.concatenate([lo, c, hi])


class CompressibleBC(AbstractBoundaryCondition):
    """Final. Gas-dynamics ghost-cell boundary condition with one rule per side of every axis.

    Parameters
    ----------
    rules : tuple of (low, high) rule pairs
        One pair of ``GasSideRule`` per grid axis.
    eos : IdealGas
        Equation of state of the conversions (injected).

    Raises
    ------
    ValueError
        At construction: ``Periodic`` on one side of an axis only, or inside a ``Split``; ``Split.axis`` equal to
        the axis it is used on or outside ``range(len(rules))``. From ``pad``: the number of rule pairs differs
        from the grid dimension; the grid is not a ``UniformGrid`` or ``StretchedGrid`` at location ``"cell"``;
        the trailing axis is not ``D + 2``; ``NoSlipWall.velocity`` or ``FarField.state`` has the wrong length;
        an axis is shorter than ``g`` cells (a periodic wrap or a mirror needs ``g`` cells).

    Notes
    -----
    The rules are those of the module docstring and the rule classes (contract docs/design/phase-04.md section 5).

    References
    ----------
    - Toro (2009), chapter 6. doi:10.1007/b79761
    - Thompson (1987). doi:10.1016/0021-9991(87)90041-6

    Examples
    --------
    >>> bc = CompressibleBC(rules=((SlipWall(), SlipWall()), (Periodic(), Periodic())), eos=IdealGas(1.4, 1.0))
    >>> bc.kind
    'ghost'
    """

    kind: ClassVar[Literal["ghost", "weak", "particle"]] = "ghost"
    rules: tuple[tuple[GasSideRule, GasSideRule], ...]
    eos: IdealGas

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        for d, pair in enumerate(self.rules):
            low, high = pair
            if isinstance(low, Periodic) != isinstance(high, Periodic):
                raise ValueError(f"Periodic must appear on both sides of axis {d} or on neither, got {pair!r}")
            for top in pair:
                for r in _leaves(top):
                    if not isinstance(r, Split):
                        continue
                    if r.axis == d or not 0 <= r.axis < len(self.rules):
                        raise ValueError(
                            f"Split.axis={r.axis} used on axis {d} must be another axis in 0..{len(self.rules) - 1}"
                        )
                    if isinstance(r.below, Periodic) or isinstance(r.above, Periodic):
                        raise ValueError("Periodic cannot be a branch of a Split")

    def _validate(self, f: Field) -> UniformGrid | StretchedGrid:
        """Check the static preconditions of ``pad`` and return the typed grid."""
        grid = f.domain
        if not isinstance(grid, UniformGrid | StretchedGrid):
            raise ValueError(f"CompressibleBC supports UniformGrid and StretchedGrid, got {type(grid).__name__}")
        if f.location != "cell":
            raise ValueError(f"CompressibleBC needs location 'cell', got {f.location!r}")
        dim = grid.ndim
        if len(self.rules) != dim:
            raise ValueError(f"CompressibleBC has {len(self.rules)} rule pairs but the grid has {dim} axes")
        if f.data.shape[-1] != dim + 2:
            raise ValueError(f"state trailing axis must be D + 2 = {dim + 2}, got {f.data.shape[-1]}")
        for d, pair in enumerate(self.rules):
            if grid.shape[d] < grid.halo:
                raise ValueError(
                    f"axis {d} with {grid.shape[d]} cells is shorter than g = {grid.halo} (periodic wrap or mirror)"
                )
            for r in (leaf for top in pair for leaf in _leaves(top)):
                if isinstance(r, NoSlipWall) and len(r.velocity) != dim:
                    raise ValueError(f"NoSlipWall velocity has {len(r.velocity)} entries, the grid has {dim} axes")
                if isinstance(r, FarField) and len(r.state) != dim + 2:
                    raise ValueError(f"FarField state has {len(r.state)} entries, expected D + 2 = {dim + 2}")
        return grid

    def pad(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, "..."]:
        """Return the conserved data extended by ``grid.halo`` ghost layers on every axis.

        Parameters
        ----------
        f : Field
            Conserved cell averages of shape ``(n_0, ..., n_{D-1}, D + 2)``.
        t : Scalar
            Time passed to ``StateGhost`` callables.
        params : PyTree
            Parameters passed to ``StateGhost`` callables.

        Returns
        -------
        Array of shape ``(n_0 + 2 g, ..., n_{D-1} + 2 g, D + 2)``
            Padded data, same dtype as ``f.data``; the interior is ``f.data`` bitwise.

        Raises
        ------
        ValueError
            See the class docstring.
        """
        grid = self._validate(f)
        g = grid.halo
        arr = f.data
        if g == 0:
            return arr
        centres = [_centres(grid, k, g, arr.dtype) for k in range(grid.ndim)]
        for d, (low, high) in enumerate(self.rules):
            n = arr.shape[d]
            if isinstance(low, Periodic):
                lo_slab = jnp.take(arr, jnp.arange(n - g, n), axis=d)
                hi_slab = jnp.take(arr, jnp.arange(0, g), axis=d)
            else:
                lo_slab = self._slab(low, arr, centres, d, "low", g, t, params)
                hi_slab = self._slab(high, arr, centres, d, "high", g, t, params)
            arr = jnp.concatenate([lo_slab, arr, hi_slab], axis=d)
        return arr

    def _slab(
        self,
        rule: GasSideRule,
        arr: Float[Array, "..."],
        centres: list[Float[Array, " _"]],
        d: int,
        side: Side,
        g: int,
        t: ScalarLike,
        params: Params,
    ) -> Float[Array, "..."]:
        """Return the ``g`` ghost layers of one side of axis ``d``, ordered along ``d`` as in the padded array."""
        n = arr.shape[d]
        mirror = jnp.arange(g - 1, -1, -1) if side == "low" else n - 1 - jnp.arange(g)
        boundary = 0 if side == "low" else n - 1
        if isinstance(rule, Extrapolate):
            return jnp.take(arr, jnp.full((g,), boundary), axis=d)
        if isinstance(rule, SlipWall):
            sign = jnp.ones(arr.shape[-1], arr.dtype).at[1 + d].set(-1.0)
            return jnp.take(arr, mirror, axis=d) * sign
        if isinstance(rule, NoSlipWall):
            return self._no_slip(rule, jnp.take(arr, mirror, axis=d))
        if isinstance(rule, FarField):
            w_b = self._far_field(rule, jnp.take(arr, jnp.array([boundary]), axis=d), d, side)
            return jnp.repeat(primitive_to_conserved(self.eos, w_b), g, axis=d)
        x = _slab_coordinates(centres, d, side, g)
        if isinstance(rule, StateGhost):
            w = jnp.asarray(rule.state(x, t, params))
            w = jnp.broadcast_to(w, (*x.shape[:-1], arr.shape[-1])).astype(arr.dtype)
            return primitive_to_conserved(self.eos, w)
        assert isinstance(rule, Split)
        below = self._slab(rule.below, arr, centres, d, side, g, t, params)
        above = self._slab(rule.above, arr, centres, d, side, g, t, params)
        return jnp.where((x[..., rule.axis] < rule.at)[..., None], below, above)

    def _no_slip(self, rule: NoSlipWall, src: Float[Array, "..."]) -> Float[Array, "..."]:
        """Ghosts ``v_g = 2 v_w - v_j``, ``p_g = p_j``, ``T_g = 2 T_w - T_j`` or ``T_j`` from mirrored cells."""
        w = conserved_to_primitive(self.eos, src)
        rho, v, p = w[..., 0], w[..., 1:-1], w[..., -1]
        vg = 2.0 * jnp.asarray(rule.velocity, src.dtype) - v
        if rule.temperature is None:
            rho_g = rho  # T_g = T_j and p_g = p_j give rho_g = rho_j
        else:
            t_g = 2.0 * rule.temperature - self.eos.temperature(rho, p)
            rho_g = p / (self.eos.gas_constant * t_g)
        w_g = jnp.concatenate([rho_g[..., None], vg, p[..., None]], axis=-1)
        return primitive_to_conserved(self.eos, w_g)

    def _far_field(self, rule: FarField, b: Float[Array, "..."], d: int, side: Side) -> Float[Array, "..."]:
        """Primitive boundary state of the characteristic far field from the boundary cells ``b``."""
        gam = self.eos.gamma
        k = 2.0 / (gam - 1.0)
        sgn = -1.0 if side == "low" else 1.0
        w_i = conserved_to_primitive(self.eos, b)
        w_inf = jnp.broadcast_to(jnp.asarray(rule.state, b.dtype), w_i.shape)
        c_i = jnp.sqrt(self.eos.sound_speed_sq(w_i[..., 0], w_i[..., -1]))
        c_inf = jnp.sqrt(self.eos.sound_speed_sq(w_inf[..., 0], w_inf[..., -1]))
        vn_i, vn_inf = sgn * w_i[..., 1 + d], sgn * w_inf[..., 1 + d]
        r_out, r_in = vn_i + k * c_i, vn_inf - k * c_inf
        vn_b = 0.5 * (r_out + r_in)
        c_b = 0.25 * (gam - 1.0) * (r_out - r_in)
        outflow = vn_b > 0.0
        src = jnp.where(outflow[..., None], w_i, w_inf)
        s_b = src[..., -1] / src[..., 0] ** gam
        rho_b = (c_b * c_b / (gam * s_b)) ** (1.0 / (gam - 1.0))
        vel = src[..., 1:-1].at[..., d].set(sgn * vn_b)
        w_sub = jnp.concatenate([rho_b[..., None], vel, (s_b * rho_b**gam)[..., None]], axis=-1)
        sup_out = (vn_i >= c_i)[..., None]
        sup_in = (vn_inf <= -c_inf)[..., None]
        return jnp.where(sup_out, w_i, jnp.where(sup_in, w_inf, w_sub))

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
        raise NotImplementedError("CompressibleBC implements pad; weak boundary residuals live in cfdlab.bc.weak")


def _slab_coordinates(centres: list[Float[Array, " _"]], d: int, side: Side, g: int) -> Float[Array, "*slab ndim"]:
    """Ghost-centre coordinates of the slab of axis ``d``: padded extent on axes ``< d``, interior on ``> d``."""
    vecs = []
    for k, c in enumerate(centres):
        if k < d:
            vecs.append(c)
        elif k == d:
            vecs.append(c[:g] if side == "low" else c[-g:])
        else:
            vecs.append(c[g:-g])
    return jnp.stack(jnp.meshgrid(*vecs, indexing="ij"), axis=-1)
