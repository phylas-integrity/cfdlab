"""Lattice Boltzmann boundaries on box faces: halfway bounce-back with moving walls, Zou-He velocity and pressure.

Discretization: a boundary acts on the populations after streaming, on the boundary layer ``L`` of a box face
(nodes with ``i_axis = 0`` for ``side = 0``, ``i_axis = n_axis - 1`` for ``side = 1``). With ``s = +1`` (side 0) or
``-1`` (side 1) the incoming set is ``I = {i : s c_{i,axis} > 0}`` (the populations that streaming wrapped around the
periodic box), the outgoing set ``O = {i : s c_{i,axis} < 0}`` and the parallel set ``P = {i : c_{i,axis} = 0}``.

- Halfway bounce-back (Ladd 1994): the wall sits halfway between ``L`` and the wrapped layer, and for ``i in I``
  ``f_i <- f*_{opposite(i)} + 2 w_i rho_wall (c_i . u_w) / c_s^2`` with the post-collision populations ``f*`` of
  the same node. The moving-wall term is a static constant per population.
- Zou-He velocity (Zou and He 1997): on-node face with ``u`` prescribed, ``rho = (sum_P f + 2 sum_O f) / (1 - s
  u_axis)``; then the non-equilibrium bounce-back ``f_i <- f_{opposite(i)} + 2 w_i rho (c_i . u) / c_s^2`` for ``i
  in I`` and, for every tangential axis ``t``, ``f_i <- f_i + c_{i,t} D_t / sum_{k in I} c_{k,t}^2`` with ``D_t = rho
  u_t - sum_j f_j c_{j,t}``. On D2Q9 this is the Zou and He closed form; in 3D it is the Hecht and Harting 2010
  correction pattern.
- Zou-He pressure: ``rho`` prescribed and zero tangential velocity, ``u_axis = s (1 - (sum_P f + 2 sum_O f) /
  rho)``, then the velocity rule with ``u = u_axis e_axis`` and the prescribed ``rho``.

Design order: halfway bounce-back places a resting wall at second order for the BGK and TRT schemes (He, Zou, Luo and
Dembo 1997; exact for Poiseuille flow with the TRT magic parameter ``3/16``, Ginzburg and d'Humieres 2003). The
Zou-He faces impose ``sum f = rho`` and ``sum f c = rho u`` exactly up to round-off.

AD modes: every ``apply`` is pure ``jnp`` (gathers, ``where``, affine updates; Zou-He velocity divides by the static
``1 - s u_axis``, Zou-He pressure is affine in ``f``), differentiable in forward and reverse mode.

Invariants: bounce-back conserves mass exactly for a wall at rest and for a tangential wall velocity (the moving-wall
terms of ``i`` and its tangential mirror cancel because ``sum_{i in I} w_i c_i`` is normal); a normal wall velocity
raises. Populations outside ``L x I`` are returned bitwise unchanged. No boundary conserves momentum
(``conserves_momentum() is False``). Populations are looked up by velocity, never by a hand-written index.

Limitations: box faces only (no curved or interpolated walls); edges and corners where two Zou-He faces meet are not
supported (``# PHASE2:`` corner treatment); a Zou-He face may meet a bounce-back wall when the wall is applied first.
Boundary values are static (no time dependence; ``t`` and ``params`` are accepted for the model interface).

References
----------
- Ladd, A. J. C. (1994). Numerical simulations of particulate suspensions via a discretized Boltzmann equation.
  Part 1. Theoretical foundation. J. Fluid Mech. 271, 285-309. doi:10.1017/S0022112094001771
- He, X., Zou, Q., Luo, L.-S. and Dembo, M. (1997). Analytic solutions of simple flows and analysis of nonslip
  boundary conditions for the lattice Boltzmann BGK model. J. Stat. Phys. 87, 115-136. doi:10.1007/BF02181482
- Zou, Q. and He, X. (1997). On pressure and velocity boundary conditions for the lattice Boltzmann BGK model. Phys.
  Fluids 9, 1591-1598. doi:10.1063/1.869307
- Hecht, M. and Harting, J. (2010). Implementation of on-site velocity boundary conditions for D3Q19 lattice
  Boltzmann simulations. J. Stat. Mech. P01018. doi:10.1088/1742-5468/2010/01/P01018
- Ginzburg, I. and d'Humieres, D. (2003). Multireflection boundary conditions for lattice Boltzmann models. Phys.
  Rev. E 68, 066614. doi:10.1103/PhysRevE.68.066614
"""

import abc

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from equinox import AbstractVar
from jaxtyping import Array, Float, ScalarLike

from cfdlab.core.interfaces import Params
from cfdlab.lbm.lattices import Lattice

__all__ = ["AbstractLatticeBoundary", "HalfwayBounceBack", "ZouHePressure", "ZouHeVelocity"]

Pop = Float[Array, "*grid q"]

_CS2 = 1.0 / 3.0
_MAX_D = 3


def _floats(t: tuple[float | int, ...]) -> tuple[float, ...]:
    return tuple(float(v) for v in t)


def _sign(side: int) -> int:
    return 1 if side == 0 else -1


def _check_pops(lat: Lattice, *fs: Pop) -> None:
    for f in fs:
        if f.ndim != lat.d + 1 or f.shape[-1] != lat.q:
            raise ValueError(
                f"populations must have shape (*grid, q) with {lat.d} grid axes and q = {lat.q}, got {f.shape}"
            )


def _check_vector_length(name: str, v: tuple[float, ...], lat: Lattice) -> None:
    if len(v) != lat.d:
        raise ValueError(f"{name} has length {len(v)}, expected the lattice dimension d = {lat.d} ({lat.name})")


def _layer_index(axis: int, side: int, shape: tuple[int, ...]) -> tuple[slice | int, ...]:
    """Index tuple of the boundary layer ``L`` in a ``(*grid, q)`` array."""
    return (*(slice(None),) * axis, 0 if side == 0 else shape[axis] - 1)


def _zou_he(lat: Lattice, axis: int, side: int, g: Pop, rho: Float[Array, "..."], u: Float[Array, "... d"]) -> Pop:
    """Non-equilibrium bounce-back plus tangential correction on the layer, given ``rho`` and ``u`` on it."""
    s = _sign(side)
    inc = [i for i, v in enumerate(lat.velocities) if s * v[axis] > 0]
    opp = [lat.opposite[i] for i in inc]
    c_np = np.asarray(lat.velocities, dtype=np.float64)
    coef = np.asarray([2.0 * float(lat.weights_exact[i]) / _CS2 for i in inc])
    idx = _layer_index(axis, side, g.shape)
    layer = g[idx]
    dtype = layer.dtype
    c = jnp.asarray(c_np, dtype=dtype)
    cu = jnp.einsum("...d,qd->...q", u, c[jnp.asarray(inc)])
    new_inc = layer[..., jnp.asarray(opp)] + jnp.asarray(coef, dtype=dtype) * rho[..., None] * cu
    for t in range(lat.d):
        if t == axis:
            continue
        ct = c_np[inc, t]
        current = layer.at[..., jnp.asarray(inc)].set(new_inc)
        d_t = rho * u[..., t] - jnp.einsum("...q,q->...", current, c[:, t])
        new_inc = new_inc + jnp.asarray(ct / float(np.sum(ct * ct)), dtype=dtype) * d_t[..., None]
    return g.at[idx].set(layer.at[..., jnp.asarray(inc)].set(new_inc))


def _parallel_outgoing_sum(lat: Lattice, axis: int, side: int, layer: Pop) -> Float[Array, "..."]:
    """Return ``sum_P f + 2 sum_O f`` on the layer (the populations known after streaming)."""
    s = _sign(side)
    wt = np.asarray([1.0 if v[axis] == 0 else (2.0 if s * v[axis] < 0 else 0.0) for v in lat.velocities])
    return jnp.einsum("...q,q->...", layer, jnp.asarray(wt, dtype=layer.dtype))


class AbstractLatticeBoundary(eqx.Module):
    """Abstract. A boundary on the box face ``(axis, side)`` acting on populations after streaming.

    Subclasses implement ``apply``; ``incoming`` and ``conserves_momentum`` are concrete and shared.

    Attributes
    ----------
    axis : int
        Normal axis of the face, ``0 .. d-1``.
    side : int
        ``0`` for the lower face (inward normal ``+e_axis``), ``1`` for the upper face.
    """

    axis: AbstractVar[int]
    side: AbstractVar[int]

    def __check_init__(self) -> None:
        """Validate ``axis`` in ``0 .. 2`` and ``side`` in ``{0, 1}`` (the lattice check is in ``incoming``)."""
        if not 0 <= self.axis < _MAX_D:
            raise ValueError(f"axis must lie in 0 .. {_MAX_D - 1}, got {self.axis}")
        if self.side not in (0, 1):
            raise ValueError(f"side must be 0 (lower face) or 1 (upper face), got {self.side}")

    @abc.abstractmethod
    def apply(self, lat: Lattice, f_post: Pop, f_streamed: Pop, t: ScalarLike, params: Params) -> Pop:
        """Return the populations after the boundary rule on the layer ``L``.

        Parameters
        ----------
        lat : Lattice
            Velocity set.
        f_post : Array of shape ``(*grid, q)``
            Post-collision populations ``f*`` before streaming.
        f_streamed : Array of shape ``(*grid, q)``
            Populations after periodic streaming (and earlier boundaries).
        t : ScalarLike
            Time (unused by the static boundaries).
        params : Params
            Parameters (unused by the static boundaries).

        Returns
        -------
        Array of shape ``(*grid, q)``
            ``f_streamed`` with the incoming populations of ``L`` replaced, in its dtype.
        """

    def incoming(self, lat: Lattice) -> tuple[int, ...]:
        """Return the indices ``i`` with ``s c_{i,axis} > 0``, ``s = +1`` (side 0) or ``-1`` (side 1), in lattice order.

        Parameters
        ----------
        lat : Lattice
            Velocity set.

        Returns
        -------
        tuple of int
            The incoming populations of the face (3 on D2Q9, 5 on D3Q19, 9 on D3Q27).

        Raises
        ------
        ValueError
            If ``axis`` is out of range for the lattice.
        """
        if self.axis >= lat.d:
            raise ValueError(f"axis {self.axis} is out of range for the {lat.name} lattice (d = {lat.d})")
        s = _sign(self.side)
        return tuple(i for i, v in enumerate(lat.velocities) if s * v[self.axis] > 0)

    def conserves_momentum(self) -> bool:
        """Return False: walls and open faces exchange momentum with the fluid.

        Returns
        -------
        bool
            Always ``False``.
        """
        return False


class HalfwayBounceBack(AbstractLatticeBoundary):
    """Halfway bounce-back wall with the Ladd moving-wall term (Ladd 1994; He, Zou, Luo and Dembo 1997).

    Attributes
    ----------
    axis, side : int
        Face of the box (see ``AbstractLatticeBoundary``).
    wall_velocity : tuple of float
        Tangential wall velocity ``u_w`` of length ``d``; ``()`` for a wall at rest. The normal component must be 0.
    rho_wall : float
        Density in the moving-wall term, ``> 0``.

    Notes
    -----
    For ``i in I`` on the layer, ``f_i <- f*_{opposite(i)} + m_i`` with the static term ``m_i = 2 w_i rho_wall (c_i .
    u_w) / c_s^2``, evaluated in Python float64 as ``2.0 * w_i * rho_wall * cu_i / (1/3)`` with ``cu_i =
    sum_k c_{ik} u_{w,k}`` and cast to the population dtype; at rest ``m`` is omitted, so ``f_i == f*_{opposite(i)}``
    bitwise. The update is a ``jnp.where`` on the static mask ``L x I``.
    """

    axis: int = eqx.field(static=True)
    side: int = eqx.field(static=True)
    wall_velocity: tuple[float, ...] = eqx.field(static=True, default=(), converter=_floats)
    rho_wall: float = eqx.field(static=True, default=1.0, converter=float)

    def __check_init__(self) -> None:
        """Validate ``wall_velocity`` (length 2 or 3, zero normal component) and ``rho_wall > 0``."""
        u = self.wall_velocity
        if u and len(u) not in (2, 3):
            raise ValueError(f"wall_velocity must be () or have length d = 2 or 3, got length {len(u)}")
        if 0 <= self.axis < len(u) and u[self.axis] != 0.0:
            raise ValueError(f"wall_velocity normal component (axis {self.axis}) must be 0, got {u[self.axis]}")
        if not self.rho_wall > 0.0:
            raise ValueError(f"rho_wall must be > 0, got {self.rho_wall}")

    def apply(self, lat: Lattice, f_post: Pop, f_streamed: Pop, t: ScalarLike, params: Params) -> Pop:
        """Bounce the incoming populations of the layer back from the halfway wall.

        Parameters
        ----------
        lat : Lattice
            Velocity set.
        f_post : Array of shape ``(*grid, q)``
            Post-collision populations ``f*``.
        f_streamed : Array of shape ``(*grid, q)``
            Streamed populations.
        t : ScalarLike
            Time (unused).
        params : Params
            Parameters (unused).

        Returns
        -------
        Array of shape ``(*grid, q)``
            ``f_streamed`` with ``f_i = f*_{opposite(i)} + m_i`` on ``L x I``.

        Raises
        ------
        ValueError
            If ``axis`` is out of range for the lattice, ``wall_velocity`` does not have length ``d`` or the
            populations do not have shape ``(*grid, q)``.
        """
        inc = self.incoming(lat)
        _check_pops(lat, f_post, f_streamed)
        if self.wall_velocity:
            _check_vector_length("wall_velocity", self.wall_velocity, lat)
        shape = f_streamed.shape
        mask = np.zeros(shape, dtype=bool)
        mask[(*_layer_index(self.axis, self.side, shape), Ellipsis, list(inc))] = True
        value = f_post[..., jnp.asarray(lat.opposite)]
        if any(v != 0.0 for v in self.wall_velocity):
            m = np.zeros(lat.q)
            for i in inc:
                cu = sum(float(ck) * uk for ck, uk in zip(lat.velocities[i], self.wall_velocity, strict=True))
                m[i] = 2.0 * float(lat.weights_exact[i]) * self.rho_wall * cu / _CS2
            value = value + jnp.asarray(m, dtype=f_streamed.dtype)
        return jnp.where(jnp.asarray(mask), value, f_streamed)


class ZouHeVelocity(AbstractLatticeBoundary):
    """Zou-He velocity face: prescribed ``u`` on the on-node layer (Zou and He 1997; Hecht and Harting 2010 for 3D).

    Attributes
    ----------
    axis, side : int
        Face of the box (see ``AbstractLatticeBoundary``).
    velocity : tuple of float
        Prescribed velocity ``u`` of length ``d``, ``|u_axis| < 1``.

    Notes
    -----
    ``rho = (sum_P f + 2 sum_O f) / (1 - s u_axis)``, then ``f_i <- f_{opposite(i)} + 2 w_i rho (c_i . u) / c_s^2``
    for ``i in I`` and the tangential corrections ``f_i <- f_i + c_{i,t} D_t / sum_{k in I} c_{k,t}^2``, ``D_t = rho
    u_t - sum_j f_j c_{j,t}``. Since ``sum_{i in I} w_i c_i = (c_s^2 / 2) s e_axis`` on all three lattices and the
    corrections have zero mass, zero normal momentum and act on one tangential axis each, afterwards ``sum f = rho``
    and ``sum f c = rho u``.
    """

    axis: int = eqx.field(static=True)
    side: int = eqx.field(static=True)
    velocity: tuple[float, ...] = eqx.field(static=True, converter=_floats)

    def __check_init__(self) -> None:
        """Validate ``velocity`` (length 2 or 3, covering ``axis``, ``|u_axis| < 1``)."""
        u = self.velocity
        if len(u) not in (2, 3):
            raise ValueError(f"velocity must have length d = 2 or 3, got length {len(u)}")
        if not 0 <= self.axis < len(u):
            raise ValueError(f"axis {self.axis} is out of range for a velocity of length {len(u)}")
        if not abs(u[self.axis]) < 1.0:
            raise ValueError(f"velocity normal component must satisfy |u_axis| < 1, got {u[self.axis]}")

    def apply(self, lat: Lattice, f_post: Pop, f_streamed: Pop, t: ScalarLike, params: Params) -> Pop:
        """Impose the velocity on the layer by non-equilibrium bounce-back with tangential corrections.

        Parameters
        ----------
        lat : Lattice
            Velocity set.
        f_post : Array of shape ``(*grid, q)``
            Post-collision populations (unused; the rule acts on the streamed populations).
        f_streamed : Array of shape ``(*grid, q)``
            Streamed populations.
        t : ScalarLike
            Time (unused).
        params : Params
            Parameters (unused).

        Returns
        -------
        Array of shape ``(*grid, q)``
            ``f_streamed`` with the incoming populations of the layer replaced.

        Raises
        ------
        ValueError
            If ``axis`` is out of range for the lattice, ``velocity`` does not have length ``d`` or the populations
            do not have shape ``(*grid, q)``.
        """
        self.incoming(lat)
        _check_pops(lat, f_post, f_streamed)
        _check_vector_length("velocity", self.velocity, lat)
        layer = f_streamed[_layer_index(self.axis, self.side, f_streamed.shape)]
        denom = 1.0 - _sign(self.side) * self.velocity[self.axis]
        rho = _parallel_outgoing_sum(lat, self.axis, self.side, layer) / denom
        u = jnp.broadcast_to(jnp.asarray(self.velocity, dtype=layer.dtype), (*rho.shape, lat.d))
        return _zou_he(lat, self.axis, self.side, f_streamed, rho, u)


class ZouHePressure(AbstractLatticeBoundary):
    """Zou-He pressure face: prescribed density ``rho`` and zero tangential velocity (Zou and He 1997).

    Attributes
    ----------
    axis, side : int
        Face of the box (see ``AbstractLatticeBoundary``).
    rho : float
        Prescribed density, ``> 0`` (pressure ``p = c_s^2 rho``).

    Notes
    -----
    ``u_axis = s (1 - (sum_P f + 2 sum_O f) / rho)``, then the velocity rule of ``ZouHeVelocity`` with ``u = u_axis
    e_axis`` and the prescribed ``rho``; afterwards ``sum f = rho``, ``sum f c_axis = rho u_axis`` and the tangential
    momentum is 0.
    """

    axis: int = eqx.field(static=True)
    side: int = eqx.field(static=True)
    rho: float = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Validate ``rho > 0``."""
        if not self.rho > 0.0:
            raise ValueError(f"rho must be > 0, got {self.rho}")

    def apply(self, lat: Lattice, f_post: Pop, f_streamed: Pop, t: ScalarLike, params: Params) -> Pop:
        """Impose the density on the layer; the normal velocity follows from the known populations.

        Parameters
        ----------
        lat : Lattice
            Velocity set.
        f_post : Array of shape ``(*grid, q)``
            Post-collision populations (unused).
        f_streamed : Array of shape ``(*grid, q)``
            Streamed populations.
        t : ScalarLike
            Time (unused).
        params : Params
            Parameters (unused).

        Returns
        -------
        Array of shape ``(*grid, q)``
            ``f_streamed`` with the incoming populations of the layer replaced.

        Raises
        ------
        ValueError
            If ``axis`` is out of range for the lattice or the populations do not have shape ``(*grid, q)``.
        """
        self.incoming(lat)
        _check_pops(lat, f_post, f_streamed)
        layer = f_streamed[_layer_index(self.axis, self.side, f_streamed.shape)]
        known = _parallel_outgoing_sum(lat, self.axis, self.side, layer)
        u_axis = _sign(self.side) * (1.0 - known / self.rho)
        u = jnp.zeros((*known.shape, lat.d), dtype=layer.dtype).at[..., self.axis].set(u_axis)
        rho = jnp.full(known.shape, self.rho, dtype=layer.dtype)
        return _zou_he(lat, self.axis, self.side, f_streamed, rho, u)
