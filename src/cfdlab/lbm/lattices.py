"""Lattice Boltzmann velocity sets D2Q9, D3Q19 and D3Q27, the Hermite equilibrium and macroscopic moments.

Discretization: a velocity set ``{c_i}`` with weights ``w_i`` (Qian, d'Humieres and Lallemand 1992) in lattice units
(``dx = dt = 1``, ``c_s^2 = 1/3``). Velocities are ``itertools.product((0, 1, -1), repeat=d)``, filtered by
``|c|^2 <= 2`` for D3Q19 and stable-sorted by ``|c|^2``. D2Q9 and D3Q27 weights are tensor products of the 1D weights
``(2/3, 1/6, 1/6)``; D3Q19 weights are ``1/3, 1/18, 1/36`` for ``|c|^2 = 0, 1, 2``. Weights are stored exactly as
``fractions.Fraction``. The equilibrium is the second-order Hermite truncation of the Maxwellian

    f_i^eq = w_i rho (1 + c_i.u / c_s^2 + (c_i.u)^2 / (2 c_s^4) - u.u / (2 c_s^2)),

and the macroscopic fields are ``rho = sum_i f_i``, ``rho u = sum_i f_i c_i + F / 2`` (the Guo, Zheng and Shi 2002
half-force shift; ``F = 0`` without forcing).

Design order: the lattices are isotropic to rank 5, ``sum_i w_i c_i^(n) = c_s^n (sum of delta pairings)`` for
``n <= 5`` (rank 6 fails), so the equilibrium has exact moments of order 0, 1 and 2 and the isotropic part of the third
moment; the third moment misses ``rho u u u`` (Qian and Orszag 1993), the ``O(u^3)`` Galilean defect of the scheme.

AD modes: ``equilibrium``, ``macroscopic`` and ``moment`` are pure ``jnp`` (polynomial, and rational in ``rho`` for
``macroscopic``), differentiable in forward and reverse mode. ``weight_moment`` and ``isotropic_tensor`` are exact
setup arithmetic with no AD claim.

Invariants: ``sum_i w_i = 1`` exactly; ``w_{opposite(i)} = w_i`` and ``c_{opposite(i)} = -c_i``; code that needs a
specific population looks it up by velocity (``Lattice.index``), never by a hand-written index. ``c`` and ``w`` are
cast to the dtype of the data, so float32 in stays float32.

Limitations: second-order equilibrium only (no third-order or entropic equilibria); D3Q15 and higher-order lattices
are not provided; ``macroscopic`` does not guard ``rho = 0``.

References
----------
- Qian, Y. H., d'Humieres, D. and Lallemand, P. (1992). Lattice BGK models for Navier-Stokes equation. Europhys.
  Lett. 17, 479-484. doi:10.1209/0295-5075/17/6/001
- Qian, Y. H. and Orszag, S. A. (1993). Lattice BGK models for the Navier-Stokes equation: nonlinear deviation in
  compressible regimes. Europhys. Lett. 21, 255-259. doi:10.1209/0295-5075/21/3/001
- Shan, X., Yuan, X.-F. and Chen, H. (2006). Kinetic theory representation of hydrodynamics: a way beyond the
  Navier-Stokes equation. J. Fluid Mech. 550, 413-441. doi:10.1017/S0022112005008153
- Guo, Z., Zheng, C. and Shi, B. (2002). Discrete lattice effects on the forcing term in the lattice Boltzmann
  method. Phys. Rev. E 65, 046308. doi:10.1103/PhysRevE.65.046308
- Kruger, T., Kusumaatmaja, H., Kuzmin, A., Shardt, O., Silva, G. and Viggen, E. M. (2017). The Lattice Boltzmann
  Method: Principles and Practice. Springer. doi:10.1007/978-3-319-44649-3
"""

import itertools
import math
from collections import Counter
from fractions import Fraction
from typing import Any, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

__all__ = [
    "Lattice",
    "d2q9",
    "d3q19",
    "d3q27",
    "equilibrium",
    "isotropic_tensor",
    "lattice",
    "macroscopic",
    "moment",
    "weight_moment",
]

Pop = Float[Array, "*grid q"]
Vec = Float[Array, "*grid d"]
Scal = Float[Array, "*grid"]

LatticeName = Literal["d2q9", "d3q19", "d3q27"]


def _check_alphas(d: int, alphas: tuple[int, ...]) -> None:
    bad = [a for a in alphas if not 0 <= a < d]
    if bad:
        raise ValueError(f"alphas: direction indices must lie in 0 .. {d - 1}, got {alphas}")


class Lattice(eqx.Module):
    """A DdQq velocity set with exact weights (static data only).

    Attributes
    ----------
    name : {"d2q9", "d3q19", "d3q27"}
        Lattice name.
    d, q : int
        Space dimension and number of velocities.
    velocities : tuple of tuple of int
        ``c_i`` in the ordering of the module docstring.
    weights_exact : tuple of Fraction
        Exact weights ``w_i``.
    opposite : tuple of int
        ``opposite[i]`` is the index of ``-c_i``.
    cs2_exact : Fraction
        Lattice speed of sound squared, ``1/3``.
    """

    name: LatticeName = eqx.field(static=True)
    d: int = eqx.field(static=True)
    q: int = eqx.field(static=True)
    velocities: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    weights_exact: tuple[Fraction, ...] = eqx.field(static=True)
    opposite: tuple[int, ...] = eqx.field(static=True)
    cs2_exact: Fraction = eqx.field(static=True, default=Fraction(1, 3))

    def c(self, dtype: Any = None) -> Int[Array, "q d"] | Float[Array, "q d"]:
        """Velocities as a ``(q, d)`` array.

        Parameters
        ----------
        dtype : dtype, optional
            Target dtype; default the integer dtype of ``jnp.asarray`` on integers.

        Returns
        -------
        Array of shape ``(q, d)``
            ``c[i] = velocities[i]`` cast to ``dtype``.
        """
        return jnp.asarray(np.asarray(self.velocities, dtype=np.int64), dtype=dtype)

    def w(self, dtype: Any = None) -> Float[Array, " q"]:
        """Weights as a ``(q,)`` floating array, ``w()[i] == float(weights_exact[i])``.

        Parameters
        ----------
        dtype : dtype, optional
            Target floating dtype; default the JAX default float dtype.

        Returns
        -------
        Array of shape ``(q,)``
            The weights, correctly rounded from the exact fractions.
        """
        return jnp.asarray(np.asarray([float(w) for w in self.weights_exact], dtype=np.float64), dtype=dtype)

    def index(self, velocity: tuple[int, ...]) -> int:
        """Index ``i`` with ``c_i == velocity``.

        Parameters
        ----------
        velocity : tuple of int
            A lattice velocity of length ``d``.

        Returns
        -------
        int
            Its index in ``velocities``.

        Raises
        ------
        ValueError
            If ``velocity`` is not in the velocity set (including a wrong length).
        """
        v = tuple(int(x) for x in velocity)
        if v not in self.velocities:
            raise ValueError(f"velocity {velocity} is not in the {self.name} velocity set")
        return self.velocities.index(v)


def _build(name: LatticeName, d: int, max_norm2: int, weight_of: Any) -> Lattice:
    """Velocities in product order, filtered by ``|c|^2 <= max_norm2`` and stable-sorted by ``|c|^2``."""

    def norm2(v: tuple[int, ...]) -> int:
        return sum(x * x for x in v)

    vel = tuple(sorted((v for v in itertools.product((0, 1, -1), repeat=d) if norm2(v) <= max_norm2), key=norm2))
    weights = tuple(Fraction(weight_of(v)) for v in vel)
    opposite = tuple(vel.index(tuple(-x for x in v)) for v in vel)
    return Lattice(name=name, d=d, q=len(vel), velocities=vel, weights_exact=weights, opposite=opposite)


_W1D = {0: Fraction(2, 3), 1: Fraction(1, 6), -1: Fraction(1, 6)}


def _tensor_weight(v: tuple[int, ...]) -> Fraction:
    return math.prod((_W1D[x] for x in v), start=Fraction(1))


_W_D3Q19 = {0: Fraction(1, 3), 1: Fraction(1, 18), 2: Fraction(1, 36)}


def d2q9() -> Lattice:
    """D2Q9 lattice: tensor product of the 1D weights, ``w = 4/9, 1/9, 1/36`` by ``|c|^2 = 0, 1, 2``.

    Returns
    -------
    Lattice
        The D2Q9 velocity set.
    """
    return _build("d2q9", 2, 2, _tensor_weight)


def d3q19() -> Lattice:
    """D3Q19 lattice: ``|c|^2 <= 2``, ``w = 1/3, 1/18, 1/36`` by ``|c|^2 = 0, 1, 2``.

    Returns
    -------
    Lattice
        The D3Q19 velocity set.
    """
    return _build("d3q19", 3, 2, lambda v: _W_D3Q19[sum(x * x for x in v)])


def d3q27() -> Lattice:
    """D3Q27 lattice: tensor product of the 1D weights, ``w = 8/27, 2/27, 1/54, 1/216`` by ``|c|^2 = 0 .. 3``.

    Returns
    -------
    Lattice
        The D3Q27 velocity set.
    """
    return _build("d3q27", 3, 3, _tensor_weight)


def lattice(name: LatticeName) -> Lattice:
    """Lattice by name.

    Parameters
    ----------
    name : {"d2q9", "d3q19", "d3q27"}
        Lattice name (an unknown name is rejected by the ``Literal`` type check).

    Returns
    -------
    Lattice
        The named velocity set.
    """
    return {"d2q9": d2q9, "d3q19": d3q19, "d3q27": d3q27}[name]()


def weight_moment(lat: Lattice, alphas: tuple[int, ...]) -> Fraction:
    """Exact weighted lattice moment ``sum_i w_i prod_k c_{i, alpha_k}``.

    Parameters
    ----------
    lat : Lattice
        Velocity set.
    alphas : tuple of int
        Direction indices in ``0 .. d-1`` (rank ``n = len(alphas)``).

    Returns
    -------
    Fraction
        The moment, in exact rational arithmetic.

    Raises
    ------
    ValueError
        If a direction index is outside ``0 .. d-1``.
    """
    _check_alphas(lat.d, alphas)
    return sum(
        (
            w * math.prod((v[a] for a in alphas), start=1)
            for v, w in zip(lat.velocities, lat.weights_exact, strict=True)
        ),
        start=Fraction(0),
    )


def isotropic_tensor(d: int, alphas: tuple[int, ...]) -> Fraction:
    """Component of the rank-``n`` isotropic tensor ``c_s^n (delta delta ... + all pairings)``, ``c_s^2 = 1/3``.

    Parameters
    ----------
    d : int
        Space dimension.
    alphas : tuple of int
        Direction indices in ``0 .. d-1``.

    Returns
    -------
    Fraction
        ``(1/3)^(n/2)`` times the number of perfect matchings of ``alphas`` into pairs of equal indices; ``0`` for odd
        ``n``.

    Raises
    ------
    ValueError
        If a direction index is outside ``0 .. d-1``.

    Notes
    -----
    If index value ``k`` occurs ``m_k`` times, the number of matchings is ``prod_k (m_k - 1)!!`` when every ``m_k``
    is even and ``0`` otherwise.
    """
    _check_alphas(d, alphas)
    counts = Counter(alphas).values()
    if any(m % 2 for m in counts):
        return Fraction(0)
    matchings = math.prod((math.prod(range(m - 1, 0, -2), start=1) for m in counts), start=1)
    return matchings * Fraction(1, 3) ** (len(alphas) // 2)


def equilibrium(lat: Lattice, rho: Scal, u: Vec) -> Pop:
    """Second-order Hermite equilibrium ``f_i^eq(rho, u)``.

    Parameters
    ----------
    lat : Lattice
        Velocity set.
    rho : Array of shape ``(*grid,)``
        Density.
    u : Array of shape ``(*grid, d)``
        Velocity.

    Returns
    -------
    Array of shape ``(*grid, q)``
        ``w_i rho (1 + 3 c_i.u + 9/2 (c_i.u)^2 - 3/2 u.u)``, in the dtype of ``rho``.

    Notes
    -----
    With ``c_s^2 = 1/3`` the coefficients ``1/c_s^2 = 3``, ``1/(2 c_s^4) = 9/2`` and ``1/(2 c_s^2) = 3/2`` are exact
    in binary floating point.
    """
    c = lat.c(rho.dtype)
    w = lat.w(rho.dtype)
    cu = jnp.einsum("...d,qd->...q", u, c)
    usq = jnp.sum(u * u, axis=-1)[..., None]
    return w * rho[..., None] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)


def macroscopic(lat: Lattice, f: Pop, force: Vec | None = None) -> tuple[Scal, Vec]:
    """Density and velocity ``rho = sum_i f_i``, ``u = (sum_i f_i c_i + F/2) / rho``.

    Parameters
    ----------
    lat : Lattice
        Velocity set.
    f : Array of shape ``(*grid, q)``
        Populations.
    force : Array of shape ``(*grid, d)``, optional
        Body force density ``F`` (Guo half-force shift); ``None`` for no force.

    Returns
    -------
    rho : Array of shape ``(*grid,)``
        Density.
    u : Array of shape ``(*grid, d)``
        Velocity.
    """
    c = lat.c(f.dtype)
    rho = jnp.sum(f, axis=-1)
    mom = jnp.einsum("...q,qd->...d", f, c)
    if force is not None:
        mom = mom + 0.5 * force
    return rho, mom / rho[..., None]


def moment(lat: Lattice, f: Pop, alphas: tuple[int, ...]) -> Scal:
    """Return the population moment ``sum_i f_i prod_k c_{i, alpha_k}``.

    Parameters
    ----------
    lat : Lattice
        Velocity set.
    f : Array of shape ``(*grid, q)``
        Populations.
    alphas : tuple of int
        Direction indices in ``0 .. d-1``.

    Returns
    -------
    Array of shape ``(*grid,)``
        The moment, in the dtype of ``f``.

    Raises
    ------
    ValueError
        If a direction index is outside ``0 .. d-1``.
    """
    _check_alphas(lat.d, alphas)
    c = np.asarray(lat.velocities, dtype=np.int64)
    weight = np.prod(c[:, list(alphas)], axis=1) if alphas else np.ones(lat.q, dtype=np.int64)
    return jnp.einsum("...q,q->...", f, jnp.asarray(weight, dtype=f.dtype))
