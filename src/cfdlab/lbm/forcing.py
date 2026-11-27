"""Guo body-force source term for lattice Boltzmann collisions and the force field read from ``params``.

Discretization: the Guo, Zheng and Shi (2002) discrete forcing term in lattice units (``c_s^2 = 1/3``),

    S_i = w_i [ (c_i - u) / c_s^2 + (c_i.u) c_i / c_s^4 ] . F = w_i [ 3 (c_i - u).F + 9 (c_i.u)(c_i.F) ],

returned without its prefactor: the collision applies ``(1 - omega/2)`` for BGK, a factor per even and odd part for
TRT and per moment for MRT. Together with the half-force velocity ``rho u = sum_i f_i c_i + F/2``
(``cfdlab.lbm.lattices.macroscopic``) a forced BGK collision changes the node momentum by exactly ``F``.

Design order: with the half-force shift the forced scheme recovers the Navier-Stokes equations with body force to
second order in the Chapman-Enskog expansion, free of the discrete lattice effects of the naive source
``w_i c_i.F / c_s^2`` (Guo, Zheng and Shi 2002).

AD modes: ``guo_source`` is bilinear in ``(u, F)`` and ``force_field`` is linear in the force (a cast and a
broadcast), both pure ``jnp`` and differentiable in forward and reverse mode.

Invariants: ``sum_i S_i = 0``, ``sum_i S_i c_i = F`` and ``sum_i S_i c_i c_i = u F + F u`` exactly in exact
arithmetic, from the lattice isotropy to rank 4. ``c`` and ``w`` are cast to the dtype of ``u``, so float32 in stays
float32.

Limitations: constant-in-time force per call (time-dependent forcing is the caller's job through ``params``); no
forcing for the entropic KBC collision (``# PHASE2:`` forced KBC); no Shan-Chen or other multiphase forcing.

References
----------
- Guo, Z., Zheng, C. and Shi, B. (2002). Discrete lattice effects on the forcing term in the lattice Boltzmann
  method. Phys. Rev. E 65, 046308. doi:10.1103/PhysRevE.65.046308
- Kruger, T., Kusumaatmaja, H., Kuzmin, A., Shardt, O., Silva, G. and Viggen, E. M. (2017). The Lattice Boltzmann
  Method: Principles and Practice. Springer. doi:10.1007/978-3-319-44649-3
"""

from typing import Any

import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.core.interfaces import Params
from cfdlab.lbm.lattices import Lattice

__all__ = ["force_field", "guo_source"]

Pop = Float[Array, "*grid q"]
Vec = Float[Array, "*grid d"]


def guo_source(lat: Lattice, u: Vec, force: Vec) -> Pop:
    """Guo forcing source ``S_i`` without the collision prefactor.

    Parameters
    ----------
    lat : Lattice
        Velocity set.
    u : Array of shape ``(*grid, d)``
        Velocity (the Guo half-force shifted velocity).
    force : Array of shape ``(*grid, d)``
        Body force density ``F``.

    Returns
    -------
    Array of shape ``(*grid, q)``
        ``S_i``, in the dtype of ``u``.

    Notes
    -----
    ``S_i = w_i [ (c_i - u) / c_s^2 + (c_i.u) c_i / c_s^4 ] . F`` with ``1/c_s^2 = 3`` and ``1/c_s^4 = 9`` exact in
    binary floating point. Its moments are ``sum_i S_i = 0``, ``sum_i S_i c_i = F`` and
    ``sum_i S_i c_i c_i = u F + F u``.
    """
    c = lat.c(u.dtype)
    w = lat.w(u.dtype)
    cf = jnp.einsum("...d,qd->...q", force, c)
    cu = jnp.einsum("...d,qd->...q", u, c)
    uf = jnp.sum(u * force, axis=-1)[..., None]
    return w * (3.0 * (cf - uf) + 9.0 * cu * cf)


def force_field(params: Params, shape: tuple[int, ...], d: int, dtype: Any) -> Vec | None:
    """Body force field ``F`` of shape ``(*shape, d)`` read from ``params["force"]``.

    Parameters
    ----------
    params : mapping
        Model parameters; the optional key ``"force"`` holds ``None``, a ``(d,)`` vector (uniform force, broadcast to
        the grid) or a ``(*shape, d)`` field.
    shape : tuple of int
        Grid shape.
    d : int
        Space dimension.
    dtype : dtype
        Output dtype.

    Returns
    -------
    Array of shape ``(*shape, d)`` or None
        The force field cast to ``dtype``; ``None`` when ``params`` has no force.

    Raises
    ------
    ValueError
        If the force has a shape other than ``(d,)`` or ``(*shape, d)``.
    """
    raw = params.get("force") if params is not None else None
    if raw is None:
        return None
    force = jnp.asarray(raw, dtype=dtype)
    full = (*tuple(shape), int(d))
    if force.shape == (int(d),):
        return jnp.broadcast_to(force, full)
    if force.shape == full:
        return force
    raise ValueError(f"force: shape must be ({d},) or {full}, got {force.shape}")
