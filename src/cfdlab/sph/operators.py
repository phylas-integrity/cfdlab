"""Gathered SPH pair geometry and the pairwise SPH sums of weakly compressible and projection SPH.

Discretization: for each particle ``i`` the ``k`` neighbour slots of a ``NeighbourList`` are gathered into a
``PairGeometry`` (``x_ij`` minimum image, ``r_ij``, ``W_ij``, ``grad_i W_ij = W'(r_ij) x_ij / r_ij``, neighbour ids
``j`` with the sentinel ``cap`` on padding slots, and the mask). Each operator is a masked sum over the slots:

- continuity (Monaghan 1992): ``rho_i' = sum_j m_j v_ij . grad_i W_ij``;
- pressure (Monaghan 1992): ``a_i = -sum_j m_j (p_i / rho_i^2 + p_j / rho_j^2) grad_i W_ij``;
- artificial viscosity (Monaghan 1992): ``a_i = -sum_j m_j Pi_ij grad_i W_ij`` with
  ``Pi_ij = -alpha c0 h (v_ij . x_ij) / (rho_bar_ij (r_ij^2 + 0.01 h^2))`` where ``v_ij . x_ij < 0``, else 0;
- laminar viscosity (Morris, Fox and Zhu 1997, ``mu = rho nu``):
  ``a_i = sum_j m_j nu (rho_i + rho_j) / (rho_i rho_j) (x_ij . grad_i W_ij) / (r_ij^2 + eta^2 h^2) v_ij``;
- delta-SPH density diffusion (Molteni and Colagrossi 2009): ``D_i = delta h c0 sum_j V_j psi_ij . grad_i W_ij``,
  ``psi_ij = 2 (rho_j - rho_i) x_ji / (r_ij^2 + 0.01 h^2)``, ``V_j = m_j / rho_j``;
- projection pair (Cummins and Rudman 1999): ``(G p)_i = sum_j V_j (p_i + p_j) grad_i W_ij`` and
  ``(D u)_i = sum_j V_j (u_j - u_i) . grad_i W_ij``.

Design order: not applicable to a pair sum (kernel-dependent consistency; section 8 measures model orders).

AD modes: pure ``jnp``; neighbour ids are integer gathers without tangents. ``pair_geometry`` and every operator are
differentiable in forward and reverse mode away from kernel breakpoints; the artificial viscosity has a switch at
``v_ij . x_ij = 0`` (reduced AD claim of the models that use it). Square roots are taken of guarded arguments and
densities ``<= 0`` (inactive slots) are replaced by 1 before division, so no NaN reaches a value or a gradient.

Invariants: ``grad_j W_ji = -grad_i W_ij`` bitwise. Pressure, artificial and Morris viscosity give
``sum_i m_i a_i = 0``; pressure and artificial viscosity (central, along ``x_ij``) also
``sum_i m_i x_i x a_i = 0`` on bounded axes; delta-SPH gives ``sum_i V_i D_i = 0``; ``sum_i V_i (G p)_i = 0``; and
``D = -G^*`` in ``<a, b>_V = sum_i V_i a_i . b_i`` (all at round-off, for a symmetric neighbour relation).

Limitations: one kernel and one smoothing length for all particles; the Morris term conserves linear momentum only;
no kernel gradient correction; inactive slots must have empty neighbour rows (``neighbour_list`` guarantees it).
Cost ``O(cap k ndim)``; ``c_pair`` (flops of one pair interaction) is about 20 for the pressure term with the gather.

References
----------
- Monaghan, J. J. (1992). Smoothed particle hydrodynamics. Annu. Rev. Astron. Astrophys. 30, 543-574.
  doi:10.1146/annurev.aa.30.090192.002551
- Monaghan, J. J. (2005). Smoothed particle hydrodynamics. Rep. Prog. Phys. 68, 1703-1759.
  doi:10.1088/0034-4885/68/8/R01
- Morris, J. P., Fox, P. J. and Zhu, Y. (1997). Modeling low Reynolds number incompressible flows using SPH.
  J. Comput. Phys. 136, 214-226. doi:10.1006/jcph.1997.5776
- Molteni, D. and Colagrossi, A. (2009). A simple procedure to improve the pressure evaluation in hydrodynamic
  context using the SPH. Comput. Phys. Commun. 180, 861-872. doi:10.1016/j.cpc.2008.12.004
- Cummins, S. J. and Rudman, M. (1999). An SPH projection method. J. Comput. Phys. 152, 584-607.
  doi:10.1006/jcph.1999.6246
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, ScalarLike

from cfdlab.particles.cell_list import CellListSpec, NeighbourList, pair_vectors
from cfdlab.sph.kernels import AbstractSPHKernel

__all__ = [
    "PairGeometry",
    "artificial_viscosity",
    "continuity_rate",
    "delta_sph_rate",
    "divergence_difference",
    "gradient_sum",
    "morris_viscosity",
    "pair_geometry",
    "pressure_acceleration",
]


class PairGeometry(eqx.Module):
    """Plain, final. Gathered pair data of one neighbour list; padding slots hold exact zeros and ``j = cap``.

    Parameters
    ----------
    xij : Array of shape ``(cap, k, ndim)``
        Minimum-image pair vectors ``x_i - x_j``.
    r : Array of shape ``(cap, k)``
        Pair distances.
    gW : Array of shape ``(cap, k, ndim)``
        Kernel gradients ``grad_i W_ij``.
    W : Array of shape ``(cap, k)``
        Kernel values ``W_ij``.
    j : Array of shape ``(cap, k)``, int
        Neighbour ids, sentinel ``cap`` on padding slots.
    mask : Array of shape ``(cap, k)``, bool
        True on real pairs.
    """

    xij: Float[Array, "cap k ndim"]
    r: Float[Array, "cap k"]
    gW: Float[Array, "cap k ndim"]
    W: Float[Array, "cap k"]
    j: Int[Array, "cap k"]
    mask: Bool[Array, "cap k"]


def _gather(a: Array, j: Int[Array, "cap k"], fill: float = 0.0) -> Array:
    """Gather rows ``a[j]`` with the sentinel ``j = cap`` reading an appended row equal to ``fill``."""
    pad = jnp.full((1, *a.shape[1:]), fill, a.dtype)
    return jnp.concatenate([a, pad], axis=0)[j]


def _safe_rho(rho: Float[Array, " cap"]) -> Float[Array, " cap"]:
    """Densities with nonpositive entries (inactive slots) replaced by 1, so divisions stay finite."""
    return jnp.where(rho > 0, rho, jnp.ones_like(rho))


def _msum(pg: PairGeometry, t: Array) -> Array:
    """Masked sum of pair terms ``t`` of shape ``(cap, k)`` or ``(cap, k, ndim)`` over the slots."""
    mask = pg.mask if t.ndim == 2 else pg.mask[..., None]
    return jnp.sum(jnp.where(mask, t, jnp.zeros_like(t)), axis=1)


def pair_geometry(
    x: Float[Array, "cap ndim"],
    active: Bool[Array, " cap"],
    nl: NeighbourList,
    spec: CellListSpec,
    kernel: AbstractSPHKernel,
    h: ScalarLike,
) -> PairGeometry:
    r"""Gather the pair geometry of a neighbour list.

    Parameters
    ----------
    x : Array of shape ``(cap, ndim)``
        Positions (unwrapped positions are valid on periodic axes).
    active : Array of shape ``(cap,)``, bool
        Slot occupancy; pairs involving an inactive slot are masked.
    nl : NeighbourList
        Neighbour rows built for ``x`` with ``spec``.
    spec : CellListSpec
        Box description (minimum image on periodic axes).
    kernel : AbstractSPHKernel
        Smoothing kernel with ``kernel.ndim == spec.ndim``.
    h : scalar
        Smoothing length.

    Returns
    -------
    PairGeometry
        Pair vectors, distances, kernel values and gradients; zeros on padding slots.

    Raises
    ------
    ValueError
        If ``kernel.ndim != spec.ndim``.

    Notes
    -----
    .. math:: x_{ij} = x_i - x_j - L\,\mathrm{round}((x_i - x_j)/L), \quad
        \nabla_i W_{ij} = W'(r_{ij}) \frac{x_{ij}}{r_{ij}}

    The distance is the square root of ``jnp.where(mask & (r^2 > 0), r^2, 1)``, zero elsewhere.
    """
    if kernel.ndim != spec.ndim:
        raise ValueError(f"kernel ndim={kernel.ndim} differs from spec ndim={spec.ndim}")
    j = nl.idx
    mask = jnp.logical_and(nl.mask, active[:, None])
    xj = _gather(x, j)
    xij = pair_vectors(x[:, None, :], xj, spec)
    xij = jnp.where(mask[..., None], xij, jnp.zeros_like(xij))
    r2 = jnp.sum(xij * xij, axis=-1)
    pos = jnp.logical_and(mask, r2 > 0)
    r = jnp.where(pos, jnp.sqrt(jnp.where(pos, r2, jnp.ones_like(r2))), jnp.zeros_like(r2))
    w = jnp.where(mask, kernel.W(r, h), jnp.zeros_like(r))
    gw = jnp.where(mask[..., None], kernel.grad(xij, h), jnp.zeros_like(xij))
    return PairGeometry(xij=xij, r=r, gW=gw, W=w, j=j, mask=mask)


def continuity_rate(pg: PairGeometry, m: Float[Array, " cap"], v: Float[Array, "cap ndim"]) -> Float[Array, " cap"]:
    r"""Continuity equation rate ``rho_i' = sum_j m_j v_ij . grad_i W_ij`` (Monaghan 1992).

    Parameters
    ----------
    pg : PairGeometry
        Gathered pair data.
    m : Array of shape ``(cap,)``
        Masses.
    v : Array of shape ``(cap, ndim)``
        Velocities.

    Returns
    -------
    Array of shape ``(cap,)``
        ``d rho_i / dt``; 0 on inactive slots.

    Notes
    -----
    .. math:: \frac{d\rho_i}{dt} = \sum_j m_j \, v_{ij} \cdot \nabla_i W_{ij}
    """
    vij = v[:, None, :] - _gather(v, pg.j)
    return _msum(pg, _gather(m, pg.j) * jnp.sum(vij * pg.gW, axis=-1))


def pressure_acceleration(
    pg: PairGeometry, m: Float[Array, " cap"], rho: Float[Array, " cap"], p: Float[Array, " cap"]
) -> Float[Array, "cap ndim"]:
    r"""Symmetric pressure acceleration ``-sum_j m_j (p_i/rho_i^2 + p_j/rho_j^2) grad_i W_ij`` (Monaghan 1992).

    Parameters
    ----------
    pg : PairGeometry
        Gathered pair data.
    m, rho, p : Array of shape ``(cap,)``
        Masses, densities and pressures.

    Returns
    -------
    Array of shape ``(cap, ndim)``
        Accelerations; conserve linear and angular momentum.

    Notes
    -----
    .. math:: a_i = -\sum_j m_j \left(\frac{p_i}{\rho_i^2} + \frac{p_j}{\rho_j^2}\right) \nabla_i W_{ij}
    """
    q = p / _safe_rho(rho) ** 2
    coef = _gather(m, pg.j) * (q[:, None] + _gather(q, pg.j))
    return -_msum(pg, coef[..., None] * pg.gW)


def artificial_viscosity(
    pg: PairGeometry,
    m: Float[Array, " cap"],
    rho: Float[Array, " cap"],
    v: Float[Array, "cap ndim"],
    *,
    alpha: ScalarLike,
    c0: ScalarLike,
    h: ScalarLike,
) -> Float[Array, "cap ndim"]:
    r"""Monaghan artificial viscosity ``-sum_j m_j Pi_ij grad_i W_ij`` (central, active on approaching pairs).

    Parameters
    ----------
    pg : PairGeometry
        Gathered pair data.
    m, rho : Array of shape ``(cap,)``
        Masses and densities.
    v : Array of shape ``(cap, ndim)``
        Velocities.
    alpha, c0, h : scalar
        Viscosity coefficient, sound speed and smoothing length.

    Returns
    -------
    Array of shape ``(cap, ndim)``
        Accelerations; conserve linear and angular momentum.

    Notes
    -----
    .. math:: \Pi_{ij} = \begin{cases} -\dfrac{\alpha c_0 h\, v_{ij}\cdot x_{ij}}
        {\bar\rho_{ij} (r_{ij}^2 + 0.01 h^2)}, & v_{ij}\cdot x_{ij} < 0 \ 0, & \text{otherwise}\end{cases},
        \qquad \bar\rho_{ij} = \tfrac12(\rho_i + \rho_j)
    """
    rs = _safe_rho(rho)
    vij = v[:, None, :] - _gather(v, pg.j)
    vx = jnp.sum(vij * pg.xij, axis=-1)
    rbar = 0.5 * (rs[:, None] + _gather(rs, pg.j, 1.0))
    pi = -jnp.asarray(alpha) * c0 * h * vx / (rbar * (pg.r**2 + 0.01 * h * h))
    pi = jnp.where(vx < 0, pi, jnp.zeros_like(pi))
    return -_msum(pg, (_gather(m, pg.j) * pi)[..., None] * pg.gW)


def morris_viscosity(
    pg: PairGeometry,
    m: Float[Array, " cap"],
    rho: Float[Array, " cap"],
    v: Float[Array, "cap ndim"],
    *,
    nu: ScalarLike,
    eta: ScalarLike,
    h: ScalarLike,
) -> Float[Array, "cap ndim"]:
    r"""Laminar viscosity of Morris, Fox and Zhu (1997) with ``mu = rho nu`` (coefficient symmetric in ``i, j``).

    Parameters
    ----------
    pg : PairGeometry
        Gathered pair data.
    m, rho : Array of shape ``(cap,)``
        Masses and densities.
    v : Array of shape ``(cap, ndim)``
        Velocities.
    nu, eta, h : scalar
        Kinematic viscosity, regularization factor and smoothing length.

    Returns
    -------
    Array of shape ``(cap, ndim)``
        Accelerations along ``v_ij``; conserve linear momentum (not angular momentum).

    Notes
    -----
    .. math:: a_i = \sum_j m_j \nu \frac{\rho_i + \rho_j}{\rho_i \rho_j}
        \frac{x_{ij}\cdot\nabla_i W_{ij}}{r_{ij}^2 + \eta^2 h^2} v_{ij}
    """
    rs = _safe_rho(rho)
    rj = _gather(rs, pg.j, 1.0)
    vij = v[:, None, :] - _gather(v, pg.j)
    coef = _gather(m, pg.j) * nu * (rs[:, None] + rj) / (rs[:, None] * rj)
    coef = coef * jnp.sum(pg.xij * pg.gW, axis=-1) / (pg.r**2 + eta * eta * h * h)
    return _msum(pg, coef[..., None] * vij)


def delta_sph_rate(
    pg: PairGeometry,
    m: Float[Array, " cap"],
    rho: Float[Array, " cap"],
    *,
    delta: ScalarLike,
    c0: ScalarLike,
    h: ScalarLike,
) -> Float[Array, " cap"]:
    r"""Density diffusion of Molteni and Colagrossi (2009), ``delta h c0 sum_j V_j psi_ij . grad_i W_ij``.

    Parameters
    ----------
    pg : PairGeometry
        Gathered pair data.
    m, rho : Array of shape ``(cap,)``
        Masses and densities (``V_j = m_j / rho_j``).
    delta, c0, h : scalar
        Diffusion coefficient, sound speed and smoothing length.

    Returns
    -------
    Array of shape ``(cap,)``
        Density rate added to the continuity equation; ``sum_i V_i D_i = 0``.

    Notes
    -----
    .. math:: D_i = \delta h c_0 \sum_j V_j \psi_{ij}\cdot\nabla_i W_{ij}, \qquad
        \psi_{ij} = 2 (\rho_j - \rho_i) \frac{x_{ji}}{r_{ij}^2 + 0.01 h^2}
    """
    rs = _safe_rho(rho)
    rj = _gather(rs, pg.j, 1.0)
    vj = _gather(m, pg.j) / rj
    psi = (2.0 * (rj - rs[:, None]) / (pg.r**2 + 0.01 * h * h))[..., None] * (-pg.xij)
    return jnp.asarray(delta) * h * c0 * _msum(pg, vj * jnp.sum(psi * pg.gW, axis=-1))


def gradient_sum(pg: PairGeometry, V: Float[Array, " cap"], p: Float[Array, " cap"]) -> Float[Array, "cap ndim"]:
    r"""Symmetric gradient ``(G p)_i = sum_j V_j (p_i + p_j) grad_i W_ij``.

    Parameters
    ----------
    pg : PairGeometry
        Gathered pair data.
    V : Array of shape ``(cap,)``
        Particle volumes.
    p : Array of shape ``(cap,)``
        Scalar field.

    Returns
    -------
    Array of shape ``(cap, ndim)``
        The gradient; ``sum_i V_i (G p)_i = 0`` and ``G = -D^*`` in ``<., .>_V``.

    Notes
    -----
    .. math:: (G p)_i = \sum_j V_j (p_i + p_j) \nabla_i W_{ij}
    """
    coef = _gather(V, pg.j) * (p[:, None] + _gather(p, pg.j))
    return _msum(pg, coef[..., None] * pg.gW)


def divergence_difference(
    pg: PairGeometry, V: Float[Array, " cap"], u: Float[Array, "cap ndim"]
) -> Float[Array, " cap"]:
    r"""Difference divergence ``(D u)_i = sum_j V_j (u_j - u_i) . grad_i W_ij = -(G^* u)_i``.

    Parameters
    ----------
    pg : PairGeometry
        Gathered pair data.
    V : Array of shape ``(cap,)``
        Particle volumes.
    u : Array of shape ``(cap, ndim)``
        Vector field.

    Returns
    -------
    Array of shape ``(cap,)``
        The divergence; exact for constant ``u`` (zero).

    Notes
    -----
    .. math:: (D u)_i = \sum_j V_j (u_j - u_i)\cdot\nabla_i W_{ij}, \qquad
        \sum_i V_i p_i (D u)_i = -\sum_i V_i u_i \cdot (G p)_i
    """
    uji = _gather(u, pg.j) - u[:, None, :]
    return _msum(pg, _gather(V, pg.j) * jnp.sum(uji * pg.gW, axis=-1))
