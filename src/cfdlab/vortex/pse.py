r"""Particle strength exchange (PSE): viscous vortex blobs with a conservative circulation exchange.

Discretization: Gaussian blobs move with the Biot-Savart velocity of ``cfdlab.vortex.blobs`` (cores fixed) and
exchange circulation (Degond and Mas-Gallic 1989)

``d Gamma_i / dt = (nu / eps^2) sum_j (V_i Gamma_j - V_j Gamma_i) eta_eps(x_i - x_j)``,
``eta(x) = (4 / pi) exp(-|x|^2)``, ``eta_eps(x) = eta(x / eps) / eps^2``,

with ``V_i`` the quadrature weights (``ParticleContainer.volumes``). The kernel is even with ``int x_1^2 eta = 2``
and ``int x_1 x_2 eta = 0``, so for ``Gamma_i = V_i omega(x_i)`` the exchange is a consistent second-order
approximation of ``V_i nu Lap omega(x_i)`` (the moment conditions are derived with SymPy in the unit test). Dense
``O(cap^2)`` sums, rows chunked like ``blob_velocity``. ``c_pair`` (velocity plus exchange) is about 45 flops, so
``ops_per_step = 4 c_pair cap^2``.

Design order: the exchange is order 2 in ``eps`` for smooth vorticity on a lattice with ``h / eps`` fixed (gated by
P09-C06 ``test_pse_rate_order``); no spatial order is claimed in the registry (``space_order = None``); time by
``FloatRK4`` (order 4).

AD modes: pure ``jnp``, smooth (Gaussian kernels); the row declares ``jvp``, ``vjp_unrolled`` and
``vjp_checkpointed`` (contract section 6). The velocity is ``blob_velocity``, whose point-vortex extension of cores
``sigma_j^2 <= 0`` (smooth in ``sigma_j^2``, positive cores unchanged; Phase 09 amendment 21) keeps the generic
Taylor sweep finite where its ``h0 = 1e-2`` perturbation drives cores negative (amendment 20).

Invariants: the exchange term of the pair ``(i, j)`` is antisymmetric, so ``sum Gamma`` is conserved by
construction (``conserved_totals = (sum Gamma,)``). The linear impulse is not conserved off symmetric lattices (the
exchange moves circulation between particles at different positions). Inactive slots are masked out.

Limitations: 2D, unbounded domain, no remeshing (the lattice distorts as the blobs move), dense sums.

References
----------
- Degond, P. and Mas-Gallic, S. (1989). The weighted particle method for convection-diffusion equations. Part 1:
  the case of an isotropic viscosity. Math. Comp. 53, 485-507. doi:10.2307/2008716
- Koumoutsakos, P. and Leonard, A. (1995). High-resolution simulations of the flow around an impulsively started
  cylinder using vortex methods. J. Fluid Mech. 296, 1-38. doi:10.1017/S0022112095002059
- Leonard, A. (1980). doi:10.1016/0021-9991(80)90040-6
"""

import math
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractModel, Params, SolverMetadata
from cfdlab.vortex.blobs import (
    BlobState,
    blob_max_stable_dt,
    blob_tendency,
    blob_velocity,
    check_blob_config,
    row_map,
    total_circulation,
    vortex_metadata,
    zero_tendency,
)

__all__ = ["PSE", "pse_exchange"]

_C_PAIR = 45  # flops of one PSE pair interaction (velocity plus exchange)
_REFERENCES = ("10.2307/2008716", "10.1017/S0022112095002059", "10.1016/0021-9991(80)90040-6")


def pse_exchange(s: BlobState, epsilon: float, nu: float) -> Float[Array, " cap"]:
    r"""PSE circulation rate ``d Gamma_i / dt`` of every slot (zero on inactive slots).

    Parameters
    ----------
    s : BlobState
        State (positions, circulations, quadrature weights ``volumes``).
    epsilon : float
        Exchange kernel width ``eps``.
    nu : float
        Kinematic viscosity.

    Returns
    -------
    Array of shape ``(cap,)``
        The exchange rates; ``sum`` is zero to round-off.

    Notes
    -----
    .. math:: \frac{d\Gamma_i}{dt} = \frac{\nu}{\varepsilon^2} \sum_j (V_i \Gamma_j - V_j \Gamma_i)
        \frac{4}{\pi \varepsilon^2} e^{-|x_i - x_j|^2 / \varepsilon^2}

    References
    ----------
    - Degond and Mas-Gallic (1989), doi:10.2307/2008716
    """
    p = s.particles
    a = p.active
    zero = jnp.zeros_like(s.gamma)
    vol = jnp.where(a, p.volumes, zero)
    g = jnp.where(a, s.gamma, zero)
    xs = p.positions
    coef = nu / epsilon**2 * 4.0 / (math.pi * epsilon**2)
    cols = jnp.stack([vol, g], axis=-1)

    def rows(blk: Float[Array, "c 4"]) -> Float[Array, " c"]:
        xi, vi, gi = blk[:, :2], blk[:, 2], blk[:, 3]
        d = xi[:, None, :] - xs[None, :, :]
        eta = jnp.exp(-jnp.sum(d * d, axis=-1) / epsilon**2)
        ex = (vi[:, None] * cols[None, :, 1] - cols[None, :, 0] * gi[:, None]) * eta
        return coef * jnp.sum(ex, axis=1)

    rate = row_map(rows, jnp.concatenate([xs, vol[:, None], g[:, None]], axis=-1), xs.shape[0])
    return jnp.where(a, rate, zero)


class PSE(AbstractModel[BlobState]):
    r"""Final. Vortex blobs with particle strength exchange (Degond and Mas-Gallic 1989).

    Parameters
    ----------
    epsilon : float
        Exchange kernel width ``eps``.
    nu : float
        Kinematic viscosity.
    cap : int
        Particle slots of the states the model is used with (for ``ops_per_step``).

    Raises
    ------
    ValueError
        If ``epsilon <= 0`` or ``nu < 0`` (section 2.2), or ``cap < 1`` (stricter).

    Notes
    -----
    .. math:: \frac{dx_i}{dt} = u(x_i), \qquad \frac{d\Gamma_i}{dt} = \frac{\nu}{\varepsilon^2}
        \sum_j (V_i \Gamma_j - V_j \Gamma_i) \eta_\varepsilon(x_i - x_j), \qquad \frac{d\sigma_i^2}{dt} = 0

    ``max_stable_dt = min(0.1 sigma_min / max|u|, 0.25 eps^2 / nu)``; ``ops_per_step = 4 c_pair cap^2`` with
    ``c_pair = 45``.

    References
    ----------
    - Degond and Mas-Gallic (1989), doi:10.2307/2008716
    """

    metadata: ClassVar[SolverMetadata] = vortex_metadata(
        "vortex.pse.gaussian.rk4", "ns2d_vorticity", frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}), _REFERENCES
    )

    epsilon: float | int = eqx.field(static=True, converter=float)
    nu: float | int = eqx.field(static=True, converter=float)
    cap: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        """Validate the section 2.2 rules."""
        if not self.epsilon > 0:
            raise ValueError(f"epsilon must be > 0, got {self.epsilon}")
        check_blob_config(self.nu, self.cap)

    def explicit_rhs(self, s: BlobState, t: ScalarLike, params: Params) -> BlobState:
        """Tendency ``(u(x_i), dGamma_i/dt, 0)`` on active slots, zero elsewhere.

        Parameters
        ----------
        s : BlobState
            State.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Parameters (unused).

        Returns
        -------
        BlobState
            Tendency (positions carry the velocity; velocities, volumes and cores zero; bool leaves copied).
        """
        u = blob_velocity(s.particles.positions, s)
        dg = pse_exchange(s, self.epsilon, self.nu)
        return blob_tendency(s, u, dg, jnp.zeros_like(s.sigma2))

    def implicit_rhs(self, s: BlobState, t: ScalarLike, params: Params) -> BlobState:
        """Zero tendency (fully explicit model).

        Parameters
        ----------
        s : BlobState
            State.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Parameters (unused).

        Returns
        -------
        BlobState
            Zeros on every inexact leaf; bool leaves copied.
        """
        return zero_tendency(s)

    def max_stable_dt(self, s: BlobState, params: Params) -> Scalar:
        """``min(0.1 sigma_min / max|u|, 0.25 eps^2 / nu)`` (the viscous term dropped for ``nu = 0``).

        Parameters
        ----------
        s : BlobState
            State.
        params : PyTree
            Parameters (unused).

        Returns
        -------
        Scalar
            Time-step bound.
        """
        dt = blob_max_stable_dt(s)
        if self.nu > 0:
            dt = jnp.minimum(dt, 0.25 * self.epsilon**2 / self.nu)
        return dt

    def conserved_totals(self, s: BlobState) -> Float[Array, " n_cons"]:
        """``(sum Gamma,)``.

        Parameters
        ----------
        s : BlobState
            State.

        Returns
        -------
        Array of shape ``(1,)``
            Total circulation.
        """
        return total_circulation(s)[None]

    def ops_per_step(self) -> int:
        """Flop count per RK4 step, ``4 c_pair cap^2``.

        Returns
        -------
        int
            ``4 x 45 x cap^2``.
        """
        return 4 * _C_PAIR * self.cap * self.cap
