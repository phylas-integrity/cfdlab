r"""Two-dimensional Gaussian vortex blobs: blob state, Biot-Savart velocity, the blob model and its moments.

Discretization: the vorticity is a sum of Gaussian blobs, ``omega(x) = sum_j Gamma_j zeta_{sigma_j}(x - x_j)`` with
``zeta_sigma(x) = exp(-|x|^2 / (2 sigma^2)) / (2 pi sigma^2)`` (Leonard 1980). The velocity is the Biot-Savart sum
``u(x) = sum_j Gamma_j K_{sigma_j}(x - x_j)``, ``K_sigma(x) = (-x_2, x_1) (1 - exp(-|x|^2 / (2 sigma^2))) /
(2 pi |x|^2)`` with the source's core, evaluated densely (``O(m cap)`` pair terms, rows chunked under ``lax.map``
when ``m cap`` exceeds ``2^22``; ``# PHASE2:`` fast multipole). ``|x|^2 = 0`` (the self pair) is guarded by
``jnp.where`` and contributes zero, the limit of ``K_sigma``. ``GaussianBlobs`` moves the blobs with the flow,
``dx_i/dt = u(x_i)``, keeps ``Gamma_i`` and, for ``nu > 0``, spreads the cores, ``d sigma_i^2 / dt = 2 nu``
(core spreading; one blob with ``sigma^2 = 2 nu t`` is exactly the Lamb-Oseen vortex). ``c_pair`` of one pair
interaction is about 30 flops, so ``ops_per_step = 4 c_pair cap^2`` (four RK4 stages).

Design order: no spatial order is claimed (meshless, ``space_order = None``); the blob row is integrated by
``cfdlab.vortex.stepping.FloatRK4`` (order 4). Core spreading converges to the Navier-Stokes solution only for
Gaussian-like vorticity (Greengard 1985); the Lamb-Oseen gate of P09-C06 is such a case.

AD modes: pure ``jnp`` and smooth (``1 - exp`` uses ``expm1``), so forward and reverse mode are exact; the row
declares ``jvp``, ``vjp_unrolled`` and ``vjp_checkpointed`` (contract section 6). Inexact-leaf well-posedness
(Phase 09 amendment 21): a core ``sigma_j^2 <= 0`` is the point-vortex limit, core factor ``1`` in place of
``1 - exp(-|x|^2 / (2 sigma_j^2))``. The extension is ``C^infinity`` in ``sigma_j^2`` for ``|x| > 0`` (every
derivative of ``exp(-a / s)`` tends to 0 as ``s -> 0+``) and leaves positive cores bitwise unchanged, so the
P11-C01 sweep, which perturbs every inexact leaf by white noise and at ``h0 = 1e-2`` drives some of the
``sigma2 = 0.01`` cores negative, sees a finite rollout instead of the overflow of ``exp(+|x|^2 / (2 |sigma^2|))``
that made it non-finite (amendment 20).

Invariants: ``sum Gamma`` is constant (no exchange). For equal cores the pair velocities ``Gamma_i u_ij`` are
antisymmetric and perpendicular to ``x_ij``, so ``d/dt sum Gamma x = 0`` and ``d/dt angular_impulse = 4 nu sum
Gamma`` hold semi-discretely; ``conserved_totals`` is ``(sum Gamma, sum Gamma y, -sum Gamma x)`` (linear invariants,
exact for every Runge-Kutta method). Inactive slots are masked out of every sum. Dtype-generic: float32 states stay
float32.

Limitations: 2D, unbounded domain, dense sums; the linear-impulse identity needs equal cores (true for every row).

References
----------
- Leonard, A. (1980). Vortex methods for flow simulation. J. Comput. Phys. 37, 289-335.
  doi:10.1016/0021-9991(80)90040-6
- Greengard, C. (1985). The core spreading vortex method approximates the wrong equation. J. Comput. Phys. 61,
  345-348. doi:10.1016/0021-9991(85)90091-9
- Cottet, G.-H. and Koumoutsakos, P. D. (2000). Vortex Methods: Theory and Practice. Cambridge University Press.
  doi:10.1017/CBO9780511526442
"""

import math
from collections.abc import Callable
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractModel, Params, SolverMetadata
from cfdlab.particles.container import ParticleContainer

__all__ = [
    "BlobState",
    "GaussianBlobs",
    "angular_impulse",
    "blob_velocity",
    "linear_impulse",
    "moment_rotation_rate",
    "second_moments",
    "total_circulation",
    "vortex_metadata",
]

_MAX_PAIRS = 2**22  # dense pair terms evaluated at once; larger sums are chunked by rows under lax.map
_REFERENCES = ("10.1016/0021-9991(80)90040-6", "10.1016/0021-9991(85)90091-9", "10.1017/CBO9780511526442")
_C_PAIR = 30  # flops of one blob pair interaction


class BlobState(eqx.Module):
    """Final (plain). State of a vortex-particle model.

    Parameters
    ----------
    particles : ParticleContainer
        Blob centres (``positions``), unused zero ``velocities``, quadrature weights ``volumes`` and the active mask.
    gamma : Array of shape ``(cap,)``
        Circulations ``Gamma_i``.
    sigma2 : Array of shape ``(cap,)``
        Squared core sizes ``sigma_i^2``.
    """

    particles: ParticleContainer
    gamma: Float[Array, " cap"]
    sigma2: Float[Array, " cap"]


def vortex_metadata(key: str, equations: str, ad_modes: frozenset[Any], references: tuple[str, ...]) -> SolverMetadata:
    """Registry metadata shared by the vortex rows (contract section 4).

    Parameters
    ----------
    key : str
        Registry key.
    equations : str
        ``"euler2d_vorticity"`` or ``"ns2d_vorticity"``.
    ad_modes : frozenset of str
        Declared AD modes.
    references : tuple of str
        DOIs of the algorithm sources.

    Returns
    -------
    SolverMetadata
        Family ``vortex``, ``time_order = 4``, ``space_order = None``, the ``conservation`` claim,
        ``dtypes_verified = {"float64"}`` and no GPL oracle.
    """
    return SolverMetadata(
        key=key,
        family="vortex",
        equations=equations,
        ad_modes=ad_modes,
        space_order=None,
        time_order=4,
        invariants=frozenset({"conservation"}),
        dtypes_verified=frozenset({"float64"}),
        references=references,
        gpl_oracles=(),
    )


def row_map(
    fn: Callable[[Float[Array, "c k"]], Float[Array, "c ..."]], x: Float[Array, "m k"], cap: int
) -> Float[Array, "m ..."]:
    """Apply a row-wise dense pair sum ``fn`` to the points ``x``, chunked so that a chunk has at most 2^22 pairs.

    Parameters
    ----------
    fn : callable
        Maps a ``(c, k)`` block of rows to a ``(c, ...)`` block of results; rows are independent.
    x : Array of shape ``(m, k)``
        Rows (points, possibly with per-row data appended).
    cap : int
        Number of source slots (columns of the pair sum).

    Returns
    -------
    Array of shape ``(m, ...)``
        ``fn(x)``; evaluated in one block when ``m cap <= 2^22``, else in row chunks under ``lax.map`` (the points
        are zero-padded to a whole number of chunks and the padding is dropped).
    """
    m = x.shape[0]
    chunk = max(1, _MAX_PAIRS // max(cap, 1))
    if m <= chunk:
        return fn(x)
    n_chunks = -(-m // chunk)
    pad = n_chunks * chunk - m
    xp = jnp.concatenate([x, jnp.zeros((pad, x.shape[1]), x.dtype)]) if pad else x
    out = jax.lax.map(fn, xp.reshape(n_chunks, chunk, x.shape[1]))
    return out.reshape((n_chunks * chunk, *out.shape[2:]))[:m]


def _active_gamma(s: BlobState) -> Float[Array, " cap"]:
    return jnp.where(s.particles.active, s.gamma, jnp.zeros_like(s.gamma))


def blob_velocity(x: Float[Array, "m 2"], s: BlobState) -> Float[Array, "m 2"]:
    r"""Biot-Savart velocity of the Gaussian blobs at arbitrary points (Leonard 1980).

    Parameters
    ----------
    x : Array of shape ``(m, 2)``
        Evaluation points.
    s : BlobState
        Blobs; inactive slots contribute nothing.

    Returns
    -------
    Array of shape ``(m, 2)``
        ``u(x)`` in the dtype of the state.

    Notes
    -----
    .. math:: u(x) = \sum_j \Gamma_j \frac{(-(x - x_j)_2, (x - x_j)_1)}{2 \pi |x - x_j|^2}
        \Big(1 - e^{-|x - x_j|^2 / (2 \sigma_j^2)}\Big)

    Coincident points (``|x - x_j| = 0``) contribute zero; a core ``sigma_j^2 <= 0`` is the point vortex (core
    factor 1, the ``sigma_j -> 0`` limit, smooth in ``sigma_j^2`` for ``|x - x_j| > 0``).

    References
    ----------
    - Leonard (1980), doi:10.1016/0021-9991(80)90040-6
    """
    xs = s.particles.positions
    g = _active_gamma(s)
    # sigma2 <= 0 is the point-vortex limit (core factor 1); inactive and point cores never divide
    cored = s.particles.active & (s.sigma2 > 0)
    two_s2 = jnp.where(cored, 2.0 * s.sigma2, jnp.ones_like(s.sigma2))

    def rows(p: Float[Array, "c 2"]) -> Float[Array, "c 2"]:
        d = p[:, None, :] - xs[None, :, :]
        r2 = jnp.sum(d * d, axis=-1)
        ok = r2 > 0
        r2s = jnp.where(ok, r2, jnp.ones_like(r2))
        core = jnp.where(cored[None, :], -jnp.expm1(-r2s / two_s2[None, :]), jnp.ones_like(r2))
        f = jnp.where(ok, core / (2.0 * math.pi * r2s), jnp.zeros_like(r2))
        f = f * g[None, :]
        return jnp.stack([-jnp.sum(f * d[..., 1], axis=1), jnp.sum(f * d[..., 0], axis=1)], axis=-1)

    return row_map(rows, x.astype(xs.dtype), xs.shape[0])


def blob_tendency(
    s: BlobState, u: Float[Array, "cap 2"], dgamma: Float[Array, " cap"], dsigma2: Float[Array, " cap"]
) -> BlobState:
    """Assemble a ``BlobState`` tendency: positions ``u``, zero velocities and volumes, bool leaves copied.

    Parameters
    ----------
    s : BlobState
        State (supplies the bool leaves and the active mask).
    u, dgamma, dsigma2 : Array
        Position, circulation and core rates; zeroed on inactive slots.

    Returns
    -------
    BlobState
        The tendency.
    """
    p = s.particles
    a = p.active
    tp = ParticleContainer(
        positions=jnp.where(a[:, None], u, jnp.zeros_like(u)),
        velocities=jnp.zeros_like(p.velocities),
        volumes=jnp.zeros_like(p.volumes),
        active=a,
        overflow=p.overflow,
        ndim=p.ndim,
    )
    zero = jnp.zeros_like(s.gamma)
    return BlobState(particles=tp, gamma=jnp.where(a, dgamma, zero), sigma2=jnp.where(a, dsigma2, zero))


def zero_tendency(s: BlobState) -> BlobState:
    """Zero tendency (fully explicit models): zeros on every inexact leaf, bool leaves copied.

    Parameters
    ----------
    s : BlobState
        State.

    Returns
    -------
    BlobState
        Zero tendency of the same structure and dtypes.
    """
    return jax.tree.map(lambda a: a if a.dtype == jnp.bool_ else jnp.zeros_like(a), s)


def total_circulation(s: BlobState) -> Float[Array, ""]:
    """Total circulation ``sum_i Gamma_i`` over active slots.

    Parameters
    ----------
    s : BlobState
        State.

    Returns
    -------
    Array of shape ``()``
        ``sum Gamma``.
    """
    return jnp.sum(_active_gamma(s))


def linear_impulse(s: BlobState) -> Float[Array, " 2"]:
    """Linear impulse ``(sum Gamma y, -sum Gamma x)`` over active slots (Cottet and Koumoutsakos 2000, ch. 1).

    Parameters
    ----------
    s : BlobState
        State.

    Returns
    -------
    Array of shape ``(2,)``
        The impulse.
    """
    g, x = _active_gamma(s), s.particles.positions
    return jnp.stack([jnp.sum(g * x[:, 1]), -jnp.sum(g * x[:, 0])])


def angular_impulse(s: BlobState) -> Float[Array, ""]:
    """Angular impulse ``sum Gamma (|x|^2 + 2 sigma^2)`` (the second moment of the Gaussian blob vorticity).

    Parameters
    ----------
    s : BlobState
        State.

    Returns
    -------
    Array of shape ``()``
        The angular impulse; ``d/dt = 4 nu sum Gamma`` under core spreading with equal cores.
    """
    x = s.particles.positions
    return jnp.sum(_active_gamma(s) * (jnp.sum(x * x, axis=-1) + 2.0 * s.sigma2))


def second_moments(s: BlobState) -> Float[Array, "2 2"]:
    """Second moments ``J = sum Gamma x x^T`` of the blob centres over active slots.

    Parameters
    ----------
    s : BlobState
        State.

    Returns
    -------
    Array of shape ``(2, 2)``
        ``J``.
    """
    x = s.particles.positions
    return jnp.einsum("i,ij,ik->jk", _active_gamma(s), x, x)


def moment_rotation_rate(s: BlobState) -> Float[Array, ""]:
    r"""Semi-discrete rotation rate of the principal axes, ``(dJ_xy/dt) / (J_xx - J_yy)``.

    Parameters
    ----------
    s : BlobState
        State (the blobs move with ``blob_velocity``).

    Returns
    -------
    Array of shape ``()``
        The rate.

    Notes
    -----
    .. math:: \frac{dJ_{xy}}{dt} = \sum_i \Gamma_i (u_{x,i} y_i + x_i u_{y,i}), \qquad
        \Omega_h = \frac{dJ_{xy}/dt}{J_{xx} - J_{yy}}

    For an ellipse with axes on ``x`` and ``y`` rotating rigidly at ``Omega``, ``dJ_xy/dt = Omega (J_xx - J_yy)``
    (Kirchhoff's elliptic vortex, Lamb 1906, Art. 159).
    """
    x = s.particles.positions
    u = blob_velocity(x, s)
    g = _active_gamma(s)
    rate = jnp.sum(g * (u[:, 0] * x[:, 1] + x[:, 0] * u[:, 1]))
    j = second_moments(s)
    return rate / (j[0, 0] - j[1, 1])


def blob_max_stable_dt(s: BlobState) -> Scalar:
    """``0.1 sigma_min / max|u|`` over active slots (``inf`` when nothing moves).

    Parameters
    ----------
    s : BlobState
        State.

    Returns
    -------
    Scalar
        Time-step bound in the state dtype.
    """
    a = s.particles.active
    u = blob_velocity(s.particles.positions, s)
    u2 = jnp.max(jnp.where(a, jnp.sum(u * u, axis=-1), jnp.zeros_like(s.gamma)))
    s2 = jnp.min(jnp.where(a, s.sigma2, jnp.full_like(s.sigma2, jnp.inf)))
    moving = u2 > 0
    return jnp.where(moving, 0.1 * jnp.sqrt(s2 / jnp.where(moving, u2, jnp.ones_like(u2))), jnp.inf)


def _check_common(nu: float, cap: int) -> None:
    if not nu >= 0:
        raise ValueError(f"nu must be >= 0, got {nu}")
    if cap < 1:
        raise ValueError(f"cap must be >= 1, got {cap}")


def check_blob_config(nu: float, cap: int) -> None:
    """Validate ``nu >= 0`` and ``cap >= 1`` (shared by the vortex models).

    Parameters
    ----------
    nu : float
        Kinematic viscosity.
    cap : int
        Particle slots.

    Raises
    ------
    ValueError
        If ``nu < 0`` or ``cap < 1``.
    """
    _check_common(nu, cap)


class GaussianBlobs(AbstractModel[BlobState]):
    r"""Final. Inviscid Gaussian vortex blobs (``nu = 0``) or core spreading (``nu > 0``) (Leonard 1980).

    Parameters
    ----------
    sigma : float
        Nominal core size of the row's initial states (the builders set ``sigma2 = sigma^2``); the dynamics use the
        per-blob ``BlobState.sigma2``.
    nu : float, default 0
        Kinematic viscosity of core spreading.
    cap : int
        Particle slots of the states the model is used with (for ``ops_per_step``).

    Raises
    ------
    ValueError
        If ``sigma <= 0`` or ``nu < 0`` (section 2.2), or ``cap < 1`` (stricter).

    Notes
    -----
    .. math:: \frac{dx_i}{dt} = u(x_i), \qquad \frac{d\Gamma_i}{dt} = 0, \qquad \frac{d\sigma_i^2}{dt} = 2 \nu

    ``max_stable_dt = 0.1 sigma_min / max|u|``; ``ops_per_step = 4 c_pair cap^2`` with ``c_pair = 30``.

    References
    ----------
    - Leonard (1980), doi:10.1016/0021-9991(80)90040-6
    """

    metadata: ClassVar[SolverMetadata] = vortex_metadata(
        "vortex.blobs.gaussian.rk4",
        "euler2d_vorticity",
        frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
        _REFERENCES,
    )

    sigma: float | int = eqx.field(static=True, converter=float)
    cap: int = eqx.field(static=True)
    nu: float | int = eqx.field(static=True, converter=float, default=0.0)

    def __check_init__(self) -> None:
        """Validate the section 2.2 rules."""
        if not self.sigma > 0:
            raise ValueError(f"sigma must be > 0, got {self.sigma}")
        check_blob_config(self.nu, self.cap)

    def explicit_rhs(self, s: BlobState, t: ScalarLike, params: Params) -> BlobState:
        """Tendency ``(u(x_i), 0, 2 nu)`` on active slots, zero elsewhere.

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
            Tendency (positions carry the velocity; velocities and volumes zero; bool leaves copied).
        """
        u = blob_velocity(s.particles.positions, s)
        zero = jnp.zeros_like(s.gamma)
        return blob_tendency(s, u, zero, jnp.full_like(s.sigma2, 2.0 * self.nu))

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
        """``0.1 sigma_min / max|u|`` over active slots.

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
        return blob_max_stable_dt(s)

    def conserved_totals(self, s: BlobState) -> Float[Array, " n_cons"]:
        """``(sum Gamma, sum Gamma y, -sum Gamma x)``: circulation and linear impulse.

        Parameters
        ----------
        s : BlobState
            State.

        Returns
        -------
        Array of shape ``(3,)``
            The totals.
        """
        return jnp.concatenate([total_circulation(s)[None], linear_impulse(s)])

    def ops_per_step(self) -> int:
        """Flop count per RK4 step, ``4 c_pair cap^2``.

        Returns
        -------
        int
            ``4 x 30 x cap^2``.
        """
        return 4 * _C_PAIR * self.cap * self.cap
