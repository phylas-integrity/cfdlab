"""Learned conservative closures for coarse 1D finite-volume solvers, trained through the solver (solver in the loop).

Discretization
    ``FluxClosure`` is a periodic two-layer CNN that outputs one face flux per cell, ``F_{i+1/2} =
    conv2(tanh(conv1(u)))_i``, and corrects a state by the flux difference ``-(dt / h) (F_{i+1/2} - F_{i-1/2})``
    (a learned closure with a conservation constraint, Kochkov et al.). ``CorrectedStepper`` applies the
    correction after each step of a base stepper: ``s^{n+1} = S(s^n) + C(S(s^n))``. The solver-in-the-loop loss
    (Um et al.) rolls the corrected solver ``unroll`` steps from windows of reference data and sums the squared
    trajectory mismatch. ``smooth_periodic_ic`` gives exact cell averages of a smooth periodic profile by
    differences of its antiderivative; ``coarse_trajectories`` restricts a fine SSPRK3 rollout (Shu and Osher)
    to a coarse grid by exact cell-average restriction.
Design order
    A learned correction has no design order; ``CorrectedStepper.order = 1`` is the base-consistency bound
    (contract section 3.11).
AD modes
    ``FluxClosure`` and ``fluctuation_energy`` are smooth ``jnp`` maps (``jvp`` and reverse). The loss is
    differentiated in reverse mode through ``cfdlab.adjoint.checkpoint.Unrolled`` rollouts (``vjp_unrolled``,
    ``integrate`` with ``checkpoint_inner=False``); ``coarse_trajectories`` and ``train_solver_in_loop`` are data
    and training drivers, no derivative is claimed through them.
Invariants
    The correction has zero sum (telescoping flux difference), so a flux-form base scheme corrected by it keeps
    the cell mean to round-off. Both convolutions and the periodic difference commute with cyclic shifts.
    Dtype-generic: a float32 state stays float32.
Limitations
    One component on a uniform periodic grid; states are ``(n, 1)``. The loss and the drivers pass
    ``params = {}`` to the model (the Burgers rows take none). The loss restarts the base stepper at every step
    of a window (one ``Unrolled`` rollout of one step each, to expose the intermediate states), exact for one-step
    base methods such as SSPRK3; a multistep base would be re-initialized each step. Parameter initialization uses
    the default floating dtype.

References
----------
- K. Um, R. Brand, Y. Fei, P. Holl, N. Thuerey, Solver-in-the-loop: learning from differentiable physics to
  interact with iterative PDE-solvers, NeurIPS 2020, doi:10.48550/arXiv.2007.00016.
- D. Kochkov, J. A. Smith, A. Alieva, Q. Wang, M. P. Brenner, S. Hoyer, Machine learning-accelerated
  computational fluid dynamics, PNAS 118 (2021) e2101784118, doi:10.1073/pnas.2101784118.
- C.-W. Shu, S. Osher, Efficient implementation of essentially non-oscillatory shock-capturing schemes,
  J. Comput. Phys. 77 (1988) 439-471, doi:10.1016/0021-9991(88)90177-5.
"""

import math
from collections.abc import Sequence
from typing import Any, ClassVar, cast

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray, Scalar, ScalarLike

from cfdlab.adjoint.checkpoint import Unrolled
from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, Params
from cfdlab.ml.layers import PeriodicConv1d
from cfdlab.ml.optim import train_adam
from cfdlab.time.ssp import SSPRK3

__all__ = [
    "CorrectedStepper",
    "FluxClosure",
    "coarse_trajectories",
    "fluctuation_energy",
    "smooth_periodic_ic",
    "solver_in_loop_loss",
    "train_solver_in_loop",
]

_N_MODES = 3  # smooth_periodic_ic wavenumbers k = 1, 2, 3


def _check_positive_int(name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")


def _check_positive(name: str, value: float) -> None:
    if not value > 0.0:
        raise ValueError(f"{name} must be > 0, got {value}")


class FluxClosure(eqx.Module):
    """Final, plain. Learned conservative closure: a periodic CNN that outputs face fluxes.

    Parameters
    ----------
    n_channels : int
        Hidden channels of the CNN, ``>= 1``.
    kernel : int
        Odd stencil width of both convolutions.
    h : float or int
        Cell width, ``> 0`` (static).
    key : PRNGKeyArray
        Split into the keys of ``conv1`` and ``conv2``.
    out_scale : float or int, optional
        Weight scale of ``conv2`` (default 0.01, so the initial correction is small).

    Raises
    ------
    ValueError
        If ``n_channels < 1``, ``h <= 0``, or ``kernel`` is below 1 or even.

    Notes
    -----
    ``F_{i+1/2} = conv2(tanh(conv1(u[None])))[0]_i`` with ``conv1: 1 -> n_channels`` (scale 1) and
    ``conv2: n_channels -> 1`` (scale ``out_scale``), and the correction

    ``C_i(u) = -(dt / h) (F_{i+1/2} - F_{i-1/2})``, so ``sum_i C_i(u) = 0`` (telescoping),

    with ``F_{-1/2} = F_{n-1/2}`` (periodic). The zero sum makes the closure conservative.

    References
    ----------
    - D. Kochkov et al., PNAS 118 (2021) e2101784118, doi:10.1073/pnas.2101784118.

    Examples
    --------
    >>> c = FluxClosure(4, 5, 0.125, key=jax.random.key(0))
    >>> c.correction(jnp.ones(8), 0.01).shape
    (8,)
    """

    conv1: PeriodicConv1d
    conv2: PeriodicConv1d
    h: float = eqx.field(static=True, converter=float)

    def __init__(
        self, n_channels: int, kernel: int, h: float | int, *, key: PRNGKeyArray, out_scale: float | int = 0.01
    ) -> None:
        _check_positive_int("n_channels", n_channels)
        _check_positive("h", float(h))
        k1, k2 = jax.random.split(key)
        self.conv1 = PeriodicConv1d(1, n_channels, kernel, key=k1, scale=1.0)
        self.conv2 = PeriodicConv1d(n_channels, 1, kernel, key=k2, scale=out_scale)
        self.h = float(h)

    def flux(self, u: Float[Array, " n"]) -> Float[Array, " n"]:
        """Return the learned face fluxes ``F_{i+1/2}``, ``i = 0, ..., n - 1``.

        Parameters
        ----------
        u : Float[Array, " n"]
            Cell averages on the periodic grid; its dtype sets the computation dtype.

        Returns
        -------
        Float[Array, " n"]
            Flux at the right face of each cell, same dtype as ``u``.
        """
        return self.conv2(jnp.tanh(self.conv1(u[None])))[0]

    def correction(self, u: Float[Array, " n"], dt: ScalarLike) -> Float[Array, " n"]:
        """Return the conservative correction ``-(dt / h) (F_{i+1/2} - F_{i-1/2})``.

        Parameters
        ----------
        u : Float[Array, " n"]
            Cell averages on the periodic grid.
        dt : ScalarLike
            Time step (may be traced); cast to the dtype of ``u``.

        Returns
        -------
        Float[Array, " n"]
            Correction with zero sum up to summation round-off, same dtype as ``u``.
        """
        f = self.flux(u)
        ratio = jnp.asarray(dt, dtype=u.dtype) / self.h
        return -ratio * (f - jnp.roll(f, 1))


def _check_state(s: Array) -> None:
    if s.ndim != 2 or s.shape[1] != 1:
        raise ValueError(f"state must have shape (n, 1) (one component per cell), got {s.shape}")


class CorrectedStepper(AbstractTimeStepper[Float[Array, "n 1"], Any]):
    """Final. A base time stepper followed by a learned conservative correction.

    Parameters
    ----------
    base : AbstractTimeStepper
        Base integrator (SSPRK3 in the Phase 12 tests).
    closure : FluxClosure
        Learned closure applied to the base step's output.

    Notes
    -----
    ``(s1, ss1) = base.step(model, s, ss, t, dt, params)`` and ``s^{n+1} = s1 + C(s1[:, 0], dt)[:, None]`` with
    ``C = closure.correction``; ``init = base.init``. ``order = 1``: a learned correction has no design order, 1 is
    the base-consistency bound. With a flux-form base scheme the cell mean is conserved to round-off.

    References
    ----------
    - K. Um et al., Solver-in-the-loop, NeurIPS 2020, doi:10.48550/arXiv.2007.00016.

    Examples
    --------
    >>> CorrectedStepper.order
    1
    """

    base: AbstractTimeStepper[Any, Any]
    closure: FluxClosure
    order: ClassVar[int] = 1

    def init(
        self, model: AbstractModel[Any], s: Float[Array, "n 1"], t0: ScalarLike, dt: ScalarLike, params: Params
    ) -> Any:
        """Return ``base.init(...)`` after checking the ``(n, 1)`` state (ValueError); see ``AbstractTimeStepper``."""
        _check_state(s)
        return self.base.init(model, s, t0, dt, params)

    def step(
        self,
        model: AbstractModel[Any],
        s: Float[Array, "n 1"],
        ss: Any,
        t: ScalarLike,
        dt: ScalarLike,
        params: Params,
    ) -> tuple[Float[Array, "n 1"], Any]:
        """Return the base step plus the closure correction; ValueError unless ``s`` is ``(n, 1)``."""
        _check_state(s)
        s1, ss1 = self.base.step(model, s, ss, t, dt, params)
        return s1 + self.closure.correction(s1[:, 0], dt)[:, None], ss1


def smooth_periodic_ic(key: PRNGKeyArray, n: int) -> Float[Array, "n 1"]:
    """Return exact cell averages on ``[0, 1)`` of a random smooth periodic profile.

    Parameters
    ----------
    key : PRNGKeyArray
        Key of the amplitudes; ``fold_in(key, 1)`` draws the phases.
    n : int
        Number of uniform cells, ``>= 1``.

    Returns
    -------
    Float[Array, "n 1"]
        Cell averages, default floating dtype.

    Raises
    ------
    ValueError
        If ``n < 1``.

    Notes
    -----
    ``u(x) = 0.5 + sum_{k=1}^{3} a_k sin(2 pi k x + phi_k)`` with ``a = 0.1 normal(key, (3,))`` and
    ``phi = 2 pi uniform(fold_in(key, 1), (3,))``. With the antiderivative of the fluctuation
    ``A(x) = -sum_k a_k cos(2 pi k x + phi_k) / (2 pi k)``, the average over ``[x_i, x_{i+1}]`` is
    ``0.5 + (A(x_{i+1}) - A(x_i)) / h`` (no quadrature), so the mean of ``r`` consecutive averages on ``r n`` cells
    is the average on ``n`` cells.

    Examples
    --------
    >>> smooth_periodic_ic(jax.random.key(0), 8).shape
    (8, 1)
    """
    _check_positive_int("n", n)
    a = 0.1 * jax.random.normal(key, (_N_MODES,))
    phi = 2.0 * math.pi * jax.random.uniform(jax.random.fold_in(key, 1), (_N_MODES,))
    k = jnp.arange(1, _N_MODES + 1, dtype=a.dtype)
    edges = jnp.arange(n + 1, dtype=a.dtype) / n
    anti = -jnp.sum(a / (2.0 * math.pi * k) * jnp.cos(2.0 * math.pi * k * edges[:, None] + phi), axis=1)
    h = 1.0 / n
    return (0.5 + (anti[1:] - anti[:-1]) / h)[:, None]


def fluctuation_energy(u: Float[Array, "n 1"], h: float | int) -> Scalar:
    """Return the fluctuation energy ``E(u) = h sum_i (u_i - mean(u))^2`` (contract section 2.2).

    Parameters
    ----------
    u : Float[Array, "n 1"]
        Cell averages of one component.
    h : float or int
        Cell width, ``> 0``.

    Returns
    -------
    Scalar
        The energy, same dtype as ``u``.

    Raises
    ------
    ValueError
        If ``h <= 0``.

    Notes
    -----
    The mean is conserved exactly by every flux-form scheme here, so only the fluctuation carries information.

    Examples
    --------
    >>> float(fluctuation_energy(jnp.asarray([[1.0], [3.0]]), 0.5))
    1.0
    """
    h_f = float(h)
    _check_positive("h", h_f)
    return h_f * jnp.sum((u - jnp.mean(u)) ** 2)


@eqx.filter_jit
def _restricted_rollouts(
    fine: AbstractModel[Any], u0: Float[Array, "b nf 1"], ratio: int, dt_fine: float, n_steps: int
) -> Float[Array, "b T nc"]:
    """Jitted body of ``coarse_trajectories`` (static ``ratio``, ``dt_fine``, ``n_steps``)."""
    n_coarse = u0.shape[1] // ratio
    params: dict[str, Any] = {}

    def restrict(s: Array) -> Array:
        return jnp.mean(s[:, 0].reshape(n_coarse, ratio), axis=1)

    def one(s0: Array) -> Array:
        def body(s: Array, k: Array) -> tuple[Array, Array]:
            t0 = k.astype(s.dtype) * (ratio * dt_fine)
            s = Unrolled().rollout(fine, SSPRK3(), s, t0=t0, dt=dt_fine, n_steps=ratio, params=params)
            return s, restrict(s)

        _, snaps = jax.lax.scan(body, s0, jnp.arange(n_steps))
        return jnp.concatenate([restrict(s0)[None], snaps], axis=0)

    return jax.vmap(one)(u0)


def coarse_trajectories(
    fine: AbstractModel[Any],
    keys: Sequence[PRNGKeyArray],
    *,
    n_coarse: int,
    ratio: int,
    dt_coarse: float | int,
    n_steps: int,
) -> Float[Array, "b T nc"]:
    """Return fine-solver reference trajectories restricted to the coarse grid.

    Parameters
    ----------
    fine : AbstractModel
        Fine model on ``n_coarse ratio`` periodic cells of ``[0, 1)`` with ``(n, 1)`` states.
    keys : sequence of PRNGKeyArray
        One key per trajectory; the initial state is ``smooth_periodic_ic(key, n_coarse ratio)``.
    n_coarse, ratio : int
        Coarse cell count and refinement ratio, each ``>= 1``.
    dt_coarse : float or int
        Coarse time step, ``> 0``; the fine step is ``dt_coarse / ratio``.
    n_steps : int
        Coarse steps, ``>= 1``.

    Returns
    -------
    Float[Array, "b T nc"]
        Restricted snapshots, ``T = n_steps + 1`` including the initial one, ``nc = n_coarse``.

    Raises
    ------
    ValueError
        If ``keys`` is empty, a count is below 1 or ``dt_coarse <= 0``.

    Notes
    -----
    SSPRK3 (Shu and Osher) with ``dt_coarse / ratio`` and ``params = {}``; after every ``ratio`` fine steps the state
    is restricted by the mean of ``ratio`` consecutive cells (exact cell-average restriction). One jitted
    ``lax.scan`` over the coarse steps, ``vmap`` over the trajectories.

    References
    ----------
    - C.-W. Shu, S. Osher, J. Comput. Phys. 77 (1988) 439-471, doi:10.1016/0021-9991(88)90177-5.
    """
    if len(keys) == 0:
        raise ValueError("keys must hold at least one key (one trajectory per key), got none")
    _check_positive_int("n_coarse", n_coarse)
    _check_positive_int("ratio", ratio)
    _check_positive_int("n_steps", n_steps)
    dt_c = float(dt_coarse)
    _check_positive("dt_coarse", dt_c)
    u0 = jnp.stack([smooth_periodic_ic(k, n_coarse * ratio) for k in keys])
    return _restricted_rollouts(fine, u0, int(ratio), dt_c / ratio, int(n_steps))


def _check_loss_config(data: Array, unroll: int, stride: int) -> None:
    _check_positive_int("unroll", unroll)
    _check_positive_int("stride", stride)
    if data.ndim != 3:
        raise ValueError(f"data must have shape (b, T, n), got {data.shape}")
    if data.shape[1] <= unroll:
        raise ValueError(f"need T > unroll (T counts snapshots), got T = {data.shape[1]} and unroll = {unroll}")


def solver_in_loop_loss(
    stepper: CorrectedStepper,
    model: AbstractModel[Any],
    data: Float[Array, "b T n"],
    *,
    dt: float | int,
    unroll: int,
    stride: int,
) -> Scalar:
    """Return the solver-in-the-loop loss of a corrected stepper on windows of reference trajectories.

    Parameters
    ----------
    stepper : CorrectedStepper
        Corrected coarse stepper.
    model : AbstractModel
        Coarse model on ``n`` cells (``(n, 1)`` states), called with ``params = {}``.
    data : Float[Array, "b T n"]
        Reference trajectories, ``T`` snapshots each, spaced by ``dt``.
    dt : float or int
        Coarse time step.
    unroll : int
        Steps per window, ``>= 1``.
    stride : int
        Distance between window starts, ``>= 1``.

    Returns
    -------
    Scalar
        The loss.

    Raises
    ------
    ValueError
        If ``unroll < 1``, ``stride < 1`` or ``T <= unroll``.

    Notes
    -----
    With starts ``s0 in range(0, T - unroll, stride)`` (``S`` windows) and ``u_j`` the corrected rollout from
    ``data[b, s0]`` at time ``s0 dt``,

    ``L = (1 / (b S n)) sum_{b, s0} sum_{j=1}^{unroll} ||u_j - data[b, s0 + j]||^2``.

    Each step is one ``Unrolled`` rollout (reverse mode through ``integrate`` with ``checkpoint_inner=False``), so
    every intermediate state enters the loss; windows are batched by ``vmap``.

    References
    ----------
    - K. Um et al., Solver-in-the-loop, NeurIPS 2020, doi:10.48550/arXiv.2007.00016.
    """
    _check_loss_config(data, unroll, stride)
    b, t_len, n = data.shape
    starts = jnp.arange(0, t_len - unroll, stride)
    n_windows = int(starts.shape[0])
    dt_f = float(dt)
    params: dict[str, Any] = {}
    u0 = data[:, starts]  # (b, S, n)
    targets = jnp.stack([data[:, starts + j] for j in range(1, unroll + 1)], axis=2)  # (b, S, unroll, n)
    t_start = starts.astype(data.dtype) * dt_f

    def window(u: Array, t: Array) -> Array:
        s = u[:, None]
        out: list[Array] = []
        for j in range(unroll):
            s = Unrolled().rollout(model, stepper, s, t0=t + j * dt_f, dt=dt_f, n_steps=1, params=params)
            out.append(s[:, 0])
        return jnp.stack(out)

    pred = jax.vmap(jax.vmap(window), in_axes=(0, None))(u0, t_start)
    count = b * n_windows * n
    return jnp.sum((pred - targets) ** 2) / count


def train_solver_in_loop(
    model: AbstractModel[Any],
    base: AbstractTimeStepper[Any, Any],
    closure: FluxClosure,
    data: Float[Array, "b T n"],
    *,
    dt: float | int,
    unroll: int,
    stride: int,
    n_steps: int,
) -> tuple[FluxClosure, Float[Array, " n_steps"]]:
    """Train a closure by Adam on the solver-in-the-loop loss.

    Parameters
    ----------
    model : AbstractModel
        Coarse model.
    base : AbstractTimeStepper
        Base coarse stepper.
    closure : FluxClosure
        Initial closure (its inexact arrays are the parameters).
    data : Float[Array, "b T n"]
        Reference trajectories.
    dt : float or int
        Coarse time step.
    unroll, stride : int
        Window length and start stride, each ``>= 1``.
    n_steps : int
        Adam steps, ``>= 1``.

    Returns
    -------
    tuple of (FluxClosure, Float[Array, " n_steps"])
        Trained closure and the loss before each update.

    Raises
    ------
    ValueError
        If ``unroll < 1``, ``stride < 1``, ``T <= unroll`` or ``n_steps < 1``.

    Notes
    -----
    ``train_adam(lambda c: solver_in_loop_loss(CorrectedStepper(base, c), model, data, ...), closure, n_steps)``
    with the contract Adam defaults (Kingma and Ba): one ``lax.scan``, one compile.

    References
    ----------
    - K. Um et al., Solver-in-the-loop, NeurIPS 2020, doi:10.48550/arXiv.2007.00016.
    - D. P. Kingma, J. Ba, Adam, ICLR 2015, doi:10.48550/arXiv.1412.6980.
    """
    _check_loss_config(data, unroll, stride)
    _check_positive_int("n_steps", n_steps)

    def loss(c: Any) -> Scalar:
        return solver_in_loop_loss(CorrectedStepper(base, c), model, data, dt=dt, unroll=unroll, stride=stride)

    trained, hist = train_adam(loss, closure, n_steps)
    return cast(FluxClosure, trained), hist
