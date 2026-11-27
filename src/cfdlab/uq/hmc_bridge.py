"""Bijections of ``ParameterSpec`` and log-density adapters for Hamiltonian Monte Carlo samplers.

Discretization
    None (closed forms). Entry ``i`` of a ``ParameterSpec`` maps an unconstrained ``z_i`` in R to a physical
    ``theta_i`` by its static transform: ``identity`` (``theta = z``), ``log`` (``theta = exp z``, ``theta > 0``)
    or ``logit`` (``theta = lower + (upper - lower) sigmoid(z)``, ``lower < theta < upper``), with the stable
    ``sigmoid(z) = exp(-softplus(-z))``. The map is diagonal, so ``log |det d theta / d z|`` is the sum of the
    per-entry terms ``0``, ``z`` and ``log(upper - lower) - softplus(-z) - softplus(z)``.
Design order
    Exact up to round-off: the round trips ``z -> theta -> z`` and ``theta -> z -> theta`` agree at round-off,
    the log-Jacobian equals ``log |det jax.jacfwd(from_unconstrained)|`` at round-off.
AD modes
    Not claimed in the AD-mode registry (values only, contract section 6). The maps are smooth elementwise
    functions without branches on traced values that change the derivative, so ``jax.grad`` of the adapters is
    what a gradient-based sampler consumes.
Invariants
    With identity transforms ``logdensity_fn(spec, lp) == lp`` bitwise; ``potential_fn == -logdensity_fn``
    bitwise; a logit entry stays finite and inside ``[lower, upper]`` for every finite ``z`` (``|z| = 800``
    gives exactly ``lower`` or ``upper``).
Limitations
    Flat ``(n,)`` positions only (no PyTree or dict positions). The bounds checks run only when ``spec.lower``
    and ``spec.upper`` are concrete; inside a ``jit`` with traced bounds they are skipped. No sampler is run:
    blackjax and numpyro are not installed in the default environment and this module imports neither
    (contract decision 6, Q3).

References
----------
- R. M. Neal, MCMC using Hamiltonian dynamics, in Handbook of Markov Chain Monte Carlo, CRC Press, 2011,
  doi:10.1201/b10905-6.
- M. D. Hoffman, A. Gelman, The No-U-Turn sampler: adaptively setting path lengths in Hamiltonian Monte Carlo,
  J. Mach. Learn. Res. 15, 1593-1623, 2014, doi:10.48550/arXiv.1111.4246.
"""

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Scalar

from cfdlab.core.interfaces import ParameterSpec

__all__ = [
    "from_unconstrained",
    "log_abs_det_jacobian",
    "logdensity_fn",
    "potential_fn",
    "to_unconstrained",
]


def _check(spec: ParameterSpec, x: Float[Array, " n"], what: str) -> None:
    """Validate the spec against a position ``x`` (static shapes always, bounds when concrete)."""
    n = len(spec.names)
    if len(spec.transforms) != n:
        raise ValueError(f"len(spec.transforms) = {len(spec.transforms)} differs from len(spec.names) = {n}")
    if tuple(x.shape) != (n,):
        raise ValueError(f"{what} has shape {tuple(x.shape)}, expected ({n},) from spec.names = {spec.names}")
    if tuple(spec.lower.shape) != (n,) or tuple(spec.upper.shape) != (n,):
        raise ValueError(
            f"spec.lower and spec.upper must have shape ({n},), got {tuple(spec.lower.shape)}, "
            f"{tuple(spec.upper.shape)}"
        )
    try:
        lo, up = np.asarray(spec.lower), np.asarray(spec.upper)
    except jax.errors.TracerArrayConversionError:
        return  # traced bounds inside jit: value checks need concrete bounds
    for i, t in enumerate(spec.transforms):
        if t != "logit":
            continue
        if not (math.isfinite(float(lo[i])) and math.isfinite(float(up[i]))):
            raise ValueError(f"logit entry {spec.names[i]!r} needs finite bounds, got [{lo[i]}, {up[i]}]")
        if not lo[i] < up[i]:
            raise ValueError(f"logit entry {spec.names[i]!r} needs lower < upper, got lower = {lo[i]}, upper = {up[i]}")


def _bounds(spec: ParameterSpec, dtype: jnp.dtype) -> tuple[Float[Array, " n"], Float[Array, " n"]]:
    return jnp.asarray(spec.lower, dtype), jnp.asarray(spec.upper, dtype)


def _sigmoid(z: Float[Array, ""]) -> Float[Array, ""]:
    return jnp.exp(-jax.nn.softplus(-z))


def from_unconstrained(spec: ParameterSpec, z: Float[Array, " n"]) -> Float[Array, " n"]:
    """Map an unconstrained position ``z`` to physical parameters ``theta``.

    Parameters
    ----------
    spec : ParameterSpec
        Names, static per-entry transforms and the bounds of the ``logit`` entries.
    z : Array of shape ``(n,)``
        Unconstrained position, ``n = len(spec.names)``.

    Returns
    -------
    Array of shape ``(n,)``
        ``theta`` in the dtype of ``z``.

    Raises
    ------
    ValueError
        If ``z.shape != (len(spec.names),)``, the transforms or bounds do not match the names, or a logit entry
        has ``lower >= upper`` or a non-finite bound.

    Notes
    -----
    ``identity``: ``theta = z``; ``log``: ``theta = exp z``; ``logit``: ``theta = lower + (upper - lower) s(z)``
    with ``s(z) = exp(-softplus(-z))``. The logit entry is evaluated as ``upper - (upper - lower) s(-z)`` for
    ``z >= 0`` (the same value, since ``s(z) = 1 - s(-z)``), so each side is reached without cancellation and
    the result never leaves ``[lower, upper]`` under rounding.

    Examples
    --------
    >>> spec = ParameterSpec(names=("k",), transforms=("log",), lower=jnp.zeros(1), upper=jnp.zeros(1))
    >>> float(from_unconstrained(spec, jnp.zeros(1))[0])
    1.0
    """
    _check(spec, z, "z")
    lo, up = _bounds(spec, z.dtype)
    out: list[Float[Array, ""]] = []
    for i, t in enumerate(spec.transforms):
        zi = z[i]
        if t == "identity":
            out.append(zi)
        elif t == "log":
            out.append(jnp.exp(zi))
        else:
            width = up[i] - lo[i]
            out.append(jnp.where(zi >= 0, up[i] - width * _sigmoid(-zi), lo[i] + width * _sigmoid(zi)))
    return jnp.stack(out)


def to_unconstrained(spec: ParameterSpec, theta: Float[Array, " n"]) -> Float[Array, " n"]:
    """Map physical parameters ``theta`` to the unconstrained position ``z`` (inverse of ``from_unconstrained``).

    Parameters
    ----------
    spec : ParameterSpec
        Names, static per-entry transforms and the bounds of the ``logit`` entries.
    theta : Array of shape ``(n,)``
        Physical parameters inside the support (``theta > 0`` for log, ``lower < theta < upper`` for logit).

    Returns
    -------
    Array of shape ``(n,)``
        ``z`` in the dtype of ``theta``.

    Raises
    ------
    ValueError
        If ``theta.shape != (len(spec.names),)``, the transforms or bounds do not match the names, or a logit
        entry has ``lower >= upper`` or a non-finite bound.

    Notes
    -----
    ``identity``: ``z = theta``; ``log``: ``z = log theta``; ``logit``: ``z = log(theta - lower) - log(upper -
    theta)``, which equals ``logit(u)``, ``u = (theta - lower) / (upper - lower)``, without forming ``1 - u``.

    Examples
    --------
    >>> spec = ParameterSpec(names=("k",), transforms=("log",), lower=jnp.zeros(1), upper=jnp.zeros(1))
    >>> float(to_unconstrained(spec, jnp.ones(1))[0])
    0.0
    """
    _check(spec, theta, "theta")
    lo, up = _bounds(spec, theta.dtype)
    out: list[Float[Array, ""]] = []
    for i, t in enumerate(spec.transforms):
        ti = theta[i]
        if t == "identity":
            out.append(ti)
        elif t == "log":
            out.append(jnp.log(ti))
        else:
            out.append(jnp.log(ti - lo[i]) - jnp.log(up[i] - ti))
    return jnp.stack(out)


def log_abs_det_jacobian(spec: ParameterSpec, z: Float[Array, " n"]) -> Scalar:
    """Return ``log |det d theta / d z|`` of ``from_unconstrained`` at ``z``.

    Parameters
    ----------
    spec : ParameterSpec
        Names, static per-entry transforms and the bounds of the ``logit`` entries.
    z : Array of shape ``(n,)``
        Unconstrained position.

    Returns
    -------
    Scalar
        The log-Jacobian in the dtype of ``z``; exactly ``0`` when every transform is ``identity``.

    Raises
    ------
    ValueError
        As ``from_unconstrained``.

    Notes
    -----
    The Jacobian is diagonal, so ``log |det J| = sum_i log |d theta_i / d z_i|`` with terms ``0`` (identity),
    ``z_i`` (log, ``d exp z / dz = exp z``) and ``log(upper - lower) - softplus(-z_i) - softplus(z_i)`` (logit,
    ``d s / dz = s(z) s(-z)`` and ``log s(z) = -softplus(-z)``), finite for every finite ``z``.

    Examples
    --------
    >>> spec = ParameterSpec(names=("k",), transforms=("log",), lower=jnp.zeros(1), upper=jnp.zeros(1))
    >>> float(log_abs_det_jacobian(spec, jnp.asarray([0.5])))
    0.5
    """
    _check(spec, z, "z")
    lo, up = _bounds(spec, z.dtype)
    total = jnp.zeros((), z.dtype)
    for i, t in enumerate(spec.transforms):
        if t == "log":
            total = total + z[i]
        elif t == "logit":
            total = total + (jnp.log(up[i] - lo[i]) - jax.nn.softplus(-z[i]) - jax.nn.softplus(z[i]))
    return total


def logdensity_fn(
    spec: ParameterSpec, log_post: Callable[[Float[Array, " n"]], Scalar]
) -> Callable[[Float[Array, " n"]], Scalar]:
    """Return the blackjax ``logdensity_fn`` of a log posterior on the unconstrained space.

    Parameters
    ----------
    spec : ParameterSpec
        Bijection between ``theta`` and the unconstrained position ``z``.
    log_post : callable
        Log posterior density of the physical parameters, ``(n,) -> ()``.

    Returns
    -------
    callable
        ``z -> log_post(from_unconstrained(spec, z)) + log_abs_det_jacobian(spec, z)`` on one flat position.

    Raises
    ------
    ValueError
        When the returned callable is given a position of the wrong shape or a spec with invalid bounds.

    Notes
    -----
    The density of ``z`` is the pushforward ``p_z(z) = p_theta(theta(z)) |det d theta / d z|`` (change of
    variables), which is what an HMC sampler on R^n targets (Neal 2011; Hoffman and Gelman 2014).

    Examples
    --------
    >>> spec = ParameterSpec(names=("x",), transforms=("identity",), lower=jnp.zeros(1), upper=jnp.zeros(1))
    >>> float(logdensity_fn(spec, lambda t: -0.5 * jnp.sum(t**2))(jnp.asarray([2.0])))
    -2.0
    """

    def logdensity(z: Float[Array, " n"]) -> Scalar:
        return log_post(from_unconstrained(spec, z)) + log_abs_det_jacobian(spec, z)

    return logdensity


def potential_fn(
    spec: ParameterSpec, log_post: Callable[[Float[Array, " n"]], Scalar]
) -> Callable[[Float[Array, " n"]], Scalar]:
    """Return the numpyro ``potential_fn`` (negative unconstrained log density) of a log posterior.

    Parameters
    ----------
    spec : ParameterSpec
        Bijection between ``theta`` and the unconstrained position ``z``.
    log_post : callable
        Log posterior density of the physical parameters, ``(n,) -> ()``.

    Returns
    -------
    callable
        ``z -> -logdensity_fn(spec, log_post)(z)``, the potential energy ``U(z)`` of Hamiltonian dynamics.

    Raises
    ------
    ValueError
        As ``logdensity_fn``.

    Notes
    -----
    ``H(z, p) = U(z) + p^T M^{-1} p / 2`` with ``U(z) = -log p_z(z)`` (Neal 2011).

    Examples
    --------
    >>> spec = ParameterSpec(names=("x",), transforms=("identity",), lower=jnp.zeros(1), upper=jnp.zeros(1))
    >>> float(potential_fn(spec, lambda t: -0.5 * jnp.sum(t**2))(jnp.asarray([2.0])))
    2.0
    """
    logdensity = logdensity_fn(spec, log_post)

    def potential(z: Float[Array, " n"]) -> Scalar:
        return -logdensity(z)

    return potential


# PHASE2: run_nuts(spec, log_post, key, z0, n_warmup, n_samples) -> samples of theta. It would call
# blackjax.window_adaptation(blackjax.nuts, logdensity_fn(spec, log_post)) or numpyro.infer.NUTS(potential_fn=
# potential_fn(spec, log_post)) and map the draws back with jax.vmap(from_unconstrained). Not implemented:
# blackjax and numpyro (the `uq` extra) are not installed in the default environment, and installing them is a
# human decision (contract decision 6, Q3); a later amendment adds an SBC test with NUTS on the linear-Gaussian
# problem.
