"""Plain Monte Carlo estimates of Gaussian expectations with standard errors.

Discretization
    ``xi_k ~ N(0, I_d)`` i.i.d., ``k = 1, ..., n``, drawn as ``jax.random.normal(key, (n, d))`` from an explicit
    PRNG key; the estimator of ``E f(xi)`` is the sample mean ``mean = (1/n) sum_k f(xi_k)`` and its standard
    error is ``SE = s / sqrt(n)`` with ``s`` the ``ddof = 1`` sample standard deviation, per output component.
Design order
    Root-mean-square error ``sigma / sqrt(n)`` (order 1/2 in ``1/n``), independent of ``d``, for any ``f`` with
    finite variance ``sigma^2`` (central limit theorem).
AD modes
    ``jvp`` and reverse through parameters of ``f`` (an ``eqx.Module`` or closure) at a fixed key, i.e. common
    random numbers: the derivative of the estimate is the sample mean of the pathwise derivative. The standard
    error is differentiable where every component has nonzero sample variance. Not claimed separately in the
    AD-mode registry.
Invariants
    The same key gives bitwise-equal estimates; ``mean`` is unbiased for ``E f`` and ``n SE^2`` is unbiased for
    ``sigma^2``; a constant ``f`` gives ``SE = 0`` exactly.
Limitations
    Standard normal inputs only (map them to other laws inside ``f``); no variance reduction; draws use the
    default floating dtype (the estimate keeps the dtype of ``f``'s output); ``f`` is evaluated by ``jax.vmap``
    on all ``n`` samples at once, so memory grows like ``n m``.

References
----------
- R. E. Caflisch, Monte Carlo and quasi-Monte Carlo methods, Acta Numer. 7, 1-49, 1998,
  doi:10.1017/S0962492900002804.
- C. P. Robert, G. Casella, Monte Carlo Statistical Methods, 2nd ed., Springer, 2004,
  doi:10.1007/978-1-4757-4145-2.
"""

import math
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

__all__ = ["MCEstimate", "mc_estimate"]


class MCEstimate(eqx.Module):
    """Final, plain. A Monte Carlo estimate of ``E f(xi)`` with its standard error.

    Parameters
    ----------
    mean : Array of shape ``(m,)``
        Sample mean ``(1/n) sum_k f(xi_k)``.
    standard_error : Array of shape ``(m,)``
        ``std(ddof = 1) / sqrt(n)`` per component.
    n : int
        Static sample count.

    Examples
    --------
    >>> est = MCEstimate(mean=jnp.asarray([1.0]), standard_error=jnp.asarray([0.1]), n=100)
    >>> est.n
    100
    """

    mean: Float[Array, " m"]
    standard_error: Float[Array, " m"]
    n: int = eqx.field(static=True)


@eqx.filter_jit
def _estimate(f: Callable[[Float[Array, " d"]], Float[Array, " m"]], key: PRNGKeyArray, n: int, d: int) -> MCEstimate:
    xi = jax.random.normal(key, (n, d))
    vals = jax.vmap(f)(xi)
    mean = jnp.mean(vals, axis=0)
    dev = vals - mean
    var = jnp.sum(dev * dev, axis=0) / (n - 1)
    return MCEstimate(mean=mean, standard_error=jnp.sqrt(var) / math.sqrt(n), n=n)


def mc_estimate(f: Callable[[Float[Array, " d"]], Float[Array, " m"]], key: PRNGKeyArray, n: int, d: int) -> MCEstimate:
    """Estimate ``E f(xi)``, ``xi ~ N(0, I_d)``, by plain Monte Carlo with ``n`` samples.

    Parameters
    ----------
    f : callable
        Model ``(d,) -> (m,)``; may be an ``eqx.Module`` whose array leaves are traced (no retrace when they
        change).
    key : PRNGKeyArray
        Explicit PRNG key; the draws are ``jax.random.normal(key, (n, d))``.
    n : int
        Sample count, ``n >= 2``.
    d : int
        Stochastic dimension, ``d >= 1``.

    Returns
    -------
    MCEstimate
        Sample mean and standard error of shape ``(m,)`` in the dtype of ``f``'s output.

    Raises
    ------
    ValueError
        If ``n < 2`` (the ``ddof = 1`` variance needs two samples) or ``d < 1``.

    Notes
    -----
    ``mean = (1/n) sum_k f(xi_k)``, ``SE = sqrt(sum_k (f(xi_k) - mean)^2 / (n - 1)) / sqrt(n)``; by the central
    limit theorem ``mean - E f`` is asymptotically ``N(0, sigma^2 / n)`` and ``SE`` estimates ``sigma / sqrt(n)``
    (Caflisch 1998). The two-pass variance avoids the cancellation of ``E f^2 - (E f)^2``.

    Examples
    --------
    >>> est = mc_estimate(lambda x: jnp.ones((1,)), jax.random.key(0), 8, 2)
    >>> float(est.mean[0]), float(est.standard_error[0])
    (1.0, 0.0)
    """
    if n < 2:
        raise ValueError(f"n must be >= 2 (ddof = 1 sample variance), got n = {n}")
    if d < 1:
        raise ValueError(f"d must be >= 1, got d = {d}")
    return _estimate(f, key, n, d)
