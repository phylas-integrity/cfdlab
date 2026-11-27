"""Simulation-based calibration (SBC) ranks of a posterior sampler (Talts et al. 2018, Algorithm 1).

Discretization
    For ``s = 1, ..., S``: ``theta_s ~ p(theta)`` (``prior_sample``), ``y_s ~ p(y | theta_s)`` (``simulate``),
    ``theta_{s,l} ~ q(theta | y_s)``, ``l = 1, ..., L`` (``posterior_sample``), and the rank
    ``r_{s,j} = #{l : theta_{s,l,j} < theta_{s,j}}`` per component ``j``, an integer in ``{0, ..., L}``. The keys
    are ``jax.random.split(key, S)``, each split in three (prior, data, posterior), and the loop over ``s`` is one
    ``jax.vmap``.
Design order
    None (an exact counting statistic). If ``q`` is the exact posterior, every ``r_{s,j}`` is uniform on
    ``{0, ..., L}`` (Talts et al. 2018, Theorem 1); a bin frequency of the ranks then has standard error
    ``sqrt(p (1 - p) / S)``, so deviations of order ``S^{-1/2}`` are resolvable.
AD modes
    None claimed: ranks are integer counts, piecewise constant in every input (section 6 of the Phase 11 contract,
    "values only").
Invariants
    ``0 <= r <= L``; the same key gives identical ranks; with continuous draws, ties ``theta_{s,l,j} =
    theta_{s,j}`` have probability zero and the strict inequality counts them as not below.
Limitations
    The prior sample must be a flat ``(d,)`` vector and the posterior sampler must return ``(L, d)`` draws for
    every data set (checked at trace time); all ``S L d`` draws are held in memory at once by ``vmap``; correlated
    draws (an MCMC chain) must be thinned by the caller, because Theorem 1 assumes independent draws.

References
----------
- S. Talts, M. Betancourt, D. Simpson, A. Vehtari, A. Gelman, Validating Bayesian inference algorithms with
  simulation-based calibration, arXiv:1804.06788, 2018, doi:10.48550/arXiv.1804.06788.
"""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray, PyTree

__all__ = ["sbc_ranks"]


@eqx.filter_jit
def _ranks(
    key: PRNGKeyArray,
    prior_sample: Callable[[PRNGKeyArray], Float[Array, " d"]],
    simulate: Callable[[PRNGKeyArray, Float[Array, " d"]], PyTree],
    posterior_sample: Callable[[PRNGKeyArray, PyTree, int], Float[Array, "L d"]],
    n_sims: int,
    n_draws: int,
) -> Int[Array, "n_sims d"]:
    def one(k: PRNGKeyArray) -> Int[Array, " d"]:
        k_prior, k_data, k_post = jax.random.split(k, 3)
        theta = prior_sample(k_prior)
        if theta.ndim != 1:
            raise ValueError(f"prior_sample must return a (d,) vector, got shape {theta.shape}")
        data = simulate(k_data, theta)
        draws = posterior_sample(k_post, data, n_draws)
        if draws.shape != (n_draws, theta.shape[0]):
            raise ValueError(
                f"posterior_sample must return (n_draws, d) = {(n_draws, theta.shape[0])} draws, got {draws.shape}"
            )
        return jnp.sum(draws < theta[None, :], axis=0)

    return jax.vmap(one)(jax.random.split(key, n_sims))


def sbc_ranks(
    key: PRNGKeyArray,
    prior_sample: Callable[[PRNGKeyArray], Float[Array, " d"]],
    simulate: Callable[[PRNGKeyArray, Float[Array, " d"]], PyTree],
    posterior_sample: Callable[[PRNGKeyArray, PyTree, int], Float[Array, "L d"]],
    *,
    n_sims: int,
    n_draws: int,
) -> Int[Array, "n_sims d"]:
    """Return the SBC rank of the true parameter among ``L`` posterior draws for ``n_sims`` simulations.

    Parameters
    ----------
    key : PRNGKeyArray
        Explicit PRNG key; split into ``n_sims`` keys, each split in three (prior, data, posterior).
    prior_sample : callable
        ``k -> theta`` of shape ``(d,)``, a draw from the prior.
    simulate : callable
        ``(k, theta) -> y``, a draw from the likelihood ``p(y | theta)``; ``y`` may be any PyTree.
    posterior_sample : callable
        ``(k, y, L) -> draws`` of shape ``(L, d)`` from the posterior sampler under test; ``L`` is static.
    n_sims : int
        Number of simulations ``S >= 1``.
    n_draws : int
        Posterior draws per simulation ``L >= 1``.

    Returns
    -------
    Int[Array, "n_sims d"]
        Ranks ``r_{s,j} = #{l : theta_{s,l,j} < theta_{s,j}}`` in ``{0, ..., L}``.

    Raises
    ------
    ValueError
        If ``n_sims < 1`` or ``n_draws < 1``; if ``prior_sample`` does not return a 1-D vector or
        ``posterior_sample`` does not return shape ``(n_draws, d)`` (checked at trace time).

    Notes
    -----
    Talts et al. 2018, Theorem 1: if ``theta ~ p(theta)``, ``y ~ p(y | theta)`` and ``theta_1, ..., theta_L`` are
    independent draws of ``p(theta | y)``, then for every component the rank ``sum_l 1[theta_{l,j} < theta_j]``
    is uniform on ``{0, ..., L}``, since ``(theta, theta_1, ..., theta_L)`` is exchangeable given ``y``. An
    overconfident sampler gives a U-shaped rank histogram, an underconfident one a hump, a biased one a slope.

    Examples
    --------
    >>> r = sbc_ranks(
    ...     jax.random.key(0), lambda k: jnp.zeros((1,)), lambda k, t: t,
    ...     lambda k, y, n: jnp.ones((n, 1)), n_sims=2, n_draws=3,
    ... )
    >>> r.tolist()
    [[0], [0]]
    """
    if n_sims < 1:
        raise ValueError(f"n_sims must be >= 1, got n_sims = {n_sims}")
    if n_draws < 1:
        raise ValueError(f"n_draws must be >= 1, got n_draws = {n_draws}")
    return _ranks(key, prior_sample, simulate, posterior_sample, n_sims, n_draws)
