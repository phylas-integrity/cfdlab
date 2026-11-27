"""Gaussian posteriors: the Laplace approximation and the linear-Gaussian closed form.

Discretization
    Finite-dimensional Bayesian inversion for a parameter ``theta`` of dimension ``d``. Laplace (Tierney and Kadane
    1986): the maximum a posteriori point ``theta_MAP`` is a root of ``grad_theta Phi(theta, data)``, ``Phi`` the
    negative log posterior, found by an injected Phase 02 root solver; the covariance is ``H^{-1}``, ``H =
    jax.hessian(Phi)(theta_MAP, data)``, a dense ``d x d`` Cholesky inverse. Linear-Gaussian closed form (Stuart
    2010, section 6.4): for ``y = G theta + eta``, ``eta ~ N(0, Gamma)``, prior ``N(m0, C0)``, the posterior is
    ``N(m, C)`` with ``C = (G^T Gamma^{-1} G + C0^{-1})^{-1}``, ``m = C (G^T Gamma^{-1} y + C0^{-1} m0)``, by
    Cholesky solves.
Design order
    Exact (to round-off) for a quadratic ``Phi``, where the posterior is Gaussian; otherwise the Laplace error is
    ``O(1/n)`` in the number of observations ``n`` for posterior means (Tierney and Kadane 1986). The closed form is
    exact for every linear-Gaussian problem.
AD modes
    ``linear_gaussian_posterior``: ``jvp`` and reverse through the Cholesky solves in every argument.
    ``laplace_approximation``: ``jvp`` and ``vjp_implicit`` in ``data`` (the MAP is differentiated by the solver's
    implicit adjoint, the covariance by differentiating the Hessian at the MAP); not with respect to ``theta0``
    (the MAP does not depend on it).
Invariants
    The returned covariance is symmetric bitwise (it is averaged with its transpose) and positive definite when
    ``H`` (resp. ``C0`` and ``Gamma``) is; for a quadratic ``Phi`` built from ``(G, Gamma, m0, C0)`` the two
    functions agree to round-off.
Limitations
    Dense ``d x d`` algebra (``d`` small). A Hessian that is not positive definite at the returned point (a saddle,
    or an unconverged solve) gives NaN entries from the Cholesky factorization. Measured Phase 02 limitation
    (Phase 11 P11-C07): ``NewtonSolver`` with ``rtol = atol = 1e-12`` meets the optimistix Cauchy test for a single
    data set of the heat inverse problem but reaches ``max_steps = 20`` for some data sets of a vmapped SBC loop,
    because the gradient has entries of size ``1 / sigma^2 = 400`` and an absolute ``1e-12`` is below its
    round-off. For quadratic ``Phi`` inject ``OneStepNewton``, which is exact in one linear solve
    (docs/decisions/solvers.md (v)).

References
----------
- L. Tierney, J. B. Kadane, Accurate approximations for posterior moments and marginal densities, J. Amer.
  Statist. Assoc. 81, 82-86, 1986, doi:10.1080/01621459.1986.10478240.
- A. M. Stuart, Inverse problems: a Bayesian perspective, Acta Numer. 19, 451-559, 2010,
  doi:10.1017/S0962492910000061.
"""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jaxtyping import Array, Float, Scalar

from cfdlab.core.interfaces import AbstractNonlinearSolver, PyTree

__all__ = ["GaussianPosterior", "laplace_approximation", "linear_gaussian_posterior"]


class GaussianPosterior(eqx.Module):
    """Final, plain. A Gaussian ``N(mean, covariance)`` on a ``d``-dimensional parameter.

    Parameters
    ----------
    mean : Array of shape ``(d,)``
        Posterior mean (the MAP point for the Laplace approximation).
    covariance : Array of shape ``(d, d)``
        Symmetric positive definite posterior covariance.

    Examples
    --------
    >>> post = GaussianPosterior(mean=jnp.zeros(2), covariance=jnp.eye(2))
    >>> post.covariance.shape
    (2, 2)
    """

    mean: Float[Array, " d"]
    covariance: Float[Array, "d d"]


def _spd_inverse(a: Float[Array, "d d"]) -> Float[Array, "d d"]:
    """Inverse of a symmetric positive definite matrix by Cholesky solves, symmetrized bitwise."""
    fac = jsl.cho_factor(a, lower=True)
    inv = jsl.cho_solve(fac, jnp.eye(a.shape[0], dtype=a.dtype))
    return 0.5 * (inv + inv.T)


@eqx.filter_jit
def _laplace(
    neg_log_post: Callable[[Float[Array, " d"], PyTree], Scalar],
    theta0: Float[Array, " d"],
    data: PyTree,
    solver: AbstractNonlinearSolver,
) -> GaussianPosterior:
    grad = jax.grad(neg_log_post)
    theta_map = solver.root(grad, theta0, data)
    hess = jax.hessian(neg_log_post)(theta_map, data)
    return GaussianPosterior(mean=theta_map, covariance=_spd_inverse(hess))


def laplace_approximation(
    neg_log_post: Callable[[Float[Array, " d"], PyTree], Scalar],
    theta0: Float[Array, " d"],
    data: PyTree,
    solver: AbstractNonlinearSolver,
) -> GaussianPosterior:
    r"""Laplace approximation ``N(theta_MAP, H^{-1})`` of the posterior ``exp(-Phi(theta, data))``.

    Parameters
    ----------
    neg_log_post : callable
        Negative log posterior ``Phi(theta, data)``, up to a constant, returning a scalar; twice differentiable in
        ``theta`` (and once more in ``data`` where derivatives in ``data`` are taken). Must capture only static
        data (it is the residual's closure for ``solver.root``).
    theta0 : Float[Array, " d"]
        Initial guess of the MAP point; its dtype is the dtype of the result.
    data : PyTree
        Observations and any other traced parameters of ``Phi``.
    solver : AbstractNonlinearSolver
        Phase 02 root finder applied to ``grad_theta Phi`` (``NewtonSolver``, ``JFNK`` or ``OneStepNewton``).

    Returns
    -------
    GaussianPosterior
        ``mean = theta_MAP`` and ``covariance = H^{-1}``, shapes ``(d,)`` and ``(d, d)``.

    Raises
    ------
    ValueError
        If ``theta0`` is not one-dimensional or ``neg_log_post`` does not return a scalar.

    Notes
    -----
    With :math:`\Phi` the negative log posterior,

    .. math::

        \nabla_\theta \Phi(\theta_\mathrm{MAP}, y) = 0, \qquad
        H = \nabla_\theta^2 \Phi(\theta_\mathrm{MAP}, y), \qquad
        \pi(\theta \mid y) \approx N(\theta_\mathrm{MAP}, H^{-1}),

    the second-order Taylor expansion of :math:`\Phi` about its minimizer (Tierney and Kadane 1986). For a
    quadratic :math:`\Phi` the expansion is exact, so the result is the exact posterior. The MAP is
    ``solver.root(grad Phi, theta0, data)``; its derivative in ``data`` is
    :math:`-H^{-1} \partial_y \nabla_\theta \Phi` through the solver's implicit adjoint (no unrolling of the
    iterations). ``H^{-1}`` is computed by Cholesky solves against the identity and symmetrized.

    Examples
    --------
    >>> from cfdlab.linalg.dense import DenseLU
    >>> from cfdlab.nonlinear.linearized import OneStepNewton
    >>> nlp = lambda t, y: 0.5 * jnp.sum((t - y) ** 2) / 0.25
    >>> solver = OneStepNewton(DenseLU(True), frozenset())
    >>> post = laplace_approximation(nlp, jnp.zeros(2), jnp.asarray([1.0, 2.0]), solver)
    >>> [round(float(v), 12) for v in post.mean], round(float(post.covariance[0, 0]), 12)
    ([1.0, 2.0], 0.25)
    """
    if theta0.ndim != 1:
        raise ValueError(f"theta0 must be one-dimensional (d,), got shape {theta0.shape}")
    out = jax.eval_shape(neg_log_post, theta0, data)
    if getattr(out, "shape", None) != ():
        raise ValueError(f"neg_log_post must return a scalar, got shape {getattr(out, 'shape', None)}")
    return _laplace(neg_log_post, theta0, data, solver)


@jax.jit
def _linear_gaussian(
    g: Float[Array, "k d"],
    y: Float[Array, " k"],
    m0: Float[Array, " d"],
    c0: Float[Array, "d d"],
    gamma: Float[Array, "k k"],
) -> GaussianPosterior:
    fg = jsl.cho_factor(gamma, lower=True)
    f0 = jsl.cho_factor(c0, lower=True)
    gig = jsl.cho_solve(fg, g)  # Gamma^{-1} G
    precision = g.T @ gig + jsl.cho_solve(f0, jnp.eye(c0.shape[0], dtype=c0.dtype))
    precision = 0.5 * (precision + precision.T)
    rhs = gig.T @ y + jsl.cho_solve(f0, m0)  # G^T Gamma^{-1} y + C0^{-1} m0 (Gamma symmetric)
    fp = jsl.cho_factor(precision, lower=True)
    mean = jsl.cho_solve(fp, rhs)
    return GaussianPosterior(mean=mean, covariance=_spd_inverse(precision))


def linear_gaussian_posterior(
    g: Float[Array, "k d"],
    y: Float[Array, " k"],
    m0: Float[Array, " d"],
    c0: Float[Array, "d d"],
    gamma: Float[Array, "k k"],
) -> GaussianPosterior:
    r"""Exact posterior of the linear-Gaussian inverse problem ``y = G theta + eta``.

    Parameters
    ----------
    g : Float[Array, "k d"]
        Forward matrix ``G``.
    y : Float[Array, " k"]
        Observations.
    m0 : Float[Array, " d"]
        Prior mean.
    c0 : Float[Array, "d d"]
        Symmetric positive definite prior covariance ``C0``.
    gamma : Float[Array, "k k"]
        Symmetric positive definite noise covariance ``Gamma``.

    Returns
    -------
    GaussianPosterior
        ``N(m, C)``, shapes ``(d,)`` and ``(d, d)``, in the common dtype of the inputs.

    Raises
    ------
    ValueError
        If ``g`` is not two-dimensional or the shapes of ``y``, ``m0``, ``c0`` or ``gamma`` do not match ``g``.

    Notes
    -----
    With prior :math:`N(m_0, C_0)` and noise :math:`\eta \sim N(0, \Gamma)` (Stuart 2010, section 6.4),

    .. math::

        C = (G^T \Gamma^{-1} G + C_0^{-1})^{-1}, \qquad m = C (G^T \Gamma^{-1} y + C_0^{-1} m_0).

    ``Gamma^{-1} G``, ``C0^{-1}``, ``C0^{-1} m0`` and the solve with the precision matrix use Cholesky factors
    (no explicit inverse of ``Gamma``); the precision and ``C`` are symmetrized. By the Woodbury identity the
    result equals the gain form ``m = m0 + K (y - G m0)``, ``C = C0 - K G C0``, ``K = C0 G^T (G C0 G^T +
    Gamma)^{-1}``.

    Examples
    --------
    >>> post = linear_gaussian_posterior(
    ...     jnp.eye(1), jnp.asarray([2.0]), jnp.zeros(1), jnp.eye(1), jnp.eye(1)
    ... )
    >>> round(float(post.mean[0]), 12), round(float(post.covariance[0, 0]), 12)
    (1.0, 0.5)
    """
    if g.ndim != 2:
        raise ValueError(f"g must be two-dimensional (k, d), got shape {g.shape}")
    k, d = g.shape
    if y.shape != (k,):
        raise ValueError(f"y must have shape ({k},) to match g {g.shape}, got {y.shape}")
    if m0.shape != (d,):
        raise ValueError(f"m0 must have shape ({d},) to match g {g.shape}, got {m0.shape}")
    if c0.shape != (d, d):
        raise ValueError(f"c0 must have shape ({d}, {d}) to match g {g.shape}, got {c0.shape}")
    if gamma.shape != (k, k):
        raise ValueError(f"gamma must have shape ({k}, {k}) to match g {g.shape}, got {gamma.shape}")
    return _linear_gaussian(g, y, m0, c0, gamma)
