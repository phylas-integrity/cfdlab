"""Laplace approximation and simulation-based calibration on a linear-Gaussian heat inverse problem (P11-C07).

Problem (contract section 8, P11-C07). Forward map ``y(theta)``: the heat equation through the registered
``spectral.burgers1d`` row (gated by ``require_ad_mode(..., "jvp")``), factory ``n = 32``, ``nu = 0.05``, ``b = 0``,
ETDRK4 (16 points, radius 1), ``T = 1`` in 10 steps from ``u0 = theta_0 + theta_1 sin x + theta_2 cos(2x + 0.3)``,
observed at nodes ``(0, 5, 11, 17, 23, 29)``. The map is linear in ``theta``, so ``G = jax.jacfwd(y)(mu)`` is its
matrix. Prior ``N(m0, C0)``, ``m0 = (0.1, -0.2, 0.3)``, ``C0 = diag(1, 2, 0.5)``, noise ``sigma = 0.05``.

Laws checked.

- Laplace exactness (Tierney and Kadane 1986, doi:10.1080/01621459.1986.10478240): for a quadratic negative log
  posterior the second-order expansion about the MAP is exact, so ``N(theta_MAP, H^{-1})`` equals the
  linear-Gaussian closed form (Stuart 2010, section 6.4, doi:10.1017/S0962492910000061) to round-off.
- SBC rank uniformity (Talts et al. 2018, Theorem 1, doi:10.48550/arXiv.1804.06788): with exact posterior draws
  the rank of the true parameter among ``L`` draws is uniform on ``{0, ..., L}``; an overconfident posterior
  (covariance divided by 4) gives a U-shaped histogram that the same 5 SE assertions reject.

Pre-registered sample sizes (section 2.2): ``n_sims = 2000``, ``L = 99``, ``jax.random.key(5)``, 10 bins of 10.
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.linalg.dense import DenseLU
from cfdlab.nonlinear.jfnk import NewtonSolver
from cfdlab.nonlinear.linearized import OneStepNewton
from cfdlab.registry import get
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.spectral.cases import make_burgers1d
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, assert_statistical
from cfdlab.time.exponential import ETDRK4
from cfdlab.time.integrate import integrate
from cfdlab.uq.laplace import GaussianPosterior, laplace_approximation, linear_gaussian_posterior
from cfdlab.uq.sbc import sbc_ranks

pytestmark = pytest.mark.verification

N_NODES, NU, N_STEPS, T_END = 32, 0.05, 10, 1.0
OBS = jnp.asarray([0, 5, 11, 17, 23, 29])
MU = jnp.asarray([0.3, -1.0, 2.0])  # P11-C06 expansion point of the Jacobian
M0 = jnp.asarray([0.1, -0.2, 0.3])
C0 = jnp.diag(jnp.asarray([1.0, 2.0, 0.5]))
SIGMA = 0.05
THETA_TRUE = jnp.asarray([0.5, 0.2, -0.4])
# Heat rollout steps x ops_per_step (34, section 2.2), a 3 x 3 solve (27) and the 6 x 3 normal equations (36).
N_OPS = N_STEPS * 34 + 27 + 36
N_SIMS, N_DRAWS, N_BINS = 2000, 99, 10
SBC_KEY = 5
NEWTON_TOL = 1e-12  # solver stopping criterion of contract P11-C07 (not an assertion tolerance)
OVERCONFIDENCE = 4.0  # control: posterior covariance divided by 4


def _forward() -> Any:
    """Return the heat forward map ``theta -> y(theta)`` of the registered spectral row (6 observations)."""
    require_ad_mode(get("spectral.burgers1d"), "jvp")
    assert get("spectral.burgers1d").factory is make_burgers1d
    model = make_burgers1d(n=N_NODES, nu=NU, b=0.0)  # the row's registry factory
    stepper = ETDRK4(linear=model.linear_part(), n_points=16, radius=1.0)
    x = jnp.arange(N_NODES) * (2.0 * jnp.pi / N_NODES)
    dt = T_END / N_STEPS

    def y(theta: Any) -> Any:
        u0 = theta[0] + theta[1] * jnp.sin(x) + theta[2] * jnp.cos(2.0 * x + 0.3)
        s_final, _ = integrate(
            model,
            stepper,
            jnp.fft.rfft(u0),
            t0=0.0,
            dt=dt,
            n_snapshots=1,
            recorder=SnapshotRecorder((), N_STEPS),
            params={},
            checkpoint_inner=False,
        )
        return jnp.fft.irfft(s_final, n=N_NODES)[OBS]

    return jax.jit(y)  # one compiled rollout instead of op-by-op dispatch


FORWARD = _forward()


def _neg_log_post(theta: Any, y: Any) -> Any:
    """``|y - y(theta)|^2 / (2 sigma^2) + (theta - m0)^T C0^{-1} (theta - m0) / 2`` with the heat map itself."""
    r = y - FORWARD(theta)
    d = theta - M0
    return 0.5 * jnp.sum(r * r) / SIGMA**2 + 0.5 * d @ jnp.linalg.solve(C0, d)


def _one_step() -> OneStepNewton:
    return OneStepNewton(linear_solver=DenseLU(throw=True), tags=frozenset())


def _newton() -> NewtonSolver:
    return NewtonSolver(
        rtol=NEWTON_TOL,
        atol=NEWTON_TOL,
        max_steps=20,
        linear_solver=DenseLU(throw=False),
        adjoint_solver=DenseLU(throw=False),
        throw=True,
    )


SOLVERS = {"one_step": _one_step, "newton": _newton}


def _g() -> Any:
    return jax.jacfwd(FORWARD)(MU)


def _gamma() -> Any:
    return SIGMA**2 * jnp.eye(OBS.shape[0])


def _data() -> Any:
    """``y = G theta_true + sigma eta``, ``eta`` from ``key(11)``."""
    eta = jax.random.normal(jax.random.key(11), (OBS.shape[0],))
    return _g() @ THETA_TRUE + SIGMA * eta


# ---------------------------------------------------------------- Laplace equals the exact posterior


@pytest.mark.parametrize("solver", list(SOLVERS))
def test_laplace_equals_linear_gaussian_posterior(solver):
    """Tierney-Kadane: Laplace on a quadratic negative log posterior is the exact linear-Gaussian posterior."""
    y = _data()
    post = laplace_approximation(_neg_log_post, jnp.zeros(3), y, SOLVERS[solver]())
    exact = linear_gaussian_posterior(_g(), y, M0, C0, _gamma())
    assert isinstance(post, GaussianPosterior)
    assert post.mean.shape == (3,)
    assert post.covariance.shape == (3, 3)
    assert_array_roundoff(post.mean, exact.mean, n_ops=N_OPS, dtype=np.float64, label=f"laplace mean {solver}")
    assert_array_roundoff(
        post.covariance, exact.covariance, n_ops=N_OPS, dtype=np.float64, label=f"laplace covariance {solver}"
    )


# ---------------------------------------------------------------- simulation-based calibration


def _prior_sample(k: Any) -> Any:
    return M0 + jnp.sqrt(jnp.diag(C0)) * jax.random.normal(k, (3,))


def _simulate(k: Any, theta: Any) -> Any:
    return FORWARD(theta) + SIGMA * jax.random.normal(k, (OBS.shape[0],))


def _laplace_sampler(scale: float) -> Any:
    """Gaussian draws from ``N(theta_MAP, H^{-1} / scale)`` (``scale = 1``: the exact posterior here)."""

    def sample(k: Any, y: Any, n: int) -> Any:
        post = laplace_approximation(_neg_log_post, M0, y, _one_step())
        chol = jnp.linalg.cholesky(post.covariance / scale)
        return post.mean[None, :] + jax.random.normal(k, (n, 3)) @ chol.T

    return sample


def _ranks(scale: float) -> np.ndarray:
    r = sbc_ranks(
        jax.random.key(SBC_KEY),
        _prior_sample,
        _simulate,
        _laplace_sampler(scale),
        n_sims=N_SIMS,
        n_draws=N_DRAWS,
    )
    out = np.asarray(r)
    assert out.shape == (N_SIMS, 3)
    assert out.min() >= 0
    assert out.max() <= N_DRAWS
    return out


def _assert_bins(ranks: np.ndarray, j: int, tag: str) -> None:
    """Per bin of 10 ranks, the indicator mean is 1/10 within 5 SE (ranks uniform on 0..99)."""
    width = (N_DRAWS + 1) // N_BINS
    for b in range(N_BINS):
        ind = (ranks[:, j] // width == b).astype(float)
        assert_statistical(ind, target=1.0 / N_BINS, label=f"sbc {tag} component {j} bin {b}")


def test_sbc_ranks_uniform():
    """Talts et al. 2018 Theorem 1: ranks under the exact (Laplace = closed-form) posterior are uniform on 0..L."""
    ranks = _ranks(1.0)
    for j in range(3):
        _assert_bins(ranks, j, "exact")
        assert_statistical(ranks[:, j] / N_DRAWS, target=0.5, label=f"sbc exact component {j} mean rank")


def test_sbc_detects_overconfident_posterior():
    """Talts et al. 2018: an overconfident posterior (covariance / 4) gives non-uniform ranks; the bins reject it."""
    ranks = _ranks(OVERCONFIDENCE)
    with pytest.raises(ToleranceError):
        _assert_bins(ranks, 0, "overconfident")
