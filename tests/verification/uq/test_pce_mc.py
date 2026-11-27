"""P11-C06: PCE moments by sparse-grid projection and the Monte Carlo N^{-1/2} law (Phase 11 section 8).

Linear-Gaussian problem (contract section 8 P11-C06): ``theta = mu + L xi``, ``xi ~ N(0, I_3)``, and the forward
map ``y(theta)`` is the heat equation (the ``spectral.burgers1d`` row's model with ``b = 0``, ``n = 32``,
``nu = 0.05``), ETDRK4 (16 points, radius 1), ``T = 1`` in 10 steps from ``u0 = theta_0 + theta_1 sin x + theta_2
cos(2x + 0.3)``, observed at six nodes. The map is linear in ``theta``, so ``E y = y(mu)`` and ``Cov y = A L L^T
A^T`` with ``A = jacfwd(y)(mu)`` are exact, and a degree-``p`` PCE projected with a Smolyak rule exact to degree
``2 ell + 1 >= 1 + p`` reproduces them at round-off (Xiu and Karniadakis 2002). The Monte Carlo test checks the
``sigma / sqrt(N)`` law of the sample-mean RMSE (Caflisch 1998).
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.spectral.cases import make_burgers1d
from cfdlab.testing.tolerances import (
    ToleranceError,
    assert_array_roundoff,
    assert_convergence_order,
    assert_roundoff,
    assert_statistical,
)
from cfdlab.time.exponential import ETDRK4
from cfdlab.time.integrate import SnapshotRecorder, integrate
from cfdlab.uq.montecarlo import mc_estimate
from cfdlab.uq.pce import fit_pce, total_degree_indices
from cfdlab.uq.sparse_grids import smolyak_gauss_hermite

pytestmark = pytest.mark.verification

N_GRID, NU, T_FINAL, N_STEPS = 32, 0.05, 1.0, 10
NODES = (0, 5, 11, 17, 23, 29)
MU = np.asarray([0.3, -1.0, 2.0])
L_CHOL = np.asarray([[1.0, 0.0, 0.0], [0.5, 0.8, 0.0], [-0.2, 0.3, 0.6]])
# n_ops per heat-map evaluation: 10 steps x 34 ops x 17 retained modes (contract section 8 P11-C06).
OPS_HEAT = N_STEPS * 34 * 17
Q_QUAD = np.asarray([[1.0, 0.3, 0.0], [0.3, 2.0, -0.5], [0.0, -0.5, 0.5]])
MC_LEVELS = (2**6, 2**8, 2**10, 2**12, 2**14)
MC_REPLICATES = 256


def _heat_map():
    """Build ``y(theta)``: the gated ``spectral.burgers1d`` model with ``b = 0`` (the heat equation u_t = nu u_xx)."""
    require_ad_mode(registry.get("spectral.burgers1d"), "jvp")
    model = make_burgers1d(n=N_GRID, nu=NU, b=0.0)
    stepper = ETDRK4(linear=model.linear_part(), n_points=16, radius=1.0)
    x = jnp.arange(N_GRID) * (2.0 * math.pi / N_GRID)
    nodes = jnp.asarray(NODES)

    def y(theta: jax.Array) -> jax.Array:
        u0 = theta[0] + theta[1] * jnp.sin(x) + theta[2] * jnp.cos(2.0 * x + 0.3)
        s, _ = integrate(
            model,
            stepper,
            jnp.fft.rfft(u0),
            t0=0.0,
            dt=T_FINAL / N_STEPS,
            n_snapshots=1,
            recorder=SnapshotRecorder((), N_STEPS),
            params={},
            checkpoint_inner=False,
        )
        return jnp.fft.irfft(s, n=N_GRID)[nodes]

    return jax.jit(y)


@pytest.fixture(scope="module")
def heat():
    """Return the heat map, its exact moments under ``theta = mu + L xi`` and its Jacobian ``A = jacfwd(y)(mu)``."""
    y = _heat_map()
    mu, lc = jnp.asarray(MU), jnp.asarray(L_CHOL)
    a_mat = jax.jacfwd(y)(mu)
    return {
        "y": y,
        "f": lambda xi: y(mu + lc @ xi),
        "mean": y(mu),
        "cov": a_mat @ lc @ lc.T @ a_mat.T,
        "A": a_mat,
    }


@pytest.mark.parametrize(("p", "ell"), [(1, 1), (2, 2)])
def test_pce_linear_gaussian_moments(heat, p, ell):
    """Exact Gaussian moments of a linear map by PCE projection (Xiu and Karniadakis 2002).

    A Smolyak rule exact to degree ``2 ell + 1 >= 1 + p`` projects ``E y = c_0 = y(mu)`` and
    ``Cov y = sum_{a != 0} c_a c_a^T = A L L^T A^T`` at round-off, and every coefficient of degree ``>= 2``
    vanishes.
    """
    rule = smolyak_gauss_hermite(3, ell)
    pce = fit_pce(heat["f"], rule, p)
    q, b = int(rule.weights.shape[0]), len(pce.indices)
    n_ops = q * (b + OPS_HEAT)
    assert_array_roundoff(pce.mean(), heat["mean"], n_ops=n_ops, dtype="float64", label=f"pce_lin_mean_p{p}")
    assert_array_roundoff(pce.covariance(), heat["cov"], n_ops=n_ops, dtype="float64", label=f"pce_lin_cov_p{p}")
    high = [i for i, a in enumerate(pce.indices) if sum(a) >= 2]
    if p == 1:
        # Total degree 1 has no degree >= 2 index: the vanishing-coefficient claim is structural here.
        assert high == []
        assert pce.indices == total_degree_indices(3, 1)
        return
    y_pts = jax.vmap(heat["f"])(rule.points)
    scale = float(jnp.sum(jnp.abs(rule.weights)) * jnp.max(jnp.abs(y_pts)))
    c_high = float(jnp.max(jnp.abs(pce.coefficients[jnp.asarray(high)])))
    assert_roundoff(c_high, scale=scale, n_ops=n_ops, dtype="float64", label=f"pce_lin_high_p{p}")


def _quad(xi: jax.Array) -> jax.Array:
    return jnp.atleast_1d(xi @ jnp.asarray(Q_QUAD, xi.dtype) @ xi)


@pytest.mark.parametrize("ell", [2, 1])
def test_pce_quadratic_moments(ell):
    """Gaussian moments of a quadratic form (Isserlis theorem) by PCE projection.

    ``E y = tr Q = 3.5`` and ``Var y = 2 tr Q^2 = 11.86`` for ``y = xi^T Q xi``. With ``p = 2`` the
    products ``y Psi_a`` have degree 4, integrated exactly by ``ell = 2`` (degree 5) but not by ``ell = 1``
    (degree 3), whose variance is wrong (8.75): the negative control.
    """
    rule = smolyak_gauss_hermite(3, ell)
    pce = fit_pce(_quad, rule, 2)
    q, b = int(rule.weights.shape[0]), len(pce.indices)
    n_ops = q * (b + 9)
    mean_ref, var_ref = float(np.trace(Q_QUAD)), float(2.0 * np.trace(Q_QUAD @ Q_QUAD))
    var = pce.covariance()[0, 0]
    assert_array_roundoff(pce.mean(), [mean_ref], n_ops=n_ops, dtype="float64", label=f"pce_quad_mean_l{ell}")
    if ell == 2:
        assert_array_roundoff([var], [var_ref], n_ops=n_ops, dtype="float64", label="pce_quad_var_l2")
    else:
        with pytest.raises(ToleranceError, match="pce_quad_var_l1"):
            assert_array_roundoff([var], [var_ref], n_ops=n_ops, dtype="float64", label="pce_quad_var_l1")


def test_mc_rate(heat):
    """Monte Carlo ``sigma / sqrt(N)`` law of the sample-mean RMSE (Caflisch 1998).

    For ``f(xi) = a . xi + c`` (``a`` the first row of
    ``A``, ``c = y(mu)_0``, ``sigma = |a|``) the RMSE of ``R = 256`` replicate means falls at order 1/2 in
    ``h = 1/N``, and at every level the replicate means are unbiased for ``c`` within 5 SE.
    """
    a_vec, c = heat["A"][0], heat["mean"][0]
    sigma = float(jnp.linalg.norm(a_vec))

    def f(xi: jax.Array) -> jax.Array:
        return jnp.atleast_1d(a_vec @ xi + c)

    keys = jax.random.split(jax.random.key(3), MC_REPLICATES)
    rmse = []
    for n in MC_LEVELS:
        means = np.asarray(jax.vmap(lambda k, n=n: mc_estimate(f, k, n, 3).mean[0])(keys))
        rmse.append(float(np.sqrt(np.mean((means - float(c)) ** 2))))
        print(f"N={n} rmse={rmse[-1]:.4e} ratio={rmse[-1] * math.sqrt(n) / sigma:.4f}")
        assert_statistical(means, target=float(c), label=f"mc_unbiased_N{n}")
    hs = [1.0 / n for n in MC_LEVELS]
    print(f"sigma={sigma:.6f} fit={np.polyfit(np.log(hs), np.log(rmse), 1)[0]:.4f}")
    assert_convergence_order(hs, rmse, expected=0.5, reference_abs=sigma, label="mc_rate")
