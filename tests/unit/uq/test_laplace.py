"""cfdlab.uq.laplace: Laplace approximation and the linear-Gaussian posterior (Phase 11 section 3.10)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from jaxtyping import TypeCheckError

from cfdlab.adjoint.taylor import select_h0, step_sequence, taylor_remainders
from cfdlab.linalg.dense import DenseLU
from cfdlab.nonlinear.jfnk import NewtonSolver
from cfdlab.nonlinear.linearized import OneStepNewton
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff, assert_taylor_slopes
from cfdlab.uq.laplace import GaussianPosterior, laplace_approximation, linear_gaussian_posterior

pytestmark = pytest.mark.unit

NEWTON_TOL = 1e-12  # contract section 3.10 / P11-C07 configuration
K, D = 5, 3
# Linear-Gaussian problem: n_ops covers the three Cholesky factorizations and solves (k^3 + 2 d^3 + 2 k d^2 terms).
LG_OPS = 4 * (K**3 + 2 * D**3 + 2 * K * D**2)
# Poisson-type objective sum(exp(theta) - y theta): MAP log y, Hessian diag(y), covariance diag(1 / y).
Y_POIS = jnp.asarray([0.5, 1.0, 2.5])


def _unchecked(fn):
    """Return the body without the jaxtyping/beartype wrapper of the pytest hook (reaches the ValueError checks)."""
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def _newton():
    return NewtonSolver(
        rtol=NEWTON_TOL,
        atol=NEWTON_TOL,
        max_steps=20,
        linear_solver=DenseLU(throw=False),
        adjoint_solver=DenseLU(throw=False),
        throw=True,
    )


def _one_step():
    return OneStepNewton(linear_solver=DenseLU(throw=True), tags=frozenset())


SOLVERS = {"newton": _newton, "one_step": _one_step}


def _problem(dtype=jnp.float64):
    """Build a k = 5, d = 3 linear-Gaussian inverse problem with SPD prior and noise covariances (fixed keys)."""
    g = jax.random.normal(jax.random.key(0), (K, D), dtype)
    b = jax.random.normal(jax.random.key(1), (D, D), dtype)
    c0 = 0.5 * b @ b.T + jnp.eye(D, dtype=dtype)
    e = jax.random.normal(jax.random.key(2), (K, K), dtype)
    gamma = 0.01 * (e @ e.T / K + jnp.eye(K, dtype=dtype))
    m0 = jnp.asarray([0.1, -0.2, 0.3], dtype)
    y = g @ jnp.asarray([0.5, 0.2, -0.4], dtype) + 0.1 * jax.random.normal(jax.random.key(3), (K,), dtype)
    return g, y, m0, c0, gamma


def _quadratic_nlp(g, m0, c0, gamma):
    """Negative log posterior |y - G theta|^2_Gamma / 2 + |theta - m0|^2_C0 / 2 with data ``y``."""
    gi, ci = jnp.linalg.inv(gamma), jnp.linalg.inv(c0)

    def nlp(theta, y):
        r, p = y - g @ theta, theta - m0
        return 0.5 * r @ (gi @ r) + 0.5 * p @ (ci @ p)

    return nlp


def _poisson_nlp(theta, y):
    return jnp.sum(jnp.exp(theta) - y * theta)


def test_linear_gaussian_scalar_hand_case():
    """Conjugate Gaussian update (Stuart 2010 6.4), d = k = 1: 1/C = a^2/s^2 + 1/s0^2, m = C (a y/s^2 + m0/s0^2)."""
    a, y, m0, s0sq, ssq = 2.0, 1.5, -0.5, 4.0, 0.25
    post = linear_gaussian_posterior(
        jnp.asarray([[a]]), jnp.asarray([y]), jnp.asarray([m0]), jnp.asarray([[s0sq]]), jnp.asarray([[ssq]])
    )
    c = 1.0 / (a * a / ssq + 1.0 / s0sq)
    assert isinstance(post, GaussianPosterior)
    assert post.mean.shape == (1,)
    assert post.covariance.shape == (1, 1)
    assert_array_roundoff(post.covariance, [[c]], n_ops=12, dtype="float64", label="laplace.lg_hand.cov")
    assert_array_roundoff(
        post.mean, [c * (a * y / ssq + m0 / s0sq)], n_ops=20, dtype="float64", label="laplace.lg_hand.mean"
    )


def test_linear_gaussian_equals_kalman_form():
    """Woodbury identity: the precision form equals the gain form m0 + K (y - G m0), C0 - K G C0, K = C0 G^T S^-1."""
    g, y, m0, c0, gamma = (np.asarray(a) for a in _problem())
    post = linear_gaussian_posterior(*(jnp.asarray(a) for a in (g, y, m0, c0, gamma)))
    s = g @ c0 @ g.T + gamma
    gain = c0 @ g.T @ np.linalg.inv(s)
    kgc = gain @ g @ c0
    m_ref, c_ref = m0 + gain @ (y - g @ m0), c0 - kgc
    # The gain form cancels C0 against K G C0: the scale is the summed magnitude of the cancelling terms.
    c_scale = float(np.max(np.abs(c0)) + np.max(np.abs(kgc)))
    c_err = float(np.max(np.abs(np.asarray(post.covariance) - c_ref)))
    print(
        f"cov err {c_err:.3e} (|C| {np.max(np.abs(c_ref)):.3e}, scale {c_scale:.3e}), |m| {np.max(np.abs(m_ref)):.3e}"
    )
    assert_array_roundoff(post.mean, m_ref, n_ops=LG_OPS, dtype="float64", label="laplace.lg_kalman.mean")
    assert_roundoff(c_err, scale=c_scale, n_ops=LG_OPS, dtype="float64", label="laplace.lg_kalman.cov")


def test_linear_gaussian_covariance_symmetric_positive_definite():
    """The posterior covariance (G^T Gamma^-1 G + C0^-1)^-1 is symmetric (bitwise) and positive definite."""
    post = linear_gaussian_posterior(*_problem())
    c = np.asarray(post.covariance)
    assert np.array_equal(c, c.T)
    eig = np.linalg.eigvalsh(c)
    assert_positive(eig, scale=float(np.max(eig)), label="laplace.lg_spd")


@pytest.mark.parametrize("name", sorted(SOLVERS))
def test_laplace_exact_for_quadratic(name):
    """Tierney and Kadane (1986): for a quadratic negative log posterior the Laplace approximation is exact."""
    g, y, m0, c0, gamma = _problem()
    post = laplace_approximation(_quadratic_nlp(g, m0, c0, gamma), jnp.zeros(D), y, SOLVERS[name]())
    ref = linear_gaussian_posterior(g, y, m0, c0, gamma)
    em, ec = float(jnp.max(jnp.abs(post.mean - ref.mean))), float(jnp.max(jnp.abs(post.covariance - ref.covariance)))
    am, ac = float(jnp.max(jnp.abs(ref.mean))), float(jnp.max(jnp.abs(ref.covariance)))
    print(f"{name}: mean err {em:.3e} (|m| {am:.3e}), cov err {ec:.3e} (|C| {ac:.3e})")
    assert_array_roundoff(post.mean, ref.mean, n_ops=2 * LG_OPS, dtype="float64", label=f"laplace.quad.{name}.mean")
    assert_array_roundoff(
        post.covariance, ref.covariance, n_ops=2 * LG_OPS, dtype="float64", label=f"laplace.quad.{name}.cov"
    )


def test_laplace_poisson_hand_case():
    """Stationarity exp(theta) - y = 0 gives theta_MAP = log y; the Hessian diag(y) gives covariance diag(1/y)."""
    post = laplace_approximation(_poisson_nlp, jnp.zeros(3), Y_POIS, _newton())
    assert post.mean.shape == (3,)
    assert post.covariance.shape == (3, 3)
    print(f"mean err {float(jnp.max(jnp.abs(post.mean - jnp.log(Y_POIS)))):.3e}")
    assert_array_roundoff(post.mean, jnp.log(Y_POIS), n_ops=40, dtype="float64", label="laplace.poisson.mean")
    assert_array_roundoff(
        post.covariance, jnp.diag(1.0 / Y_POIS), n_ops=40, dtype="float64", label="laplace.poisson.cov"
    )
    assert np.array_equal(np.asarray(post.covariance), np.asarray(post.covariance).T)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_and_jit_equals_eager(dtype):
    """Dtype contract: float32 stays float32, float64 stays float64; jitted results equal eager ones."""
    tag = np.dtype(dtype).name
    args = _problem(dtype)
    eager = linear_gaussian_posterior(*args)
    jitted = jax.jit(linear_gaussian_posterior)(*args)
    assert eager.mean.dtype == jitted.covariance.dtype == dtype
    assert_array_roundoff(jitted.mean, eager.mean, n_ops=LG_OPS, dtype=tag, label=f"laplace.jit.lg.{tag}")
    assert_array_roundoff(jitted.covariance, eager.covariance, n_ops=LG_OPS, dtype=tag, label=f"laplace.jit.lgc.{tag}")
    g, y, m0, c0, gamma = args
    nlp, solver = _quadratic_nlp(g, m0, c0, gamma), _one_step()
    eager = laplace_approximation(nlp, jnp.zeros(D, dtype), y, solver)
    jitted = eqx.filter_jit(lambda s, q: laplace_approximation(nlp, jnp.zeros(D, dtype), q, s))(solver, y)
    assert eager.mean.dtype == jitted.covariance.dtype == dtype
    assert_array_roundoff(jitted.mean, eager.mean, n_ops=LG_OPS, dtype=tag, label=f"laplace.jit.la.{tag}")
    assert_array_roundoff(jitted.covariance, eager.covariance, n_ops=LG_OPS, dtype=tag, label=f"laplace.jit.lac.{tag}")


def test_vmap_over_data():
    """Both maps batch over the data y: vmap equals the per-data-set loop."""
    g, y, m0, c0, gamma = _problem()
    ys = jnp.stack([y, 2.0 * y, y - 1.0])
    lg = jax.vmap(lambda q: linear_gaussian_posterior(g, q, m0, c0, gamma))(ys)
    assert lg.mean.shape == (3, D)
    assert lg.covariance.shape == (3, D, D)
    ys_p = jnp.stack([Y_POIS, 2.0 * Y_POIS, Y_POIS + 0.5])
    la = jax.vmap(lambda q: laplace_approximation(_poisson_nlp, jnp.zeros(3), q, _newton()))(ys_p)
    assert la.mean.shape == (3, 3)
    for b in range(3):
        one = linear_gaussian_posterior(g, ys[b], m0, c0, gamma)
        assert_array_roundoff(lg.mean[b], one.mean, n_ops=LG_OPS, dtype="float64", label="laplace.vmap.lg")
        one = laplace_approximation(_poisson_nlp, jnp.zeros(3), ys_p[b], _newton())
        assert_array_roundoff(la.mean[b], one.mean, n_ops=40, dtype="float64", label="laplace.vmap.la.mean")
        assert_array_roundoff(la.covariance[b], one.covariance, n_ops=40, dtype="float64", label="laplace.vmap.la.cov")


def test_check_grads_linear_gaussian():
    """Declared jvp and reverse modes of the closed form: derivatives in (G, y, m0, C0, Gamma) match finite diffs."""
    check_grads(jax.jit(linear_gaussian_posterior), _problem(), order=1, modes=("fwd", "rev"))


def test_check_grads_laplace_in_data():
    """Implicit differentiation of the MAP through the Phase 02 solver (vjp_implicit): d(mean, cov)/dy matches FD."""
    solver = _newton()
    check_grads(
        jax.jit(lambda q: laplace_approximation(_poisson_nlp, jnp.zeros(3), q, solver)),
        (Y_POIS,),
        order=1,
        modes=("fwd", "rev"),
    )


def test_taylor_laplace_in_data():
    """Taylor remainder test (Farrell et al. 2013) of J(y) = sum(mean) + sum(cov) through the solver: slopes 1 and 2."""
    solver = _newton()

    @jax.jit
    def jfun(q):
        post = laplace_approximation(_poisson_nlp, jnp.zeros(3), q, solver)
        return jnp.sum(post.mean) + jnp.sum(post.covariance)

    d = jax.random.normal(jax.random.key(0), Y_POIS.shape, Y_POIS.dtype)
    dj = float(jnp.vdot(jax.grad(jfun)(Y_POIS), d))
    h0 = select_h0(jfun, Y_POIS, d, dj)
    rec = taylor_remainders(jfun, Y_POIS, d, dj, step_sequence(h0))
    print(f"J = {rec.j0:.6e}, dJ = {dj:.6e}, h0 = {h0}, start ratio {rec.start_ratio:.2f}")
    assert_positive([rec.start_ratio - 10.0], scale=10.0, label="laplace.taylor.start_ratio")
    assert_taylor_slopes(rec.hs, rec.r0, rec.r1, scale=abs(rec.j0), label="laplace.taylor")


def _lg_args(**over):
    args = dict(zip(("g", "y", "m0", "c0", "gamma"), _problem(), strict=True))
    args.update(over)
    return args


INVALID = {
    "g_ndim": (linear_gaussian_posterior, lambda: _lg_args(g=jnp.zeros((K, D, 1))), "g"),
    "y_length": (linear_gaussian_posterior, lambda: _lg_args(y=jnp.zeros(K + 1)), "y"),
    "m0_length": (linear_gaussian_posterior, lambda: _lg_args(m0=jnp.zeros(D + 1)), "m0"),
    "c0_shape": (linear_gaussian_posterior, lambda: _lg_args(c0=jnp.eye(D + 1)), "c0"),
    "gamma_shape": (linear_gaussian_posterior, lambda: _lg_args(gamma=jnp.zeros((K, K + 1))), "gamma"),
    "theta0_ndim": (
        laplace_approximation,
        lambda: {"neg_log_post": _poisson_nlp, "theta0": jnp.zeros((3, 1)), "data": Y_POIS, "solver": _one_step()},
        "theta0",
    ),
    "neg_log_post_not_scalar": (
        laplace_approximation,
        lambda: {"neg_log_post": lambda t, y: t - y, "theta0": jnp.zeros(3), "data": Y_POIS, "solver": _one_step()},
        "neg_log_post",
    ),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Shape rules of section 3.10 raise ValueError naming the argument; the jaxtyping hook may reject first."""
    fn, make, field = INVALID[rule]
    with pytest.raises((ValueError, TypeCheckError)):
        fn(**make())
    with pytest.raises(ValueError, match=field):
        _unchecked(fn)(**make())


def test_no_retracing():
    """Repeated calls with the same shapes reuse one trace (eqx.debug.assert_max_traces)."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(solver, q, y):
        return laplace_approximation(_poisson_nlp, jnp.zeros(3), q, solver), linear_gaussian_posterior(
            g, y, m0, c0, gamma
        )

    g, y, m0, c0, gamma = _problem()
    solver = _newton()
    a = run(solver, Y_POIS, y)
    b = run(solver, 2.0 * Y_POIS, 2.0 * y)
    assert a[0].mean.shape == b[0].mean.shape == (3,)
    assert not bool(jnp.array_equal(a[0].mean, b[0].mean))
    assert not bool(jnp.array_equal(a[1].mean, b[1].mean))
