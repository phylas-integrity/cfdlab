"""cfdlab.spectral.shen: Shen Chebyshev-Galerkin Dirichlet basis (criterion P06-C01, Shen part)."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpy.polynomial.chebyshev as npc
import pytest
from jax.test_util import check_grads

from cfdlab.grids.chebyshev import ChebyshevGrid
from cfdlab.linalg.dense import DenseLU
from cfdlab.spectral.shen import ShenDirichletBasis
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit


def _nodes(n: int) -> np.ndarray:
    return np.asarray(ChebyshevGrid(shape=(n,), lower=(-1.0,), upper=(1.0,)).coordinates("node")[:, 0])


def _phi(k: int) -> np.ndarray:
    c = np.zeros(k + 3)
    c[k] = 1.0
    c[k + 2] = -1.0
    return c


def _shen_coefficients(a: np.ndarray) -> np.ndarray:
    """Invert a_k = u_k - u_{k-2} for a Chebyshev series that vanishes at x = +-1."""
    n = a.size - 1
    u = np.zeros(n - 1)
    for k in range(n - 1):
        u[k] = a[k] + (u[k - 2] if k >= 2 else 0.0)
    return u


# ---------------------------------------------------------------------------------------------
# P06-C01 criterion tests
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [6, 10, 17])
def test_closed_form_matrices(n):
    """Shen (1995) Lemma 2.1 closed forms equal Gauss-Chebyshev quadrature with 2n + 8 points (exact here)."""
    q = 2 * n + 8
    x = np.cos(np.pi * (2 * np.arange(q) + 1) / (2 * q))
    w = np.pi / q
    phis = [npc.chebval(x, _phi(k)) for k in range(n - 1)]
    d2 = [npc.chebval(x, npc.chebder(_phi(k), 2)) for k in range(n - 1)]
    a_quad = -w * np.array([[np.sum(d2[j] * phis[k]) for j in range(n - 1)] for k in range(n - 1)])
    b_quad = w * np.array([[np.sum(phis[j] * phis[k]) for j in range(n - 1)] for k in range(n - 1)])
    basis = ShenDirichletBasis(n)
    assert_array_roundoff(basis.stiffness(), a_quad, n_ops=2 * n + 8, dtype="float64", label=f"shen_A_n{n}")
    assert_array_roundoff(basis.mass(), b_quad, n_ops=2 * n + 8, dtype="float64", label=f"shen_B_n{n}")


@pytest.mark.parametrize("n", [8, 16, 32, 48])
def test_shen_exact_on_polynomial(n):
    """Shen-Galerkin solve of u'' = f is exact for u = (1 - x^2) q, deg q = N - 2 (forward-error bound).

    Scale 2 ||A^{-1}||_inf max(|A||u_hat| + |load|) + max|u| (Higham 2002, Thm 7.4, plus the two
    transforms), n_ops = 3 (N + 1).
    """
    q = np.random.default_rng(2).standard_normal(n - 1)
    u_c = npc.chebmul(npc.chebsub([1.0], npc.chebmulx(npc.chebmulx([1.0]))), q)
    x = _nodes(n)
    u = npc.chebval(x, u_c)
    u[0] = 0.0
    u[-1] = 0.0
    f = npc.chebval(x, npc.chebder(u_c, 2))
    basis = ShenDirichletBasis(n)
    got = basis.solve(jnp.asarray(f), DenseLU(throw=True))
    a = np.asarray(basis.stiffness())
    u_hat = _shen_coefficients(u_c)
    load = np.asarray(basis.load(jnp.asarray(f)))
    inv_norm = float(np.max(np.abs(np.linalg.inv(a)).sum(axis=1)))
    scale = 2 * inv_norm * float(np.max(np.abs(a) @ np.abs(u_hat) + np.abs(load))) + float(np.max(np.abs(u)))
    assert_roundoff(
        float(np.max(np.abs(np.asarray(got) - u))), scale=scale, n_ops=3 * (n + 1), dtype="float64", label=f"shen_N{n}"
    )


# ---------------------------------------------------------------------------------------------
# D4 checklist: hand values, shapes, dtypes, jit/eager, vmap, invalid config, grads, retracing
# ---------------------------------------------------------------------------------------------


def test_matrices_hand_values_n4():
    """Shen closed forms, n = 4: A = pi [[4, 0, 4], [0, 12, 0], [0, 0, 24]], B = (pi/2) [[3, 0, -1], [0, 2, 0], ...]."""
    basis = ShenDirichletBasis(4)
    pi = math.pi
    a = [[4 * pi, 0.0, 4 * pi], [0.0, 12 * pi, 0.0], [0.0, 0.0, 24 * pi]]
    b = [[1.5 * pi, 0.0, -0.5 * pi], [0.0, pi, 0.0], [-0.5 * pi, 0.0, pi]]
    assert basis.stiffness().shape == (3, 3)
    assert_array_roundoff(basis.stiffness(), a, n_ops=4, dtype="float64", label="shen_A_n4")
    assert_array_roundoff(basis.mass(), b, n_ops=4, dtype="float64", label="shen_B_n4")
    assert basis.stiffness(jnp.float32).dtype == jnp.float32
    assert basis.mass(jnp.float32).dtype == jnp.float32


def test_load_and_to_chebyshev_hand_values():
    """(1, phi_0)_w = pi and (T_2, phi_k)_w = (-pi/2, 0, pi/2); phi_0 + 2 phi_1 = T_0 + 2 T_1 - T_2 - 2 T_3."""
    basis = ShenDirichletBasis(4)
    x = _nodes(4)
    assert_array_roundoff(basis.load(jnp.ones(5)), [math.pi, 0.0, 0.0], n_ops=8, dtype="float64", label="load_1")
    t2 = jnp.asarray(2 * x**2 - 1)
    assert_array_roundoff(basis.load(t2), [-math.pi / 2, 0.0, math.pi / 2], n_ops=8, dtype="float64", label="load_T2")
    a = basis.to_chebyshev(jnp.asarray([1.0, 2.0, 0.0]))
    assert jnp.array_equal(a, jnp.asarray([1.0, 2.0, -1.0, -2.0, 0.0]))


@pytest.mark.parametrize("sigma", [0.0, 1.0])
def test_solve_hand_value(sigma):
    """The degree-2 u = 1 - x^2 solves u'' - sigma u = -2 - sigma (1 - x^2) with u(+-1) = 0 exactly."""
    basis = ShenDirichletBasis(6)
    x = _nodes(6)
    u = 1 - x**2
    got = basis.solve(jnp.asarray(-2 - sigma * u), DenseLU(throw=True), sigma=sigma)
    assert_array_roundoff(got, u, n_ops=3 * 7, dtype="float64", label=f"shen_hand_sigma{sigma}")


def test_dtypes_preserved_and_jit_matches_eager():
    """float32 stays float32 and float64 stays float64 for load, to_chebyshev and solve; jit equals eager."""
    basis = ShenDirichletBasis(8)
    f64 = jnp.asarray(np.random.default_rng(3).standard_normal(9))
    for dtype in (jnp.float32, jnp.float64):
        f = f64.astype(dtype)
        assert basis.load(f).dtype == dtype
        assert basis.to_chebyshev(basis.load(f)).dtype == dtype
        assert basis.solve(f, DenseLU(throw=True), sigma=0.5).dtype == dtype
    eager = basis.solve(f64, DenseLU(throw=True))
    jitted = jax.jit(lambda v: basis.solve(v, DenseLU(throw=True)))(f64)
    assert_array_roundoff(jitted, eager, n_ops=3 * 9, dtype="float64", label="shen_jit")


def test_vmap_matches_loop():
    """Batching law: vmap of solve and load over right-hand sides equals the per-sample evaluation."""
    basis = ShenDirichletBasis(8)
    fs = jnp.asarray(np.random.default_rng(4).standard_normal((3, 9)))
    vm = jax.vmap(lambda v: basis.solve(v, DenseLU(throw=True), sigma=1.0))(fs)
    loop = jnp.stack([basis.solve(v, DenseLU(throw=True), sigma=1.0) for v in fs])
    assert vm.shape == (3, 9)
    assert_array_roundoff(vm, loop, n_ops=3 * 9, dtype="float64", label="shen_vmap_solve")
    lv = jax.vmap(basis.load)(fs)
    assert lv.shape == (3, 7)
    assert_array_roundoff(lv, jnp.stack([basis.load(v) for v in fs]), n_ops=9, dtype="float64", label="shen_vmap")


def test_check_grads():
    """Linear load and to_chebyshev; solve is differentiable in f through the injected solver (vjp_implicit)."""
    basis = ShenDirichletBasis(8)
    rng = np.random.default_rng(5)
    f = jnp.asarray(rng.standard_normal(9))
    check_grads(jax.jit(basis.load), (f,), order=1, modes=["fwd", "rev"])
    check_grads(jax.jit(basis.to_chebyshev), (jnp.asarray(rng.standard_normal(7)),), order=1, modes=["fwd", "rev"])
    check_grads(jax.jit(lambda v: basis.solve(v, DenseLU(throw=True), sigma=0.5)), (f,), order=1, modes=["fwd", "rev"])


def test_no_retrace():
    """Repeated jitted solves with equal shapes trace once (eqx.debug.assert_max_traces)."""
    basis = ShenDirichletBasis(8)

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(v):
        return basis.solve(v, DenseLU(throw=True))

    for seed in range(3):
        run(jnp.asarray(np.random.default_rng(seed).standard_normal(9)))


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: ShenDirichletBasis(3), "n"),
        (lambda: ShenDirichletBasis(6).solve(jnp.zeros(7), DenseLU(throw=True), sigma=-1.0), "sigma"),
    ],
    ids=["n_lt_4", "sigma_negative"],
)
def test_invalid_config_raises(call, match):
    """ShenDirichletBasis ValueError rules: n >= 4 (section 2.2) and sigma >= 0 in solve."""
    with pytest.raises(ValueError, match=match):
        call()


def test_wrong_lengths_raise():
    """Values must have n + 1 entries and Shen coefficients n - 1 (ValueError naming the argument)."""
    basis = ShenDirichletBasis(6)
    with pytest.raises(ValueError, match="f_values"):
        basis.load(jnp.zeros(6))
    with pytest.raises(ValueError, match="u_hat"):
        basis.to_chebyshev(jnp.zeros(6))
