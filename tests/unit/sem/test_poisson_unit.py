"""cfdlab.sem.poisson: SEMPoisson, matrix-free spectral element -Lap u + sigma u = f (unit tier, section 9).

Laws checked: the element tensor kernel with gather and scatter-add equals the assembled Kronecker form
``K1 (x) M1 + M1 (x) K1`` on a uniform box (Patera 1984; Deville, Fischer and Mund 2002, section 4.4);
the Dirichlet-reduced operator is symmetric and positive definite (Galerkin form of a coercive
problem); the GLL-quadrature Galerkin solve is exact for polynomial solutions whose bilinear and load
integrands have degree at most ``2p - 1`` (Canuto et al. 2006, section 2.2.3); P2 hand values; plus
the D4 unit-test checklist. No reference-registry key is used (all values derived).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.linalg.dense import DenseLU
from cfdlab.sem.gll import gll_differentiation_matrix, gll_nodes_weights
from cfdlab.sem.mesh import SEMMesh
from cfdlab.sem.poisson import SEMPoisson
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit


def _assembled_1d(n_el: int, p: int, lower: float, upper: float) -> tuple[np.ndarray, np.ndarray]:
    """Independent NumPy assembly of the 1D stiffness K1 = sum_e (2/h) D^T W D and diagonal mass M1."""
    w = np.asarray(gll_nodes_weights(p)[1])
    d = np.asarray(gll_differentiation_matrix(p))
    h = (upper - lower) / n_el
    n = n_el * p + 1
    k = np.zeros((n, n))
    m = np.zeros(n)
    for e in range(n_el):
        idx = np.arange(e * p, e * p + p + 1)
        k[np.ix_(idx, idx)] += (2.0 / h) * d.T @ np.diag(w) @ d
        m[idx] += 0.5 * h * w
    return k, np.diag(m)


def _materialize(pois: SEMPoisson, dtype=jnp.float64) -> np.ndarray:
    op = pois.operator(dtype)
    n = op.in_size()
    eye = jnp.eye(n, dtype=dtype)
    return np.asarray(jax.vmap(op.mv, out_axes=1)(eye))


def test_hand_values_p2():
    """E = 1, p = 2 on [-1, 1]: K = [[7, -8, 1], [-8, 16, -8], [1, -8, 7]] / 6; M = diag(1/3, 4/3, 1/3)."""
    pois = SEMPoisson(SEMMesh((1,), 2, (-1.0,), (1.0,)), sigma=3.0)
    k = np.array([[7.0, -8.0, 1.0], [-8.0, 16.0, -8.0], [1.0, -8.0, 7.0]]) / 6.0
    m = np.diag([1 / 3, 4 / 3, 1 / 3])
    cols = np.stack([np.asarray(pois.apply(jnp.eye(3)[j])) for j in range(3)], axis=1)
    assert_array_roundoff(cols, k + 3.0 * m, n_ops=12, dtype="float64", label="sem_p2_hand")
    load = pois.load(jnp.array([1.0, 2.0, 3.0]))
    assert_array_roundoff(load, [1 / 3, 8 / 3, 1.0], n_ops=4, dtype="float64", label="sem_p2_load")
    assert pois.sigma == 3.0


@pytest.mark.parametrize(("n_el", "p"), [(2, 4), (3, 8), (2, 12)])
def test_matrix_free_equals_assembled(n_el, p):
    """2D tensor kernel with scatter-add equals (K1 (x) M1 + M1 (x) K1) u (scale max of |.| |u|, n_ops 2(p+1)+4)."""
    lower, upper = (0.0, -1.0), (2.0, 0.5)
    mesh = SEMMesh((n_el, n_el), p, lower, upper)
    kx, mx = _assembled_1d(n_el, p, lower[0], upper[0])
    ky, my = _assembled_1d(n_el, p, lower[1], upper[1])
    a = np.kron(kx, my) + np.kron(mx, ky)
    a_abs = np.abs(np.kron(kx, my)) + np.abs(np.kron(mx, ky))
    u = np.random.default_rng(3).standard_normal(mesh.nodes.shape[0])
    got = np.asarray(SEMPoisson(mesh).apply(jnp.asarray(u)))
    scale = float(np.max(a_abs @ np.abs(u)))
    assert_roundoff(
        float(np.max(np.abs(got - a @ u))),
        scale=scale,
        n_ops=2 * (p + 1) + 4,
        dtype="float64",
        label=f"sem_mf_vs_kron_E{n_el}_p{p}",
    )


@pytest.mark.parametrize(("n_el", "p"), [(3, 5), (4, 2)])
def test_matrix_free_equals_assembled_1d(n_el, p):
    """1D kernel with scatter-add equals (K1 + sigma M1) u for the independently assembled K1, M1."""
    k, m = _assembled_1d(n_el, p, -0.5, 1.0)
    u = np.random.default_rng(4).standard_normal(n_el * p + 1)
    got = np.asarray(SEMPoisson(SEMMesh((n_el,), p, (-0.5,), (1.0,)), sigma=0.7).apply(jnp.asarray(u)))
    ref = (k + 0.7 * m) @ u
    scale = float(np.max((np.abs(k) + 0.7 * np.abs(m)) @ np.abs(u)))
    assert_roundoff(
        float(np.max(np.abs(got - ref))), scale=scale, n_ops=2 * (p + 1) + 4, dtype="float64", label="sem_mf_1d"
    )


@pytest.mark.parametrize(("n_el", "p"), [(2, 4), (3, 6)])
def test_sem_operator_symmetric_pd(n_el, p):
    """Dirichlet-reduced 2D operator is symmetric (scale max|A|, n_ops 2(p+1)+4) and positive definite."""
    pois = SEMPoisson(SEMMesh((n_el, n_el), p, (0.0, 0.0), (1.0, 1.0)))
    op = pois.operator(jnp.float64)
    assert isinstance(op, lx.FunctionLinearOperator)
    assert lx.is_symmetric(op)
    assert lx.is_positive_semidefinite(op)
    a = _materialize(pois)
    n_int = (n_el * p - 1) ** 2
    assert a.shape == (n_int, n_int)
    assert_roundoff(
        float(np.max(np.abs(a - a.T))),
        scale=float(np.max(np.abs(a))),
        n_ops=2 * (p + 1) + 4,
        dtype="float64",
        label=f"sem_sym_E{n_el}_p{p}",
    )
    lam_min = float(np.linalg.eigvalsh(0.5 * (a + a.T))[0])
    assert lam_min > 0.0, lam_min


def _exact_problem(mesh: SEMMesh, sigma: float):
    """Return u = prod_d (1 - x_d^2) on [-1, 1]^d and f = -Lap u + sigma u."""
    x = np.asarray(mesh.nodes)
    q = 1.0 - x**2
    u = np.prod(q, axis=1)
    lap = sum(-2.0 * np.prod(np.delete(q, d, axis=1), axis=1) for d in range(mesh.ndim))
    return u, -lap + sigma * u


@pytest.mark.parametrize(
    ("elements", "p", "sigma"), [((2,), 4, 0.0), ((3,), 6, 1.5), ((2, 2), 4, 0.0), ((2, 3), 5, 2.0)]
)
def test_solve_exact_on_polynomial(elements, p, sigma):
    """GLL Galerkin is exact for u = prod (1 - x_d^2) when p >= 3 (integrands of degree <= 2p - 1).

    Forward-error scale ||A^-1||_inf max(|A||u_I| + |b|) (Higham 2002, Thm 7.4), n_ops p + 1 (P06-C08).
    """
    d = len(elements)
    mesh = SEMMesh(elements, p, (-1.0,) * d, (1.0,) * d)
    pois = SEMPoisson(mesh, sigma=sigma)
    u, f = _exact_problem(mesh, sigma)
    got = np.asarray(pois.solve(jnp.asarray(f), DenseLU(throw=True)))
    interior = ~np.asarray(mesh.boundary_mask())
    a = _materialize(pois)
    b = np.asarray(pois.load(jnp.asarray(f)))[interior]
    scale = float(np.max(np.abs(np.linalg.inv(a)).sum(axis=1)) * np.max(np.abs(a) @ np.abs(u[interior]) + np.abs(b)))
    assert_roundoff(
        float(np.max(np.abs(got - u))), scale=scale, n_ops=p + 1, dtype="float64", label=f"sem_exact_{d}d_p{p}"
    )
    assert np.all(got[~interior] == 0.0)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_and_jit_equals_eager(dtype):
    """float32 stays float32 and float64 stays float64 in apply, load and solve; jit equals eager."""
    pois = SEMPoisson(SEMMesh((2, 2), 3, (0.0, 0.0), (1.0, 1.0)), sigma=0.5)
    u = jnp.asarray(np.random.default_rng(6).standard_normal(pois.mesh.nodes.shape[0]), dtype=dtype)
    fns = (
        (pois.apply, 12),
        (pois.load, 2),
        (lambda v: pois.solve(v, DenseLU(throw=True)), 200),
    )
    for fn, n_ops in fns:
        eager = fn(u)
        jitted = eqx.filter_jit(fn)(u)
        assert eager.shape == u.shape
        assert eager.dtype == dtype
        assert jitted.dtype == dtype
        assert_array_roundoff(jitted, eager, n_ops=n_ops, dtype=dtype, label="sem_jit_eager")


def test_filter_jit_with_traced_mesh():
    """The mesh may be a traced argument of eqx.filter_jit (amendment 5: GLL setup under compile-time eval)."""
    pois = SEMPoisson(SEMMesh((2, 2), 4, (0.0, 0.0), (1.0, 1.0)), sigma=1.0)
    f = jnp.asarray(np.random.default_rng(7).standard_normal(pois.mesh.nodes.shape[0]))

    @eqx.filter_jit
    def run(model, rhs):
        return model.apply(rhs), model.load(rhs), model.solve(rhs, DenseLU(throw=True))

    for got, ref in zip(run(pois, f), (pois.apply(f), pois.load(f), pois.solve(f, DenseLU(throw=True))), strict=True):
        assert_array_roundoff(got, ref, n_ops=200, dtype="float64", label="sem_filter_jit")


def test_vmap_over_fields():
    """Batching by jax.vmap over fields equals per-sample apply and solve."""
    pois = SEMPoisson(SEMMesh((3,), 4, (0.0,), (1.0,)), sigma=0.0)
    batch = jnp.asarray(np.random.default_rng(8).standard_normal((3, 13)))
    for fn in (pois.apply, lambda v: pois.solve(v, DenseLU(throw=True))):
        got = jax.vmap(fn)(batch)
        ref = jnp.stack([fn(v) for v in batch])
        assert got.shape == (3, 13)
        assert_array_roundoff(got, ref, n_ops=200, dtype="float64", label="sem_vmap")


def test_check_grads():
    """Apply and load are linear; solve is vjp_implicit w.r.t. f through the injected solver (fwd and rev)."""
    pois = SEMPoisson(SEMMesh((2, 2), 3, (0.0, 0.0), (1.0, 1.0)), sigma=0.5)
    v = jnp.asarray(np.random.default_rng(9).standard_normal(pois.mesh.nodes.shape[0]))
    for fn in (pois.apply, pois.load, lambda r: pois.solve(r, DenseLU(throw=True))):
        check_grads(eqx.filter_jit(fn), (v,), order=1, modes=["fwd", "rev"])


def test_invalid_config_raises():
    """Section 2.2 rule: sigma < 0 raises ValueError naming sigma."""
    with pytest.raises(ValueError, match="sigma"):
        SEMPoisson(SEMMesh((2,), 2, (0.0,), (1.0,)), sigma=-0.1)


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    pois = SEMPoisson(SEMMesh((2, 2), 3, (0.0, 0.0), (1.0, 1.0)))

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(model, r):
        return model.solve(r, DenseLU(throw=True))

    n = pois.mesh.nodes.shape[0]
    for scale in (1.0, 2.0, 3.0):
        f(pois, scale * jnp.ones(n))
