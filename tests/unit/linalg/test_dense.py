"""Unit tests for cfdlab.linalg.dense.DenseLU (dense LU solve through lineax, implicit differentiation)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractLinearSolver, LinearSolution
from cfdlab.linalg.dense import DenseLU
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.unit

N_HELM = 8
S_HELM = 3.0


def _lu_ops(n):
    """Operation count of an n x n dense LU solve: gamma_{3n} (Higham 2002 Thm 9.4, doi:10.1137/1.9780898718027)."""
    return 1 if n == 1 else 3 * n


def _helmholtz(n, dtype):
    """1D Dirichlet Laplacian (unit spacing) plus S_HELM I: symmetric positive definite, tridiagonal."""
    a = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1) + S_HELM * np.eye(n)
    return jnp.asarray(a, dtype=dtype)


def _rhs(n, dtype):
    return jnp.asarray(np.random.default_rng(5).uniform(0.5, 1.5, size=n), dtype=dtype)


def _solve(a, b, throw=True, **kw):
    return DenseLU(throw=throw).solve(lx.MatrixLinearOperator(a), b, **kw)


def _scale(a, x):
    """Higham Thm 9.4 scale: the largest summed term magnitude max_i (|A||x|)_i."""
    return float(np.max(np.abs(np.asarray(a)) @ np.abs(np.asarray(x))))


def test_hand_value_and_fields():
    """[[2,1],[1,3]] x = [5,10] has x = [1,3]; the solution carries 0 steps, converged, residual at round-off."""
    a = jnp.array([[2.0, 1.0], [1.0, 3.0]])
    sol = _solve(a, jnp.array([5.0, 10.0]))
    assert isinstance(sol, LinearSolution)
    assert sol.value.shape == (2,)
    assert_array_roundoff(sol.value, np.array([1.0, 3.0]), n_ops=_lu_ops(2), dtype="float64", label="dense.hand")
    assert int(sol.num_steps) == 0
    assert bool(sol.converged)
    assert sol.num_steps.shape == ()
    assert sol.residual_norm.shape == ()
    assert sol.converged.shape == ()


def test_residual_norm_has_no_tangent():
    """``residual_norm`` is a non-differentiable diagnostic: its JVP w.r.t. b is exactly 0 (stop_gradient).

    On the ill-conditioned 8 x 8 Hilbert matrix the LU residual is nonzero, and the norm is positively homogeneous of
    degree 1 in b, so a live norm would have tangent along b equal to the norm itself (Euler's theorem).
    """
    n = 8
    hilbert = jnp.asarray([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])
    b = _rhs(n, jnp.float64)

    def norm(bb):
        return _solve(hilbert, bb).residual_norm

    primal, tangent = jax.jvp(norm, (b,), (b,))
    assert float(primal) > 0.0
    assert float(tangent) == 0.0


def test_is_abstract_linear_solver_and_as_lineax():
    """DenseLU implements AbstractLinearSolver and as_lineax returns lineax.LU (design 4.2)."""
    s = DenseLU(throw=False)
    assert isinstance(s, AbstractLinearSolver)
    assert isinstance(s.as_lineax(), lx.LU)
    assert s.throw is False


@pytest.mark.parametrize("n", [1, 2, 8, 33])
def test_residual_at_roundoff(n):
    """Backward error of LU with partial pivoting: |b - A x| <= gamma_{3n} |A||x| scale (Higham 2002 Thm 9.4)."""
    a = _helmholtz(n, jnp.float64) if n > 1 else jnp.array([[4.0]])
    b = _rhs(n, jnp.float64)
    x = _solve(a, b).value
    defect = float(np.max(np.abs(np.asarray(b) - np.asarray(a) @ np.asarray(x))))
    # n_ops: 3n for the solve plus the n-term dot product of the residual evaluation, absorbed as 4n
    assert_roundoff(defect, scale=_scale(a, x), n_ops=4 * n, dtype="float64", label=f"dense.residual:n={n}")


def test_reported_residual_norm_matches_recomputed():
    """residual_norm equals max |b - A x| recomputed independently; both are at round-off scale."""
    a, b = _helmholtz(N_HELM, jnp.float64), _rhs(N_HELM, jnp.float64)
    sol = _solve(a, b)
    ref = float(np.max(np.abs(np.asarray(b) - np.asarray(a) @ np.asarray(sol.value))))
    assert_roundoff(
        float(sol.residual_norm) - ref,
        scale=_scale(a, sol.value),
        n_ops=4 * N_HELM,
        dtype="float64",
        label="dense.residual_norm",
    )


def test_x0_ignored():
    """x0 is ignored (direct solve): the solution with a wild x0 is bitwise the solution without."""
    a, b = _helmholtz(N_HELM, jnp.float64), _rhs(N_HELM, jnp.float64)
    plain = _solve(a, b).value
    with_x0 = _solve(a, b, x0=1e3 * jnp.ones(N_HELM)).value
    assert bool(jnp.all(plain == with_x0))


def test_pytree_rhs():
    """A PyTree right-hand side (dict of two arrays) solves the block system; equals the flat solve."""
    a = _helmholtz(4, jnp.float64)
    b = _rhs(4, jnp.float64)
    in_struct = {"p": jax.ShapeDtypeStruct((2,), jnp.float64), "q": jax.ShapeDtypeStruct((2,), jnp.float64)}

    def mv(y):
        v = a @ jnp.concatenate([y["p"], y["q"]])
        return {"p": v[:2], "q": v[2:]}

    op = lx.FunctionLinearOperator(mv, in_struct)
    sol = DenseLU(throw=True).solve(op, {"p": b[:2], "q": b[2:]})
    flat = jnp.concatenate([sol.value["p"], sol.value["q"]])
    ref = _solve(a, b).value
    assert_array_roundoff(flat, ref, n_ops=_lu_ops(4), dtype="float64", label="dense.pytree")


def test_singular_throw_false_reports_unconverged():
    """throw=False on a singular matrix returns converged False instead of raising."""
    a = jnp.array([[1.0, 2.0], [2.0, 4.0]])
    sol = _solve(a, jnp.array([1.0, 1.0]), throw=False)
    assert not bool(sol.converged)


def test_singular_throw_true_raises():
    """throw=True on a singular matrix raises through eqx.error_if (lineax behavior)."""
    a = jnp.array([[1.0, 2.0], [2.0, 4.0]])
    with pytest.raises(Exception, match="singular"):
        _solve(a, jnp.array([1.0, 1.0]), throw=True)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_preserved_and_jit_equals_eager(dtype):
    """float32 stays float32 and float64 stays float64; jit and eager agree at round-off."""
    a, b = _helmholtz(N_HELM, dtype), _rhs(N_HELM, dtype)
    eager = _solve(a, b)
    jitted = jax.jit(lambda a_, b_: _solve(a_, b_).value)(a, b)
    assert eager.value.dtype == dtype
    assert eager.residual_norm.dtype == dtype
    assert jitted.dtype == dtype
    name = "float32" if dtype == jnp.float32 else "float64"
    assert_array_roundoff(jitted, eager.value, n_ops=_lu_ops(N_HELM), dtype=name, label=f"dense.jit:{name}")


def test_vmap_over_rhs():
    """Batching with vmap over a batch of right-hand sides equals the stacked per-rhs solves at round-off."""
    a = _helmholtz(N_HELM, jnp.float64)
    bs = jnp.stack([_rhs(N_HELM, jnp.float64), 2.0 * _rhs(N_HELM, jnp.float64) + 1.0, -_rhs(N_HELM, jnp.float64)])
    out = jax.vmap(lambda b: _solve(a, b).value)(bs)
    assert out.shape == (3, N_HELM)
    ref = jnp.stack([_solve(a, b).value for b in bs])
    assert_array_roundoff(out, ref, n_ops=_lu_ops(N_HELM), dtype="float64", label="dense.vmap")


def test_vmap_over_matrices():
    """Batching with vmap over a batch of matrices (parameter sweep in s) equals the loop at round-off."""
    ss = jnp.array([1.0, 3.0, 7.0])
    b = _rhs(N_HELM, jnp.float64)
    base = _helmholtz(N_HELM, jnp.float64) - S_HELM * jnp.eye(N_HELM)
    out = jax.vmap(lambda s: _solve(base + s * jnp.eye(N_HELM), b).value)(ss)
    ref = jnp.stack([_solve(base + s * jnp.eye(N_HELM), b).value for s in ss])
    assert_array_roundoff(out, ref, n_ops=_lu_ops(N_HELM), dtype="float64", label="dense.vmap_matrix")


def test_no_retrace():
    """Repeated jitted solves with equal shapes trace once (eqx.debug.assert_max_traces)."""
    a, b = _helmholtz(N_HELM, jnp.float64), _rhs(N_HELM, jnp.float64)

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(a_, b_):
        return _solve(a_, b_).value

    f = jax.jit(run)
    for k in range(3):
        f(a + k * jnp.eye(N_HELM), b)


def _loss(theta, throw=True):
    """J = sum x^2 with A = Helmholtz(s) and rhs (1 + beta) b (the P02-C11 DenseLU case)."""
    s, beta = theta
    base = _helmholtz(N_HELM, jnp.float64) - S_HELM * jnp.eye(N_HELM)
    a = base + s * jnp.eye(N_HELM)
    x = _solve(a, (1.0 + beta) * _rhs(N_HELM, jnp.float64), throw=throw).value
    return jnp.sum(x**2)


def test_check_grads_wrt_rhs_and_matrix():
    """Forward and reverse derivatives w.r.t. the rhs and the matrix pass check_grads to order 1 (float64)."""
    a, b = _helmholtz(4, jnp.float64), _rhs(4, jnp.float64)
    check_grads(lambda a_, b_: _solve(a_, b_).value, (a, b), order=1, modes=["fwd", "rev"])


def test_adjoint_matches_analytic():
    """d/db sum x^2 = 2 A^{-T} x (adjoint of x = A^{-1} b) to round-off; A symmetric so A^{-T} = A^{-1}."""
    a, b = _helmholtz(N_HELM, jnp.float64), _rhs(N_HELM, jnp.float64)
    g = jax.grad(lambda b_: jnp.sum(_solve(a, b_).value ** 2))(b)
    x = np.linalg.solve(np.asarray(a), np.asarray(b))
    ref = 2.0 * np.linalg.solve(np.asarray(a).T, x)
    # n_ops: LU solve of the transpose system plus the forward solve it consumes
    assert_array_roundoff(g, ref, n_ops=2 * _lu_ops(N_HELM), dtype="float64", label="dense.adjoint")


def test_taylor_slopes_helmholtz():
    """Taylor test of J(s, beta): zeroth-order remainder slope 1, first-order slope 2 (implicit gradient)."""
    theta = jnp.array([S_HELM, 0.25])
    d = jax.random.normal(jax.random.key(2), (2,))
    j0, g = jax.value_and_grad(_loss)(theta)
    hs = [1e-2 / 2**k for k in range(5)]
    r0 = [abs(float(_loss(theta + h * d)) - float(j0)) for h in hs]
    r1 = [abs(float(_loss(theta + h * d)) - float(j0) - h * float(jnp.dot(g, d))) for h in hs]
    assert_taylor_slopes(hs, r0, r1, scale=abs(float(j0)), label="dense.taylor")


def test_backward_uses_linear_solve_not_loop():
    """Backward pass carries linear_solve primitives (implicit differentiation) and no scan (design 4.2, 8)."""
    jaxpr = str(jax.make_jaxpr(jax.grad(_loss))(jnp.array([S_HELM, 0.25])))
    assert "linear_solve" in jaxpr
    assert "scan" not in jaxpr
