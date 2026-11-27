"""Unit tests for cfdlab.verification.mms (SymPy to jax.numpy codegen and dense affine solve)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from jax.test_util import check_grads

from cfdlab.testing.tolerances import C_ROUNDOFF, assert_array_roundoff, assert_roundoff
from cfdlab.verification.mms import lambdify_jax, manufactured_source, solve_affine_dense

pytestmark = pytest.mark.unit

X, Y = sp.symbols("x y")
U2D = sp.sin(2 * sp.pi * X + sp.Rational(3, 10)) * sp.exp(sp.sin(2 * Y)) + sp.cos(3 * Y)


def _pts(dtype, n=7):
    rng = np.random.default_rng(3)
    return jnp.asarray(rng.uniform(0.05, 0.95, size=(n, 2)), dtype=dtype)


def _chain_ops(expr):
    """Floating-point operations on the critical path of the expression tree (sequential fold of Add/Mul).

    Each Add or Mul with k arguments contributes k - 1 operations after its slowest argument; every other
    node (sin, exp, Pow, ...) contributes one. This is the length of the longest dependency chain, which is
    what the gamma_k relative-error bound of Higham 2002 (Lemma 3.1, doi:10.1137/1.9780898718027) counts;
    it is at most sp.count_ops(expr).
    """
    if not expr.args:
        return 0
    deeper = max(_chain_ops(a) for a in expr.args)
    return deeper + (len(expr.args) - 1 if isinstance(expr, (sp.Add, sp.Mul)) else 1)


def _lu_ops(n):
    """Operation count of an n x n dense LU solve: gamma_{3n} (Higham 2002 Thm 9.4); n = 1 is one division."""
    return 1 if n == 1 else 3 * n


def _sympy_values(expr, pts):
    return np.array([float(sp.N(expr.subs({X: float(p[0]), Y: float(p[1])}), 30)) for p in np.asarray(pts)])


def _advdiff(u):
    """Steady a . grad u - nu Laplacian u with a = (1, 1/2), nu = 1/10 (the P01-C09 operator)."""
    return (
        sp.diff(u, X) + sp.Rational(1, 2) * sp.diff(u, Y) - sp.Rational(1, 10) * (sp.diff(u, X, 2) + sp.diff(u, Y, 2))
    )


def test_lambdify_hand_value():
    """Evaluate x^2 + 3 y at (2, 5): 4 + 15 = 19 (exact in binary floating point)."""
    f = lambdify_jax(X**2 + 3 * Y, (X, Y))
    out = f(jnp.array([[2.0, 5.0]]))
    assert out.shape == (1,)
    assert float(out[0]) == 19.0


def test_lambdify_matches_sympy_evaluation():
    """Lambdified jnp code equals sp.N evaluation (30 digits) to round-off on a transcendental expression."""
    pts = _pts(jnp.float64)
    out = lambdify_jax(U2D, (X, Y))(pts)
    # n_ops: critical-path ops of U2D, _chain_ops = 6 (count_ops is 12); the sin, exp and cos terms run in parallel
    assert_array_roundoff(
        out, _sympy_values(U2D, pts), n_ops=_chain_ops(U2D), dtype="float64", label="lambdify_vs_sympy"
    )


@pytest.mark.parametrize("shape", [(7,), (3, 4), (2, 3, 4)])
def test_lambdify_shapes_and_vmap(shape):
    """Output shape is x.shape[:-1]; vmap over a leading batch agrees with the batched call."""
    f = lambdify_jax(U2D, (X, Y))
    x = jnp.asarray(np.random.default_rng(0).uniform(size=(*shape, 2)))
    out = f(x)
    assert out.shape == shape
    batched = jax.vmap(f)(jnp.stack([x, x]))
    assert batched.shape == (2, *shape)
    assert jnp.array_equal(batched[0], out)


def test_lambdify_constant_expression_broadcasts():
    """A symbol-free expression still returns an array of shape x.shape[:-1] in the input dtype."""
    for expr, val in ((sp.Integer(3), 3.0), (sp.Rational(1, 2), 0.5)):
        out = lambdify_jax(expr, (X, Y))(jnp.ones((4, 2), dtype=jnp.float32))
        assert out.shape == (4,)
        assert out.dtype == jnp.float32
        assert float(out[0]) == val


def test_lambdify_one_dimension():
    """A single symbol reads column 0 of a (n, 1) array: d/dx sin(x) = cos(x)."""
    f = lambdify_jax(sp.diff(sp.sin(X), X), (X,))
    x = jnp.linspace(0.0, 1.0, 5)[:, None]
    # n_ops: the expression cos(x) is one library call (_chain_ops = 1); jnp.cos is the same call
    assert_array_roundoff(f(x), jnp.cos(x[:, 0]), n_ops=1, dtype="float64", label="lambdify_1d")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_lambdify_dtype_preserved_and_jit_equals_eager(dtype):
    """float32 input stays float32 and float64 stays float64; jit equals eager to round-off."""
    f = lambdify_jax(U2D, (X, Y))
    pts = _pts(dtype)
    eager = f(pts)
    jitted = jax.jit(f)(pts)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    # n_ops: jit and eager each within gamma_k of exact, k = _chain_ops(U2D) = 6; the factor 2 is covered by C = 10
    assert_array_roundoff(
        jitted, eager, n_ops=_chain_ops(U2D), dtype=dtype, label=f"lambdify_jit_{jnp.dtype(dtype).name}"
    )


def test_lambdify_float32_accuracy():
    """float32 evaluation is within gamma_n of the 30-digit SymPy value (Higham 2002, Thm 3.1 style bound)."""
    pts = _pts(jnp.float32)
    out = lambdify_jax(U2D, (X, Y))(pts)
    ref = _sympy_values(U2D, pts.astype(jnp.float64))
    # n_ops: gamma_k with k = _chain_ops(U2D) = 6 (count_ops 12); float32 pi and sin(arg) rounding sit inside C = 10
    assert_array_roundoff(out, ref, n_ops=_chain_ops(U2D), dtype="float32", label="lambdify_f32")


def test_lambdify_invalid_config_raises():
    """Mismatched symbol count, duplicate symbols and free symbols not in `symbols` raise ValueError."""
    f = lambdify_jax(X + Y, (X, Y))
    with pytest.raises(ValueError, match="symbols"):
        f(jnp.ones((4, 3)))
    with pytest.raises(ValueError, match="duplicate"):
        lambdify_jax(X, (X, X))
    with pytest.raises(ValueError, match="free symbols"):
        lambdify_jax(X + Y, (X,))
    with pytest.raises(ValueError, match="at least one"):
        lambdify_jax(sp.Integer(1), ())


def test_lambdify_check_grads():
    """check_grads (orders 1 and 2, fwd and rev) on the lambdified manufactured solution."""
    f = lambdify_jax(U2D, (X, Y))
    check_grads(lambda p: f(jnp.asarray(p)), (_pts(jnp.float64, 3),), order=2, modes=["fwd", "rev"])


def test_lambdify_gradient_matches_symbolic():
    """jax.grad of the lambdified u equals the lambdified symbolic gradient (chain rule, exact derivative)."""
    pts = _pts(jnp.float64)
    f = lambdify_jax(U2D, (X, Y))
    gx = lambdify_jax(sp.diff(U2D, X), (X, Y))(pts)
    gy = lambdify_jax(sp.diff(U2D, Y), (X, Y))(pts)
    ad = jax.vmap(jax.grad(f))(pts)
    # n_ops: AD and symbolic chains both follow the derivative expression: 2 * max(_chain_ops(dU/dx) = 7, (dU/dy) = 8)
    n_ops = 2 * max(_chain_ops(sp.diff(U2D, X)), _chain_ops(sp.diff(U2D, Y)))
    assert_array_roundoff(ad, jnp.stack([gx, gy], axis=-1), n_ops=n_ops, dtype="float64", label="grad_vs_symbolic")


def test_lambdify_no_retracing():
    """Repeated jitted calls with the same shape trace once."""
    f = lambdify_jax(U2D, (X, Y))

    @eqx.debug.assert_max_traces(max_traces=1)
    def g(p):
        return f(p)

    jg = jax.jit(g)
    pts = _pts(jnp.float64)
    jg(pts)
    jg(pts + 0.01)


def test_manufactured_source_hand_value():
    """Laplace operator on u = x^2 y gives f = 2 y; at y = 3 the source is 6 (exact)."""
    f = manufactured_source(X**2 * Y, lambda u: sp.diff(u, X, 2) + sp.diff(u, Y, 2), (X, Y))
    assert float(f(jnp.array([[0.7, 3.0]]))[0]) == 6.0


def test_manufactured_source_matches_sympy_advection_diffusion():
    """Source of the P01-C09 operator on the P01-C09 solution equals sp.N evaluation at 10 points."""
    pts = _pts(jnp.float64, 10)
    f = manufactured_source(U2D, _advdiff, (X, Y))
    ref = _sympy_values(_advdiff(U2D), pts)
    out = f(pts)
    assert out.shape == (10,)
    # n_ops: critical path of the symbolic source, _chain_ops = 13 (count_ops is 79 but the terms evaluate in parallel)
    assert_array_roundoff(out, ref, n_ops=_chain_ops(_advdiff(U2D)), dtype="float64", label="source_vs_sympy")


def test_manufactured_source_residual_vanishes():
    """Method of manufactured solutions: operator(u) - f vanishes when operator is applied by AD (jax.hessian)."""
    u = lambdify_jax(U2D, (X, Y))
    f = manufactured_source(U2D, _advdiff, (X, Y))
    pts = _pts(jnp.float64)

    def op(p):
        g = jax.grad(u)(p)
        h = jax.hessian(u)(p)
        return g[0] + 0.5 * g[1] - 0.1 * (h[0, 0] + h[1, 1])

    ad_source = jax.vmap(op)(pts)
    assert_roundoff(
        float(jnp.max(jnp.abs(ad_source - f(pts)))),
        scale=float(jnp.max(jnp.abs(ad_source))),
        n_ops=2 * _chain_ops(_advdiff(U2D)),  # n_ops: AD chain follows the symbolic source chain (13) twice over
        dtype="float64",
        label="mms_residual_ad_vs_symbolic",
    )


def test_manufactured_source_float32_and_jit():
    """float32 stays float32 through the source and jit equals eager."""
    f = manufactured_source(U2D, _advdiff, (X, Y))
    pts = _pts(jnp.float32)
    assert f(pts).dtype == jnp.float32
    # n_ops: jit and eager each within gamma_13 of exact (_chain_ops of the source = 13): 2 * 13
    assert_array_roundoff(
        jax.jit(f)(pts), f(pts), n_ops=2 * _chain_ops(_advdiff(U2D)), dtype="float32", label="source_jit_f32"
    )


def test_manufactured_source_invalid_config_raises():
    """An operator that returns a non-SymPy object, or leaves unknown symbols, raises ValueError."""
    z = sp.Symbol("z")
    with pytest.raises(ValueError, match="sympy"):
        manufactured_source(X, lambda u: 1.0, (X,))  # pyright: ignore[reportArgumentType]  # why: invalid return is the case under test
    with pytest.raises(ValueError, match="free symbols"):
        manufactured_source(X, lambda u: u * z, (X,))


def test_manufactured_source_check_grads():
    """check_grads on the source function (first order, fwd and rev)."""
    f = manufactured_source(U2D, _advdiff, (X, Y))
    check_grads(lambda p: f(jnp.asarray(p)), (_pts(jnp.float64, 3),), order=1, modes=["fwd", "rev"])


def _affine_problem(n, dtype, seed=0):
    rng = np.random.default_rng(seed)
    a = jnp.asarray(rng.standard_normal((n, n)) + n * np.eye(n), dtype=dtype)
    b = jnp.asarray(rng.standard_normal(n), dtype=dtype)
    return a, b


def test_solve_affine_hand_value():
    """R(u) = (2 u0 + u1 - 4, u0 + 3 u1 - 7) has root (1, 2) (Cramer rule, det 5)."""

    def res(u):
        return jnp.stack([2.0 * u[0] + u[1] - 4.0, u[0] + 3.0 * u[1] - 7.0])

    u, rmax = solve_affine_dense(res, 2, jnp.float64)
    # n_ops: LU forward error gamma_{3n} (Higham 2002 Thm 9.4), n = 2 gives 6; scale max|x| = 2 (Skeel cond 1.9 < C)
    assert_array_roundoff(u, jnp.array([1.0, 2.0]), n_ops=_lu_ops(2), dtype="float64", label="affine_hand_u")
    # n_ops: residual |r| <= gamma_{3n} |L||U||x| ~ gamma_{3n} |A||x| (Thm 9.4), n = 2 gives 6; scale max(|A||x|) = 7
    assert_roundoff(float(rmax), scale=7.0, n_ops=_lu_ops(2), dtype="float64", label="affine_hand_residual")


@pytest.mark.parametrize("n", [1, 5, 40])
def test_solve_affine_matches_numpy_and_residual_reported(n):
    """The LU solve of A u = b matches numpy.linalg.solve; the reported residual is max |A u - b| at the solution."""
    a, b = _affine_problem(n, jnp.float64)
    u, rmax = solve_affine_dense(lambda v: a @ v - b, n, jnp.float64)
    ref = np.linalg.solve(np.asarray(a), np.asarray(b))
    assert u.shape == (n,)
    assert rmax.shape == ()
    a_np = np.asarray(a)
    skeel = float(np.max(np.abs(np.linalg.inv(a_np)) @ (np.abs(a_np) @ np.abs(ref))) / np.max(np.abs(ref)))
    assert 2.0 * skeel <= C_ROUNDOFF  # both solves (ours and LAPACK) carry gamma_3n * cond_Skeel(A, x), inside C
    # n_ops: forward error <= gamma_{3n} cond_Skeel(A, x) max|x| (Thm 9.4, |dx| <= |A^-1||dA||x|), 3n
    assert_roundoff(
        float(jnp.max(jnp.abs(u - ref))),
        scale=float(np.max(np.abs(ref))),
        n_ops=_lu_ops(n),
        dtype="float64",
        label=f"affine_vs_numpy_{n}",
    )
    direct = float(jnp.max(jnp.abs(a @ u - b)))
    ax = float(np.max(np.abs(a_np) @ np.abs(np.asarray(u))))
    # n_ops: same dot products in two orders, each within gamma_n |A||u| (Higham eq. 3.5); the factor 2 sits inside C
    assert_roundoff(abs(float(rmax) - direct), scale=ax, n_ops=n, dtype="float64", label="rmax_report")
    # n_ops: residual |r| <= gamma_{3n} |L||U||x| ~ gamma_{3n} |A||x| (Thm 9.4), scale max(|A||x|) (P01-C04)
    assert_roundoff(float(rmax), scale=ax, n_ops=_lu_ops(n), dtype="float64", label="affine_resid")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_solve_affine_dtype_and_jit(dtype):
    """Output dtype equals the requested dtype; jit equals eager."""
    a, b = _affine_problem(6, dtype)

    def res(v):
        return a @ v - b

    u, rmax = solve_affine_dense(res, 6, dtype)
    uj, _ = jax.jit(lambda: solve_affine_dense(res, 6, dtype))()
    assert u.dtype == dtype
    assert rmax.dtype == dtype
    # n_ops: same LU compiled two ways, each within gamma_{3n} (Thm 9.4), n = 6 gives 18; factor 2 and cond inside C
    assert_array_roundoff(uj, u, n_ops=_lu_ops(6), dtype=dtype, label=f"affine_jit_{jnp.dtype(dtype).name}")


def test_solve_affine_vmap_over_rhs():
    """Vmap over a right-hand side batch agrees with solving each system separately."""
    a, _ = _affine_problem(5, jnp.float64)
    bs = jnp.asarray(np.random.default_rng(9).standard_normal((3, 5)))
    batched = jax.vmap(lambda b: solve_affine_dense(lambda v: a @ v - b, 5, jnp.float64)[0])(bs)
    assert batched.shape == (3, 5)
    for i in range(3):
        single, _ = solve_affine_dense(lambda v, i=i: a @ v - bs[i], 5, jnp.float64)
        # n_ops: batched and single LU each within gamma_{3n} (Thm 9.4), n = 5 gives 15; factor 2 and cond inside C
        assert_array_roundoff(batched[i], single, n_ops=_lu_ops(5), dtype="float64", label="affine_vmap")


def test_solve_affine_invalid_config_raises():
    """A size n < 1, a non-floating dtype and a residual of the wrong shape raise ValueError."""
    with pytest.raises(ValueError, match="n must be"):
        solve_affine_dense(lambda v: v, 0, jnp.float64)
    with pytest.raises(ValueError, match="floating"):
        solve_affine_dense(lambda v: v, 3, jnp.int32)
    with pytest.raises(ValueError, match="shape"):
        solve_affine_dense(lambda v: v[:2], 3, jnp.float64)


def test_solve_affine_check_grads():
    """check_grads through the solve with respect to the right-hand side (u = A^{-1} b is linear in b)."""
    a, b = _affine_problem(4, jnp.float64)
    check_grads(
        lambda rhs: solve_affine_dense(lambda v: a @ v - jnp.asarray(rhs), 4, jnp.float64)[0],
        (b,),
        order=2,
        modes=["fwd", "rev"],
    )


def test_solve_affine_no_retracing():
    """Repeated jitted solves with the same shapes trace once."""
    a, b = _affine_problem(4, jnp.float64)

    @eqx.debug.assert_max_traces(max_traces=1)
    def solve(rhs):
        return solve_affine_dense(lambda v: a @ v - rhs, 4, jnp.float64)[0]

    js = jax.jit(solve)
    js(b)
    js(2.0 * b)


def test_solve_affine_recovers_manufactured_poisson():
    """1D Poisson -u'' = f, u = sin(pi x): sin is a discrete eigenvector, u_h = (pi^2 / lambda_h) sin(pi x)."""
    n = 15
    h = 1.0 / (n + 1)
    x = jnp.arange(1, n + 1) * h
    f = manufactured_source(sp.sin(sp.pi * X), lambda u: -sp.diff(u, X, 2), (X,))(x[:, None])

    def res(v):
        vp = jnp.concatenate([jnp.zeros(1, v.dtype), v, jnp.zeros(1, v.dtype)])
        return -(vp[:-2] - 2 * vp[1:-1] + vp[2:]) / h**2 - f

    u, rmax = solve_affine_dense(res, n, jnp.float64)
    lam_h = (2.0 - 2.0 * np.cos(np.pi * h)) / h**2  # eigenvalue of the 3-point stencil on sin(pi x)
    exact = jnp.pi**2 / lam_h * jnp.sin(jnp.pi * x)
    # n_ops: n*n = 225 retained, EMPIRICAL: the Thm 9.4 worst case gamma_{3n} cond_Skeel(A,x) (cond ~ 104) is looser
    assert_array_roundoff(u, exact, n_ops=n * n, dtype="float64", label="poisson_discrete_eigenvector")
    err = float(jnp.max(jnp.abs(u - jnp.sin(jnp.pi * x))))
    assert err > 1e3 * float(jnp.finfo(jnp.float64).eps)  # the discretization error is visible, not round-off
    # n_ops: n*n = 225 retained, EMPIRICAL: Thm 9.4 gives gamma_{3n} max|A||u| ~ 5e-12 (|A||u| ~ 4/h^2 >> |f|), looser
    assert_roundoff(float(rmax), scale=float(jnp.max(jnp.abs(f))), n_ops=n * n, dtype="float64", label="poisson_resid")
