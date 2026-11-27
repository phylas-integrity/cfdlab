"""Unit tests of cfdlab.linalg.precond (contract phase-02 sections 2.2, 4.4, 10, 14 row 14).

Laws checked: a weighted Jacobi sweep is ``u + w D^{-1} (f - A u)`` and a red-black Gauss-Seidel sweep
is the matrix splitting ``u + (D + L)^{-1} (f - A u)`` in red-black ordering, since a 5-point stencil
couples only opposite colors (Saad 2003, sections 4.1 and 12.4; Briggs, Henson and McCormick 2000,
chapter 2); the symmetric red-black sweep from zero is the SSOR(1) preconditioner
``M = (D + L) D^{-1} (D + U)``, symmetric positive definite when ``A`` is (Saad 2003, section 10.2);
the exact solution is a fixed point of every sweep; preconditioned conjugate gradients
(Hestenes and Stiefel 1952) reach the requested residual in fewer iterations than unpreconditioned CG.
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.grids.uniform import UniformGrid
from cfdlab.linalg.krylov import CG, GMRES, BiCGStab
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.linalg.precond import (
    JacobiPreconditioner,
    SymmetricGaussSeidelPreconditioner,
    red_black_gauss_seidel,
    weighted_jacobi,
)
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

REQUESTED_RTOL = 1.0e-10
REQUESTED_ATOL = 0.0
RTOL_FP32 = 1.0e-4
WEIGHT_HALF = 0.5
WEIGHT_TWO_THIRDS = 2.0 / 3.0
WEIGHT_ZERO = 0.0
WEIGHT_ABOVE_ONE = 1.5
D, N, P = "dirichlet", "neumann", "periodic"
KIND_SETS = {
    "dd": ((D, D), (D, D)),
    "nn_sigma": ((N, N), (N, N)),
    "mixed": ((D, N), (P, P)),
}
SIGMA = {"dd": 0.0, "nn_sigma": 0.7, "mixed": 0.3}


def _grid(shape, upper=None):
    upper = tuple(1.0 for _ in shape) if upper is None else upper
    return UniformGrid(shape=shape, lower=tuple(0.0 for _ in shape), upper=upper, halo=1)


def _problem(key="dd", n=8):
    return PoissonProblem(grid=_grid((n, n)), kinds=KIND_SETS[key], sigma=SIGMA[key])


def _problem_1d():
    """Dirichlet -u'' on 4 cells of width 1: diagonal (3, 2, 2, 3), off-diagonals -1."""
    return PoissonProblem(grid=_grid((4,), upper=(4.0,)), kinds=((D, D),), sigma=0.0)


def _rand(shape, seed=0, dtype=jnp.float64):
    return jax.random.normal(jax.random.key(seed), shape, dtype)


def _dense(problem):
    """Materialize the matrix of ``problem.apply`` in lexicographic ordering (jacfwd of a linear map)."""
    shape = problem.grid.shape
    size = int(np.prod(shape))
    return np.asarray(jax.jacfwd(lambda v: problem.apply(v.reshape(shape)).reshape(size))(jnp.zeros(size)))


def _materialize(fn, shape):
    size = int(np.prod(shape))
    return np.asarray(jax.jacfwd(lambda v: fn(v.reshape(shape)).reshape(size))(jnp.zeros(size)))


def _red_black_permutation(shape):
    """Return the indices of the red cells (sum of indices even) followed by the black cells (lexicographic each)."""
    parity = np.indices(shape).sum(axis=0).reshape(-1) % 2
    return np.concatenate([np.flatnonzero(parity == 0), np.flatnonzero(parity == 1)])


def _splitting(problem):
    """Return (A, D + L, D + U, D) of ``problem`` permuted to red-black ordering, plus the permutation."""
    perm = _red_black_permutation(problem.grid.shape)
    a = _dense(problem)[np.ix_(perm, perm)]
    lower = np.tril(a)
    upper = np.triu(a)
    return a, lower, upper, np.diag(np.diag(a)), perm


def _dense_sweeps_columns(problem, u, f, steps):
    """Apply the dense splitting steps ("fwd": (D + L), "bwd": (D + U)) in red-black ordering.

    ``u`` and ``f`` are (cells, k) arrays of k lexicographic columns; returns the (cells, k) result.
    """
    a, lower, upper, _, perm = _splitting(problem)
    x, b = np.asarray(u)[perm], np.asarray(f)[perm]
    for step in steps:
        m = lower if step == "fwd" else upper
        x = x + np.linalg.solve(m, b - a @ x)
    out = np.empty_like(x)
    out[perm] = x
    return out


def _dense_sweeps(problem, u, f, steps):
    """Single-field version of ``_dense_sweeps_columns`` on arrays of shape ``grid.shape``."""
    cols = _dense_sweeps_columns(problem, np.asarray(u).reshape(-1, 1), np.asarray(f).reshape(-1, 1), steps)
    return cols.reshape(problem.grid.shape)


# --------------------------------------------------------------------------------------------
# static validation (contract section 2.2)
# --------------------------------------------------------------------------------------------


def _z():
    return jnp.zeros((8, 8))


INVALID = {
    "rbgs_sweeps": (lambda: red_black_gauss_seidel(_problem(), _z(), _z(), -1, False), "sweeps"),
    "jacobi_sweeps": (lambda: weighted_jacobi(_problem(), _z(), _z(), -1, WEIGHT_HALF), "sweeps"),
    "jacobi_weight_zero": (lambda: weighted_jacobi(_problem(), _z(), _z(), 1, WEIGHT_ZERO), "weight"),
    "jacobi_weight_above_one": (lambda: weighted_jacobi(_problem(), _z(), _z(), 1, WEIGHT_ABOVE_ONE), "weight"),
    "sgs_sweeps": (lambda: SymmetricGaussSeidelPreconditioner(problem=_problem(), sweeps=0), "sweeps"),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Each ValueError rule of contract section 2.2 raises with a message naming the offending argument."""
    make, match = INVALID[rule]
    with pytest.raises(ValueError, match=match):
        make()


def test_zero_sweeps_is_identity():
    """``sweeps = 0`` is allowed for both smoothers (multigrid V(nu, 0) cycles) and returns ``u`` unchanged."""
    p = _problem()
    u, f = _rand((8, 8), 1), _rand((8, 8), 2)
    assert bool(jnp.array_equal(red_black_gauss_seidel(p, u, f, 0, False), u))
    assert bool(jnp.array_equal(weighted_jacobi(p, u, f, 0, 1.0), u))


# --------------------------------------------------------------------------------------------
# hand values
# --------------------------------------------------------------------------------------------


def test_weighted_jacobi_hand_value():
    """One weighted Jacobi sweep from zero: ``u_1 = w f / D`` with D = (3, 2, 2, 3) (Saad 2003, section 4.1)."""
    f = jnp.array([1.0, 2.0, 3.0, 4.0])
    out = weighted_jacobi(_problem_1d(), jnp.zeros(4), f, 1, WEIGHT_HALF)
    expected = np.array([1.0 / 6.0, 1.0 / 2.0, 3.0 / 4.0, 2.0 / 3.0])
    assert_array_roundoff(out, expected, n_ops=4, dtype="float64", label="precond.jacobi.hand")


def test_red_black_gauss_seidel_hand_value():
    """One red-black sweep from zero on D = (3, 2, 2, 3): red cells 0, 2 first, then black 1, 3 (and reversed).

    Gauss-Seidel point update ``u_i = (f_i + u_{i-1} + u_{i+1}) / D_i`` with f = (3, 2, 4, 3): forward gives
    (1, 5/2, 2, 5/3), reverse (black first) gives (4/3, 1, 3, 1).
    """
    p, f, u0 = _problem_1d(), jnp.array([3.0, 2.0, 4.0, 3.0]), jnp.zeros(4)
    fwd = red_black_gauss_seidel(p, u0, f, 1, False)
    rev = red_black_gauss_seidel(p, u0, f, 1, True)
    assert_array_roundoff(fwd, np.array([1.0, 2.5, 2.0, 5.0 / 3.0]), n_ops=6, dtype="float64", label="rbgs.hand.fwd")
    assert_array_roundoff(rev, np.array([4.0 / 3.0, 1.0, 3.0, 1.0]), n_ops=6, dtype="float64", label="rbgs.hand.rev")


def test_jacobi_preconditioner_hand_value_and_tags():
    """``M^{-1} v = v / diagonal`` (Jacobi preconditioner, Saad 2003, section 10.2); tagged symmetric and PSD."""
    diag = jnp.array([[2.0, 4.0], [5.0, 8.0]])
    op = JacobiPreconditioner(diagonal=diag).operator(jnp.float64)
    v = jnp.array([[1.0, 1.0], [10.0, -2.0]])
    assert_array_roundoff(op.mv(v), np.array([[0.5, 0.25], [2.0, -0.25]]), n_ops=1, dtype="float64", label="jacobi.mv")
    assert lx.is_symmetric(op)
    assert lx.is_positive_semidefinite(op)
    assert op.in_structure() == jax.ShapeDtypeStruct((2, 2), jnp.float64)


def test_sgs_preconditioner_hand_value_1d():
    """1D SSOR(1) from zero on D = (3, 2, 2, 3), v = (3, 2, 4, 3) (Saad 2003, section 10.2).

    Forward red-black gives (1, 5/2, 2, 5/3); the reverse black update leaves the black cells unchanged (their
    residual is already zero), then red: u_0 = (3 + 5/2) / 3 = 11/6, u_2 = (4 + 5/2 + 5/3) / 2 = 49/12.
    """
    op = SymmetricGaussSeidelPreconditioner(problem=_problem_1d(), sweeps=1).operator(jnp.float64)
    out = op.mv(jnp.array([3.0, 2.0, 4.0, 3.0]))
    expected = np.array([11.0 / 6.0, 2.5, 49.0 / 12.0, 5.0 / 3.0])
    assert_array_roundoff(out, expected, n_ops=8, dtype="float64", label="precond.sgs.hand_1d")
    assert lx.is_symmetric(op)
    assert lx.is_positive_semidefinite(op)
    assert op.in_structure() == jax.ShapeDtypeStruct((4,), jnp.float64)


# --------------------------------------------------------------------------------------------
# matrix-splitting laws
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("key", list(KIND_SETS))
def test_rbgs_equals_dense_gauss_seidel(key, reverse):
    """Two red-black sweeps equal ``u + (D + L)^{-1} (f - A u)`` twice (``D + U`` if reversed), red-black ordering.

    Law: Gauss-Seidel as the splitting ``A = (D + L) + U`` (Saad 2003, section 4.1); the 5-point stencil couples
    only opposite colors, so the simultaneous update of one color is the sequential one. Round-off: scale
    max |reference|, n_ops = 2 sweeps x 64 cells (longest dependent chain of the triangular solves) x 2.
    """
    p = _problem(key)
    u, f = _rand((8, 8), 3), _rand((8, 8), 4) * 50.0
    out = red_black_gauss_seidel(p, u, f, 2, reverse)
    ref = _dense_sweeps(p, u, f, ["bwd" if reverse else "fwd"] * 2)
    assert_array_roundoff(out, ref, n_ops=256, dtype="float64", label=f"precond.rbgs.dense[{key}][{reverse}]")


@pytest.mark.parametrize("key", list(KIND_SETS))
def test_weighted_jacobi_equals_dense(key):
    """Three sweeps equal ``u <- u + w D^{-1} (f - A u)`` with the dense matrix (Saad 2003, section 4.1).

    Round-off: scale max |reference|, n_ops = 3 sweeps x (64-term dense row + update) / 4 rounded to 48.
    """
    p = _problem(key)
    u, f = _rand((8, 8), 5), _rand((8, 8), 6) * 50.0
    a = _dense(p)
    dinv = 1.0 / np.diag(a)
    x, b = np.asarray(u).reshape(-1), np.asarray(f).reshape(-1)
    for _ in range(3):
        x = x + WEIGHT_TWO_THIRDS * dinv * (b - a @ x)
    out = weighted_jacobi(p, u, f, 3, WEIGHT_TWO_THIRDS)
    assert_array_roundoff(out, x.reshape(8, 8), n_ops=48, dtype="float64", label=f"precond.jacobi.dense[{key}]")


@pytest.mark.parametrize("sweeps", [1, 2])
@pytest.mark.parametrize("key", list(KIND_SETS))
def test_sgs_equals_ssor_matrix_form(key, sweeps):
    """The materialized preconditioner equals ``sweeps`` (D + L) steps then ``sweeps`` (D + U) steps from zero.

    For ``sweeps = 1`` this is ``M^{-1} = (D + U)^{-1} D (D + L)^{-1}``, the SSOR(1) preconditioner in red-black
    ordering (Saad 2003, section 10.2), checked against that closed form as well. Round-off: scale max |M^{-1}|,
    n_ops = 2 x sweeps x 64 cells x 4 (bounded by 512).
    """
    p = _problem(key)
    op = SymmetricGaussSeidelPreconditioner(problem=p, sweeps=sweeps).operator(jnp.float64)
    m = _materialize(op.mv, (8, 8))
    steps = ["fwd"] * sweeps + ["bwd"] * sweeps
    ref = _dense_sweeps_columns(p, np.zeros((64, 64)), np.eye(64), steps)
    assert_array_roundoff(m, ref, n_ops=512, dtype="float64", label=f"precond.sgs.matrix[{key}][{sweeps}]")
    if sweeps == 1:
        _, lower, upper, diag, perm = _splitting(p)
        closed = np.linalg.solve(upper, diag @ np.linalg.inv(lower))
        inv_perm = np.argsort(perm)
        closed = closed[np.ix_(inv_perm, inv_perm)]
        assert_array_roundoff(m, closed, n_ops=512, dtype="float64", label=f"precond.sgs.closed_form[{key}]")


@pytest.mark.parametrize("sweeps", [1, 2])
@pytest.mark.parametrize("key", list(KIND_SETS))
def test_rbsgs_symmetric_pd(key, sweeps):
    """Materialized ``M^{-1}`` at n = 8 is symmetric at round-off with positive eigenvalues (Saad 2003, 10.2).

    Symmetry follows from the palindromic product of A-self-adjoint color updates. Round-off: scale max |M^{-1}|,
    n_ops = 2 x sweeps x 2 colors x 8 (stencil and update chain) per entry.
    """
    op = SymmetricGaussSeidelPreconditioner(problem=_problem(key), sweeps=sweeps).operator(jnp.float64)
    m = _materialize(op.mv, (8, 8))
    assert_array_roundoff(m, m.T, n_ops=32 * sweeps, dtype="float64", label=f"precond.sgs.symmetry[{key}][{sweeps}]")
    lam = np.linalg.eigvalsh(0.5 * (m + m.T))
    assert float(lam.min()) > 0.0


def test_jacobi_preconditioner_symmetric_pd():
    """``v -> v / diag(A)`` with a positive diagonal is the SPD matrix ``D^{-1}`` (materialized at n = 8)."""
    p = _problem("mixed")
    op = JacobiPreconditioner(diagonal=p.diagonal()).operator(jnp.float64)
    m = _materialize(op.mv, (8, 8))
    ref = np.diag(1.0 / np.asarray(p.diagonal()).reshape(-1))
    assert_array_roundoff(m, ref, n_ops=1, dtype="float64", label="precond.jacobi.matrix")
    assert float(np.linalg.eigvalsh(m).min()) > 0.0


@pytest.mark.parametrize("key", list(KIND_SETS))
def test_exact_solution_is_fixed_point(key):
    """The solution of ``A u = f`` is a fixed point of both smoothers (consistency of a splitting, Saad 2003, 4.1).

    Round-off: scale ``max(apply_abs(u) + |f|) / D_min`` (residual round-off divided by the diagonal) plus
    the dense-solve error, n_ops = 6 per color update x 2 sweeps x 2 colors.
    """
    p = _problem(key)
    f = _rand((8, 8), 7)
    u = jnp.asarray(np.linalg.solve(_dense(p), np.asarray(f).reshape(-1)).reshape(8, 8))
    scale = float(jnp.max(p.apply_abs(u) + jnp.abs(f)) / jnp.min(p.diagonal()))
    for name, out in (
        ("rbgs", red_black_gauss_seidel(p, u, f, 2, False)),
        ("jacobi", weighted_jacobi(p, u, f, 2, WEIGHT_TWO_THIRDS)),
    ):
        defect = float(jnp.max(jnp.abs(out - u)))
        assert_roundoff(defect, scale=scale, n_ops=24, dtype="float64", label=f"precond.fixed_point[{key}][{name}]")


# --------------------------------------------------------------------------------------------
# preconditioner comparison with the Krylov wrappers (contract section 10, P02-C07 note)
# --------------------------------------------------------------------------------------------


def _dirichlet_poisson(n):
    """P02-C07 Poisson problem: (n, n) cells on [0, 1]^2, Dirichlet on all sides, sigma = 0."""
    return PoissonProblem(grid=_grid((n, n)), kinds=KIND_SETS["dd"], sigma=0.0)


def _make(name, **kw):
    cls = {"cg": CG, "gmres": GMRES, "bicgstab": BiCGStab}[name]
    if name == "gmres":
        kw.setdefault("restart", 50)
        kw.setdefault("stagnation_iters", 50)
    return cls(rtol=REQUESTED_RTOL, atol=REQUESTED_ATOL, **kw)


def _assert_requested_residual(apply, apply_abs, b, sol, label):
    """Assert the true residual meets ``|r_i| <= atol + rtol |b_i|`` up to the round-off of evaluating ``b - A x``.

    Defect ``max_i max(|r_i| - (atol + rtol |b_i|), 0)``; scale ``max_i ((|A||x|)_i + |b_i|)``; n_ops = 6
    (5-point stencil plus the subtraction), as in P02-C07.
    """
    x = sol.value
    r = np.asarray(b - apply(x))
    bb = np.abs(np.asarray(b))
    defect = float(np.max(np.maximum(np.abs(r) - (REQUESTED_ATOL + REQUESTED_RTOL * bb), 0.0)))
    scale = float(np.max(np.asarray(apply_abs(x)) + bb))
    assert_roundoff(defect, scale=scale, n_ops=6, dtype="float64", label=label)
    assert bool(sol.converged)


SOLVERS = ["cg", "gmres", "bicgstab"]


@pytest.mark.parametrize("n", [32, 64])
@pytest.mark.parametrize("name", SOLVERS)
@pytest.mark.slow
def test_rbsgs_preconditioner_reduces_krylov_steps(name, n):
    """RB-SGS (SSOR(1)) preconditioning reaches the requested residual in fewer Krylov steps than no preconditioner.

    Law: preconditioning by ``M ~ A`` clusters the spectrum of ``M^{-1} A`` (Saad 2003, sections 9.2 and 10.2);
    for the 5-point Poisson operator SSOR lowers the CG iteration count. Each solve also meets the P02-C07
    residual criterion (Hestenes and Stiefel 1952; Saad and Schultz 1986; van der Vorst 1992).
    """
    p = _dirichlet_poisson(n)
    op = p.operator(jnp.float64)
    b = jax.random.normal(jax.random.key(0), (n, n), jnp.float64)
    pre = SymmetricGaussSeidelPreconditioner(problem=p, sweeps=1).operator(jnp.float64)
    plain = _make(name).solve(op, b)
    precond = _make(name, preconditioner=pre).solve(op, b)
    _assert_requested_residual(p.apply, p.apply_abs, b, plain, f"precond.krylov.plain[{name}][{n}]")
    _assert_requested_residual(p.apply, p.apply_abs, b, precond, f"precond.krylov.rbsgs[{name}][{n}]")
    assert int(precond.num_steps) < int(plain.num_steps)


def test_jacobi_preconditioner_reduces_cg_steps_on_scaled_system():
    """Jacobi preconditioning removes a bad diagonal scaling: CG on ``S A S`` with ``s`` spanning 3 decades.

    Law: Jacobi (diagonal) preconditioning of ``S A S`` gives ``M^{-1} (S A S)`` similar to ``D_A^{-1} A``, so the
    iteration count returns to that of the unscaled problem (Saad 2003, section 10.2;
    van der Sluis 1969, doi:10.1007/BF02165096).
    """
    n = 32
    p = _dirichlet_poisson(n)
    s = 10.0 ** (3.0 * jax.random.uniform(jax.random.key(1), (n, n), jnp.float64))

    def apply(u):
        return s * p.apply(s * u)

    def apply_abs(u):
        return s * p.apply_abs(s * u)

    tags = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
    op = lx.FunctionLinearOperator(apply, jax.ShapeDtypeStruct((n, n), jnp.float64), tags=tags)
    b = jax.random.normal(jax.random.key(0), (n, n), jnp.float64)
    pre = JacobiPreconditioner(diagonal=s * s * p.diagonal()).operator(jnp.float64)
    plain = _make("cg", throw=False, max_steps=20 * n * n).solve(op, b)
    precond = _make("cg", preconditioner=pre).solve(op, b)
    _assert_requested_residual(apply, apply_abs, b, precond, "precond.krylov.jacobi_scaled")
    assert int(precond.num_steps) < int(plain.num_steps)


@pytest.mark.slow
def test_sgs_preconditioned_cg_float32():
    """float32 operator, preconditioner and rhs: the preconditioned CG solution stays float32 and converges."""
    n = 16
    p = _dirichlet_poisson(n)
    b = jax.random.normal(jax.random.key(0), (n, n), jnp.float32)
    pre = SymmetricGaussSeidelPreconditioner(problem=p, sweeps=1).operator(jnp.float32)
    sol = CG(rtol=RTOL_FP32, atol=REQUESTED_ATOL, preconditioner=pre).solve(p.operator(jnp.float32), b)
    assert sol.value.dtype == jnp.float32
    assert bool(sol.converged)


def test_jacobi_preconditioned_cg_float32():
    """A float32 solve gets a float32 Jacobi preconditioner even from the float64 default diagonal (dtype honored).

    ``diagonal(dtype)`` and ``eigenvalues(dtype)`` return the requested dtype, ``operator(dtype)`` has float32 input
    and output structures, and the preconditioned CG solution stays float32 and converges (Saad 2003, section 10.2).
    """
    n = 16
    p = _dirichlet_poisson(n)
    assert p.diagonal(jnp.float32).dtype == jnp.float32
    assert p.eigenvalues(jnp.float32).dtype == jnp.float32
    pre = JacobiPreconditioner(diagonal=p.diagonal()).operator(jnp.float32)
    structure = jax.ShapeDtypeStruct((n, n), jnp.float32)
    assert pre.in_structure() == structure
    assert pre.out_structure() == structure
    b = jax.random.normal(jax.random.key(0), (n, n), jnp.float32)
    sol = CG(rtol=RTOL_FP32, atol=REQUESTED_ATOL, preconditioner=pre).solve(p.operator(jnp.float32), b)
    assert sol.value.dtype == jnp.float32
    assert bool(sol.converged)


# --------------------------------------------------------------------------------------------
# jit, vmap, dtype, AD, retracing
# --------------------------------------------------------------------------------------------


def _fns(dtype):
    """Each public map as a function of one array argument on (8, 8) data (mixed kinds, sigma = 0.3)."""
    p = _problem("mixed")
    f = _rand((8, 8), 11, dtype)
    diag = p.diagonal().astype(dtype)
    return {
        "rbgs": lambda u: red_black_gauss_seidel(p, u, f, 2, False),
        "rbgs_reverse": lambda u: red_black_gauss_seidel(p, u, f, 1, True),
        "jacobi": lambda u: weighted_jacobi(p, u, f, 2, WEIGHT_TWO_THIRDS),
        "jacobi_pre": lambda v: JacobiPreconditioner(diagonal=diag).operator(dtype).mv(v),
        "sgs_pre": lambda v: SymmetricGaussSeidelPreconditioner(problem=p, sweeps=2).operator(dtype).mv(v),
    }


FN_NAMES = ["rbgs", "rbgs_reverse", "jacobi", "jacobi_pre", "sgs_pre"]


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", FN_NAMES)
def test_jit_equals_eager_and_dtype_preserved(name, dtype):
    """Jit agrees with eager at round-off (scale max |out|, n_ops = 64); float32 stays float32, float64 float64."""
    fn = _fns(dtype)[name]
    u = _rand((8, 8), 12, dtype)
    eager = fn(u)
    jitted = jax.jit(fn)(u)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert eager.shape == (8, 8)
    assert_array_roundoff(jitted, eager, n_ops=64, dtype=np.dtype(dtype), label=f"precond.jit[{name}][{dtype}]")


def test_smoothers_rhs_dtype_follows_u():
    """A float32 iterate with float32 data stays float32 and the diagonal (float64) does not promote it."""
    p = _problem("dd")
    u, f = _rand((8, 8), 1, jnp.float32), _rand((8, 8), 2, jnp.float32)
    assert red_black_gauss_seidel(p, u, f, 1, False).dtype == jnp.float32
    assert weighted_jacobi(p, u, f, 1, WEIGHT_HALF).dtype == jnp.float32


@pytest.mark.parametrize("name", FN_NAMES)
def test_vmap_over_batch(name):
    """Vmap over a leading batch axis equals the per-sample loop at round-off (scale max |out|, n_ops = 64)."""
    fn = _fns(jnp.float64)[name]
    batch = _rand((3, 8, 8), 13)
    out = jax.vmap(fn)(batch)
    assert out.shape == batch.shape
    assert_array_roundoff(out, jnp.stack([fn(b) for b in batch]), n_ops=64, dtype="float64", label=f"vmap[{name}]")


def test_vmap_over_rhs_of_smoothers():
    """Vmap over the right-hand side ``f`` of both smoothers equals the per-sample loop (n_ops = 64)."""
    p = _problem("dd")
    u = _rand((8, 8), 14)
    fs = _rand((3, 8, 8), 15)
    for name, fn in (
        ("rbgs", lambda f: red_black_gauss_seidel(p, u, f, 2, True)),
        ("jacobi", lambda f: weighted_jacobi(p, u, f, 2, WEIGHT_HALF)),
    ):
        out = jax.vmap(fn)(fs)
        assert_array_roundoff(out, jnp.stack([fn(f) for f in fs]), n_ops=64, dtype="float64", label=f"vmap_f[{name}]")


def test_jacobi_preconditioner_traced_diagonal():
    """``JacobiPreconditioner`` accepts a traced diagonal (no construction check): jit over it matches ``v / d``."""
    diag = 1.0 + jnp.abs(_rand((8, 8), 16))
    v = _rand((8, 8), 17)

    def apply(d):
        return JacobiPreconditioner(diagonal=d).operator(jnp.float64).mv(v)

    assert_array_roundoff(jax.jit(apply)(diag), v / diag, n_ops=1, dtype="float64", label="jacobi.traced_diagonal")


@pytest.mark.parametrize("name", FN_NAMES)
def test_check_grads(name):
    """Every map is linear in its argument: forward and reverse derivatives pass check_grads at order 1 (float64)."""
    fn = _fns(jnp.float64)[name]
    check_grads(jax.jit(fn), (_rand((8, 8), 18),), order=1, modes=["fwd", "rev"])


GRAD_CASES = ["rbgs_rhs", "jacobi_rhs", "jacobi_pre_diagonal"]


@pytest.mark.parametrize("case", GRAD_CASES)
def test_check_grads_wrt_rhs_and_diagonal(case):
    """Derivatives w.r.t. ``f`` (smoothers) and the diagonal (``v / d``) pass check_grads at order 1 (float64)."""
    p = _problem("mixed")
    u, v = _rand((8, 8), 19), _rand((8, 8), 20)
    fns = {
        "rbgs_rhs": lambda f: red_black_gauss_seidel(p, u, f, 2, False),
        "jacobi_rhs": lambda f: weighted_jacobi(p, u, f, 2, WEIGHT_HALF),
        "jacobi_pre_diagonal": lambda d: JacobiPreconditioner(diagonal=d).operator(jnp.float64).mv(v),
    }
    x0 = 1.0 + jnp.abs(_rand((8, 8), 23)) if case == "jacobi_pre_diagonal" else _rand((8, 8), 21)
    check_grads(jax.jit(fns[case]), (x0,), order=1, modes=["fwd", "rev"])


@pytest.mark.parametrize("name", FN_NAMES)
def test_no_retrace(name):
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    fn = _fns(jnp.float64)[name]

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(u):
        return fn(u)

    jr = jax.jit(run)
    jr(jnp.zeros((8, 8)))
    jr(jnp.ones((8, 8)))


def test_dataclass_fields_and_static_sweeps():
    """``sweeps`` is static configuration and ``problem`` / ``diagonal`` are the declared fields (contract 4.4)."""
    p = _problem()
    sgs = SymmetricGaussSeidelPreconditioner(problem=p, sweeps=3)
    assert sgs.sweeps == 3
    assert sgs.problem is p
    meta = {f.name: f.metadata for f in dataclasses.fields(SymmetricGaussSeidelPreconditioner)}
    assert meta["sweeps"].get("static") is True
    assert not meta["problem"].get("static", False)
    jac = JacobiPreconditioner(diagonal=p.diagonal())
    assert jac.diagonal.shape == (8, 8)
