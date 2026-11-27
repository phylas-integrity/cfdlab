"""Unit tests of cfdlab.linalg.fft_poisson (P02-C09; contract phase-02 sections 4.6, 10, 14 row 16).

Laws checked: per axis the FFT (periodic), DST-II (Dirichlet, ``u_g = -u_0``), DCT-II (Neumann,
``u_g = u_0``) and DCT-IV / DST-IV (Neumann on one side, Dirichlet on the other) diagonalize the
order-2 cell-centered operator exactly, with the analytic eigenvalues of ``PoissonProblem``
(Schumann and Sweet 1988); the transforms are orthonormal (Strang 1999), so the solve is backward
stable and the residual is at round-off of the summed-term scale (Higham 2002, section 3.5); for the
singular pure-Neumann or periodic operator the compatibility condition (zero-mean right-hand side)
is enforced by projection, the solution is the zero-mean one, and the removed mean is returned.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractLinearSolver, LinearSolution
from cfdlab.grids.uniform import UniformGrid
from cfdlab.linalg.fft_poisson import (
    FFTPoissonSolver,
    _dct2,
    _dct4,
    _dst2,
    _dst4,
    _idct2,
    _idst2,
    fft_poisson_solve,
)
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

D, N, P = "dirichlet", "neumann", "periodic"
INCOMPATIBLE_MEAN = 0.3

# P02-C09 cases: (kinds per axis, sigma, shape).
CASES = {
    "DDxDD": (((D, D), (D, D)), 0.0, (32, 24)),
    "NDxDD": (((N, D), (D, D)), 0.0, (32, 24)),
    "PPxNN": (((P, P), (N, N)), 0.0, (32, 24)),
    "NNxNN": (((N, N), (N, N)), 0.0, (32, 24)),
    "PPxPP": (((P, P), (P, P)), 0.0, (16, 16)),
    "DNxNN_sigma3": (((D, N), (N, N)), 3.0, (32, 24)),
    "NNxNNxDD": (((N, N), (N, N), (D, D)), 0.0, (8, 6, 10)),
}
SINGULAR = ["NNxNN", "PPxNN", "PPxPP"]


def _problem(kinds, sigma, shape):
    grid = UniformGrid(shape=shape, lower=tuple(0.0 for _ in shape), upper=tuple(1.0 for _ in shape), halo=1)
    return PoissonProblem(grid=grid, kinds=kinds, sigma=sigma)


def _singular(kinds, sigma):
    return sigma == 0.0 and all(k != D for pair in kinds for k in pair)


def _rhs(kinds, sigma, shape, dtype=jnp.float64):
    """Return f = jax.random.normal(key(1), shape), projected to zero mean for singular cases (contract P02-C09)."""
    f = jax.random.normal(jax.random.key(1), shape, dtype)
    return f - jnp.mean(f) if _singular(kinds, sigma) else f


def _n_ops(shape):
    """Contract n_ops = 4 sum_d log2 n_d + 20, with log2 rounded up to an integer per axis (n_d = 24, 6, 10)."""
    return 4 * sum(math.ceil(math.log2(n)) for n in shape) + 20


# --------------------------------------------------------------------------------------------
# P02-C09 criterion tests
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", list(CASES))
def test_fft_solve_to_roundoff(case):
    """P02-C09: the transform solve of -Lap_h u + sigma u = f has residual at round-off (Schumann and Sweet 1988)."""
    kinds, sigma, shape = CASES[case]
    problem = _problem(kinds, sigma, shape)
    f = _rhs(kinds, sigma, shape)
    u, removed = fft_poisson_solve(problem, f)
    assert u.shape == shape
    assert u.dtype == jnp.float64
    residual = float(jnp.max(jnp.abs(problem.apply(u) - f)))
    scale = float(jnp.max(problem.apply_abs(u) + jnp.abs(f)))
    assert_roundoff(residual, scale=scale, n_ops=_n_ops(shape), dtype="float64", label=f"fft_poisson.{case}.residual")
    # f is already compatible, so the removed mean is the round-off mean of f (or exactly 0 if nonsingular).
    if _singular(kinds, sigma):
        assert_roundoff(
            float(removed),
            scale=float(jnp.max(jnp.abs(f))),
            n_ops=math.prod(shape),
            dtype="float64",
            label=f"fft_poisson.{case}.removed_mean",
        )
    else:
        assert float(removed) == 0.0


@pytest.mark.parametrize("case", SINGULAR)
def test_pure_neumann_zero_mean(case):
    """P02-C09: without Dirichlet sides and sigma = 0 the solution is the zero-mean one (null space = constants)."""
    kinds, sigma, shape = CASES[case]
    problem = _problem(kinds, sigma, shape)
    u, _ = fft_poisson_solve(problem, _rhs(kinds, sigma, shape))
    assert_roundoff(
        float(jnp.mean(u)),
        scale=float(jnp.mean(jnp.abs(u))),
        n_ops=math.prod(shape),
        dtype="float64",
        label=f"fft_poisson.{case}.mean_u",
    )


def test_pure_neumann_incompatible_rhs():
    """P02-C09: an incompatible rhs f + 0.3 is projected: removed mean 0.3, residual is the constant 0.3 (Fredholm)."""
    kinds, sigma, shape = CASES["NNxNN"]
    problem = _problem(kinds, sigma, shape)
    f = _rhs(kinds, sigma, shape)
    b = f + INCOMPATIBLE_MEAN
    u, removed = fft_poisson_solve(problem, b)
    n_cells = math.prod(shape)
    assert_roundoff(
        float(removed) - INCOMPATIBLE_MEAN,
        scale=float(jnp.max(jnp.abs(f))) + INCOMPATIBLE_MEAN,
        n_ops=n_cells,
        dtype="float64",
        label="fft_poisson.incompatible.removed_mean",
    )
    sol = FFTPoissonSolver(problem=problem).solve(problem.operator(jnp.float64), b)
    assert isinstance(sol, LinearSolution)
    scale = float(jnp.max(problem.apply_abs(sol.value) + jnp.abs(b)))
    assert_roundoff(
        float(sol.residual_norm) - INCOMPATIBLE_MEAN,
        scale=scale,
        n_ops=_n_ops(shape),
        dtype="float64",
        label="fft_poisson.incompatible.residual_norm",
    )
    assert_array_roundoff(sol.value, u, n_ops=1, dtype="float64", label="fft_poisson.incompatible.solver_vs_function")
    assert bool(sol.converged)
    assert int(sol.num_steps) == 0


def test_residual_norm_has_no_tangent():
    """``residual_norm`` is a non-differentiable diagnostic: its JVP w.r.t. b is exactly 0 (stop_gradient).

    For the incompatible pure-Neumann rhs the residual is |mean b| = 0.3 (Fredholm), nonzero, so a live ``b`` in
    ``max |b - A u|`` contributes the tangent ``sign(r_i) db_i`` at the maximizing entry.
    """
    kinds, sigma, shape = CASES["NNxNN"]
    problem = _problem(kinds, sigma, shape)
    b = _rhs(kinds, sigma, shape) + INCOMPATIBLE_MEAN
    solver = FFTPoissonSolver(problem=problem)

    def norm(bb):
        return solver.solve(problem.operator(jnp.float64), bb).residual_norm

    primal, tangent = jax.jvp(norm, (b,), (b,))
    assert float(primal) > 0.0
    assert float(tangent) == 0.0


# --------------------------------------------------------------------------------------------
# transforms and eigenpairs
# --------------------------------------------------------------------------------------------


def _basis(name, n):
    """Orthonormal transform matrices (rows = modes k, columns = cells j), hand formulas (Strang 1999)."""
    j = np.arange(n)[None, :]
    k = np.arange(n)[:, None]
    s = np.sqrt(2.0 / n)
    if name == "dct2":
        m = s * np.cos(np.pi * k * (2 * j + 1) / (2 * n))
        m[0] /= np.sqrt(2.0)
    elif name == "dst2":
        m = s * np.sin(np.pi * (k + 1) * (2 * j + 1) / (2 * n))
        m[-1] /= np.sqrt(2.0)
    elif name == "dct4":
        m = s * np.cos(np.pi * (2 * k + 1) * (2 * j + 1) / (4 * n))
    else:
        m = s * np.sin(np.pi * (2 * k + 1) * (2 * j + 1) / (4 * n))
    return m


TRANSFORMS = {
    "dct2": (_dct2, _idct2),
    "dst2": (_dst2, _idst2),
    "dct4": (_dct4, _dct4),
    "dst4": (_dst4, _dst4),
}


@pytest.mark.parametrize("n", [1, 2, 7, 8])
@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_dst_dct_roundtrip(name, n):
    """Each transform equals its orthonormal matrix (hand formula) along any axis and the inverse undoes it."""
    fwd, inv = TRANSFORMS[name]
    x = jax.random.normal(jax.random.key(2), (3, n))
    ref = x @ jnp.asarray(_basis(name, n)).T
    n_ops = 4 * max(1, math.ceil(math.log2(2 * n))) + 20
    assert_array_roundoff(fwd(x, -1), ref, n_ops=n_ops, dtype="float64", label=f"fft_poisson.{name}{n}.matrix")
    assert_array_roundoff(fwd(x.T, 0), ref.T, n_ops=n_ops, dtype="float64", label=f"fft_poisson.{name}{n}.axis0")
    assert_array_roundoff(inv(fwd(x, -1), -1), x, n_ops=2 * n_ops, dtype="float64", label=f"fft_poisson.{name}{n}.rt")


EIGEN_KINDS = {"PP": (P, P), "DD": (D, D), "NN": (N, N), "ND": (N, D), "DN": (D, N)}


def _eigvec(pair, k, n):
    """Analytic eigenvector of mode k (the mode numbering of PoissonProblem.eigenvalues)."""
    x = (2 * np.arange(n) + 1) / 2.0  # cell centers in units of h
    if pair == "PP":
        return np.cos(2 * np.pi * k * x / n) + np.sin(2 * np.pi * k * x / n)
    if pair == "DD":
        return np.sin(np.pi * (k + 1) * x / n)
    if pair == "NN":
        return np.cos(np.pi * k * x / n)
    if pair == "ND":
        return np.cos(np.pi * (2 * k + 1) * x / (2 * n))
    return np.sin(np.pi * (2 * k + 1) * x / (2 * n))


@pytest.mark.parametrize("pair", list(EIGEN_KINDS))
def test_eigenvalues_match_operator(pair):
    """At n = 8 the analytic eigenvectors satisfy A v_k = lambda_k v_k with PoissonProblem.eigenvalues (round-off)."""
    n = 8
    problem = _problem((EIGEN_KINDS[pair],), 0.0, (n,))
    lam = problem.eigenvalues()
    for k in range(n):
        v = jnp.asarray(_eigvec(pair, k, n))
        defect = float(jnp.max(jnp.abs(problem.apply(v) - lam[k] * v)))
        scale = float(jnp.max(problem.apply_abs(v) + lam[k] * jnp.abs(v)))
        assert_roundoff(defect, scale=scale, n_ops=_n_ops((n,)), dtype="float64", label=f"fft_poisson.eig.{pair}{k}")


@pytest.mark.parametrize("pair", list(EIGEN_KINDS))
def test_solver_inverts_each_eigenvector(pair):
    """At n = 8 the solve maps A v_k (non-null modes) back to v_k: transform ordering matches the eigenvalues.

    Forward error, so the scale is kappa max |v_k| with kappa = lambda_max / lambda_min over nonzero eigenvalues
    (forward error <= kappa x backward error; Higham 2002, section 7.1).
    """
    n = 8
    problem = _problem((EIGEN_KINDS[pair],), 0.0, (n,))
    lam = problem.eigenvalues()
    nonzero = lam[lam > 0.0]
    kappa = float(jnp.max(nonzero) / jnp.min(nonzero))
    for k in range(n):
        if float(lam[k]) == 0.0:
            continue
        v = jnp.asarray(_eigvec(pair, k, n))
        u, _ = fft_poisson_solve(problem, lam[k] * v)
        assert_roundoff(
            float(jnp.max(jnp.abs(u - v))),
            scale=kappa * float(jnp.max(jnp.abs(v))),
            n_ops=_n_ops((n,)),
            dtype="float64",
            label=f"fft_poisson.inv.{pair}{k}",
        )


# --------------------------------------------------------------------------------------------
# hand values and interface
# --------------------------------------------------------------------------------------------


def test_hand_values_1d():
    """Hand values, h = 1: periodic n = 4 gives the zero-mean inverse; Dirichlet n = 2 solves [[3,-1],[-1,3]] u = 2."""
    g = UniformGrid(shape=(4,), lower=(0.0,), upper=(4.0,), halo=1)
    p = PoissonProblem(grid=g, kinds=((P, P),), sigma=0.0)
    u, removed = fft_poisson_solve(p, jnp.array([-1.0, 2.0, -1.0, 0.0]))
    expected = jnp.array([-0.25, 0.75, -0.25, -0.25])
    assert_array_roundoff(u, expected, n_ops=_n_ops((4,)), dtype="float64", label="fft_poisson.hand.periodic")
    assert_roundoff(float(removed), scale=2.0, n_ops=4, dtype="float64", label="fft_poisson.hand.periodic_mean")
    g2 = UniformGrid(shape=(2,), lower=(0.0,), upper=(2.0,), halo=1)
    p2 = PoissonProblem(grid=g2, kinds=((D, D),), sigma=0.0)
    u2, removed2 = fft_poisson_solve(p2, jnp.array([2.0, 2.0]))
    assert_array_roundoff(u2, jnp.ones(2), n_ops=_n_ops((2,)), dtype="float64", label="fft_poisson.hand.dirichlet")
    assert float(removed2) == 0.0


def test_solver_is_abstract_linear_solver_and_ignores_x0():
    """FFTPoissonSolver implements AbstractLinearSolver: direct solve, num_steps 0, converged, x0 has no effect."""
    kinds, sigma, shape = CASES["DNxNN_sigma3"]
    problem = _problem(kinds, sigma, shape)
    solver = FFTPoissonSolver(problem=problem)
    assert isinstance(solver, AbstractLinearSolver)
    b = _rhs(kinds, sigma, shape)
    op = problem.operator(jnp.float64)
    sol = solver.solve(op, b)
    sol_x0 = solver.solve(op, b, x0=jnp.full(shape, 7.0))
    assert bool(jnp.all(sol.value == sol_x0.value))
    assert int(sol.num_steps) == 0
    assert sol.num_steps.dtype == jnp.int32
    assert bool(sol.converged)
    scale = float(jnp.max(problem.apply_abs(sol.value) + jnp.abs(b)))
    assert_roundoff(
        float(sol.residual_norm), scale=scale, n_ops=_n_ops(shape), dtype="float64", label="fft_poisson.solver.residual"
    )
    assert isinstance(op, lx.FunctionLinearOperator)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("case", ["NDxDD", "PPxNN"])
def test_dtype_preserved_and_jit_equals_eager(case, dtype):
    """float32 stays float32, float64 stays float64; jit and eager agree to round-off; residual at round-off."""
    kinds, sigma, shape = CASES[case]
    problem = _problem(kinds, sigma, shape)
    f = _rhs(kinds, sigma, shape, dtype)
    u, removed = fft_poisson_solve(problem, f)
    uj, removedj = eqx.filter_jit(fft_poisson_solve)(problem, f)
    assert removedj.dtype == dtype
    label = jnp.dtype(dtype).name
    assert u.dtype == dtype
    assert uj.dtype == dtype
    assert removed.dtype == dtype
    assert removed.shape == ()
    assert_array_roundoff(uj, u, n_ops=_n_ops(shape), dtype=label, label=f"fft_poisson.{case}.jit.{label}")
    residual = float(jnp.max(jnp.abs(problem.apply(u) - f)))
    scale = float(jnp.max(problem.apply_abs(u) + jnp.abs(f)))
    assert_roundoff(residual, scale=scale, n_ops=_n_ops(shape), dtype=label, label=f"fft_poisson.{case}.res.{label}")
    sol = FFTPoissonSolver(problem=problem).solve(problem.operator(dtype), f)
    assert sol.value.dtype == dtype
    assert sol.residual_norm.dtype == dtype


@pytest.mark.parametrize("case", ["DDxDD", "NNxNN"])
def test_vmap_over_rhs(case):
    """Batching with vmap over right-hand sides equals the stacked per-rhs solves to round-off."""
    kinds, sigma, shape = CASES[case]
    problem = _problem(kinds, sigma, shape)
    bs = jax.random.normal(jax.random.key(3), (3, *shape))
    out_u, out_m = jax.vmap(lambda b: fft_poisson_solve(problem, b))(bs)
    refs = [fft_poisson_solve(problem, b) for b in bs]
    assert out_u.shape == (3, *shape)
    assert out_m.shape == (3,)
    ref_u = jnp.stack([r[0] for r in refs])
    ref_m = jnp.stack([r[1] for r in refs])
    assert_array_roundoff(out_u, ref_u, n_ops=_n_ops(shape), dtype="float64", label=f"fft_poisson.{case}.vmap_u")
    assert_roundoff(
        float(jnp.max(jnp.abs(out_m - ref_m))),
        scale=float(jnp.max(jnp.abs(bs))),
        n_ops=math.prod(shape),
        dtype="float64",
        label=f"fft_poisson.{case}.vmap_mean",
    )


@pytest.mark.parametrize("case", ["NDxDD", "PPxNN", "DNxNN_sigma3"])
def test_check_grads_wrt_rhs(case):
    """Forward and reverse derivatives of the linear transform solve w.r.t. f pass check_grads at order 1 (float64)."""
    kinds, sigma, shape = CASES[case]
    problem = _problem(kinds, sigma, shape)
    check_grads(
        lambda f: fft_poisson_solve(problem, jnp.asarray(f)),
        (_rhs(kinds, sigma, shape),),
        order=1,
        modes=["fwd", "rev"],
    )


def test_no_retrace():
    """Repeated jitted solves with equal shapes trace once (eqx.debug.assert_max_traces)."""
    kinds, sigma, shape = CASES["PPxNN"]
    problem = _problem(kinds, sigma, shape)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(b):
        return FFTPoissonSolver(problem=problem).solve(problem.operator(jnp.float64), b).value

    for seed in range(3):
        run(jax.random.normal(jax.random.key(seed), shape))


INVALID = {
    "rhs_shape": lambda: fft_poisson_solve(_problem(((D, D), (D, D)), 0.0, (4, 4)), jnp.zeros((4, 5))),
    "solver_rhs_shape": lambda: FFTPoissonSolver(problem=_problem(((N, N),), 0.0, (4,))).solve(
        _problem(((N, N),), 0.0, (4,)).operator(jnp.float64), jnp.zeros(5)
    ),
    "solver_operator_shape": lambda: FFTPoissonSolver(problem=_problem(((N, N),), 0.0, (4,))).solve(
        _problem(((N, N),), 0.0, (5,)).operator(jnp.float64), jnp.zeros(4)
    ),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """A right-hand side whose shape differs from grid.shape raises ValueError naming the shape (contract 2.2)."""
    with pytest.raises(ValueError, match="shape"):
        INVALID[rule]()


def test_solver_rejects_operator_dtype_mismatch():
    """``op`` must be ``problem.operator(b.dtype)``: a float32 operator for a float64 rhs raises ValueError."""
    problem = _problem(((N, N),), 0.0, (4,))
    with pytest.raises(ValueError, match="dtype"):
        FFTPoissonSolver(problem=problem).solve(problem.operator(jnp.float32), jnp.zeros(4, jnp.float64))
