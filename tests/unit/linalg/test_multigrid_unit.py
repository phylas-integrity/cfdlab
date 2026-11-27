"""Unit tests of cfdlab.linalg.multigrid (contract phase-02 sections 2.2, 4.5, 8, 10, 14 row 15).

Laws checked: one multigrid cycle is pre-smoothing, restriction of the residual by the average of the four
children, a recursive coarse-grid correction on the rediscretized problem ``problem.coarsen()``, bilinear
prolongation (weights 9/16, 3/16, 3/16, 1/16 with the operator's ghost rule) and post-smoothing in reverse color
order (Brandt 1977; Briggs, Henson and McCormick 2000, chapters 3 and 4; Trottenberg, Oosterlee and Schuller 2001,
section 2.4); the exact solution is a fixed point of a consistent cycle; the symmetric cycles define symmetric
positive definite preconditioners; the solver's derivative is the implicit derivative ``A^{-1} db`` given by
``jax.lax.custom_linear_solve`` (docs/decisions/solvers.md, entry (i)).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.grids.uniform import UniformGrid
from cfdlab.linalg.krylov import CG
from cfdlab.linalg.multigrid import MultigridSolver
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.testing.jaxprs import backward_jaxpr, eqn_count, primitive_counts
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

REQUESTED_RTOL = 1.0e-10
REQUESTED_ATOL = 0.0
NEGATIVE_TOL = -1.0e-10
RTOL_FP32 = 1.0e-5
RTOL_GRAD = 1.0e-13
JACOBI_WEIGHT = 0.8
D, N, P = "dirichlet", "neumann", "periodic"
KIND_SETS = {
    "dd": ((D, D), (D, D)),
    "nn": ((N, N), (N, N)),
    "mixed": ((D, N), (P, P)),
    "pp_sigma": ((P, P), (P, P)),
}
SIGMA = {"dd": 0.0, "nn": 0.0, "mixed": 0.3, "pp_sigma": 2.0}


def _grid(shape):
    return UniformGrid(shape=shape, lower=tuple(0.0 for _ in shape), upper=tuple(1.0 for _ in shape), halo=1)


def _problem(key="dd", n=8, shape=None):
    shape = (n, n) if shape is None else shape
    return PoissonProblem(grid=_grid(shape), kinds=KIND_SETS[key], sigma=SIGMA[key])


def _mg(problem, **kw):
    cfg = {
        "cycle": "V",
        "smoother": "rbgs",
        "pre_sweeps": 2,
        "post_sweeps": 2,
        "jacobi_weight": JACOBI_WEIGHT,
        "coarsest": 2,
        "rtol": REQUESTED_RTOL,
        "atol": REQUESTED_ATOL,
        "max_cycles": 30,
        "throw": True,
    }
    cfg.update(kw)
    return MultigridSolver(problem=problem, **cfg)


def _rand(shape, seed=0, dtype=jnp.float64):
    return jax.random.normal(jax.random.key(seed), shape, dtype)


def _singular(problem):
    return problem.sigma == 0.0 and all(k != D for pair in problem.kinds for k in pair)


@eqx.filter_jit
def _jsolve(mg, op, b, x0=None):
    """Jitted ``mg.solve`` (eager dispatch of the cycle is slow)."""
    return mg.solve(op, b, x0=x0)


def _zero_mean(v, problem):
    return v - jnp.mean(v) if _singular(problem) else v


# --------------------------------------------------------------------------------------------
# dense NumPy reference cycle, assembled from the textbook formulas (Briggs, Henson and McCormick 2000)
# --------------------------------------------------------------------------------------------


_DENSE_CACHE = {}


def _dense(problem):
    """Materialize the matrix of ``problem.apply`` in lexicographic (row-major) ordering (cached per problem)."""
    shape = problem.grid.shape
    key = (shape, problem.kinds, problem.sigma)
    if key not in _DENSE_CACHE:
        size = int(np.prod(shape))
        apply = jax.jit(jax.jacfwd(lambda v: problem.apply(v.reshape(shape)).reshape(size)))
        _DENSE_CACHE[key] = np.asarray(apply(jnp.zeros(size)))
    return _DENSE_CACHE[key]


def _materialize(fn, shape):
    size = int(np.prod(shape))
    return np.asarray(jax.jit(jax.jacfwd(lambda v: fn(v.reshape(shape)).reshape(size)))(jnp.zeros(size)))


def _restriction_1d(nc):
    """(nc, 2 nc) average of the two children; the 2D restriction is the Kronecker product."""
    r = np.zeros((nc, 2 * nc))
    for i in range(nc):
        r[i, 2 * i] = r[i, 2 * i + 1] = 0.5
    return r


def _prolongation_1d(nc, low, high):
    """(2 nc, nc) linear interpolation 3/4, 1/4 to the cell-centered children, ghosts by the side rule.

    Child ``2 I`` takes ``3/4 c_I + 1/4 c_{I-1}``, child ``2 I + 1`` takes ``3/4 c_I + 1/4 c_{I+1}``; an
    out-of-range neighbor is the ghost ``-c_I`` (Dirichlet), ``c_I`` (Neumann) or the wrapped cell (periodic).
    """
    p = np.zeros((2 * nc, nc))
    for i in range(nc):
        for child, nb, kind in ((2 * i, i - 1, low), (2 * i + 1, i + 1, high)):
            p[child, i] += 0.75
            if 0 <= nb < nc:
                p[child, nb] += 0.25
            elif kind == P:
                p[child, nb % nc] += 0.25
            elif kind == N:
                p[child, i] += 0.25
            else:
                p[child, i] -= 0.25
    return p


def _transfer(problem):
    """Return (R, P) between ``problem`` and ``problem.coarsen()`` in lexicographic ordering (2D tensor products)."""
    (nx, ny), ((lx0, hx0), (ly0, hy0)) = problem.grid.shape, problem.kinds
    r = np.kron(_restriction_1d(nx // 2), _restriction_1d(ny // 2))
    p = np.kron(_prolongation_1d(nx // 2, lx0, hx0), _prolongation_1d(ny // 2, ly0, hy0))
    return r, p


def _rb_split(problem):
    """Return (A, D + L, D + U) of ``problem`` in red-black ordering and the permutation."""
    parity = np.indices(problem.grid.shape).sum(axis=0).reshape(-1) % 2
    perm = np.concatenate([np.flatnonzero(parity == 0), np.flatnonzero(parity == 1)])
    a = _dense(problem)[np.ix_(perm, perm)]
    return a, np.tril(a), np.triu(a), perm


def _smooth(problem, u, f, sweeps, smoother, reverse):
    a_full = _dense(problem)
    if smoother == "jacobi":
        dinv = 1.0 / np.diag(a_full)
        for _ in range(sweeps):
            u = u + JACOBI_WEIGHT * dinv * (f - a_full @ u)
        return u
    a, lower, upper, perm = _rb_split(problem)
    x, b = u[perm], f[perm]
    m = upper if reverse else lower
    for _ in range(sweeps):
        x = x + np.linalg.solve(m, b - a @ x)
    out = np.empty_like(x)
    out[perm] = x
    return out


def _proj(v, problem):
    return v - v.mean() if _singular(problem) else v


def _dense_cycle(problem, u, f, cycle, pre, post, smoother, coarsest, symmetric=False):
    """Recursive dense reference of one cycle on ``problem`` with flattened ``u`` and ``f``.

    ``symmetric`` False is the solve cycle (restriction R = four-child average, forward-order post-smoothing);
    True is the preconditioner cycle (restriction ``P^T / 4``, reverse-order post-smoothing).
    """
    f, u = _proj(f, problem), _proj(u, problem)
    a = _dense(problem)
    if min(problem.grid.shape) == coarsest:
        m = a + np.ones_like(a) / a.shape[0] if _singular(problem) else a
        return np.linalg.solve(m, f)
    u = _smooth(problem, u, f, pre, smoother, False)
    r_mat, p_mat = _transfer(problem)
    coarse = problem.coarsen()
    if symmetric:
        r_mat = 0.25 * p_mat.T
    rc = r_mat @ (f - a @ u)
    ec = np.zeros_like(rc)
    if cycle == "V":
        ec = _dense_cycle(coarse, ec, rc, "V", pre, post, smoother, coarsest, symmetric)
    elif cycle == "W":
        for _ in range(2):
            ec = _dense_cycle(coarse, ec, rc, "W", pre, post, smoother, coarsest, symmetric)
    else:
        ec = _dense_cycle(coarse, ec, rc, "F", pre, post, smoother, coarsest, symmetric)
        ec = _dense_cycle(coarse, ec, rc, "V", pre, post, smoother, coarsest, symmetric)
    return _proj(_smooth(problem, u + p_mat @ ec, f, post, smoother, symmetric), problem)


# --------------------------------------------------------------------------------------------
# static validation (contract section 2.2)
# --------------------------------------------------------------------------------------------


def _nonsymmetric_op():
    p = _problem()
    return lx.FunctionLinearOperator(p.apply, jax.ShapeDtypeStruct((8, 8), jnp.float64))


INVALID = {
    "ndim": (lambda: _mg(PoissonProblem(grid=_grid((8,)), kinds=((D, D),), sigma=0.0)), "ndim"),
    "shape_not_power": (lambda: _mg(_problem(shape=(8, 12))), "coarsest"),
    "shape_k0": (lambda: _mg(_problem(n=2)), "coarsest"),
    "pre_sweeps": (lambda: _mg(_problem(), pre_sweeps=-1), "pre_sweeps"),
    "post_sweeps": (lambda: _mg(_problem(), post_sweeps=-1), "post_sweeps"),
    "sweeps_sum": (lambda: _mg(_problem(), pre_sweeps=0, post_sweeps=0), "pre_sweeps"),
    "coarsest": (lambda: _mg(_problem(), coarsest=1), "coarsest"),
    "rtol": (lambda: _mg(_problem(), rtol=NEGATIVE_TOL), "rtol"),
    "atol": (lambda: _mg(_problem(), atol=NEGATIVE_TOL), "atol"),
    "max_cycles": (lambda: _mg(_problem(), max_cycles=0), "max_cycles"),
    "jacobi_weight_zero": (lambda: _mg(_problem(), jacobi_weight=0.0), "jacobi_weight"),
    "jacobi_weight_above_one": (lambda: _mg(_problem(), jacobi_weight=1.5), "jacobi_weight"),
    "solve_nonsymmetric": (lambda: _mg(_problem()).solve(_nonsymmetric_op(), jnp.ones((8, 8))), "symmetric"),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Each MultigridSolver ValueError rule of contract section 2.2 raises with a message naming the field."""
    make, match = INVALID[rule]
    with pytest.raises(ValueError, match=match):
        make()


def test_residual_norm_has_no_tangent():
    """``residual_norm`` is a non-differentiable diagnostic: its JVP w.r.t. b is exactly 0 (stop_gradient).

    One V-cycle leaves a nonzero residual r = b - A x; a live ``b`` in ``max |r|`` would contribute the tangent
    ``sign(r_i) db_i`` at the maximizing entry.
    """
    problem = _problem()
    solver = _mg(problem, max_cycles=1, throw=False)
    op = problem.operator(jnp.float64)

    def norm(bb):
        return solver.solve(op, bb).residual_norm

    b = jax.random.normal(jax.random.key(3), problem.grid.shape, jnp.float64)
    primal, tangent = jax.jvp(norm, (b,), (b,))
    assert float(primal) > 0.0
    assert float(tangent) == 0.0


def test_valid_unequal_axes_and_coarsest():
    """Unequal hierarchy depths per axis and an odd coarsest size are valid.

    ``n_d = coarsest * 2^k_d`` with different ``k_d`` (8 x 16, coarsest 2) and ``coarsest = 3`` (12 x 12) construct
    and their cycle reduces a smooth error (Brandt 1977: the hierarchy depth is ``min_d k_d``).
    """
    for p, c in ((_problem(shape=(8, 16)), 2), (_problem(n=12), 3)):
        mg = _mg(p, coarsest=c)
        e0 = _rand(p.grid.shape, 1)
        e1 = jax.jit(mg.cycle_once)(e0, jnp.zeros_like(e0))
        assert float(jnp.max(jnp.abs(e1))) < float(jnp.max(jnp.abs(e0)))


# --------------------------------------------------------------------------------------------
# hand values and the dense reference
# --------------------------------------------------------------------------------------------


def test_constant_mode_hand_value():
    """Hand value: one cycle on a constant right-hand side is exact.

    Periodic Helmholtz ``A = -Lap_h + 2``: constants are eigenvectors (``A 1 = 2``); weighted Jacobi from zero, the
    averaging restriction, the coarsest solve and the bilinear prolongation all map constants to constants and the
    coarse-grid correction is exact on them, so one V(2,2) cycle from zero on ``f = 3`` returns ``u = 3 / 2``
    everywhere (Briggs, Henson and McCormick 2000, ch. 3). Round-off: scale 1.5, n_ops = 3 levels x 30 operations.
    """
    p = _problem("pp_sigma")
    out = jax.jit(_mg(p, smoother="jacobi").cycle_once)(jnp.zeros((8, 8)), jnp.full((8, 8), 3.0))
    assert_array_roundoff(out, np.full((8, 8), 1.5), n_ops=90, dtype="float64", label="mg.hand.constant")


def test_prolongation_weights_hand_value():
    """Hand value: the dense prolongation has the contract weights.

    The 1D factors of the dense reference reproduce the contract weights: the tensor product of (3/4, 1/4) gives
    9/16, 3/16, 3/16, 1/16 at an interior child, and a Dirichlet ghost ``-c_0`` gives the edge child ``3/4 c_0 - 1/4
    c_0 = 1/2 c_0`` (cell-centered bilinear interpolation, Trottenberg et al. 2001, 2.3).
    """
    p1 = _prolongation_1d(4, D, N)
    assert_array_roundoff(p1[0], np.array([0.5, 0.0, 0.0, 0.0]), n_ops=1, dtype="float64", label="mg.p1.dirichlet")
    assert_array_roundoff(p1[7], np.array([0.0, 0.0, 0.0, 1.0]), n_ops=1, dtype="float64", label="mg.p1.neumann")
    p2 = np.kron(p1, p1)
    row = p2[3 * 8 + 3].reshape(4, 4)  # fine (3, 3) = child 1 of coarse (1, 1): neighbors (2, 2) direction
    ref = np.zeros((4, 4))
    ref[1, 1], ref[1, 2], ref[2, 1], ref[2, 2] = 9.0 / 16.0, 3.0 / 16.0, 3.0 / 16.0, 1.0 / 16.0
    assert_array_roundoff(row, ref, n_ops=2, dtype="float64", label="mg.p2.interior")


CYCLE_CONFIGS = {
    "V22_rbgs": {"cycle": "V", "pre_sweeps": 2, "post_sweeps": 2, "smoother": "rbgs"},
    "V21_rbgs": {"cycle": "V", "pre_sweeps": 2, "post_sweeps": 1, "smoother": "rbgs"},
    "W11_rbgs": {"cycle": "W", "pre_sweeps": 1, "post_sweeps": 1, "smoother": "rbgs"},
    "F11_rbgs": {"cycle": "F", "pre_sweeps": 1, "post_sweeps": 1, "smoother": "rbgs"},
    "V33_jacobi": {"cycle": "V", "pre_sweeps": 3, "post_sweeps": 3, "smoother": "jacobi"},
    "V10_jacobi": {"cycle": "V", "pre_sweeps": 1, "post_sweeps": 0, "smoother": "jacobi"},
}


def _apply_operator(op):
    """Return ``v -> op.mv(v)`` as a plain function (jit cannot hash the lineax operator's bound method)."""

    def apply(v):
        return op.mv(v)

    return apply


def _squared_solution(mg, op):
    """Return ``b -> sum(mg.solve(op, b).value ** 2)``."""

    def fn(b):
        return jnp.sum(mg.solve(op, b).value ** 2)

    return fn


def _dense_reference(p, cfg, u, f, symmetric):
    return _dense_cycle(
        p,
        np.asarray(u).reshape(-1),
        np.asarray(f).reshape(-1),
        cfg["cycle"],
        cfg["pre_sweeps"],
        cfg["post_sweeps"],
        cfg["smoother"],
        2,
        symmetric,
    ).reshape(p.grid.shape)


@pytest.mark.parametrize("key", ["dd", "nn", "mixed"])
@pytest.mark.parametrize("config", list(CYCLE_CONFIGS))
def test_cycle_matches_dense_reference(config, key):
    """The solve cycle equals the dense recursive reference cycle.

    ``cycle_once`` (the solve cycle: four-child average restriction, forward red-black post-smoothing) on 8 x 8
    cells (3 levels, coarsest 2) equals the dense recursive cycle built from the Kronecker restriction and
    prolongation matrices, the dense red-black splitting and a dense coarsest solve (Briggs, Henson and McCormick
    2000, ch. 3-4; W and F recursion of Trottenberg et al. 2001, section 2.4). Round-off: scale max |reference|
    times 2 (cancellation in f - A u), n_ops = 4000 (3 levels, up to 4 coarsest visits, 6 sweeps of 64-cell
    triangular chains).
    """
    p = _problem(key)
    cfg = CYCLE_CONFIGS[config]
    u, f = _rand((8, 8), 2), _rand((8, 8), 3) * 50.0
    out = jax.jit(_mg(p, **cfg).cycle_once)(u, f)
    ref = _dense_reference(p, cfg, u, f, False)
    defect = float(np.max(np.abs(np.asarray(out) - ref)))
    scale = 2.0 * float(np.max(np.abs(ref)))
    assert_roundoff(defect, scale=scale, n_ops=4000, dtype="float64", label=f"mg.dense[{config}][{key}]")


@pytest.mark.parametrize("key", ["dd", "nn", "mixed"])
@pytest.mark.parametrize("config", ["V22_rbgs", "W11_rbgs", "F11_rbgs", "V33_jacobi"])
def test_preconditioner_matches_dense_reference(config, key):
    """The preconditioner cycle equals the dense variational reference cycle.

    ``as_preconditioner`` applies the preconditioner cycle from zero: restriction ``P^T / 4`` (the exact transpose
    of the bilinear prolongation) and reverse-order post-smoothing, equal to the dense recursive cycle with ``R =
    P^T / 4`` (variational restriction, Briggs, Henson and McCormick 2000, ch. 5; Trottenberg et al. 2001, 2.4).
    Round-off as in test_cycle_matches_dense_reference.
    """
    p = _problem(key)
    cfg = CYCLE_CONFIGS[config]
    f = _rand((8, 8), 3) * 50.0
    op = _mg(p, **cfg).as_preconditioner(jnp.float64)
    out = jax.jit(_apply_operator(op))(f)
    ref = _dense_reference(p, cfg, jnp.zeros((8, 8)), f, True)
    defect = float(np.max(np.abs(np.asarray(out) - ref)))
    scale = 2.0 * float(np.max(np.abs(ref)))
    assert_roundoff(defect, scale=scale, n_ops=4000, dtype="float64", label=f"mg.dense_precond[{config}][{key}]")


@pytest.mark.parametrize("key", ["dd", "nn", "mixed"])
def test_exact_solution_is_fixed_point(key):
    """The exact solution is a fixed point of a cycle.

    The solution of ``A u = f`` is a fixed point of a cycle (consistent smoothers and a zero coarse residual;
    Briggs, Henson and McCormick 2000, ch. 3). Round-off: scale ``max(apply_abs(u) + |f|) / D_min``, n_ops = 400 (4
    sweeps of 6-operation color updates on 3 levels plus the dense reference solve).
    """
    p = _problem(key)
    f = _zero_mean(_rand((8, 8), 7), p)
    a = _dense(p)
    if _singular(p):
        a = a + np.ones_like(a) / a.shape[0]
    u = jnp.asarray(np.linalg.solve(a, np.asarray(f).reshape(-1)).reshape(8, 8))
    out = jax.jit(_mg(p).cycle_once)(u, f)
    scale = float(jnp.max(p.apply_abs(u) + jnp.abs(f)) / jnp.min(p.diagonal()))
    defect = float(jnp.max(jnp.abs(out - u)))
    assert_roundoff(defect, scale=scale, n_ops=400, dtype="float64", label=f"mg.fixed_point[{key}]")


# --------------------------------------------------------------------------------------------
# solve: requested residual, x0, flags
# --------------------------------------------------------------------------------------------


def _assert_requested_residual(p, b, sol, rtol, label, dtype="float64"):
    """Normwise criterion ``max |b - A x| <= atol + rtol max |b|`` up to the round-off of evaluating ``b - A x``.

    Defect ``max(max |r| - (atol + rtol max |b|), 0)``; scale ``max(|A||x| + |b|)``; n_ops = 6 (5-point stencil plus
    the subtraction), the P02-C07 form.
    """
    x = sol.value
    r = np.asarray(b - p.apply(x), dtype=np.float64)
    bmax = float(np.max(np.abs(np.asarray(b, dtype=np.float64))))
    defect = max(float(np.max(np.abs(r))) - (REQUESTED_ATOL + rtol * bmax), 0.0)
    scale = float(np.max(np.asarray(p.apply_abs(x) + jnp.abs(b), dtype=np.float64)))
    assert_roundoff(defect, scale=scale, n_ops=6, dtype=dtype, label=label)
    assert bool(sol.converged)


@pytest.mark.parametrize("key", ["dd", "nn", "mixed"])
def test_solve_reaches_requested_residual(key):
    """``solve`` meets the normwise criterion and reports its residual.

    Defect correction with V(2,2) cycles meets the normwise criterion at n = 32 (Brandt 1977); for the singular
    Neumann problem with a compatible (zero-mean) right-hand side the solution has zero mean. ``residual_norm``
    equals the recomputed ``max |b - A x|`` (scale ``max(|A||x| + |b|)``, n_ops 6).
    """
    p = _problem(key, n=32)
    b = _zero_mean(_rand((32, 32), 4), p)
    sol = _jsolve(_mg(p), p.operator(jnp.float64), b)
    _assert_requested_residual(p, b, sol, REQUESTED_RTOL, f"mg.solve[{key}]")
    r = float(jnp.max(jnp.abs(b - p.apply(sol.value))))
    scale = float(jnp.max(p.apply_abs(sol.value) + jnp.abs(b)))
    assert_roundoff(float(sol.residual_norm) - r, scale=scale, n_ops=6, dtype="float64", label=f"mg.rnorm[{key}]")
    assert 1 <= int(sol.num_steps) <= 15
    if _singular(p):
        mean = float(jnp.mean(sol.value))
        assert_roundoff(
            mean, scale=float(jnp.max(jnp.abs(sol.value))), n_ops=1024 * 15, dtype="float64", label="mg.solve.zero_mean"
        )


def test_solve_from_exact_x0_takes_no_cycle():
    """An exact ``x0`` needs no cycle.

    With ``x0`` the solution of a 32 x 32 Dirichlet problem the initial residual already meets the criterion, so
    ``num_steps == 0`` and the value is ``x0`` (defect correction starting point, Brandt 1977).
    """
    p = _problem("dd", n=32)
    b = _rand((32, 32), 5)
    x_star = _jsolve(_mg(p), p.operator(jnp.float64), b).value
    sol = _jsolve(_mg(p), p.operator(jnp.float64), b, x_star)
    assert int(sol.num_steps) == 0
    assert bool(jnp.array_equal(sol.value, x_star))


@pytest.mark.slow
def test_solve_x0_reduces_cycles():
    """A good initial guess (the solution plus a 1e-6 perturbation) needs fewer cycles than zero (Brandt 1977)."""
    p = _problem("dd", n=32)
    b = _rand((32, 32), 5)
    mg = _mg(p)
    x_star = _jsolve(mg, p.operator(jnp.float64), b).value
    cold = _jsolve(mg, p.operator(jnp.float64), b)
    warm = _jsolve(mg, p.operator(jnp.float64), b, x_star + 1.0e-6 * _rand((32, 32), 6))
    _assert_requested_residual(p, b, warm, REQUESTED_RTOL, "mg.solve.warm")
    assert int(warm.num_steps) < int(cold.num_steps)


@pytest.mark.slow
def test_throw_false_reports_unconverged():
    """An unconverged solve is flagged (throw False) or raises (throw True).

    ``throw = False`` with ``max_cycles = 2`` cannot reach 1e-10 at a factor near 0.08: ``converged`` is false and
    ``num_steps == 2``; with ``throw = True`` the same solve raises through ``eqx.error_if``.
    """
    p = _problem("dd", n=32)
    b = _rand((32, 32), 5)
    sol = _jsolve(_mg(p, max_cycles=2, throw=False), p.operator(jnp.float64), b)
    assert not bool(sol.converged)
    assert int(sol.num_steps) == 2
    with pytest.raises(eqx.EquinoxRuntimeError, match="MultigridSolver"):
        jax.block_until_ready(_jsolve(_mg(p, max_cycles=2, throw=True), p.operator(jnp.float64), b).value)


# --------------------------------------------------------------------------------------------
# JAX checklist: dtype, jit, vmap, retrace, derivatives
# --------------------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_preserved_and_jit_equals_eager(dtype):
    """Dtype is preserved and jit equals eager.

    float32 stays float32 through ``cycle_once`` and ``solve``; the jitted cycle equals the eager one to round-off
    (scale max |eager|, n_ops = 400 as in the fixed-point test).
    """
    p = _problem("mixed", n=16)
    label = "float32" if dtype == jnp.float32 else "float64"
    rtol = RTOL_FP32 if dtype == jnp.float32 else REQUESTED_RTOL
    mg = _mg(p, rtol=rtol)
    u, f = _rand((16, 16), 1, dtype), _rand((16, 16), 2, dtype)
    eager = mg.cycle_once(u, f)
    jitted = jax.jit(mg.cycle_once)(u, f)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=400, dtype=label, label=f"mg.jit:{label}")
    sol = _jsolve(mg, p.operator(dtype), f)
    assert sol.value.dtype == dtype
    assert sol.residual_norm.dtype == dtype
    _assert_requested_residual(p, f, sol, rtol, f"mg.solve:{label}", dtype=label)


@pytest.mark.slow
def test_vmap_over_rhs():
    """Batching with vmap over right-hand sides equals the stacked single calls.

    ``vmap`` over right-hand sides of ``solve`` and ``cycle_once`` equals the stacked single calls (round-off, scale
    max |reference|, n_ops = 15 cycles x 400).
    """
    p = _problem("dd", n=8)
    mg = _mg(p)
    op = p.operator(jnp.float64)
    bs = jnp.stack([_rand((8, 8), k) for k in range(3)])
    out = jax.jit(jax.vmap(lambda b: mg.solve(op, b).value))(bs)
    assert out.shape == (3, 8, 8)
    ref = jnp.stack([_jsolve(mg, op, b).value for b in bs])
    assert_array_roundoff(out, ref, n_ops=6000, dtype="float64", label="mg.vmap.solve")
    cyc = jax.jit(jax.vmap(lambda b: mg.cycle_once(jnp.zeros_like(b), b)))(bs)
    ref_c = jnp.stack([jax.jit(mg.cycle_once)(jnp.zeros_like(b), b) for b in bs])
    assert_array_roundoff(cyc, ref_c, n_ops=400, dtype="float64", label="mg.vmap.cycle")


def test_no_retrace():
    """Repeated jitted solves and cycles with equal shapes trace once (eqx.debug.assert_max_traces)."""
    p = _problem("dd", n=16)
    mg = _mg(p)
    op = p.operator(jnp.float64)

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(b):
        return mg.solve(op, b).value

    @eqx.debug.assert_max_traces(max_traces=1)
    def cyc(b):
        return mg.cycle_once(b, b)

    f, g = jax.jit(run), jax.jit(cyc)
    b = _rand((16, 16), 0)
    for k in range(3):
        f(b + 0.1 * k)
        g(b + 0.1 * k)


@pytest.mark.parametrize("key", ["dd", "nn"])
def test_check_grads_wrt_rhs(key):
    """Forward and reverse derivatives of ``solve`` w.r.t.

    ``b`` (implicit differentiation through ``jax.lax.custom_linear_solve``, transpose solve = the same multigrid)
    pass ``check_grads`` to order 1.
    """
    p = _problem(key, n=8)
    mg = _mg(p, rtol=RTOL_GRAD)
    op = p.operator(jnp.float64)
    b = _zero_mean(_rand((8, 8), 3), p)
    proj = (lambda v: v - jnp.mean(v)) if _singular(p) else (lambda v: v)
    check_grads(jax.jit(lambda b_: mg.solve(op, proj(b_)).value), (b,), order=1, modes=["fwd", "rev"])


def test_gradient_equals_dense_adjoint():
    """The reverse-mode gradient equals the dense adjoint.

    ``d/db sum x^2 = 2 A^{-1} x`` (A symmetric) for the Dirichlet problem at n = 16, to the solver accuracy
    (implicit function theorem: ``dx = A^{-1} db``). Round-off scale max |reference|, n_ops = 2 solves x 15 cycles x
    400, reached because the requested relative tolerance 1e-13 is near the floor.
    """
    p = _problem("dd", n=16)
    mg = _mg(p, rtol=RTOL_GRAD)
    op = p.operator(jnp.float64)
    b = _rand((16, 16), 8)
    g = jax.jit(jax.grad(lambda b_: jnp.sum(mg.solve(op, b_).value ** 2)))(b)
    a = _dense(p)
    x = np.linalg.solve(a, np.asarray(b).reshape(-1))
    ref = (2.0 * np.linalg.solve(a, x)).reshape(16, 16)
    assert_array_roundoff(g, ref, n_ops=12000, dtype="float64", label="mg.adjoint")


def test_backward_uses_custom_linear_solve():
    """The backward pass uses custom_linear_solve, not unrolled cycles.

    The reverse pass contains ``custom_linear_solve`` (decision record solvers.md (i)) and its equation count does
    not depend on ``max_cycles`` (no unrolled cycles in the backward pass).
    """
    p = _problem("dd", n=8)
    op = p.operator(jnp.float64)
    b = _rand((8, 8), 1)
    counts, sizes = [], []
    for cycles in (5, 50):
        jaxpr = backward_jaxpr(_squared_solution(_mg(p, max_cycles=cycles), op), b)
        counts.append(primitive_counts(jaxpr))
        sizes.append(eqn_count(jaxpr))
    assert counts[0]["custom_linear_solve"] >= 1
    assert sizes[0] == sizes[1]


# --------------------------------------------------------------------------------------------
# as_preconditioner
# --------------------------------------------------------------------------------------------


def _complement_eigs(m, singular):
    """Eigenvalues of the symmetric part of ``m``, restricted to the zero-mean subspace when ``singular``."""
    sym = 0.5 * (m + m.T)
    if singular:
        q, _ = np.linalg.qr(np.eye(m.shape[0])[:, 1:] - 1.0 / m.shape[0])
        sym = q.T @ sym @ q
    return np.linalg.eigvalsh(sym)


SYMMETRIC_CONFIGS = ["V22_rbgs", "W11_rbgs", "V33_jacobi"]


@pytest.mark.parametrize("key", ["dd", "nn", "mixed"])
@pytest.mark.parametrize("config", SYMMETRIC_CONFIGS)
def test_mg_preconditioner_symmetric(config, key):
    """Symmetric preconditioner cycles are symmetric positive definite.

    The preconditioner cycle V(nu, nu) or W(nu, nu) (restriction ``P^T / 4``, reverse-order post-smoothing) gives a
    symmetric ``M^{-1} = (I - E) A^{-1}``: the error propagator is a palindromic product of A-self-adjoint factors
    (Trottenberg et al. 2001, section 2.4; Briggs, Henson and McCormick 2000, ch. 4-5). Materialized at n = 8:
    symmetric at round-off with scale the summed term magnitudes ``max_i sum_j |M_ij|`` (the largest magnitude of a
    sum ``M v`` with ``|v| <= 1``) and n_ops = 4000 as for the dense reference; positive eigenvalues (on the
    zero-mean subspace for Neumann); tagged symmetric and PSD.
    """
    p = _problem(key)
    op = _mg(p, **CYCLE_CONFIGS[config]).as_preconditioner(jnp.float64)
    assert lx.is_symmetric(op)
    assert lx.is_positive_semidefinite(op)
    assert op.in_structure() == jax.ShapeDtypeStruct((8, 8), jnp.float64)
    m = _materialize(op.mv, (8, 8))
    scale = float(np.max(np.sum(np.abs(m), axis=1)))
    asym = float(np.max(np.abs(m - m.T)))
    assert_roundoff(asym, scale=scale, n_ops=4000, dtype="float64", label=f"mg.precond.symmetry[{config}][{key}]")
    assert float(_complement_eigs(m, _singular(p)).min()) > 0.0


@pytest.mark.parametrize("config", ["V21_rbgs", "F11_rbgs", "V10_jacobi"])
def test_nonsymmetric_cycles_are_not_tagged(config):
    """Non-symmetric preconditioner cycles are not tagged.

    For the preconditioner cycle, unequal pre/post sweeps and the F-cycle (``E_V E_F`` with non-commuting factors)
    give a non-symmetric ``M^{-1}``: materialized at n = 16 (4 levels; at 3 levels the F-cycle degenerates to a
    V-cycle because both coarse visits end in the exact coarsest solve) the asymmetry exceeds the round-off bound of
    test_mg_preconditioner_symmetric, and the operator carries no symmetric tag (so CG rejects it).
    """
    p = _problem("dd", n=16)
    op = _mg(p, **CYCLE_CONFIGS[config]).as_preconditioner(jnp.float64)
    assert not lx.is_symmetric(op)
    assert not lx.is_positive_semidefinite(op)
    m = _materialize(op.mv, (16, 16))
    scale = float(np.max(np.sum(np.abs(m), axis=1)))
    asym = float(np.max(np.abs(m - m.T)))
    with pytest.raises(ToleranceError):
        assert_roundoff(asym, scale=scale, n_ops=4000, dtype="float64", label=f"mg.precond.asym[{config}]")


@pytest.mark.slow
@pytest.mark.parametrize("n", [32, 64])
def test_mg_preconditioned_cg_reduces_steps(n):
    """The symmetric V(2,2) preconditioner reduces CG steps.

    One symmetric V(2,2) preconditioner cycle (an h-independent spectral equivalence, Briggs, Henson and McCormick
    2000, ch. 4) lets CG reach the P02-C07 componentwise criterion at the P02-C07 levels n = 32, 64 in fewer steps
    than plain CG.
    """
    p = _problem("dd", n=n)
    op = p.operator(jnp.float64)
    b = _rand((n, n), 0)
    pre = _mg(p).as_preconditioner(jnp.float64)
    plain = CG(rtol=REQUESTED_RTOL, atol=REQUESTED_ATOL).solve(op, b)
    precond = CG(rtol=REQUESTED_RTOL, atol=REQUESTED_ATOL, preconditioner=pre).solve(op, b)
    x = precond.value
    r = np.abs(np.asarray(b - p.apply(x)))
    defect = float(np.max(np.maximum(r - REQUESTED_RTOL * np.abs(np.asarray(b)), 0.0)))
    scale = float(np.max(np.asarray(p.apply_abs(x) + jnp.abs(b))))
    assert_roundoff(
        defect,
        scale=scale,
        n_ops=6,
        dtype="float64",
        label=f"mg.precond.cg.n{n}:steps={int(precond.num_steps)},plain={int(plain.num_steps)}",
    )
    assert bool(precond.converged)
    assert int(precond.num_steps) < int(plain.num_steps)
