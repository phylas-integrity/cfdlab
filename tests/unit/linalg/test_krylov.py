"""Unit tests of cfdlab.linalg.krylov (P02-C07; contract phase-02 sections 4.3, 10, 14 row 5).

Laws checked: the cell-centered Dirichlet Poisson operator is symmetric positive definite with the
analytic spectrum (Golub and Van Loan 2013, section 4.1; Schumann and Sweet 1988), which is what
CG requires (Hestenes and Stiefel 1952); CG, GMRES and BiCGStab reach the requested componentwise
residual ``|r_i| <= atol + rtol |b_i|`` up to the round-off of evaluating the residual (Higham 2002,
section 3.5; Saad and Schultz 1986; van der Vorst 1992); the lineax primitive carries implicit
derivatives (Rader, Lyons and Kidger 2023).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.bc.ghost import Dirichlet, GhostBC
from cfdlab.core.field import make_field
from cfdlab.core.interfaces import AbstractLinearSolver, LinearSolution
from cfdlab.fd.derivative import Derivative
from cfdlab.fd.upwind import UpwindDifference
from cfdlab.grids.uniform import UniformGrid
from cfdlab.linalg.krylov import CG, GMRES, BiCGStab
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

REQUESTED_RTOL = 1.0e-10
REQUESTED_ATOL = 0.0
# Named solver settings for the unit checklist (not tolerances of an assertion).
RTOL_1E9, RTOL_1E10, RTOL_1E12, RTOL_1E13, RTOL_1E14 = 1.0e-9, 1.0e-10, 1.0e-12, 1.0e-13, 1.0e-14
RTOL_FP32 = 1.0e-4
ATOL_1E8, ATOL_1E11 = 1.0e-8, 1.0e-11
ZERO_TOL = 0.0
NEG_TOL = -1.0
NU = 0.05
ADVECTION = (1.0, 0.5)
D = "dirichlet"
TAGS = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})


def _problem(n):
    grid = UniformGrid(shape=(n, n), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=1)
    return PoissonProblem(grid=grid, kinds=((D, D), (D, D)), sigma=0.0)


def _zero(x, t, params):
    return jnp.zeros((*x.shape[:-1], 1), dtype=x.dtype)


def _nonsym_apply(problem):
    """Build nu (-Lap_h u) + sum_d a_d upwind(u) with homogeneous Dirichlet ghost rules (contract P02-C07)."""
    grid = problem.grid
    bc = GhostBC(rules=tuple((Dirichlet(_zero), Dirichlet(_zero)) for _ in range(2)), order=2)

    def apply(u):
        field = make_field(u[..., None], grid, "cell", ("u",))
        out = NU * problem.apply(u)
        for d in range(2):
            term = Derivative(UpwindDifference(1, d, +1), bc)(field, 0.0, None).data[..., 0]
            out = out + ADVECTION[d] * term
        return out

    return apply


def _nonsym_apply_abs(problem):
    """|A||x| for the nonsymmetric operator: absolute weights on |x|, Dirichlet ghost |x_g| = |x_0|."""
    h = problem.grid.spacing

    def apply_abs(x):
        ax = jnp.abs(x)
        out = NU * problem.apply_abs(x)
        for d in range(2):
            first = jax.lax.slice_in_dim(ax, 0, 1, axis=d)
            shifted = jnp.concatenate([first, jax.lax.slice_in_dim(ax, 0, ax.shape[d] - 1, axis=d)], axis=d)
            out = out + abs(ADVECTION[d]) * (ax + shifted) / float(h[d])
        return out

    return apply_abs


def _rhs(n, dtype=jnp.float64):
    return jax.random.normal(jax.random.key(0), (n, n), dtype)


def _spd_op(n, dtype):
    """1D Dirichlet Laplacian plus 3 I (symmetric positive definite), tagged for CG."""
    a = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1) + 3.0 * np.eye(n)
    return lx.MatrixLinearOperator(jnp.asarray(a, dtype=dtype), tags=TAGS)


def _spd_rhs(n, dtype):
    return jnp.asarray(np.random.default_rng(5).uniform(0.5, 1.5, size=n), dtype=dtype)


def _make(name, **kw):
    cls = {"cg": CG, "gmres": GMRES, "bicgstab": BiCGStab}[name]
    if name == "gmres":
        kw.setdefault("restart", 50)
        kw.setdefault("stagnation_iters", 50)
    return cls(**kw)


SOLVERS = ["cg", "gmres", "bicgstab"]


# --------------------------------------------------------------------------------------------
# P02-C07 criterion tests
# --------------------------------------------------------------------------------------------


def test_poisson_is_spd():
    """P02-C07: n = 16 Dirichlet Poisson Jacobian is symmetric, its spectrum is the analytic tensor sum, positive."""
    n = 16
    problem = _problem(n)
    a = np.asarray(jax.jacfwd(lambda v: problem.apply(v.reshape(n, n)).reshape(n * n))(jnp.zeros(n * n)))
    assert a.shape == (256, 256)
    assert_roundoff(
        float(np.max(np.abs(a - a.T))),
        scale=float(np.max(np.abs(a))),
        n_ops=1,
        dtype="float64",
        label="krylov.poisson16.symmetry",
    )
    h = 1.0 / n
    k = np.arange(1, n + 1)
    s = np.sin(np.pi * k / (2 * n)) ** 2
    analytic = np.sort(((4.0 / h**2) * (s[:, None] + s[None, :])).ravel())
    eig = np.linalg.eigvalsh(a)
    lam_max = float(analytic[-1])
    assert_roundoff(
        float(np.max(np.abs(eig - analytic))),
        scale=lam_max,
        n_ops=256,
        dtype="float64",
        label="krylov.poisson16.spectrum",
    )
    assert float(eig[0]) > 0.0
    op = problem.operator(jnp.float64)
    assert lx.is_symmetric(op)
    assert lx.is_positive_semidefinite(op)


@pytest.mark.parametrize("n", [32, 64])
def test_operator_passed_to_cg_is_spd(n):
    """P02-C07: the operator given to CG.solve at each level is tagged and <Ax,y> = <x,Ay> at summed-term scale."""
    problem = _problem(n)
    op = problem.operator(jnp.float64)
    assert lx.is_symmetric(op)
    assert lx.is_positive_semidefinite(op)
    kx, ky = jax.random.split(jax.random.key(3))
    x = jax.random.normal(kx, (n, n))
    y = jax.random.normal(ky, (n, n))
    ax, ay = problem.apply(x), problem.apply(y)
    defect = float(jnp.sum(ax * y) - jnp.sum(x * ay))
    scale = float(jnp.sum(problem.apply_abs(x) * jnp.abs(y)) + jnp.sum(jnp.abs(x) * problem.apply_abs(y)))
    assert_roundoff(defect, scale=scale, n_ops=n * n + 6, dtype="float64", label=f"krylov.cg_operator.symmetry:n={n}")
    assert float(jnp.sum(ax * x)) > 0.0
    sol = CG(rtol=REQUESTED_RTOL, atol=REQUESTED_ATOL).solve(op, _rhs(n))
    assert bool(sol.converged)


def test_cg_rejects_untagged_operator():
    """CG.solve raises ValueError (trace time) for an operator without the symmetric and PSD tags."""
    problem = _problem(8)
    structure = jax.ShapeDtypeStruct((8, 8), jnp.float64)
    untagged = lx.FunctionLinearOperator(problem.apply, structure)
    only_sym = lx.FunctionLinearOperator(problem.apply, structure, tags=frozenset({lx.symmetric_tag}))
    for op in (untagged, only_sym):
        with pytest.raises(ValueError, match="symmetric"):
            CG(rtol=REQUESTED_RTOL, atol=REQUESTED_ATOL).solve(op, _rhs(8))


@pytest.mark.parametrize("n", [32, 64])
@pytest.mark.parametrize("name", SOLVERS)
def test_requested_residual_reached(name, n):
    """P02-C07: each Krylov solver meets |r_i| <= atol + rtol |b_i| up to the round-off of the residual evaluation."""
    problem = _problem(n)
    b = _rhs(n)
    structure = jax.ShapeDtypeStruct((n, n), jnp.float64)
    if name == "cg":
        op = problem.operator(jnp.float64)
        apply, apply_abs = problem.apply, problem.apply_abs
    else:
        apply, apply_abs = _nonsym_apply(problem), _nonsym_apply_abs(problem)
        op = lx.FunctionLinearOperator(apply, structure)
    sol = _make(name, rtol=REQUESTED_RTOL, atol=REQUESTED_ATOL).solve(op, b)
    assert isinstance(sol, LinearSolution)
    x = sol.value
    r = np.asarray(b - apply(x))
    bb = np.abs(np.asarray(b))
    defect = float(np.max(np.maximum(np.abs(r) - (REQUESTED_ATOL + REQUESTED_RTOL * bb), 0.0)))
    scale = float(np.max(np.asarray(apply_abs(x)) + bb))
    assert_roundoff(defect, scale=scale, n_ops=6, dtype="float64", label=f"krylov.{name}.residual_defect:n={n}")
    assert bool(sol.converged)
    assert int(sol.num_steps) >= 1
    assert_roundoff(
        float(sol.residual_norm) - float(np.max(np.abs(r))),
        scale=scale,
        n_ops=6,
        dtype="float64",
        label=f"krylov.{name}.residual_norm_consistency:n={n}",
    )


@pytest.mark.parametrize("name", SOLVERS)
def test_residual_norm_has_no_tangent(name):
    """``residual_norm`` is a non-differentiable diagnostic: its JVP w.r.t. b is exactly 0 (stop_gradient).

    The solve stops at the relative tolerance with a nonzero residual r = b - A x; a live ``b`` in ``max |r|``
    would contribute the tangent ``sign(r_i) db_i`` at the maximizing entry.
    """
    n = 8
    problem = _problem(n)
    if name == "cg":
        op = problem.operator(jnp.float64)
    else:
        op = lx.FunctionLinearOperator(_nonsym_apply(problem), jax.ShapeDtypeStruct((n, n), jnp.float64))
    solver = _make(name, rtol=REQUESTED_RTOL, atol=REQUESTED_ATOL, max_steps=200)

    def norm(bb):
        return solver.solve(op, bb).residual_norm

    b = _rhs(n)
    primal, tangent = jax.jvp(norm, (b,), (b,))
    assert float(primal) > 0.0
    assert float(tangent) == 0.0


def test_nonsymmetric_operator_matches_hand_formula():
    """The test operator equals nu(-Lap_h u) + a_d (u_i - u_{i-1})/h with Dirichlet ghost -u_0 (hand formula)."""
    n = 8
    problem = _problem(n)
    u = _rhs(n)
    h = 1.0 / n
    out = NU * problem.apply(u)
    for d in range(2):
        low = jnp.concatenate(
            [-jax.lax.slice_in_dim(u, 0, 1, axis=d), jax.lax.slice_in_dim(u, 0, n - 1, axis=d)], axis=d
        )
        out = out + ADVECTION[d] * (u - low) / h
    assert_array_roundoff(_nonsym_apply(problem)(u), out, n_ops=8, dtype="float64", label="krylov.nonsym_hand")


# --------------------------------------------------------------------------------------------
# unit checklist
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", SOLVERS)
def test_hand_value_2x2(name):
    """[[2,1],[1,3]] x = [5,10] has x = [1,3] (exact in 2 Krylov steps); statistics fields are scalars."""
    a = lx.MatrixLinearOperator(jnp.array([[2.0, 1.0], [1.0, 3.0]]), tags=TAGS)
    sol = _make(name, rtol=RTOL_1E12, atol=ZERO_TOL).solve(a, jnp.array([5.0, 10.0]))
    assert isinstance(sol, LinearSolution)
    assert sol.value.shape == (2,)
    assert sol.num_steps.shape == ()
    assert sol.residual_norm.shape == ()
    assert sol.converged.shape == ()
    assert bool(sol.converged)
    # n_ops: a 2 x 2 solve in at most 3 Krylov iterations of about 8 operations each, absorbed as 100
    assert_array_roundoff(sol.value, np.array([1.0, 3.0]), n_ops=100, dtype="float64", label=f"krylov.{name}.hand")


def test_classes_are_abstract_linear_solvers_and_defaults():
    """All three implement AbstractLinearSolver; defaults are documented values."""
    for s in (CG(), GMRES(), BiCGStab()):
        assert isinstance(s, AbstractLinearSolver)
        assert s.preconditioner is None
        assert s.throw is True
        assert s.max_steps is None
    g = GMRES()
    assert g.restart == 20
    assert g.stagnation_iters == 20


@pytest.mark.parametrize("name", SOLVERS)
def test_x0_honored(name):
    """Starting from the exact solution takes no more iterations than one; from zero it takes several."""
    n = 16
    op, b = _spd_op(n, jnp.float64), _spd_rhs(n, jnp.float64)
    solver = _make(name, rtol=RTOL_1E10, atol=ZERO_TOL)
    cold = solver.solve(op, b)
    exact = jnp.linalg.solve(op.as_matrix(), b)
    warm = solver.solve(op, b, x0=exact)
    assert int(cold.num_steps) > 2
    assert int(warm.num_steps) <= 2
    assert int(warm.num_steps) < int(cold.num_steps)


@pytest.mark.parametrize("name", SOLVERS)
def test_preconditioner_option_used(name):
    """A diagonal system with the exact inverse-diagonal preconditioner converges in one step (Saad 2003, ch. 9)."""
    n = 16
    d = jnp.linspace(1.0, 1.0e4, n)
    op = lx.DiagonalLinearOperator(d)
    op = lx.TaggedLinearOperator(op, TAGS)
    pre = lx.TaggedLinearOperator(lx.DiagonalLinearOperator(1.0 / d), TAGS)
    b = _spd_rhs(n, jnp.float64)
    # GMRES restart 3 < n: the plain solve needs many cycles, the preconditioned one is the identity system
    extra = {"restart": 3, "max_steps": 40, "throw": False} if name == "gmres" else {}
    plain = _make(name, rtol=RTOL_1E10, atol=ZERO_TOL, **extra).solve(op, b)
    precond = _make(name, rtol=RTOL_1E10, atol=ZERO_TOL, preconditioner=pre, **extra).solve(op, b)
    assert bool(precond.converged)
    # GMRES counts a residual-forming pass, one cycle and a confirming pass (3); CG and BiCGStab at most 2
    assert int(precond.num_steps) <= (3 if name == "gmres" else 2)
    assert int(plain.num_steps) > int(precond.num_steps)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", SOLVERS)
def test_dtype_preserved_and_jit_equals_eager(name, dtype):
    """float32 stays float32, float64 stays float64; jit and eager follow the same iteration to round-off."""
    n = 16
    op, b = _spd_op(n, dtype), _spd_rhs(n, dtype)
    rtol = RTOL_FP32 if dtype == jnp.float32 else RTOL_1E10
    solver = _make(name, rtol=rtol, atol=ZERO_TOL)
    eager = solver.solve(op, b)
    jitted = jax.jit(lambda b_: solver.solve(op, b_).value)(b)
    assert eager.value.dtype == dtype
    assert eager.residual_norm.dtype == dtype
    assert jitted.dtype == dtype
    label = "float32" if dtype == jnp.float32 else "float64"
    # n_ops: the iteration count times about 10 operations per iteration, absorbed as 10 * steps
    assert_array_roundoff(
        jitted, eager.value, n_ops=10 * int(eager.num_steps), dtype=label, label=f"krylov.{name}.jit:{label}"
    )


@pytest.mark.parametrize("name", SOLVERS)
def test_vmap_over_rhs(name):
    """Batching with vmap over right-hand sides equals the stacked per-rhs solves to round-off."""
    n = 16
    op = _spd_op(n, jnp.float64)
    solver = _make(name, rtol=RTOL_1E10, atol=ZERO_TOL)
    bs = jnp.stack([_spd_rhs(n, jnp.float64), 2.0 * _spd_rhs(n, jnp.float64) + 1.0, -_spd_rhs(n, jnp.float64)])
    out = jax.vmap(lambda b: solver.solve(op, b).value)(bs)
    assert out.shape == (3, n)
    ref = jnp.stack([solver.solve(op, b).value for b in bs])
    # n_ops: 20 iterations of about 10 operations; batched lanes keep iterating until all converge
    assert_array_roundoff(out, ref, n_ops=200, dtype="float64", label=f"krylov.{name}.vmap")


@pytest.mark.parametrize("name", SOLVERS)
def test_no_retrace(name):
    """Repeated jitted solves with equal shapes trace once (eqx.debug.assert_max_traces)."""
    n = 16
    op, b = _spd_op(n, jnp.float64), _spd_rhs(n, jnp.float64)
    solver = _make(name, rtol=RTOL_1E10, atol=ZERO_TOL)

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(b_):
        return solver.solve(op, b_).value

    f = jax.jit(run)
    for k in range(3):
        f(b + 0.1 * k)


@pytest.mark.parametrize("name", SOLVERS)
def test_check_grads_wrt_rhs(name):
    """Forward and reverse derivatives w.r.t. b (implicit differentiation) pass check_grads to order 1 (float64)."""
    n = 6
    op = _spd_op(n, jnp.float64)
    solver = _make(name, rtol=RTOL_1E13, atol=ZERO_TOL)
    check_grads(lambda b_: solver.solve(op, b_).value, (_spd_rhs(n, jnp.float64),), order=1, modes=["fwd", "rev"])


def test_backward_uses_linear_solve_primitive():
    """The backward pass of a Krylov solve is another lineax linear_solve, not unrolled iterations (design 4.3)."""
    op, b = _spd_op(6, jnp.float64), _spd_rhs(6, jnp.float64)
    solver = CG(rtol=RTOL_1E12, atol=ZERO_TOL)
    jaxpr = str(jax.make_jaxpr(jax.grad(lambda b_: jnp.sum(solver.solve(op, b_).value ** 2)))(b))
    assert "linear_solve" in jaxpr


def test_adjoint_matches_analytic():
    """d/db sum x^2 = 2 A^{-T} x for x = A^{-1} b, to the solver tolerance, in max norm relative to |g|."""
    n = 6
    op, b = _spd_op(n, jnp.float64), _spd_rhs(n, jnp.float64)
    g = jax.grad(lambda b_: jnp.sum(CG(rtol=RTOL_1E13, atol=ZERO_TOL).solve(op, b_).value ** 2))(b)
    a = np.asarray(op.as_matrix())
    x = np.linalg.solve(a, np.asarray(b))
    ref = 2.0 * np.linalg.solve(a.T, x)
    # n_ops: two CG solves of at most n = 6 iterations (about 10 operations each) plus the dense reference
    assert_array_roundoff(g, ref, n_ops=200, dtype="float64", label="krylov.adjoint")


INVALID = {
    "cg_rtol": (lambda: CG(rtol=NEG_TOL, atol=ATOL_1E8), "rtol"),
    "cg_atol": (lambda: CG(rtol=ATOL_1E8, atol=NEG_TOL), "atol"),
    "cg_max_steps": (lambda: CG(max_steps=0), "max_steps"),
    "cg_all_unset": (lambda: CG(rtol=ZERO_TOL, atol=ZERO_TOL, max_steps=None), "at least one"),
    "gmres_rtol": (lambda: GMRES(rtol=NEG_TOL), "rtol"),
    "gmres_atol": (lambda: GMRES(atol=NEG_TOL), "atol"),
    "gmres_max_steps": (lambda: GMRES(max_steps=0), "max_steps"),
    "gmres_all_unset": (lambda: GMRES(rtol=ZERO_TOL, atol=ZERO_TOL), "at least one"),
    "gmres_restart": (lambda: GMRES(restart=0), "restart"),
    "gmres_stagnation": (lambda: GMRES(stagnation_iters=0), "stagnation_iters"),
    "bicgstab_rtol": (lambda: BiCGStab(rtol=NEG_TOL), "rtol"),
    "bicgstab_atol": (lambda: BiCGStab(atol=NEG_TOL), "atol"),
    "bicgstab_max_steps": (lambda: BiCGStab(max_steps=-3), "max_steps"),
    "bicgstab_all_unset": (lambda: BiCGStab(rtol=ZERO_TOL, atol=ZERO_TOL), "at least one"),
}


@pytest.mark.parametrize("case", list(INVALID))
def test_invalid_config_raises(case):
    """Every __check_init__ rule raises ValueError naming the offending field."""
    make, match = INVALID[case]
    with pytest.raises(ValueError, match=match):
        make()


def test_max_steps_alone_is_valid():
    """Zero tolerances with max_steps set are accepted (fixed iteration count)."""
    assert CG(rtol=ZERO_TOL, atol=ZERO_TOL, max_steps=5).max_steps == 5


def test_max_steps_exhausted_reports_unconverged():
    """throw=False with too few steps returns converged False and num_steps = max_steps."""
    op, b = _spd_op(16, jnp.float64), _spd_rhs(16, jnp.float64)
    sol = CG(rtol=RTOL_1E14, atol=ZERO_TOL, max_steps=2, throw=False).solve(op, b)
    assert not bool(sol.converged)
    assert int(sol.num_steps) == 2


def test_as_lineax_round_trip():
    """as_lineax returns the lineax solver with the same tolerances, steps and GMRES fields."""
    c = CG(rtol=RTOL_1E9, atol=ATOL_1E11, max_steps=77).as_lineax()
    assert isinstance(c, lx.CG)
    assert (c.rtol, c.atol, c.max_steps) == (1.0e-9, 1.0e-11, 77)
    g = GMRES(rtol=RTOL_1E9, atol=ATOL_1E11, max_steps=9, restart=7, stagnation_iters=3).as_lineax()
    assert isinstance(g, lx.GMRES)
    assert (g.rtol, g.atol, g.max_steps, g.restart, g.stagnation_iters) == (1.0e-9, 1.0e-11, 9, 7, 3)
    b = BiCGStab(rtol=RTOL_1E9, atol=ZERO_TOL).as_lineax()
    assert isinstance(b, lx.BiCGStab)
    assert (b.rtol, b.atol, b.max_steps) == (1.0e-9, 0.0, None)
    op, rhs = _spd_op(6, jnp.float64), _spd_rhs(6, jnp.float64)
    direct = lx.linear_solve(op, rhs, CG(rtol=RTOL_1E12, atol=ZERO_TOL).as_lineax()).value
    wrapped = CG(rtol=RTOL_1E12, atol=ZERO_TOL).solve(op, rhs).value
    assert bool(jnp.all(direct == wrapped))
