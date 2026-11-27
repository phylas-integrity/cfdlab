"""Unit tests for cfdlab.nonlinear.jfnk (NewtonSolver, JFNK, RootSolution on optimistix with ImplicitAdjoint).

Models are local: the scalar equation ``y^2 - a = 0`` and the Bratu residual ``-Lap u - lam e^u`` built from
``PoissonProblem`` (Bratu 1914; Kelley 2003, doi:10.1137/1.9780898718898).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

import cfdlab.nonlinear.jfnk as jfnk_mod
from cfdlab.core.interfaces import AbstractNonlinearSolver
from cfdlab.grids.uniform import UniformGrid
from cfdlab.linalg.dense import DenseLU
from cfdlab.linalg.krylov import CG, GMRES, BiCGStab
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.nonlinear.jfnk import JFNK, NewtonSolver, RootSolution
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

# requested solver tolerances (they configure a solver, they are not assertion tolerances)
NEWTON_RTOL = 1.0e-11
NEWTON_ATOL = 1.0e-11
KRYLOV_RTOL = 0.0
KRYLOV_ATOL = 1.0e-12
ADJOINT_RTOL = 1.0e-10
ADJOINT_ATOL = 1.0e-14
F32_TOL = 1.0e-5
REQUESTED_TOL = 1.0e-6
ZERO_TOL = 0.0
MAX_STEPS = 50
LAM = 6.0
N_BRATU = 8


def _newton(linear="lu", *, throw=True, max_steps=MAX_STEPS, rtol=NEWTON_RTOL, atol=NEWTON_ATOL):
    ls = {"lu": DenseLU(throw=False), "gmres": GMRES(rtol=ADJOINT_RTOL, atol=ADJOINT_ATOL, max_steps=200)}[linear]
    return NewtonSolver(
        rtol=rtol, atol=atol, max_steps=max_steps, linear_solver=ls, adjoint_solver=DenseLU(throw=False), throw=throw
    )


def _gmres(rtol=KRYLOV_RTOL, atol=KRYLOV_ATOL):
    return GMRES(rtol=rtol, atol=atol, max_steps=50, restart=20, stagnation_iters=20, throw=False)


def _jfnk(*, throw=True, max_steps=MAX_STEPS, krylov=None):
    return JFNK(
        rtol=NEWTON_RTOL,
        atol=NEWTON_ATOL,
        max_steps=max_steps,
        krylov=_gmres() if krylov is None else krylov,
        adjoint_krylov=GMRES(rtol=ADJOINT_RTOL, atol=ADJOINT_ATOL, max_steps=200, throw=False),
        throw=throw,
    )


def _square(y, a):
    """Scalar model y^2 - a (root sqrt(a))."""
    return y * y - a


def _problem(n=N_BRATU):
    g = UniformGrid(shape=(n, n), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=1)
    return PoissonProblem(grid=g, kinds=(("dirichlet", "dirichlet"), ("dirichlet", "dirichlet")), sigma=0.0)


def _bratu(u, params):
    """Bratu residual -Lap_h u - lam e^u with params = (PoissonProblem, lam)."""
    problem, lam = params
    return problem.apply(u) - lam * jnp.exp(u)


def _bratu_scale(u, params):
    """Return the summed term magnitudes of the Bratu residual at u."""
    problem, lam = params
    return float(jnp.max(problem.apply_abs(u) + lam * jnp.exp(u)))


# ---------------------------------------------------------------------------------------------------------------
# hand values and fields


@pytest.mark.parametrize("name", ["newton", "jfnk"])
def test_scalar_root_hand_value_and_fields(name):
    """Newton on y^2 = 2 from y0 = 1 converges to sqrt 2 (quadratic Newton; Kelley 2003); fields are well formed."""
    solver = _newton() if name == "newton" else _jfnk()
    sol = solver.root_with_stats(_square, jnp.asarray(1.0), jnp.asarray(2.0))
    assert isinstance(solver, AbstractNonlinearSolver)
    assert isinstance(sol, RootSolution)
    assert sol.value.shape == ()
    assert_roundoff(
        float(sol.value) - np.sqrt(2.0), scale=np.sqrt(2.0), n_ops=8, dtype="float64", label=f"{name}.sqrt2"
    )
    assert bool(sol.converged)
    assert sol.converged.shape == ()
    assert sol.num_steps.shape == ()
    assert sol.residual_norm.shape == ()
    assert 1 <= int(sol.num_steps) <= 8
    assert_roundoff(float(sol.residual_norm), scale=2.0, n_ops=8, dtype="float64", label=f"{name}.sqrt2.residual")


@pytest.mark.parametrize("name", ["newton", "jfnk"])
def test_residual_norm_has_no_tangent(name):
    """``residual_norm`` is a non-differentiable diagnostic: its JVP w.r.t. params is exactly 0 (stop_gradient).

    Two Newton steps on y^2 = a leave a nonzero residual |y^2 - a|, whose derivative in ``a`` is -sign(r) != 0
    when ``params`` stays live in the norm; under stop_gradient of the whole norm the tangent is 0.
    """
    solver = _newton(throw=False, max_steps=2) if name == "newton" else _jfnk(throw=False, max_steps=2)

    def norm(a):
        return solver.root_with_stats(_square, jnp.asarray(1.0), a).residual_norm

    primal, tangent = jax.jvp(norm, (jnp.asarray(2.0),), (jnp.asarray(1.0),))
    assert float(primal) > 0.0
    assert float(tangent) == 0.0


def test_root_equals_root_with_stats_value():
    """``root`` returns exactly the value of ``root_with_stats`` (same driver)."""
    solver = _newton()
    a = jnp.asarray(3.0)
    v1 = solver.root(_square, jnp.asarray(1.0), a)
    v2 = solver.root_with_stats(_square, jnp.asarray(1.0), a).value
    assert bool(v1 == v2)


def test_affine_residual_solved_in_few_steps():
    """An affine residual A y - b is solved by one Newton step (the Newton model is exact)."""
    a = jnp.array([[2.0, 1.0], [1.0, 3.0]])
    b = jnp.array([5.0, 10.0])
    sol = _newton().root_with_stats(lambda y, p: p[0] @ y - p[1], jnp.zeros(2), (a, b))
    assert_array_roundoff(sol.value, np.array([1.0, 3.0]), n_ops=6, dtype="float64", label="newton.affine")
    assert bool(sol.converged)
    assert int(sol.num_steps) <= 2


def test_pytree_state():
    """A dict state {p, q} with p^2 = a, q = 2 p solves to p = sqrt a, q = 2 sqrt a and keeps its structure."""

    def fn(y, a):
        return {"p": y["p"] ** 2 - a, "q": y["q"] - 2.0 * y["p"]}

    y0 = {"p": jnp.asarray(1.0), "q": jnp.asarray(0.0)}
    out = _newton().root(fn, y0, jnp.asarray(4.0))
    assert set(out) == {"p", "q"}
    assert_roundoff(float(out["p"]) - 2.0, scale=2.0, n_ops=8, dtype="float64", label="newton.pytree.p")
    assert_roundoff(float(out["q"]) - 4.0, scale=4.0, n_ops=8, dtype="float64", label="newton.pytree.q")


@pytest.mark.parametrize("name", ["newton", "newton_gmres", "jfnk", "jfnk_bicgstab"])
def test_bratu_residual_at_roundoff(name):
    """Bratu -Lap u = lam e^u, lam = 6, n = 8, from u0 = 0: residual at round-off of the term magnitudes."""
    params = (_problem(), jnp.asarray(LAM))
    solver = {
        "newton": _newton(),
        "newton_gmres": _newton("gmres"),
        "jfnk": _jfnk(),
        "jfnk_bicgstab": _jfnk(krylov=BiCGStab(rtol=KRYLOV_RTOL, atol=KRYLOV_ATOL, max_steps=200, throw=False)),
    }[name]
    sol = solver.root_with_stats(_bratu, jnp.zeros((N_BRATU, N_BRATU)), params)
    assert bool(sol.converged)
    assert sol.value.shape == (N_BRATU, N_BRATU)
    scale = _bratu_scale(sol.value, params)
    # the residual is the dense/Krylov solution defect of the last Newton step: 8 operations on the term magnitudes
    assert_roundoff(float(sol.residual_norm), scale=scale, n_ops=8, dtype="float64", label=f"bratu.{name}.n8")
    recomputed = float(jnp.max(jnp.abs(_bratu(sol.value, params))))
    assert_roundoff(float(sol.residual_norm) - recomputed, scale=scale, n_ops=8, dtype="float64", label=f"{name}.norm")


def test_bratu_solution_is_positive_and_symmetric():
    """The minimal Bratu solution at lam = 6 is positive (maximum principle) and symmetric under x <-> 1 - x."""
    params = (_problem(), jnp.asarray(LAM))
    u = _newton().root(_bratu, jnp.zeros((N_BRATU, N_BRATU)), params)
    assert bool(jnp.all(u > 0.0))
    scale = float(jnp.max(jnp.abs(u)))
    assert_array_roundoff(u, u[::-1, :], n_ops=64, dtype="float64", label="bratu.symmetry")
    assert scale > 0.1


# ---------------------------------------------------------------------------------------------------------------
# termination behavior


def test_max_steps_exhausted_reports_unconverged():
    """``max_steps = 1`` with ``throw = False`` returns converged False and a residual above the converged one."""
    params = (_problem(), jnp.asarray(LAM))
    solver = _newton(throw=False, max_steps=1)
    sol = solver.root_with_stats(_bratu, jnp.zeros((N_BRATU, N_BRATU)), params)
    assert not bool(sol.converged)
    assert int(sol.num_steps) == 1
    full = _newton().root_with_stats(_bratu, jnp.zeros((N_BRATU, N_BRATU)), params)
    assert float(sol.residual_norm) > 1e3 * float(full.residual_norm)


def test_max_steps_exhausted_throw_true_raises():
    """``throw = True`` raises when the step budget is exhausted (optimistix error)."""
    params = (_problem(), jnp.asarray(LAM))
    with pytest.raises(Exception, match="maximum number of steps"):
        _newton(throw=True, max_steps=1).root(_bratu, jnp.zeros((N_BRATU, N_BRATU)), params)


def test_newton_built_with_cauchy_termination(monkeypatch):
    """The optimistix solver both classes build has cauchy_termination True (optimistix #221, solvers.md (ii))."""
    built = []
    real = jfnk_mod.optx.Newton

    def spy(*args, **kwargs):
        solver = real(*args, **kwargs)
        built.append(solver)
        return solver

    monkeypatch.setattr(jfnk_mod.optx, "Newton", spy)
    a = jnp.asarray(2.0)
    _newton().root(_square, jnp.asarray(1.0), a)
    _jfnk().root(_square, jnp.asarray(1.0), a)
    assert len(built) == 2
    assert all(s.cauchy_termination is True for s in built)
    assert (
        jfnk_mod._make_newton(REQUESTED_TOL, REQUESTED_TOL, DenseLU(throw=False).as_lineax()).cauchy_termination is True
    )


# ---------------------------------------------------------------------------------------------------------------
# jit, dtype, vmap, retracing


@pytest.mark.parametrize("name", ["newton", "jfnk"])
def test_jit_matches_eager(name):
    """Jit and eager agree on the Bratu root to round-off of the term magnitudes."""
    params = (_problem(4), jnp.asarray(LAM))
    solver = _newton() if name == "newton" else _jfnk()
    u0 = jnp.zeros((4, 4))
    eager = solver.root(_bratu, u0, params)
    jitted = eqx.filter_jit(lambda u, p: solver.root(_bratu, u, p))(u0, params)
    assert_array_roundoff(jitted, eager, n_ops=64, dtype="float64", label=f"{name}.jit")


@pytest.mark.parametrize("name", ["newton", "jfnk"])
def test_float32_stays_float32(name):
    """A float32 initial guess and parameter give a float32 root and float32 residual (dtype-generic code)."""
    kw = {"rtol": F32_TOL, "atol": F32_TOL}
    if name == "newton":
        solver = NewtonSolver(
            max_steps=MAX_STEPS,
            linear_solver=DenseLU(throw=False),
            adjoint_solver=DenseLU(throw=False),
            throw=False,
            **kw,
        )
    else:
        solver = JFNK(
            max_steps=MAX_STEPS,
            krylov=_gmres(KRYLOV_RTOL, F32_TOL),
            adjoint_krylov=_gmres(KRYLOV_RTOL, F32_TOL),
            throw=False,
            **kw,
        )
    sol = solver.root_with_stats(_square, jnp.asarray(1.0, jnp.float32), jnp.asarray(2.0, jnp.float32))
    assert sol.value.dtype == jnp.float32
    assert sol.residual_norm.dtype == jnp.float32
    assert_roundoff(
        float(sol.value) - float(np.sqrt(np.float32(2.0))), scale=1.5, n_ops=8, dtype="float32", label=f"{name}.f32"
    )


def test_vmap_over_parameters():
    """Vmap over the parameter a of y^2 = a returns sqrt(a) for every entry."""
    a = jnp.array([1.0, 2.0, 4.0, 9.0])
    roots = jax.vmap(lambda ai: _newton().root(_square, jnp.asarray(2.0), ai))(a)
    assert roots.shape == (4,)
    assert_array_roundoff(roots, np.sqrt(np.asarray(a)), n_ops=8, dtype="float64", label="newton.vmap")


@pytest.mark.parametrize("name", ["newton", "jfnk"])
def test_no_retrace(name):
    """Repeated jitted solves with equal shapes trace once (eqx.debug.assert_max_traces)."""
    solver = _newton() if name == "newton" else _jfnk()

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(y0, a):
        return solver.root(_square, y0, a)

    solve = eqx.filter_jit(run)
    for a in (2.0, 3.0, 5.0):
        solve(jnp.asarray(1.0), jnp.asarray(a))


# ---------------------------------------------------------------------------------------------------------------
# differentiation (ImplicitAdjoint)


@pytest.mark.parametrize("name", ["newton", "jfnk"])
def test_grad_wrt_params_hand_value(name):
    """Derivative d sqrt(a)/da = 1 / (2 sqrt a) by implicit differentiation, reverse and forward mode."""
    solver = _newton() if name == "newton" else _jfnk()
    a = jnp.asarray(2.0)

    def root(a_):
        return solver.root(_square, jnp.asarray(1.0), a_)

    exact = 1.0 / (2.0 * np.sqrt(2.0))
    assert_roundoff(float(jax.grad(root)(a)) - exact, scale=exact, n_ops=8, dtype="float64", label=f"{name}.grad.rev")
    assert_roundoff(float(jax.jacfwd(root)(a)) - exact, scale=exact, n_ops=8, dtype="float64", label=f"{name}.grad.fwd")


@pytest.mark.parametrize("name", ["newton", "jfnk"])
def test_check_grads_bratu_wrt_lambda(name):
    """Forward and reverse derivatives of the Bratu root w.r.t. lam pass check_grads to order 1 (float64)."""
    solver = _newton() if name == "newton" else _jfnk()
    problem = _problem(4)

    def root(lam):
        return solver.root(_bratu, jnp.zeros((4, 4)), (problem, lam))

    check_grads(root, (jnp.asarray(4.0),), order=1, modes=["fwd", "rev"])


def test_gradient_equal_for_lu_and_gmres_adjoint():
    """The adjoint solver changes the cost, not the derivative: LU and GMRES adjoints give the same d u / d lam."""
    problem = _problem(4)
    lu = _newton()
    gm = NewtonSolver(
        rtol=NEWTON_RTOL,
        atol=NEWTON_ATOL,
        max_steps=MAX_STEPS,
        linear_solver=DenseLU(throw=False),
        adjoint_solver=GMRES(rtol=ADJOINT_RTOL, atol=ADJOINT_ATOL, max_steps=200, throw=False),
        throw=True,
    )

    def grad_of(solver):
        return jax.jacrev(lambda lam: solver.root(_bratu, jnp.zeros((4, 4)), (problem, lam)))(jnp.asarray(4.0))

    g_lu, g_gm = grad_of(lu), grad_of(gm)
    assert_array_roundoff(g_gm, g_lu, n_ops=64, dtype="float64", label="newton.adjoint.lu_vs_gmres")
    assert float(jnp.max(jnp.abs(g_lu))) > 0.0


# ---------------------------------------------------------------------------------------------------------------
# invalid static configuration

INVALID = {
    "rtol_negative": ({"rtol": -1.0, "atol": REQUESTED_TOL, "max_steps": 5}, "rtol"),
    "atol_negative": ({"rtol": REQUESTED_TOL, "atol": -1.0, "max_steps": 5}, "atol"),
    "both_zero": ({"rtol": ZERO_TOL, "atol": ZERO_TOL, "max_steps": 5}, "rtol and atol"),
    "max_steps_zero": ({"rtol": REQUESTED_TOL, "atol": REQUESTED_TOL, "max_steps": 0}, "max_steps"),
}


def _make(cls, **kw):
    if cls is NewtonSolver:
        return NewtonSolver(linear_solver=DenseLU(throw=False), adjoint_solver=DenseLU(throw=False), throw=True, **kw)
    return JFNK(krylov=_gmres(), adjoint_krylov=_gmres(), throw=True, **kw)


@pytest.mark.parametrize("cls", [NewtonSolver, JFNK])
@pytest.mark.parametrize("case", list(INVALID))
def test_invalid_config_raises(cls, case):
    """Every __check_init__ rule raises ValueError naming the offending field."""
    kw, match = INVALID[case]
    with pytest.raises(ValueError, match=match):
        _make(cls, **kw)


def test_valid_config_accepted():
    """One tolerance may be zero when the other is positive (boundary of the rule)."""
    assert _make(NewtonSolver, rtol=ZERO_TOL, atol=REQUESTED_TOL, max_steps=1).max_steps == 1
    assert _make(JFNK, rtol=REQUESTED_TOL, atol=ZERO_TOL, max_steps=1).atol == ZERO_TOL


def test_cg_is_not_an_accepted_linear_solver():
    """CG is excluded from ``NewtonSolver.linear_solver`` (no PSD tag on the Jacobian): construction fails."""
    with pytest.raises(Exception, match="linear_solver"):
        NewtonSolver(
            rtol=REQUESTED_TOL,
            atol=REQUESTED_TOL,
            max_steps=5,
            linear_solver=CG(rtol=REQUESTED_TOL, atol=REQUESTED_TOL, max_steps=5),
            adjoint_solver=DenseLU(throw=False),
            throw=True,
        )
