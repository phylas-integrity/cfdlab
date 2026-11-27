"""Unit tests for cfdlab.nonlinear.linearized (OneStepNewton, the linearly implicit stage solve).

Models are local (design section 14, step 8): the relaxation stage residual of section 5.1,
``z - base - gamma dt (0, (sin x - y) / eps)``, the Bratu residual ``-Lap_h u - lam e^u`` built from
``PoissonProblem`` (Bratu 1914; Kelley 2003, doi:10.1137/1.9780898718898), an affine Helmholtz residual
``-Lap_h u + s u - (1 + beta) b``, a 2 x 2 affine system and the scalar ``y^2 - a``.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractNonlinearSolver
from cfdlab.grids.uniform import UniformGrid
from cfdlab.linalg.dense import DenseLU
from cfdlab.linalg.krylov import CG
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.nonlinear.jfnk import NewtonSolver
from cfdlab.nonlinear.linearized import OneStepNewton
from cfdlab.testing.tolerances import (
    assert_array_roundoff,
    assert_roundoff,
    assert_taylor_slopes,
    roundoff_atol,
)

pytestmark = pytest.mark.unit

# requested solver tolerances (they configure a solver, they are not assertion tolerances)
STIFF_NEWTON_TOL = 1.0e-12  # section 5.1 stiff-stage configuration, rtol = atol
STIFF_MAX_STEPS = 20
NEWTON_TOL = 1.0e-12
NEWTON_MAX_STEPS = 50
CG_TOL = 1.0e-13
CG_MAX_STEPS = 1000
LAM = 6.0
N_BRATU = 16
N_TAYLOR = 16
SHIFT = 3.0
GAMMA_DT = (1.0 - 1.0 / np.sqrt(2.0)) / 64.0
BASE = (np.pi / 2.0 - 0.01, 0.99)
TAYLOR_HS = [1.0e-2 / 2**k for k in range(5)]
NO_TAGS: frozenset[object] = frozenset()
SPD_TAGS: frozenset[object] = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})


def _one_step(tags=NO_TAGS, throw=True):
    return OneStepNewton(linear_solver=DenseLU(throw=throw), tags=tags)


def _newton(*, tol=NEWTON_TOL, max_steps=NEWTON_MAX_STEPS, throw=True):
    return NewtonSolver(
        rtol=tol,
        atol=tol,
        max_steps=max_steps,
        linear_solver=DenseLU(throw=False),
        adjoint_solver=DenseLU(throw=False),
        throw=throw,
    )


@eqx.filter_jit
def _jroot(solver, fn, y0, params):
    """Jitted ``solver.root`` (eager dense Jacobians of the Poisson residuals are slow)."""
    return solver.root(fn, y0, params)


@eqx.filter_jit
def _jstats(solver, fn, y0, params):
    """Jitted ``NewtonSolver.root_with_stats``."""
    return solver.root_with_stats(fn, y0, params)


def _square(y, a):
    """Scalar model y^2 - a."""
    return y * y - a


def _affine2(y, params):
    """2 x 2 affine system A y - b."""
    a, b = params
    return a @ y - b


def _problem(n):
    g = UniformGrid(shape=(n, n), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=1)
    return PoissonProblem(grid=g, kinds=(("dirichlet", "dirichlet"), ("dirichlet", "dirichlet")), sigma=0.0)


def _source(problem):
    """Right-hand side sin(pi x) sin(pi y) at cell centers."""
    xy = problem.grid.coordinates("cell")
    return jnp.sin(jnp.pi * xy[..., 0]) * jnp.sin(jnp.pi * xy[..., 1])


def _bratu(u, params):
    """Bratu residual -Lap_h u - lam e^u with params = (PoissonProblem, lam)."""
    problem, lam = params
    return problem.apply(u) - lam * jnp.exp(u)


def _bratu_scale(u, problem, lam):
    """Return the summed term magnitudes max(|A| |u| + lam e^u) of the Bratu residual."""
    return float(jnp.max(problem.apply_abs(u) + lam * jnp.exp(u)))


def _helmholtz(u, params):
    """Affine residual -Lap_h u + s u - (1 + beta) b with params = (PoissonProblem, b, s, beta)."""
    problem, b, s, beta = params
    return problem.apply(u) + s * u - (1.0 + beta) * b


def _relax_stage(z, params):
    """Implicit relaxation stage z - base - gamma dt (0, (sin x - y) / eps) (design section 5.1)."""
    base, gamma_dt, eps = params
    g = jnp.stack([jnp.zeros_like(z[0]), (jnp.sin(z[0]) - z[1]) / eps])
    return z - base - gamma_dt * g


def _relax_scale(z, params):
    """Return the summed term magnitudes |z| + |base| + gamma dt (|sin x| + |y|) / eps of the stage residual."""
    base, gamma_dt, eps = params
    stiff = gamma_dt * (jnp.abs(jnp.sin(z[0])) + jnp.abs(z[1])) / eps
    return float(jnp.max(jnp.abs(z) + jnp.abs(base) + jnp.stack([0.0 * stiff, stiff])))


def _relax_params(eps):
    return (jnp.asarray(BASE), jnp.asarray(GAMMA_DT), jnp.asarray(eps))


def _relax_exact(eps):
    """Exact stage solution: x = base_x, y = (base_y + c sin x) / (1 + c) with c = gamma dt / eps."""
    c = GAMMA_DT / eps
    x = BASE[0]
    return np.array([x, (BASE[1] + c * np.sin(x)) / (1.0 + c)])


# ---------------------------------------------------------------------------------------------------------------
# hand values


def test_scalar_one_step_hand_value():
    """One Newton step on y^2 = 2 from y0 = 1: y1 = 1 - (1 - 2) / 2 = 3/2 exactly (Newton 1669; Kelley 2003)."""
    solver = _one_step()
    assert isinstance(solver, AbstractNonlinearSolver)
    y1 = solver.root(_square, jnp.asarray(1.0), jnp.asarray(2.0))
    assert y1.shape == ()
    assert y1.dtype == jnp.float64
    assert float(y1) == 1.5


def test_affine_system_exact():
    """For affine fn = A y - b one Newton step from 0 is the exact root A^{-1} b = (1, 3) (Newton model is exact)."""
    a = jnp.array([[2.0, 1.0], [1.0, 3.0]])
    b = jnp.array([5.0, 10.0])
    y = _one_step().root(_affine2, jnp.zeros(2), (a, b))
    assert y.shape == (2,)
    assert_array_roundoff(y, np.array([1.0, 3.0]), n_ops=6, dtype="float64", label="onestep.affine2")
    # independent of the start point: affine residual, exact Newton model
    y_other = _one_step().root(_affine2, jnp.array([-7.0, 4.0]), (a, b))
    assert_array_roundoff(y_other, np.array([1.0, 3.0]), n_ops=12, dtype="float64", label="onestep.affine2.y0")


def test_relaxation_stage_exact():
    """The implicit relaxation stage at eps = 1e-12 is affine in y given x = base_x: one step is exact."""
    params = _relax_params(1.0e-12)
    z = _one_step().root(_relax_stage, params[0], params)
    exact = _relax_exact(1.0e-12)
    assert float(z[0]) == BASE[0]
    assert_array_roundoff(z, exact, n_ops=8, dtype="float64", label="onestep.relax.eps1e-12")


def test_pytree_state():
    """A dict state {p, q} with affine residual (p - a, q - 2 p) solves exactly and keeps its structure."""

    def fn(y, a):
        return {"p": y["p"] - a, "q": y["q"] - 2.0 * y["p"]}

    y = _one_step().root(fn, {"p": jnp.asarray(1.0), "q": jnp.asarray(0.0)}, jnp.asarray(4.0))
    assert set(y) == {"p", "q"}
    assert_roundoff(float(y["p"]) - 4.0, scale=4.0, n_ops=6, dtype="float64", label="onestep.pytree.p")
    assert_roundoff(float(y["q"]) - 8.0, scale=8.0, n_ops=6, dtype="float64", label="onestep.pytree.q")


# ---------------------------------------------------------------------------------------------------------------
# relation to NewtonSolver (design section 10, unit tests without a gate criterion)


def test_newton_matches_one_step_on_affine():
    """On the affine Helmholtz residual NewtonSolver (DenseLU) and OneStepNewton give the same root at round-off."""
    problem = _problem(8)
    params = (problem, _source(problem), jnp.asarray(SHIFT), jnp.asarray(0.0))
    u0 = jnp.zeros((8, 8))
    one = _jroot(_one_step(), _helmholtz, u0, params)
    sol = _jstats(_newton(), _helmholtz, u0, params)
    assert bool(sol.converged)
    # longest chain: the dense LU solve of n^2 = 64 unknowns on both sides
    assert_array_roundoff(sol.value, one, n_ops=3 * 64, dtype="float64", label="onestep.vs.newton.affine")


def test_newton_matches_one_step_on_relaxation_stage():
    """At eps = 1e-2 Newton terminates in 2 steps on the relaxation stage and equals the one-step value."""
    params = _relax_params(1.0e-2)
    one = _one_step().root(_relax_stage, params[0], params)
    sol = _newton(tol=STIFF_NEWTON_TOL, max_steps=STIFF_MAX_STEPS, throw=False).root_with_stats(
        _relax_stage, params[0], params
    )
    assert bool(sol.converged)
    assert int(sol.num_steps) == 2
    assert_array_roundoff(sol.value, one, n_ops=8, dtype="float64", label="onestep.vs.newton.relax.eps1e-2")
    assert_roundoff(
        float(sol.residual_norm),
        scale=_relax_scale(sol.value, params),
        n_ops=8,
        dtype="float64",
        label="newton.relax.eps1e-2.residual",
    )


def test_newton_does_not_terminate_on_stiff_stage():
    """Section 5.1 stiff stage (eps = 1e-12): Newton's Cauchy test in f space cannot be met.

    The residual carries round-off u gamma dt / eps, so Newton ends at max_steps = 20 unconverged although its
    value is the one-step value.
    """
    params = _relax_params(1.0e-12)
    one = _one_step().root(_relax_stage, params[0], params)
    sol = _newton(tol=STIFF_NEWTON_TOL, max_steps=STIFF_MAX_STEPS, throw=False).root_with_stats(
        _relax_stage, params[0], params
    )
    assert int(sol.num_steps) == STIFF_MAX_STEPS
    assert not bool(sol.converged)
    assert bool(jnp.all(sol.value == one))
    scale = _relax_scale(sol.value, params)
    # the residual is round-off of the summed stiff terms (scale about gamma dt / eps), far above the requested atol
    assert float(sol.residual_norm) > STIFF_NEWTON_TOL
    assert_roundoff(float(sol.residual_norm), scale=scale, n_ops=8, dtype="float64", label="newton.stiff.residual")


@pytest.mark.slow  # measured 12.6 s (n = 16 dense Jacobian and Newton compile)
def test_one_step_residual_nonzero_on_nonlinear_fn():
    """On Bratu (n = 16, lam = 6, from 0) root() returns the first Newton iterate, not a root.

    max |F| is O(1) and equals the residual of NewtonSolver with max_steps = 1 at round-off (Kelley 2003).
    """
    problem = _problem(N_BRATU)
    params = (problem, jnp.asarray(LAM))
    u0 = jnp.zeros((N_BRATU, N_BRATU))
    u1 = _jroot(_one_step(), _bratu, u0, params)
    res = float(jnp.max(jnp.abs(_bratu(u1, params))))
    first = _jstats(_newton(max_steps=1, throw=False), _bratu, u0, params)
    scale = _bratu_scale(u1, problem, LAM)
    assert res > 1000.0 * roundoff_atol(8, scale, "float64")
    assert_roundoff(res - float(first.residual_norm), scale=scale, n_ops=8, dtype="float64", label="onestep.bratu.res")
    assert_array_roundoff(u1, first.value, n_ops=3 * N_BRATU**2, dtype="float64", label="onestep.bratu.iterate")


# ---------------------------------------------------------------------------------------------------------------
# tags and the injected linear solver


def test_spd_tags_allow_cg():
    """With tags {symmetric, PSD} the Jacobian of the Helmholtz residual is accepted by CG and matches DenseLU."""
    problem = _problem(8)
    params = (problem, _source(problem), jnp.asarray(SHIFT), jnp.asarray(0.0))
    u0 = jnp.zeros((8, 8))
    cg = OneStepNewton(linear_solver=CG(rtol=CG_TOL, atol=CG_TOL, max_steps=CG_MAX_STEPS), tags=SPD_TAGS)
    u_cg = _jroot(cg, _helmholtz, u0, params)
    u_lu = _jroot(_one_step(), _helmholtz, u0, params)
    # CG stops at the requested componentwise tolerance 1e-13, i.e. near round-off: compare at 64-term chains
    assert_array_roundoff(u_cg, u_lu, n_ops=3 * 64, dtype="float64", label="onestep.cg_vs_lu")


def test_without_tags_cg_rejects_operator():
    """Without tags the Jacobian is not tagged symmetric PSD, so CG raises ValueError (CG contract)."""
    problem = _problem(4)
    params = (problem, _source(problem), jnp.asarray(SHIFT), jnp.asarray(0.0))
    cg = OneStepNewton(linear_solver=CG(rtol=CG_TOL, atol=CG_TOL, max_steps=CG_MAX_STEPS), tags=NO_TAGS)
    with pytest.raises(ValueError, match="symmetric"):
        cg.root(_helmholtz, jnp.zeros((4, 4)), params)


def test_invalid_field_types_rejected():
    """No value-range rules exist (design section 2.2 table); typed fields reject wrong types at construction."""
    with pytest.raises(Exception, match="linear_solver"):
        OneStepNewton(linear_solver=lx.LU(), tags=NO_TAGS)
    with pytest.raises(Exception, match="tags"):
        OneStepNewton(linear_solver=DenseLU(throw=True), tags=[lx.symmetric_tag])


# ---------------------------------------------------------------------------------------------------------------
# jit, dtype, vmap, retracing


def test_jit_matches_eager():
    """Jit and eager agree on the Bratu one-step iterate to round-off."""
    problem = _problem(4)
    params = (problem, jnp.asarray(LAM))
    solver = _one_step()
    u0 = jnp.zeros((4, 4))
    eager = solver.root(_bratu, u0, params)
    jitted = eqx.filter_jit(lambda u, p: solver.root(_bratu, u, p))(u0, params)
    assert_array_roundoff(jitted, eager, n_ops=3 * 16, dtype="float64", label="onestep.jit")


def test_float32_stays_float32():
    """A float32 state and parameter give a float32 iterate; y^2 = 2 from 1 gives 3/2 exactly in float32."""
    y1 = _one_step().root(_square, jnp.asarray(1.0, jnp.float32), jnp.asarray(2.0, jnp.float32))
    assert y1.dtype == jnp.float32
    assert float(y1) == 1.5
    problem = _problem(4)
    u = _jroot(_one_step(), _bratu, jnp.zeros((4, 4), jnp.float32), (problem, jnp.asarray(LAM, jnp.float32)))
    assert u.dtype == jnp.float32
    u64 = _jroot(_one_step(), _bratu, jnp.zeros((4, 4)), (problem, jnp.asarray(LAM)))
    assert_array_roundoff(u, u64, n_ops=3 * 16, dtype="float32", label="onestep.f32.bratu")


def test_vmap_over_initial_states():
    """Vmap over y0 of the scalar step y1 = (y0 + a / y0) / 2 (Newton for y^2 = a) matches the closed form."""
    y0 = jnp.array([1.0, 2.0, 3.0, 0.5])
    a = jnp.asarray(2.0)
    y1 = jax.vmap(lambda y: _one_step().root(_square, y, a))(y0)
    assert y1.shape == (4,)
    exact = (np.asarray(y0) + 2.0 / np.asarray(y0)) / 2.0
    assert_array_roundoff(y1, exact, n_ops=6, dtype="float64", label="onestep.vmap")


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    solver = _one_step()

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(y0, a):
        return solver.root(_square, y0, a)

    solve = eqx.filter_jit(run)
    for a in (2.0, 3.0, 5.0):
        solve(jnp.asarray(1.0), jnp.asarray(a))


# ---------------------------------------------------------------------------------------------------------------
# differentiation (through the linear solve)


def test_grad_hand_value():
    """d/da of one step y1 = (y0 + a / y0) / 2 from y0 = 1 is 1/2 (exact derivative of the one-step map)."""

    def step(a):
        return _one_step().root(_square, jnp.asarray(1.0), a)

    assert float(jax.grad(step)(jnp.asarray(2.0))) == 0.5
    assert float(jax.jacfwd(step)(jnp.asarray(2.0))) == 0.5


def test_check_grads_bratu_one_step():
    """Forward and reverse derivatives of the Bratu one-step map w.r.t. lam and y0 pass check_grads (order 1)."""
    problem = _problem(4)

    @jax.jit
    def step(lam, u0):
        return _one_step().root(_bratu, u0, (problem, lam))

    check_grads(step, (jnp.asarray(4.0), jnp.full((4, 4), 0.1)), order=1, modes=["fwd", "rev"])


def test_check_grads_affine_root():
    """On the affine Helmholtz residual the one-step value is the root: check_grads w.r.t. (s, beta)."""
    problem = _problem(4)
    b = _source(problem)

    @jax.jit
    def step(s, beta):
        return _one_step().root(_helmholtz, jnp.zeros((4, 4)), (problem, b, s, beta))

    check_grads(step, (jnp.asarray(SHIFT), jnp.asarray(0.25)), order=1, modes=["fwd", "rev"])


def _taylor_case(case):
    """Loss J(theta) = mean(u(theta)) of the two P02-C11 OneStepNewton cases, with theta0."""
    problem = _problem(N_TAYLOR)
    u0 = jnp.zeros((N_TAYLOR, N_TAYLOR))
    if case == "affine":
        b = _source(problem)

        @jax.jit
        def loss(theta):
            return jnp.mean(_one_step().root(_helmholtz, u0, (problem, b, theta[0], theta[1])))

        return loss, jnp.array([SHIFT, 0.0])

    @jax.jit
    def loss_nl(theta):
        return jnp.mean(_one_step().root(_bratu, u0, (problem, theta[0] * (1.0 + theta[1]))))

    return loss_nl, jnp.array([LAM, 0.0])


@pytest.mark.parametrize("case", ["affine", "nonlinear"])
def test_one_step_taylor(case):
    """Taylor test of the reverse-mode gradient of J(theta) = mean(u): remainder slopes 1 and 2 (TESTING_STANDARDS)."""
    loss, theta0 = _taylor_case(case)
    d = jax.random.normal(jax.random.key(2), theta0.shape, theta0.dtype)
    j0 = float(loss(theta0))
    dj = float(jnp.vdot(jax.jit(jax.grad(loss))(theta0), d))
    r0, r1 = [], []
    for h in TAYLOR_HS:
        jh = float(loss(theta0 + h * d))
        r0.append(abs(jh - j0))
        r1.append(abs(jh - j0 - h * dj))
    assert_taylor_slopes(TAYLOR_HS, r0, r1, scale=abs(j0), label=f"onestep.taylor.{case}")
