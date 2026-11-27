"""Quadratic convergence of Jacobian-free Newton-Krylov on the Bratu problem (criterion P02-C10).

Bratu ``-Lap u = lam e^u`` on ``[0, 1]^2`` with homogeneous Dirichlet data, discretized by ``PoissonProblem``
(second order, cell centered), solved from ``u0 = 0`` by ``JFNK`` (optimistix Newton with
``cauchy_termination=True`` and unpreconditioned lineax GMRES on Jacobian-vector products). Newton's method
converges q-quadratically near a nonsingular root, ``|e_{k+1}| <= C |e_k|^2`` (Kelley 2003, Thm 1.1; for the
inexact, Jacobian-free form with a forcing term at the round-off level, Knoll and Keyes 2004). Errors are
measured against a DenseLU Newton reference root. The contract is docs/design/phase-02.md revision 3,
section 10 P02-C10 and section 11 finding 12.

References
----------
- Kelley, C. T. (2003), Solving Nonlinear Equations with Newton's Method, SIAM. doi:10.1137/1.9780898718898
- Knoll, D. A. and Keyes, D. E. (2004), Jacobian-free Newton-Krylov methods: a survey of approaches and
  applications, J. Comput. Phys. 193, 357-397. doi:10.1016/j.jcp.2003.08.010
"""

import functools
import math

import jax.numpy as jnp
import numpy as np
import pytest

import cfdlab.nonlinear.jfnk as jfnk_mod
from cfdlab.grids.uniform import UniformGrid
from cfdlab.linalg.dense import DenseLU
from cfdlab.linalg.krylov import GMRES
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.nonlinear.jfnk import JFNK, NewtonSolver
from cfdlab.testing.problems import bratu_residual, bratu_residual_scale
from cfdlab.testing.tolerances import (
    MIN_LEVELS,
    PLATEAU_FACTOR,
    assert_convergence_order,
    assert_roundoff,
    assert_within_band,
    observed_order,
    roundoff_atol,
)

pytestmark = pytest.mark.verification

# requested solver tolerances (they configure solvers, they are not assertion tolerances; section 10 P02-C10)
NEWTON_RTOL = 1.0e-10
NEWTON_ATOL = 1.0e-10
KRYLOV_RTOL = 0.0
KRYLOV_ATOL = 1.0e-12
ADJOINT_RTOL = 1.0e-10
ADJOINT_ATOL = 1.0e-14
REFERENCE_TOL = 1.0e-11  # DenseLU reference root, rtol = atol
KRYLOV_RTOL_REL = 1.0e-12  # section 5.1 finding: componentwise relative inner tolerance
KRYLOV_ATOL_ZERO = 0.0
MAX_STEPS = 50
RESTART = 20
STAGNATION_ITERS = 20
K_MAX = 8  # iterates u_k for k = 0..K_MAX

# a priori case choice (section 10 P02-C10): largest quarter-grid lam at relative distance >= 0.10 from the fold
LAM_C_GUIDE = 6.81  # continuous fold value, a design guide only (not asserted)
FOLD_MARGIN = 0.10
LAM_GRID_STEP = 0.25
CONTRACT_LAM = 6.0

# C01 window rule and the quadratic-constant check (named in the contract)
EXPECTED_ORDER = 2.0
ORDER_WINDOW = 0.1
FIT_WINDOW = 0.06
QUAD_CONSTANT_SPREAD = 2.0
RESIDUAL_N_OPS = 8  # n_ops of one Bratu residual entry (5-point stencil plus the exponential term)
LOG_N_OPS = 1  # max(excess, 0) checks: excess is exactly 0 when the criterion holds

# reproduction pins (section 10 P02-C10: 1 percent per level for k <= 4, 0.01 on the window fit)
REPRO_REL = 0.01
REPRO_FIT = 0.01
REPRO_K_MAX = 4
CONTRACT_E16 = (7.99e-01, 1.46e-01, 8.78e-03, 3.69e-05, 6.54e-10)  # e_k, n = 16, k = 0..4
CONTRACT_R16 = (6.00e00, 1.61e00, 1.14e-01, 5.07e-04, 9.08e-09)  # r_k, n = 16, k = 0..4
CONTRACT_FIT = {16: 1.984, 24: 1.984, 32: 1.985}  # section 11 finding 12, lam = 6.0
GRIDS = (16, 24, 32)  # n = 16 is the gate case; 24 and 32 are the finding-12 grids at lam = 6.0


def _lam_by_rule() -> float:
    """Return the largest multiple of LAM_GRID_STEP with (LAM_C_GUIDE - lam) / LAM_C_GUIDE >= FOLD_MARGIN."""
    lam_max = LAM_C_GUIDE * (1.0 - FOLD_MARGIN)
    return LAM_GRID_STEP * math.floor(lam_max / LAM_GRID_STEP)


LAM = _lam_by_rule()


def _problem(n):
    g = UniformGrid(shape=(n, n), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=1)
    return PoissonProblem(grid=g, kinds=(("dirichlet", "dirichlet"), ("dirichlet", "dirichlet")), sigma=0.0)


def _gmres(rtol, atol):
    return GMRES(rtol=rtol, atol=atol, restart=RESTART, stagnation_iters=STAGNATION_ITERS, throw=False)


def _jfnk(max_steps, *, throw, krylov_rtol=KRYLOV_RTOL, krylov_atol=KRYLOV_ATOL):
    return JFNK(
        rtol=NEWTON_RTOL,
        atol=NEWTON_ATOL,
        max_steps=max_steps,
        krylov=_gmres(krylov_rtol, krylov_atol),
        adjoint_krylov=_gmres(ADJOINT_RTOL, ADJOINT_ATOL),
        throw=throw,
    )


def _reference_newton():
    return NewtonSolver(
        rtol=REFERENCE_TOL,
        atol=REFERENCE_TOL,
        max_steps=MAX_STEPS,
        linear_solver=DenseLU(throw=False),
        adjoint_solver=DenseLU(throw=False),
        throw=True,
    )


def _fn(problem):
    def fn(u, lam):
        return bratu_residual(u, lam, problem)

    return fn


@functools.cache
def _history(n, lam=LAM):
    """Return the Newton history of the P02-C10 configuration on the n x n grid (cached per grid).

    Keys: ``e`` and ``r`` (errors ``max |u_k - u*|`` and residuals ``max |F(u_k)|`` for k = 0..K_MAX),
    ``steps`` (``num_steps`` of each ``max_steps = k`` run), ``u_max`` (``max |u*|``), ``ref_res`` (residual
    of the DenseLU root) and ``ref_steps``, ``scale`` (``bratu_residual_scale(u*)``), ``full`` (the
    Cauchy-terminated ``RootSolution`` with ``throw = True``) and ``num_steps`` (its Newton step count).
    """
    problem = _problem(n)
    fn = _fn(problem)
    lam_a = jnp.asarray(lam)
    u0 = jnp.zeros((n, n))
    ref = _reference_newton().root_with_stats(fn, u0, lam_a)
    u_star = ref.value
    e = [float(jnp.max(jnp.abs(u0 - u_star)))]
    r = [float(jnp.max(jnp.abs(fn(u0, lam_a))))]
    steps = [0]
    for k in range(1, K_MAX + 1):
        sol = _jfnk(k, throw=False).root_with_stats(fn, u0, lam_a)
        e.append(float(jnp.max(jnp.abs(sol.value - u_star))))
        r.append(float(sol.residual_norm))
        steps.append(int(sol.num_steps))
    full = _jfnk(MAX_STEPS, throw=True).root_with_stats(fn, u0, lam_a)
    return {
        "e": e,
        "r": r,
        "steps": steps,
        "u_max": float(jnp.max(jnp.abs(u_star))),
        "ref_res": float(ref.residual_norm),
        "ref_steps": int(ref.num_steps),
        "scale": bratu_residual_scale(u_star, lam, problem),
        "full": full,
        "num_steps": int(full.num_steps),
    }


def _error_floor(n, u_max):
    """Return the Phase 01 solve-policy floor ``1000 gamma(n^2) max |u*|`` (n^2 unknowns; 2.3e-11 at n = 16)."""
    return PLATEAU_FACTOR * roundoff_atol(n * n, u_max, "float64")


def _residual_floor(scale):
    """Return the residual floor ``1000 gamma(8) S`` (1.45e-9 at n = 16)."""
    return PLATEAU_FACTOR * roundoff_atol(RESIDUAL_N_OPS, scale, "float64")


def _local_orders(e):
    """Return ``q[k] = log(e_{k+1}/e_k) / log(e_k/e_{k-1})`` for k = 1..len(e)-2 (index 0 unused, None)."""
    return [None] + [math.log(e[k + 1] / e[k]) / math.log(e[k] / e[k - 1]) for k in range(1, len(e) - 1)]


def _window(e, floor):
    """Apply the C01 window rule a priori to the pairs ``(e_k, e_{k+1})``.

    Keep the pairs with ``e_{k+1} > floor`` (a prefix, since the errors decrease), then take the longest run
    of kept pairs ending at the last kept one in which every local order ``q_j`` (linking pairs j-1 and j)
    is within ORDER_WINDOW of 2. Return ``(run, kept, q)`` with ``run`` and ``kept`` lists of pair indices k.
    """
    kept = []
    for k in range(len(e) - 1):
        if e[k + 1] > floor:
            kept.append(k)
        else:
            break
    q = _local_orders(e[: len(kept) + 1])
    if not kept:
        return [], kept, q
    start = kept[-1]
    while start - 1 >= 0 and abs(q[start] - EXPECTED_ORDER) <= ORDER_WINDOW:
        start -= 1
    return list(range(start, kept[-1] + 1)), kept, q


def _fit(e, run):
    """Return the least-squares slope of log e_{k+1} against log e_k over the pairs in ``run``."""
    return observed_order([e[k] for k in run], [e[k + 1] for k in run])[0]


def _fmt(values):
    return ",".join(f"{v:.3g}" for v in values)


# ---------------------------------------------------------------------------------------------------------------
# case choice (no solve)


def test_case_choice_rule_selects_lam_6():
    """A priori case rule (P02-C10): the largest quarter-grid lam with (lam_c - lam)/lam_c >= 0.10 is 6.0.

    The next quarter, 6.25, is at relative distance 0.082 from the fold and violates the margin.
    """
    assert LAM == CONTRACT_LAM
    assert (LAM_C_GUIDE - LAM) / LAM_C_GUIDE >= FOLD_MARGIN
    assert (LAM_C_GUIDE - (LAM + LAM_GRID_STEP)) / LAM_C_GUIDE < FOLD_MARGIN


def test_newton_built_with_cauchy_termination(monkeypatch):
    """The optimistix Newton that JFNK and NewtonSolver build has cauchy_termination True (optimistix #221)."""
    built = []
    real = jfnk_mod.optx.Newton

    def spy(*args, **kwargs):
        solver = real(*args, **kwargs)
        built.append(solver)
        return solver

    monkeypatch.setattr(jfnk_mod.optx, "Newton", spy)
    n = 4
    problem = _problem(n)
    u0 = jnp.zeros((n, n))
    _jfnk(MAX_STEPS, throw=True).root(_fn(problem), u0, jnp.asarray(LAM))
    _reference_newton().root(_fn(problem), u0, jnp.asarray(LAM))
    assert len(built) == 2
    assert all(s.cauchy_termination is True for s in built)


# ---------------------------------------------------------------------------------------------------------------
# P02-C10 gate


@pytest.mark.slow
@pytest.mark.parametrize("n", GRIDS)
def test_jfnk_quadratic_convergence(n):
    """Newton q-quadratic convergence (Kelley 2003, Thm 1.1): window fit of log e_{k+1} vs log e_k is 2.

    C01 window rule a priori: pairs above the floor ``1000 gamma(n^2) max |u*|``, longest trailing run with
    local orders within 0.1 of 2, at least MIN_LEVELS pairs; the helper's 0.15 band and the C01 fit
    window 0.06 both apply.
    """
    h = _history(n)
    e = h["e"]
    floor = _error_floor(n, h["u_max"])
    run, kept, q = _window(e, floor)
    run_q = [q[k] for k in run[1:]]
    label = (
        f"jfnk.bratu.n{n}.lam6:newton_steps={h['num_steps']}:q={_fmt(run_q)}"
        f":q_all={_fmt(q[1:])}:kept={kept}:window={run}"
    )
    assert len(run) >= MIN_LEVELS, f"{label}: window has {len(run)} pairs, e={e}, floor={floor:.3e}"
    assert_convergence_order(
        [e[k] for k in run],
        [e[k + 1] for k in run],
        expected=EXPECTED_ORDER,
        reference_abs=h["u_max"],
        n_ops_hint=n * n,
        label=label,
    )
    fit = _fit(e, run)
    assert_roundoff(
        max(abs(fit - EXPECTED_ORDER) - FIT_WINDOW, 0.0),
        scale=1.0,
        n_ops=LOG_N_OPS,
        dtype="float64",
        label=f"jfnk.bratu.n{n}.lam6:fit_window:fit={fit:.4f}:window={FIT_WINDOW}",
    )


@pytest.mark.slow
@pytest.mark.parametrize("n", GRIDS)
def test_jfnk_quadratic_constant_bounded(n):
    """Bounded quadratic constant: C_k = r_{k+1}/r_k^2 spreads by at most 2 over pairs above the residual floor.

    A linearly convergent method with factor rho has C_k = rho / r_k, which grows by the per-step reduction
    (at least 3.7 here), so three steps would spread C_k by at least 50.
    """
    h = _history(n)
    r = h["r"]
    floor = _residual_floor(h["scale"])
    c = [r[k + 1] / r[k] ** 2 for k in range(len(r) - 1) if r[k + 1] > floor]
    assert len(c) >= MIN_LEVELS, f"jfnk.bratu.n{n}: {len(c)} pairs above residual floor {floor:.3e}, r={r}"
    spread = max(c) / min(c)
    assert_roundoff(
        max(spread - QUAD_CONSTANT_SPREAD, 0.0),
        scale=1.0,
        n_ops=LOG_N_OPS,
        dtype="float64",
        label=f"jfnk.bratu.n{n}.lam6:C_k={_fmt(c)}:spread={spread:.3f}:floor={floor:.3e}",
    )


@pytest.mark.slow
def test_jfnk_converges_and_logs_steps():
    """Cauchy-terminated JFNK converges; its root is the num_steps-th Newton iterate bitwise; residual at round-off.

    Residual tolerance ``10 gamma(8) S`` with ``S = bratu_residual_scale(u*)`` (1.45e-11 at n = 16).
    """
    n = GRIDS[0]
    h = _history(n)
    full = h["full"]
    num_steps = h["num_steps"]
    assert bool(full.converged)
    assert 1 <= num_steps < MAX_STEPS
    problem = _problem(n)
    again = _jfnk(num_steps, throw=False).root_with_stats(_fn(problem), jnp.zeros((n, n)), jnp.asarray(LAM))
    assert np.array_equal(np.asarray(again.value), np.asarray(full.value))
    assert_roundoff(
        float(full.residual_norm),
        scale=h["scale"],
        n_ops=RESIDUAL_N_OPS,
        dtype="float64",
        label=f"jfnk.bratu:final:num_steps={num_steps}:ref_steps={h['ref_steps']}:ref_res={h['ref_res']:.3e}",
    )


@pytest.mark.slow
def test_jfnk_reproduces_contract_history():
    """Reproduction pin (P02-C10): e_k and r_k for k <= 4 within 1 percent of the contract table, fits within 0.01.

    Same lineax and optimistix code and configuration as the design prototype, so the Newton history must
    reproduce; a larger deviation stops the build (section 10 P02-C10, section 15 risk 1).
    """
    h = _history(GRIDS[0])
    for k in range(REPRO_K_MAX + 1):
        for name, value, ref in (("e", h["e"][k], CONTRACT_E16[k]), ("r", h["r"][k], CONTRACT_R16[k])):
            assert_within_band(
                value,
                ref=ref,
                band=REPRO_REL * ref,
                label=f"jfnk.bratu.n16.lam6:repro:{name}_{k}:steps={h['steps'][k]}",
                band_kind="proposed",
            )
    for n in GRIDS:
        hn = _history(n)
        run, _, _ = _window(hn["e"], _error_floor(n, hn["u_max"]))
        assert_within_band(
            _fit(hn["e"], run),
            ref=CONTRACT_FIT[n],
            band=REPRO_FIT,
            label=f"jfnk.bratu.n{n}.lam6:repro:fit:window={run}",
            band_kind="proposed",
        )


@pytest.mark.slow
@pytest.mark.parametrize("lam", [CONTRACT_LAM, 6.5])
def test_gmres_relative_inner_tolerance_stagnates(lam):
    """Section 5.1 finding: a componentwise relative GMRES tolerance (rtol 1e-12, atol 0) stalls Newton on Bratu.

    The test ``|r_i| <= rtol |b_i|`` cannot be met where the Newton residual is tiny, so lineax reports
    stagnation and the outer solve stops before MAX_STEPS without converging.
    """
    n = GRIDS[0]
    problem = _problem(n)
    solver = _jfnk(MAX_STEPS, throw=False, krylov_rtol=KRYLOV_RTOL_REL, krylov_atol=KRYLOV_ATOL_ZERO)
    sol = solver.root_with_stats(_fn(problem), jnp.zeros((n, n)), jnp.asarray(lam))
    num_steps = int(sol.num_steps)
    res = float(sol.residual_norm)
    assert not bool(sol.converged), f"lam={lam}: converged in {num_steps} steps, residual {res:.3e}"
    assert num_steps < MAX_STEPS, f"lam={lam}: stopped at the step budget, not by stagnation"
    if lam == CONTRACT_LAM:
        h = _history(n)
        assert_roundoff(
            res - h["r"][num_steps],
            scale=h["scale"],
            n_ops=RESIDUAL_N_OPS,
            dtype="float64",
            label=f"jfnk.bratu.stagnation:lam={lam}:num_steps={num_steps}:res={res:.3e}",
        )
