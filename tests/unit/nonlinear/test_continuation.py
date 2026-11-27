"""Unit tests for cfdlab.nonlinear.continuation (natural-parameter and Keller pseudo-arclength continuation).

Local test model (design section 14, step 18): the scalar fold ``F(y, lam) = lam - y e^{-y}``. Its solution curve
``lam = y e^{-y}`` has ``d lam / dy = (1 - y) e^{-y}``, which vanishes at ``y = 1``: a simple fold at
``(y, lam) = (1, 1/e)``, beyond which (``lam > 1/e``) no solution exists (Keller 1977; Allgower and Georg 1990,
doi:10.1007/978-3-642-61257-2, chapter 2). The kernel of ``[F_y, F_lam] = [-(1 - y) e^{-y}, 1]`` is spanned by
``(1, (1 - y) e^{-y})``, so the unit tangent oriented with increasing ``y`` is known in closed form.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.linalg.dense import DenseLU
from cfdlab.nonlinear.continuation import NaturalContinuation, PseudoArclength
from cfdlab.nonlinear.jfnk import NewtonSolver
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff, roundoff_atol

pytestmark = pytest.mark.unit

# requested solver tolerances (they configure a solver, they are not assertion tolerances)
NEWTON_RTOL = 1.0e-11
NEWTON_ATOL = 1.0e-11
F32_TOL = 1.0e-5
MAX_STEPS = 50
Y_START = 0.1
FOLD_Y = 1.0
FOLD_LAM = float(np.exp(-1.0))
DS_LEVELS = (0.2, 0.1, 0.05)
ARC_LENGTH = 3.0


def _newton(*, throw=True, max_steps=MAX_STEPS, rtol=NEWTON_RTOL, atol=NEWTON_ATOL):
    return NewtonSolver(
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        linear_solver=DenseLU(throw=False),
        adjoint_solver=DenseLU(throw=False),
        throw=throw,
    )


def _fold(y, lam, shift):
    """Scalar fold residual lam - shift - y e^{-y} on a (1,) state; fold at (1, 1/e + shift)."""
    return lam - shift - y * jnp.exp(-y)


def _fold_scale(y, lam, shift):
    """Return the summed term magnitudes |lam| + |shift| + |y e^{-y}| (round-off scale of the residual)."""
    return np.abs(lam) + np.abs(shift) + np.abs(y * np.exp(-y))


def _square(y, lam, params):
    """Residual y^2 - lam (root sqrt(lam) on the positive branch)."""
    del params
    return y * y - lam


def _start(dtype=jnp.float64, shift=0.0):
    y0 = jnp.asarray([Y_START], dtype)
    lam0 = jnp.asarray(Y_START * np.exp(-Y_START) + shift, dtype)
    return y0, lam0


def _trace(ds, solver=None, dtype=jnp.float64):
    pa = PseudoArclength(solver=_newton() if solver is None else solver, ds=ds, n_steps=round(ARC_LENGTH / ds))
    y0, lam0 = _start(dtype)
    return pa.trace(_fold, y0, lam0, jnp.asarray(0.0, dtype))


def _unit_tangent(y):
    """Closed-form unit tangent (dy, dlam) of lam = y e^{-y}, oriented with increasing y."""
    s = (1.0 - y) * np.exp(-y)
    nrm = np.sqrt(1.0 + s * s)
    return 1.0 / nrm, s / nrm


def _fold_estimate(ys, lams):
    """Vertex of the quadratic lam(y) through the computed point with the largest lam and its two neighbors."""
    k = int(np.argmax(lams))
    yy, ll = ys[k - 1 : k + 2], lams[k - 1 : k + 2]
    a, b, c = np.polyfit(yy, ll, 2)
    y_star = -b / (2.0 * a)
    return y_star, c - b * b / (4.0 * a), (yy[0], yy[-1])


# ---------------------------------------------------------------------------------------------------------------
# pseudo-arclength: passing the fold


@pytest.mark.slow
@pytest.mark.parametrize("ds", DS_LEVELS)
def test_pseudo_arclength_passes_fold(ds):
    """Keller's pseudo-arclength continuation passes the simple fold of lam = y e^{-y} at (1, 1/e).

    Every point solves F = 0 at round-off, d lam changes sign exactly once (one turning point), and the
    branch is followed to y = 3.03 after arclength 3 from y = 0.1 (Keller 1977; Allgower and Georg 1990, ch. 2).
    """
    n_steps = round(ARC_LENGTH / ds)
    ys, lams = _trace(ds)
    assert ys.shape == (n_steps + 1, 1)
    assert lams.shape == (n_steps + 1,)
    y, lam = np.asarray(ys[:, 0]), np.asarray(lams)
    res = np.abs(np.asarray(_fold(ys[:, 0], lams, 0.0)))
    scale = _fold_scale(y, lam, 0.0)
    worst = int(np.argmax(res / scale))
    assert_roundoff(float(res[worst]), scale=float(scale[worst]), n_ops=8, dtype="float64", label=f"pal.residual.{ds}")
    dlam = np.diff(lam)
    assert int(np.sum(np.sign(dlam[1:]) != np.sign(dlam[:-1]))) == 1
    assert np.all(np.diff(y) > 0.0)
    assert y[-1] > 3.0
    assert y[0] < FOLD_Y < y[-1]
    assert np.all(lam < FOLD_LAM)


def test_natural_continuation_fails_at_fold():
    """Natural continuation in lam cannot pass the fold: for lam > 1/e no root of lam - y e^{-y} exists.

    Below the fold every warm-started Newton root is at round-off; above it ``|F(y, lam)| >= lam - 1/e > 0`` for
    every ``y``, so the residual is bounded away from round-off, while pseudo-arclength continuation turns
    around at the fold (test_pseudo_arclength_passes_fold).
    """
    lambdas = jnp.linspace(0.05, 0.45, 9)
    y0, _ = _start()
    ys = NaturalContinuation(solver=_newton(throw=False)).trace(_fold, y0, lambdas, jnp.asarray(0.0))
    assert ys.shape == (9, 1)
    lam = np.asarray(lambdas)
    res = np.abs(np.asarray(_fold(ys[:, 0], lambdas, 0.0)))
    below = lam < FOLD_LAM
    for k in np.flatnonzero(below):
        scale = float(_fold_scale(float(ys[k, 0]), lam[k], 0.0))
        assert_roundoff(float(res[k]), scale=scale, n_ops=8, dtype="float64", label=f"natural.below_fold.{k}")
    for k in np.flatnonzero(~below):
        floor = 1000.0 * roundoff_atol(8, float(lam[k]), "float64")
        assert np.isnan(res[k]) or res[k] > floor
    assert int(np.sum(~below)) == 2


@pytest.mark.parametrize("ds", DS_LEVELS)
def test_arclength_constraint_every_step(ds):
    """The pseudo-arclength constraint t_k . (z_{k+1} - z_k) = ds holds at round-off at every step.

    ``t_k`` is the closed-form unit tangent ``(1, (1 - y_k) e^{-y_k}) / norm`` of the curve at ``z_k`` (the kernel
    of ``[F_y, F_lam]``), oriented with increasing y (Keller 1977). The constraint is linear in ``z``, so every
    Newton iterate of the corrector satisfies it to the round-off of the bordered linear solve.
    """
    ys, lams = _trace(ds)
    y, lam = np.asarray(ys[:, 0]), np.asarray(lams)
    ty, tl = _unit_tangent(y[:-1])
    defect = ty * (y[1:] - y[:-1]) + tl * (lam[1:] - lam[:-1]) - ds
    scale = float(np.max(np.abs(y)) + np.max(np.abs(lam)) + ds)
    assert_roundoff(float(np.max(np.abs(defect))), scale=scale, n_ops=16, dtype="float64", label=f"pal.arclength.{ds}")
    # the secant is at least as long as its projection on the unit tangent
    chord = np.hypot(np.diff(y), np.diff(lam))
    assert np.all(chord >= ds * (1.0 - roundoff_atol(16, 1.0, "float64")))


def test_fold_location_from_quadratic_fit():
    """The quadratic-fit fold estimate from the three points around max lam converges to (1, 1/e).

    The fit interpolates lam(y) near its maximum; the error of the vertex value against lam = 1/e decreases
    monotonically with ds (design section 10: prototype errors 1.6e-4, 3.8e-5, 3.6e-6 for ds = 0.2, 0.1,
    0.05), and the vertex and the exact fold y = 1 both lie inside the bracket of the three sampled points.
    """
    errs, y_errs = [], []
    for ds in DS_LEVELS:
        ys, lams = _trace(ds)
        y_star, lam_star, (lo, hi) = _fold_estimate(np.asarray(ys[:, 0]), np.asarray(lams))
        assert lo < y_star < hi
        assert lo < FOLD_Y < hi
        errs.append(abs(lam_star - FOLD_LAM))
        y_errs.append(abs(y_star - FOLD_Y))
        # the fit locates the fold value better than the best sampled point (1/e is a strict maximum)
        assert errs[-1] < FOLD_LAM - float(np.max(np.asarray(lams)))
    assert errs[0] > errs[1] > errs[2]
    assert y_errs[0] > y_errs[1] > y_errs[2]


def test_tangent_orientation_kept_through_fold():
    """The bordered tangent keeps the orientation of the previous tangent: y increases through the fold.

    For this model the tangent's y-component never vanishes, so a sign flip would reverse y; the trace must
    instead keep moving along the branch, so dlam changes sign at the fold but dy does not.
    """
    ys, lams = _trace(0.1)
    dy = np.diff(np.asarray(ys[:, 0]))
    dlam = np.diff(np.asarray(lams))
    assert np.all(dy > 0.0)
    assert dlam[0] > 0.0
    assert dlam[-1] < 0.0


def test_first_point_is_corrected_start():
    """Point 0 is y0 corrected at fixed lam0: an off-curve guess y0 = 0.3 returns the root of lam0 = y e^{-y}."""
    pa = PseudoArclength(solver=_newton(), ds=0.1, n_steps=2)
    lam0 = jnp.asarray(Y_START * np.exp(-Y_START))
    ys, lams = pa.trace(_fold, jnp.asarray([0.3]), lam0, jnp.asarray(0.0))
    assert_roundoff(float(ys[0, 0]) - Y_START, scale=Y_START, n_ops=16, dtype="float64", label="pal.start")
    assert float(lams[0]) == float(lam0)


# ---------------------------------------------------------------------------------------------------------------
# natural continuation


def test_natural_continuation_hand_value():
    """Natural continuation of y^2 = lam from y0 = 1 returns sqrt(lam) at each lam (positive branch)."""
    lambdas = jnp.array([1.0, 2.0, 4.0, 9.0])
    ys = NaturalContinuation(solver=_newton()).trace(_square, jnp.asarray(1.0), lambdas, None)
    assert ys.shape == (4,)
    assert_array_roundoff(ys, np.sqrt(np.asarray(lambdas)), n_ops=8, dtype="float64", label="natural.sqrt")


def test_natural_continuation_warm_start():
    """Natural continuation warm-starts each solve from the previous root (Allgower and Georg 1990, ch. 2).

    With one Newton step per lam the trace equals the hand-written warm-started loop bitwise and differs from
    cold starts at y0.
    """
    solver = _newton(throw=False, max_steps=1)
    lambdas = jnp.array([1.0, 1.5, 2.0, 2.5])
    ys = NaturalContinuation(solver=solver).trace(_square, jnp.asarray(1.0), lambdas, None)
    y = jnp.asarray(1.0)
    manual, cold = [], []
    for lam in lambdas:
        y = solver.root(lambda v, p: _square(v, p, None), y, lam)
        manual.append(float(y))
        cold.append(float(solver.root(lambda v, p: _square(v, p, None), jnp.asarray(1.0), lam)))
    assert np.array_equal(np.asarray(ys), np.asarray(manual))
    assert not np.array_equal(np.asarray(manual), np.asarray(cold))


def test_natural_continuation_pytree_state():
    """A dict state {p, q} with p^2 = lam, q = 2 p is stacked leafwise along a new axis 0."""

    def fn(y, lam, params):
        del params
        return {"p": y["p"] ** 2 - lam, "q": y["q"] - 2.0 * y["p"]}

    lambdas = jnp.array([1.0, 4.0, 9.0])
    y0 = {"p": jnp.asarray(1.0), "q": jnp.asarray(0.0)}
    out = NaturalContinuation(solver=_newton()).trace(fn, y0, lambdas, None)
    assert set(out) == {"p", "q"}
    assert out["p"].shape == (3,)
    assert_array_roundoff(out["p"], np.array([1.0, 2.0, 3.0]), n_ops=8, dtype="float64", label="natural.pytree.p")
    assert_array_roundoff(out["q"], np.array([2.0, 4.0, 6.0]), n_ops=8, dtype="float64", label="natural.pytree.q")


# ---------------------------------------------------------------------------------------------------------------
# jit, dtype, vmap, retracing


def test_jit_matches_eager():
    """Jit and eager agree on both traces at round-off of the solution magnitudes."""
    pa = PseudoArclength(solver=_newton(), ds=0.2, n_steps=15)
    y0, lam0 = _start()
    eager = pa.trace(_fold, y0, lam0, jnp.asarray(0.0))
    jitted = eqx.filter_jit(lambda a, b, c: pa.trace(_fold, a, b, c))(y0, lam0, jnp.asarray(0.0))
    assert_array_roundoff(jitted[0], eager[0], n_ops=64, dtype="float64", label="pal.jit.y")
    assert_array_roundoff(jitted[1], eager[1], n_ops=64, dtype="float64", label="pal.jit.lam")
    nc = NaturalContinuation(solver=_newton())
    lambdas = jnp.array([1.0, 2.0, 3.0])
    e = nc.trace(_square, jnp.asarray(1.0), lambdas, None)
    j = eqx.filter_jit(lambda a, b: nc.trace(_square, a, b, None))(jnp.asarray(1.0), lambdas)
    assert_array_roundoff(j, e, n_ops=8, dtype="float64", label="natural.jit")


def test_float32_stays_float32():
    """Float32 inputs give float32 traces whose residuals are at float32 round-off (dtype-generic code)."""
    solver = _newton(throw=False, rtol=F32_TOL, atol=F32_TOL)
    ys, lams = _trace(0.2, solver=solver, dtype=jnp.float32)
    assert ys.dtype == jnp.float32
    assert lams.dtype == jnp.float32
    res = np.abs(np.asarray(_fold(ys[:, 0], lams, jnp.float32(0.0))))
    scale = _fold_scale(np.asarray(ys[:, 0], np.float64), np.asarray(lams, np.float64), 0.0)
    worst = int(np.argmax(res / scale))
    assert_roundoff(float(res[worst]), scale=float(scale[worst]), n_ops=16, dtype="float32", label="pal.f32")
    assert float(ys[-1, 0]) > FOLD_Y
    nat = NaturalContinuation(solver=solver).trace(
        _square, jnp.asarray(1.0, jnp.float32), jnp.array([1.0, 4.0], jnp.float32), None
    )
    assert nat.dtype == jnp.float32


def test_vmap_over_shift():
    """Vmap over a lam-shift c of the fold (fold at (1, 1/e + c)): the y-trace is shift invariant, lam moves by c."""
    pa = PseudoArclength(solver=_newton(), ds=0.2, n_steps=15)
    shifts = jnp.array([0.0, 0.25, 0.5])
    y0, _ = _start()

    def run(c):
        return pa.trace(_fold, y0, jnp.asarray(Y_START * np.exp(-Y_START)) + c, c)

    ys, lams = jax.vmap(run)(shifts)
    assert ys.shape == (3, 16, 1)
    assert lams.shape == (3, 16)
    for i in range(3):
        assert_array_roundoff(ys[i], ys[0], n_ops=64, dtype="float64", label=f"pal.vmap.y.{i}")
        assert_array_roundoff(lams[i] - shifts[i], lams[0], n_ops=64, dtype="float64", label=f"pal.vmap.lam.{i}")


def test_no_retrace():
    """Repeated jitted traces with equal shapes trace once (eqx.debug.assert_max_traces)."""
    pa = PseudoArclength(solver=_newton(), ds=0.2, n_steps=5)
    nc = NaturalContinuation(solver=_newton())

    @eqx.debug.assert_max_traces(max_traces=1)
    def run_pa(y0, lam0):
        return pa.trace(_fold, y0, lam0, jnp.asarray(0.0))

    @eqx.debug.assert_max_traces(max_traces=1)
    def run_nc(y0, lambdas):
        return nc.trace(_square, y0, lambdas, None)

    f_pa, f_nc = eqx.filter_jit(run_pa), eqx.filter_jit(run_nc)
    for y in (0.1, 0.2, 0.3):
        f_pa(jnp.asarray([y]), jnp.asarray(y * np.exp(-y)))
        f_nc(jnp.asarray(1.0), jnp.array([1.0, 1.0 + y]))


# ---------------------------------------------------------------------------------------------------------------
# invalid configuration (design section 2.2 table)


INVALID = {
    "natural_lambdas_one_entry": (
        lambda: NaturalContinuation(solver=_newton()).trace(_square, jnp.asarray(1.0), jnp.array([1.0]), None),
        "lambdas",
    ),
    "ds_zero": (lambda: PseudoArclength(solver=_newton(), ds=0.0, n_steps=5), "ds"),
    "ds_negative": (lambda: PseudoArclength(solver=_newton(), ds=-0.1, n_steps=5), "ds"),
    "n_steps_zero": (lambda: PseudoArclength(solver=_newton(), ds=0.1, n_steps=0), "n_steps"),
}


@pytest.mark.parametrize("case", list(INVALID))
def test_invalid_config_raises(case):
    """Every ValueError rule of design section 2.2 (NaturalContinuation.trace, PseudoArclength) names its field."""
    build, match = INVALID[case]
    with pytest.raises(ValueError, match=match):
        build()


def test_valid_boundary_config_accepted():
    """n_steps = 1 and a tiny positive ds are valid (boundary of the rules); the trace has n_steps + 1 points."""
    pa = PseudoArclength(solver=_newton(), ds=1.0e-3, n_steps=1)
    y0, lam0 = _start()
    ys, lams = pa.trace(_fold, y0, lam0, jnp.asarray(0.0))
    assert ys.shape == (2, 1)
    assert lams.shape == (2,)
