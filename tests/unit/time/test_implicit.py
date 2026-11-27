"""cfdlab.time._dirk and cfdlab.time.implicit: BDF1 (backward Euler), Crank-Nicolson, SDIRK2/3, BDF2.

Laws checked: one step on the linear test equation ``y' = lambda y`` equals the stability function
``R(z) y0``, ``z = lambda dt`` (``1/(1 - z)``, ``(1 + z/2)/(1 - z/2)``, ``(1 + (1 - 2g) z)/(1 - g z)^2``,
``(1 + (1 - 3g) z + (1/2 - 3g + 3g^2) z^2)/(1 - g z)^3``; Hairer and Wanner 1996, section IV.3 and
IV.6), including a stiff point ``z = -1e6``; BDF2 satisfies its two-step recurrence
``(1 - 2z/3) y_{n+1} = 4/3 y_n - 1/3 y_{n-1}`` after a backward Euler first step (HW II, section
V.1); the quadrature order of each method on ``y' = p t^(p-1)`` (exact up to ``p = order``, not
beyond), which checks the stage times; the stage relation ``k = (z - base)/(gamma dt)`` equals
``F(z)`` for a non-stiff model (design section 11, finding 3); the stage residual
``z - base - gamma dt F(z)`` by hand; both model parts are advanced; plus the D4 checklist (shapes and
dtypes, vmap, jit versus eager, float32 preserved, ``check_grads``, no retracing, PyTree states,
``integrate``). Both injected solvers are exercised (``NewtonSolver`` and ``OneStepNewton``). No
reference-registry key is used (all values derived). Section 2.2 lists no ValueError rule for the
implicit steppers (their only field is the injected solver, type-checked only) and the ``_dirk``
``part`` is a Literal, so there is no ``test_invalid_config_raises`` here.
"""

import dataclasses
import math
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import (
    AbstractModel,
    AbstractNonlinearSolver,
    AbstractTimeStepper,
    SnapshotRecorder,
    SolverMetadata,
)
from cfdlab.linalg.dense import DenseLU
from cfdlab.nonlinear.jfnk import NewtonSolver
from cfdlab.nonlinear.linearized import OneStepNewton
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff, roundoff_atol
from cfdlab.time._dirk import solve_stage, stage_residual
from cfdlab.time.implicit import BDF2, SDIRK2, SDIRK3, BackwardEuler, BDF2State, CrankNicolson
from cfdlab.time.integrate import integrate
from cfdlab.time.tableaus import CRANK_NICOLSON, SDIRK2_ALEXANDER, SDIRK3_ALEXANDER

pytestmark = pytest.mark.unit

# Requested solver tolerances (solver configuration, not assertion tolerances; design section 2.2).
NEWTON_RTOL = 1.0e-12
NEWTON_ATOL = 1.0e-12
FLOAT32_NEWTON_RTOL = 1.0e-5
FLOAT32_NEWTON_ATOL = 1.0e-5
NEWTON_MAX_STEPS = 20
# A quadrature defect beyond the design order must exceed the round-off bound by this factor
# (a named threshold that defines "not exact", not an assertion tolerance).
NOT_EXACT_FACTOR = 1.0e3

G2 = 1.0 - 1.0 / math.sqrt(2.0)
G3 = 0.43586652150845899942

_META = SolverMetadata(
    key="test.implicit_local",
    family="toy",
    equations="local",
    ad_modes=frozenset({"jvp", "vjp_unrolled"}),
    space_order=None,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=(),
)


def _newton(rtol=NEWTON_RTOL, atol=NEWTON_ATOL):
    return NewtonSolver(
        rtol=rtol,
        atol=atol,
        max_steps=NEWTON_MAX_STEPS,
        linear_solver=DenseLU(throw=True),
        adjoint_solver=DenseLU(throw=True),
        throw=True,
    )


NEWTON = _newton()
ONESTEP = OneStepNewton(linear_solver=DenseLU(throw=True), tags=frozenset())
SOLVERS = {"newton": NEWTON, "onestep": ONESTEP}
CLASSES = {
    "BackwardEuler": BackwardEuler,
    "CrankNicolson": CrankNicolson,
    "SDIRK2": SDIRK2,
    "SDIRK3": SDIRK3,
    "BDF2": BDF2,
}
ORDERS = {"BackwardEuler": 1, "CrankNicolson": 2, "SDIRK2": 2, "SDIRK3": 3, "BDF2": 2}
# Per-step evaluation count e = explicit evaluations + 3 x implicit stage solves (design section 10).
EVALS = {"BackwardEuler": 3, "CrankNicolson": 4, "SDIRK2": 6, "SDIRK3": 9, "BDF2": 3}
STAGES = {"BackwardEuler": 1, "CrankNicolson": 2, "SDIRK2": 2, "SDIRK3": 3, "BDF2": 1}
NAMES = list(CLASSES)
ONE_STEP_NAMES = ["BackwardEuler", "CrankNicolson", "SDIRK2", "SDIRK3"]


def _n_ops(name):
    """Longest dependent chain of one step: ``8 e + 8``."""
    return 8 * EVALS[name] + 8


class SplitLinear(AbstractModel[jax.Array]):
    """Final test model (non-stiff linear). ``y' = lam_e y + lam_i y`` with ``params["le"]``, ``params["li"]``."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return the explicit part."""
        return params["le"] * s

    def implicit_rhs(self, s, t, params):
        """Return the implicit part."""
        return params["li"] * s

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused)."""
        return jnp.asarray(1.0, s.dtype)

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 4


class Quadrature(AbstractModel[jax.Array]):
    """Final test model. ``y' = p t^(p-1)`` (state independent), exact ``y(t) = y0 + t^p - t0^p``."""

    metadata: ClassVar[SolverMetadata] = _META
    p: int = eqx.field(static=True)

    def explicit_rhs(self, s, t, params):
        """Return the explicit part."""
        tt = jnp.asarray(t, s.dtype)
        return jnp.full_like(s, self.p * tt ** (self.p - 1))

    def implicit_rhs(self, s, t, params):
        """Return the implicit part (zero)."""
        return jnp.zeros_like(s)

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused)."""
        return jnp.asarray(jnp.inf, s.dtype)

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 8


class Forced(AbstractModel[jax.Array]):
    """Final test model (scalar nonlinear, componentwise). ``y' = -k y + sin(w t)`` explicit, ``-a y^2`` implicit."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return the explicit part."""
        tt = jnp.asarray(t, s.dtype)
        return -params["k"] * s + jnp.sin(params["w"] * tt)

    def implicit_rhs(self, s, t, params):
        """Return the implicit part."""
        return -params["a"] * s**2

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused)."""
        return jnp.asarray(1.0, s.dtype)

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 8


class ForcedCombined(AbstractModel[jax.Array]):
    """Final test model. The right-hand side of ``Forced`` entirely in ``implicit_rhs``."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return the explicit part (zero)."""
        return jnp.zeros_like(s)

    def implicit_rhs(self, s, t, params):
        """Return the implicit part."""
        tt = jnp.asarray(t, s.dtype)
        return (-params["k"] * s + jnp.sin(params["w"] * tt)) + (-params["a"] * s**2)

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused)."""
        return jnp.asarray(1.0, s.dtype)

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 8


class TreeDecay(AbstractModel[dict]):
    """Final test model. Leafwise ``y' = -k y`` on a dict PyTree state (split 0.5 / 0.5 over the parts)."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return the explicit part."""
        return jax.tree.map(lambda x: -0.5 * params["k"] * x, s)

    def implicit_rhs(self, s, t, params):
        """Return the implicit part."""
        return jax.tree.map(lambda x: -0.5 * params["k"] * x, s)

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused)."""
        return jnp.asarray(1.0)

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved."""
        return jnp.zeros((0,))

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 4


FORCED_PARAMS = {"k": jnp.asarray(0.8), "w": jnp.asarray(3.0), "a": jnp.asarray(0.4)}


def _y0(n=5, dtype=jnp.float64):
    return jnp.linspace(0.5, 1.5, n, dtype=dtype)


def _make(name, solver: AbstractNonlinearSolver = NEWTON):
    return CLASSES[name](solver=solver)


def _step(name, model, s, t, dt, params, solver: AbstractNonlinearSolver = NEWTON):
    stepper = _make(name, solver)
    ss = stepper.init(model, s, t, dt, params)
    return stepper.step(model, s, ss, t, dt, params)


def _full(model, s, t, params):
    return model.explicit_rhs(s, t, params) + model.implicit_rhs(s, t, params)


# Stability functions R = P/Q as coefficient lists (lowest degree first), from the literature
# (Hairer and Wanner 1996, sections IV.3 and IV.6; Alexander 1977).
RATIONAL = {
    "BackwardEuler": ([1.0], [1.0, -1.0]),
    "CrankNicolson": ([1.0, 0.5], [1.0, -0.5]),
    "SDIRK2": ([1.0, 1.0 - 2.0 * G2], [1.0, -2.0 * G2, G2**2]),
    "SDIRK3": ([1.0, 1.0 - 3.0 * G3, 0.5 - 3.0 * G3 + 3.0 * G3**2], [1.0, -3.0 * G3, 3.0 * G3**2, -(G3**3)]),
}


def _poly_eval(coeffs, z):
    return sum(c * z**k for k, c in enumerate(coeffs))


def _rational_and_scale(name, z):
    """Return ``R(z)`` and the round-off scale ``(sum_k |p_k||z|^k + |R| sum_k |q_k||z|^k)/|Q(z)|``."""
    p, q = RATIONAL[name]
    r = _poly_eval(p, z) / _poly_eval(q, z)
    num = _poly_eval([abs(c) for c in p], abs(z)) + abs(r) * _poly_eval([abs(c) for c in q], abs(z))
    return r, num / abs(_poly_eval(q, z))


TABLEAUS = {
    "BackwardEuler": ((1.0,),),
    "CrankNicolson": CRANK_NICOLSON.a,
    "SDIRK2": SDIRK2_ALEXANDER.a,
    "SDIRK3": SDIRK3_ALEXANDER.a,
}


def _max_stage_base(name, z):
    """Return ``max_i |base_i|/|y0|`` for ``y' = lambda y``: ``Y = (I - z A)^{-1} 1``, ``base_i = (1 - z a_ii) Y_i``."""
    a = np.asarray(TABLEAUS[name], dtype=float)
    y = np.linalg.solve(np.eye(a.shape[0]) - z * a, np.ones(a.shape[0]))
    return float(np.max(np.abs((1.0 - z * np.diag(a)) * y)))


def _linear_params(z, dt):
    """Split ``lambda = z/dt`` over the two parts (0.6 explicit, 0.4 implicit)."""
    lam = z / dt
    return {"le": jnp.asarray(0.6 * lam), "li": jnp.asarray(0.4 * lam)}


@pytest.mark.parametrize("name", NAMES)
def test_is_final_stepper_with_classvar_order_and_injected_solver(name):
    """Contract section 3.3: each stepper implements AbstractTimeStepper, has a ClassVar order and one solver field."""
    stepper = _make(name)
    assert isinstance(stepper, AbstractTimeStepper)
    assert [f.name for f in dataclasses.fields(stepper)] == ["solver"]
    values = [getattr(stepper, f.name) for f in dataclasses.fields(stepper)]
    assert isinstance(values[0], AbstractNonlinearSolver)
    assert type(stepper).order == ORDERS[name]
    assert "order" not in vars(stepper)


@pytest.mark.parametrize("name", ONE_STEP_NAMES)
def test_one_step_init_returns_none(name):
    """The one-step implicit methods keep no stepper state (SState = None, no FSAL cache)."""
    assert _make(name).init(Forced(), _y0(), 0.0, 0.1, FORCED_PARAMS) is None


def test_stage_residual_hand_value():
    """``z - base - gamma dt F(z)`` by hand: z = 2, base = 1, gamma dt = 0.5, lam_e = 1, lam_i = 3.

    ``part = "full"``: 2 - 1 - 0.5 (1 + 3) 2 = -3; ``part = "implicit"``: 2 - 1 - 0.5 (3) 2 = -2.
    Round-off: ``scale = 6``, ``n_ops = 6``.
    """
    params = {"le": jnp.asarray(1.0), "li": jnp.asarray(3.0)}
    z, base = jnp.asarray([2.0]), jnp.asarray([1.0])
    full = stage_residual(z, (SplitLinear(), base, 0.0, 0.5, params, "full"))
    imp = stage_residual(z, (SplitLinear(), base, 0.0, 0.5, params, "implicit"))
    assert full.shape == (1,)
    assert_roundoff(float(full[0]) + 3.0, scale=6.0, n_ops=6, dtype="float64", label="stage_residual_full")
    assert_roundoff(float(imp[0]) + 2.0, scale=6.0, n_ops=6, dtype="float64", label="stage_residual_implicit")


@pytest.mark.parametrize("solver", list(SOLVERS))
@pytest.mark.parametrize("part", ["full", "implicit"])
def test_solve_stage_linear_hand_value(solver, part):
    """On ``F = lam y`` the stage solution is ``z = base/(1 - gamma dt lam)`` and ``k = (z - base)/(gamma dt)``.

    ``lam = lam_e + lam_i = -3`` (full) or ``lam_i = -2`` (implicit), ``gamma dt = 0.25``, base = (1, 2, 4).
    The derivative ``k`` equals ``lam z``. Round-off: ``scale = max |z|`` and ``max |k|``,
    ``n_ops = 16``.
    """
    params = {"le": jnp.asarray(-1.0), "li": jnp.asarray(-2.0)}
    lam = -3.0 if part == "full" else -2.0
    base = jnp.asarray([1.0, 2.0, 4.0])
    z, k = solve_stage(SOLVERS[solver], SplitLinear(), base, 0.3, 0.25, params, part)
    assert z.shape == base.shape
    assert k.shape == base.shape
    z_ref = base / (1.0 - 0.25 * lam)
    assert_array_roundoff(z, z_ref, n_ops=16, dtype="float64", label=f"solve_stage_z_{part}_{solver}")
    assert_array_roundoff(k, lam * z_ref, n_ops=16, dtype="float64", label=f"solve_stage_k_{part}_{solver}")


@pytest.mark.parametrize("part", ["full", "implicit"])
def test_stage_relation_derivative(part):
    """Design section 11 (finding 3): ``k = (z - base)/(gamma dt)`` equals ``F(z, t_stage)`` for a non-stiff model.

    Scalar nonlinear ``Forced`` model, Newton to ``1e-12``. The difference is the converged stage
    residual divided by ``gamma dt``. Round-off: ``scale = (max|z| + max|base|)/(gamma dt) + max|F(z)|``,
    ``n_ops = 32`` (three Newton iterations of the 8-operation residual plus the division).
    """
    base, t_stage, gamma_dt = _y0(), 0.4, 0.07
    z, k = solve_stage(NEWTON, Forced(), base, t_stage, gamma_dt, FORCED_PARAMS, part)
    model = Forced()
    f = _full(model, z, t_stage, FORCED_PARAMS) if part == "full" else model.implicit_rhs(z, t_stage, FORCED_PARAMS)
    scale = (float(jnp.max(jnp.abs(z))) + float(jnp.max(jnp.abs(base)))) / gamma_dt + float(jnp.max(jnp.abs(f)))
    defect = float(jnp.max(jnp.abs(k - f)))
    assert_roundoff(defect, scale=scale, n_ops=32, dtype="float64", label=f"stage_relation_{part}")


def test_backward_euler_hand_value():
    """Backward Euler on y' = -y, y0 = 2, dt = 0.1: y1 = 2/1.1 (hand computed). Round-off: scale 2, n_ops 8."""
    params = {"le": jnp.asarray(-0.5), "li": jnp.asarray(-0.5)}
    y1, ss = _step("BackwardEuler", SplitLinear(), jnp.asarray([2.0]), 0.0, 0.1, params)
    assert ss is None
    assert_roundoff(float(y1[0]) - 2.0 / 1.1, scale=2.0, n_ops=8, dtype="float64", label="backward_euler_hand")


def test_crank_nicolson_hand_value():
    """Crank-Nicolson on y' = -2 y, y0 = 1, dt = 0.5: y1 = (1 - 0.5)/(1 + 0.5) = 1/3 (hand computed).

    Round-off: scale 1, n_ops 16.
    """
    params = {"le": jnp.asarray(-1.0), "li": jnp.asarray(-1.0)}
    y1, _ = _step("CrankNicolson", SplitLinear(), jnp.asarray([1.0]), 0.0, 0.5, params)
    assert_roundoff(float(y1[0]) - 1.0 / 3.0, scale=1.0, n_ops=16, dtype="float64", label="crank_nicolson_hand")


@pytest.mark.parametrize("name", ONE_STEP_NAMES)
@pytest.mark.parametrize(
    ("solver", "z"),
    [
        ("newton", -2.5),
        ("newton", -0.7),
        ("newton", 0.3),
        ("newton", 1.1),
        ("onestep", -2.5),
        ("onestep", 0.3),
        ("onestep", -1.0e6),
    ],
)
def test_one_step_equals_closed_form(name, solver, z):
    """One step on y' = lambda y equals ``R(z) y0`` with the closed-form stability function (HW II IV.3, IV.6).

    Both model parts are used (``lambda = lam_e + lam_i``, split 0.6 / 0.4), so the stepper treats
    ``explicit_rhs + implicit_rhs`` implicitly. ``z = -1e6`` is a stiff stage (OneStepNewton only:
    NewtonSolver cannot terminate there, design section 5.1); it checks that the update does not
    amplify round-off by ``|z|`` beyond the stage solve. Round-off: ``scale = max(S_R, 2 max_i |base_i|/|y0|)
    max|y0|`` with the P02-C02 scale ``S_R = (sum_k |p_k||z|^k + |R| sum_k |q_k||z|^k)/|Q(z)|`` and the
    summed terms of the stage update ``z_i = base_i - J^{-1} r(base_i)`` (a Newton step from the initial
    guess ``base_i`` cancels terms of size ``|base_i|``; measured at ``z = -1e6``: backward Euler 1.6e-16,
    Crank-Nicolson 5.8e-11 with ``|base| = 5e5 |y0|``), ``n_ops = 8 s + 8``.
    """
    dt = 0.25
    y0 = _y0()
    y1, _ = _step(name, SplitLinear(), y0, 0.0, dt, _linear_params(z, dt), SOLVERS[solver])
    r, scale = _rational_and_scale(name, z)
    scale = max(scale, 2.0 * _max_stage_base(name, z))
    defect = float(jnp.max(jnp.abs(y1 - r * y0)))
    n_ops = 8 * STAGES[name] + 8
    label = f"{name}_{solver}_R(z={z})"
    assert_roundoff(defect, scale=scale * float(jnp.max(jnp.abs(y0))), n_ops=n_ops, dtype="float64", label=label)


def test_bdf2_init_state():
    """``BDF2.init`` returns ``previous = s`` and ``started = False`` (contract section 3.3)."""
    y0 = _y0()
    ss = _make("BDF2").init(Forced(), y0, 0.0, 0.1, FORCED_PARAMS)
    assert isinstance(ss, BDF2State)
    assert ss.started.shape == ()
    assert ss.started.dtype == jnp.bool_
    assert not bool(ss.started)
    assert np.array_equal(np.asarray(ss.previous), np.asarray(y0))


@pytest.mark.parametrize("solver", list(SOLVERS))
def test_bdf2_first_step_is_backward_euler(solver):
    """The first BDF2 step is one BDF1 step ``(c1, c2, beta) = (1, 0, 1)`` (contract section 3.3).

    Nonlinear time-dependent model; after the step ``started`` is True and ``previous = s_0``.
    Round-off: ``scale = max |y1|``, ``n_ops = 32``.
    """
    y0, t, dt = _y0(), 0.2, 0.1
    bdf2 = _make("BDF2", SOLVERS[solver])
    y1, ss1 = bdf2.step(Forced(), y0, bdf2.init(Forced(), y0, t, dt, FORCED_PARAMS), t, dt, FORCED_PARAMS)
    be, _ = _step("BackwardEuler", Forced(), y0, t, dt, FORCED_PARAMS, SOLVERS[solver])
    assert_array_roundoff(y1, be, n_ops=32, dtype="float64", label=f"bdf2_first_step_{solver}")
    assert bool(ss1.started)
    assert np.array_equal(np.asarray(ss1.previous), np.asarray(y0))


@pytest.mark.parametrize("solver", list(SOLVERS))
@pytest.mark.parametrize("z", [-2.5, -0.7, 0.3])
def test_bdf2_recurrence_closed_form(solver, z):
    """BDF2 on y' = lambda y: ``y1 = y0/(1 - z)``, ``y_{n+1} = (4/3 y_n - 1/3 y_{n-1})/(1 - 2z/3)`` (HW II V.1).

    Five steps from the BDF1 start. Round-off: ``scale`` is the same recurrence on absolute values
    times ``max |y0|``, ``n_ops = 5 (8 e + 8)``.
    """
    n, dt = 5, 0.25
    params = _linear_params(z, dt)
    bdf2 = _make("BDF2", SOLVERS[solver])
    s = _y0()
    ss = bdf2.init(SplitLinear(), s, 0.0, dt, params)
    t = 0.0
    for _ in range(n):
        s, ss = bdf2.step(SplitLinear(), s, ss, t, dt, params)
        t = t + dt
    prev, cur = 1.0, 1.0 / (1.0 - z)
    aprev, acur = 1.0, 1.0 / abs(1.0 - z)
    for _ in range(n - 1):
        prev, cur = cur, (4.0 / 3.0 * cur - prev / 3.0) / (1.0 - 2.0 * z / 3.0)
        aprev, acur = acur, (4.0 / 3.0 * acur + aprev / 3.0) / abs(1.0 - 2.0 * z / 3.0)
    defect = float(jnp.max(jnp.abs(s - cur * _y0())))
    scale = acur * float(jnp.max(jnp.abs(_y0())))
    assert_roundoff(defect, scale=scale, n_ops=n * _n_ops("BDF2"), dtype="float64", label=f"bdf2_rec_{solver}_{z}")


@pytest.mark.parametrize("name", NAMES)
def test_quadrature_order_and_stage_times(name):
    """On y' = p t^(p-1) a method of order q integrates exactly for p <= q and not for p = q + 1.

    The quadrature conditions ``sum_i b_i c_i^(p-1) = 1/p`` (HNW I, section II.1) fail if a stage is
    evaluated at the wrong time, so this checks ``t + c_i dt`` and the use of ``t`` (``t = 0.3``,
    ``dt = 0.2``). BDF2 is started with the exact ``previous = y(t - dt)`` (its quadrature order is
    2 with exact history). Round-off: ``scale = (1 + (t + dt)^p + t^p) / min(gamma)`` (the stage
    division by ``gamma dt``), ``n_ops = 8 e + 4 p``.
    """
    t, dt, q = 0.3, 0.2, ORDERS[name]
    stepper = _make(name)
    for p in range(1, q + 2):
        model = Quadrature(p=p)
        y0 = jnp.asarray([1.0])
        ss = stepper.init(model, y0, t, dt, {})
        if name == "BDF2":
            ss = BDF2State(previous=jnp.asarray([1.0 + (t - dt) ** p - t**p]), started=jnp.asarray(True))
        y1, _ = stepper.step(model, y0, ss, t, dt, {})
        exact = 1.0 + (t + dt) ** p - t**p
        scale = (1.0 + (t + dt) ** p + t**p) / G2
        n_ops = 8 * EVALS[name] + 4 * p
        defect = float(y1[0]) - exact
        if p <= q:
            assert_roundoff(defect, scale=scale, n_ops=n_ops, dtype="float64", label=f"{name}_quad_p{p}")
        else:
            assert abs(defect) > NOT_EXACT_FACTOR * roundoff_atol(n_ops, scale, "float64")


@pytest.mark.parametrize("name", NAMES)
def test_both_parts_advanced(name):
    """The stepper treats ``explicit_rhs + implicit_rhs`` implicitly (contract sections 2.2 and 3.3).

    Splitting the same nonlinear right-hand side across the two parts gives the same step as putting
    it all in ``implicit_rhs``. Two steps, so BDF2 uses its started formula. Round-off:
    ``scale = max |y2|``, ``n_ops = 2 (8 e + 8)``.
    """
    y0, t, dt = _y0(), 0.2, 0.3
    stepper = _make(name)
    outs = []
    for model in (Forced(), ForcedCombined()):
        s, ss, tt = y0, stepper.init(model, y0, t, dt, FORCED_PARAMS), t
        for _ in range(2):
            s, ss = stepper.step(model, s, ss, tt, dt, FORCED_PARAMS)
            tt = tt + dt
        outs.append(s)
    assert_array_roundoff(outs[0], outs[1], n_ops=2 * _n_ops(name), dtype="float64", label=f"{name}_parts")


@pytest.mark.parametrize("name", NAMES)
def test_pytree_state(name):
    """A dict PyTree state is advanced leafwise, identically to each leaf advanced alone (contract 2.2)."""
    params = {"k": jnp.asarray(0.9)}
    state = {"a": jnp.linspace(0.0, 1.0, 4), "b": (jnp.full((2, 3), 2.0),)}
    out, _ = _step(name, TreeDecay(), state, 0.0, 0.1, params)
    assert jax.tree.structure(out) == jax.tree.structure(state)
    lin = {"le": -0.5 * params["k"], "li": -0.5 * params["k"]}
    for leaf_out, leaf_in in zip(jax.tree.leaves(out), jax.tree.leaves(state), strict=True):
        ref, _ = _step(name, SplitLinear(), leaf_in, 0.0, 0.1, lin)
        assert leaf_out.shape == leaf_in.shape
        assert_array_roundoff(leaf_out, ref, n_ops=_n_ops(name), dtype="float64", label=f"{name}_tree")


def _two_steps(stepper, model, y, t, dt, params):
    """Two steps from ``(y, t)`` (BDF2 reaches its started formula in the second)."""
    ss = stepper.init(model, y, t, dt, params)
    y, ss = stepper.step(model, y, ss, t, dt, params)
    y, ss = stepper.step(model, y, ss, t + dt, dt, params)
    return y


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_dtype_preserved_and_jit_matches_eager(name, dtype):
    """float32 stays float32 and float64 stays float64 (weakly typed coefficients); jit equals eager.

    float32 uses Newton tolerances ``1e-5`` (``1e-12`` is not reachable in float32, design section 10).
    Round-off: ``scale = max |y2|``, ``n_ops = 2 (8 e + 8)`` in the state dtype.
    """
    params = {"k": jnp.asarray(0.8, dtype), "w": jnp.asarray(3.0, dtype), "a": jnp.asarray(0.4, dtype)}
    solver = NEWTON if dtype == jnp.float64 else _newton(FLOAT32_NEWTON_RTOL, FLOAT32_NEWTON_ATOL)
    stepper = _make(name, solver)
    y0 = _y0(dtype=dtype)

    def f(y, t):
        return _two_steps(stepper, Forced(), y, t, 0.1, params)

    eager = f(y0, 0.2)
    jitted = jax.jit(f)(y0, 0.2)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert eager.shape == y0.shape
    label = f"{name}_jit_{jnp.dtype(dtype).name}"
    assert_array_roundoff(jitted, eager, n_ops=2 * _n_ops(name), dtype=jnp.dtype(dtype).name, label=label)


@pytest.mark.parametrize("name", NAMES)
def test_float32_onestep_linear(name):
    """float32 with OneStepNewton (exact for linear stages): the state stays float32 and matches float64.

    Round-off: ``scale = max |y2|``, ``n_ops = 2 (8 e + 8)`` in float32.
    """
    stepper = _make(name, ONESTEP)
    out = {}
    for dtype in (jnp.float32, jnp.float64):
        params = {"le": jnp.asarray(-1.2, dtype), "li": jnp.asarray(-0.8, dtype)}
        out[dtype] = _two_steps(stepper, SplitLinear(), _y0(dtype=dtype), 0.0, 0.1, params)
    assert out[jnp.float32].dtype == jnp.float32
    assert_array_roundoff(
        out[jnp.float32], out[jnp.float64], n_ops=2 * _n_ops(name), dtype="float32", label=f"{name}_f32_onestep"
    )


@pytest.mark.parametrize("name", NAMES)
def test_vmap_over_initial_states(name):
    """Mapping with vmap over a batch of initial states equals stepping each state alone (shape (3, 5) kept)."""
    batch = jnp.stack([_y0(), 2.0 * _y0(), -0.5 * _y0()])
    stepper = _make(name)

    def f(y):
        return _two_steps(stepper, Forced(), y, 0.2, 0.1, FORCED_PARAMS)

    out = jax.vmap(f)(batch)
    assert out.shape == batch.shape
    ref = jnp.stack([f(row) for row in batch])
    assert_array_roundoff(out, ref, n_ops=2 * _n_ops(name), dtype="float64", label=f"{name}_vmap")


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("solver", list(SOLVERS))
def test_check_grads_state_and_params(name, solver):
    """Forward and reverse derivatives of two steps w.r.t. state and params match finite differences.

    NewtonSolver differentiates by optimistix ImplicitAdjoint; OneStepNewton through its linear solve
    (exact on the linear model, design section 8).
    """
    stepper = _make(name, SOLVERS[solver])
    if solver == "newton":

        def f(y, k, a):
            params = {"k": k, "w": FORCED_PARAMS["w"], "a": a}
            return _two_steps(stepper, Forced(), y, 0.2, 0.1, params)

        args = (_y0(), jnp.asarray(0.8), jnp.asarray(0.4))
    else:

        def f(y, k, a):
            return _two_steps(stepper, SplitLinear(), y, 0.2, 0.1, {"le": k, "li": a})

        args = (_y0(), jnp.asarray(-0.8), jnp.asarray(-1.4))
    check_grads(jax.jit(f), args, order=1, modes=["fwd", "rev"])


@pytest.mark.parametrize("name", NAMES)
def test_traced_dt_and_no_retrace(name):
    """Time arguments may be traced (ScalarLike); repeated calls with new values do not retrace."""
    stepper = _make(name)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(y, t, dt):
        return _two_steps(stepper, Forced(), y, t, dt, FORCED_PARAMS)

    a = f(_y0(), jnp.asarray(0.2), jnp.asarray(0.1))
    b = f(2.0 * _y0(), jnp.asarray(0.5), jnp.asarray(0.05))
    ref = _two_steps(stepper, Forced(), 2.0 * _y0(), 0.5, 0.05, FORCED_PARAMS)
    assert a.shape == b.shape
    assert_array_roundoff(b, ref, n_ops=2 * _n_ops(name), dtype="float64", label=f"{name}_traced")


@pytest.mark.parametrize("name", NAMES)
def test_no_tracer_leaks(name):
    """A jitted step under ``jax.checking_leaks`` leaks no tracer (TESTING_STANDARDS unit tier).

    Uses ``OneStepNewton``: a bare ``NewtonSolver.root`` already reports a tracer held by equinox's
    while-loop cache (``equinox/internal/_loop/common.py``, measured outside any stepper), so that
    solver cannot isolate a leak of the stepper code.
    """
    stepper = _make(name, ONESTEP)
    with jax.checking_leaks():
        out = jax.jit(lambda y: _two_steps(stepper, Forced(), y, 0.2, 0.1, FORCED_PARAMS))(_y0())
    assert out.shape == _y0().shape
    assert np.all(np.isfinite(np.asarray(out)))


def _closed_form_power(name, z, n):
    """Return the n-step amplification and its absolute-value scale (one-step R^n or the BDF2 recurrence)."""
    if name != "BDF2":
        r, scale = _rational_and_scale(name, z)
        return r**n, scale**n
    prev, cur = 1.0, 1.0 / (1.0 - z)
    aprev, acur = 1.0, 1.0 / abs(1.0 - z)
    for _ in range(n - 1):
        prev, cur = cur, (4.0 / 3.0 * cur - prev / 3.0) / (1.0 - 2.0 * z / 3.0)
        aprev, acur = acur, (4.0 / 3.0 * acur + aprev / 3.0) / abs(1.0 - 2.0 * z / 3.0)
    return cur, acur


@pytest.mark.parametrize("name", NAMES)
def test_integrate_equals_closed_form_power(name):
    """``integrate`` with n steps on y' = lambda y gives ``R(z)^n y0`` (BDF2: its recurrence), n = 12, z = -0.3.

    Round-off: ``scale`` = the closed form on absolute values times ``max |y0|``, ``n_ops = n (8 e + 8)``.
    """
    n, dt, z = 12, 0.1, -0.3
    rec = SnapshotRecorder(observables=(), every=n)
    y0 = _y0()
    model, stepper = SplitLinear(), _make(name)
    out, _ = integrate(model, stepper, y0, t0=0.0, dt=dt, n_snapshots=1, recorder=rec, params=_linear_params(z, dt))
    amp, scale = _closed_form_power(name, z, n)
    defect = float(jnp.max(jnp.abs(out - amp * y0)))
    n_ops = n * _n_ops(name)
    label = f"{name}_integrate_R^n"
    assert_roundoff(defect, scale=scale * float(jnp.max(jnp.abs(y0))), n_ops=n_ops, dtype="float64", label=label)


@pytest.mark.parametrize("name", NAMES)
def test_integrate_matches_step_loop(name):
    """``integrate`` (t advanced by dt per step) equals a Python loop of steps on a time-dependent model.

    Round-off: ``scale = max |y_N|``, ``n_ops = N (8 e + 8)`` with ``N = 2 x 3``.
    """
    n_snap, every, dt = 2, 3, 0.05
    rec = SnapshotRecorder(observables=(), every=every)
    stepper = _make(name)
    y0 = _y0()
    out, _ = jax.jit(
        lambda y: integrate(Forced(), stepper, y, t0=0.1, dt=dt, n_snapshots=n_snap, recorder=rec, params=FORCED_PARAMS)
    )(y0)
    s, t = y0, jnp.asarray(0.1)
    ss = stepper.init(Forced(), s, t, dt, FORCED_PARAMS)
    for _ in range(n_snap * every):
        s, ss = stepper.step(Forced(), s, ss, t, dt, FORCED_PARAMS)
        t = t + dt
    n_ops = n_snap * every * _n_ops(name)
    assert_array_roundoff(out, s, n_ops=n_ops, dtype="float64", label=f"{name}_integrate_loop")
