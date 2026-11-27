"""cfdlab.time.imex: ARS(2,2,2) and Kennedy-Carpenter ARK3(2)4L[2]SA additive Runge-Kutta steppers.

Laws checked: one step on the split linear test equation ``y' = lam_e y + lam_i y`` equals the additive
stability function ``R(z_e, z_i) = 1 + (z_e b_E + z_i b_I)^T (I - z_e A_E - z_i A_I)^{-1} 1``
(Ascher, Ruuth and Spiteri 1997; Kennedy and Carpenter 2003), including a stiff implicit point
``z_i = -1e6``; with one part zero the ARS(2,2,2) parts have the literature forms ``1 + z + z^2/2``
(explicit) and ``(1 + (1 - 2g) z)/(1 - g z)^2`` (implicit, Alexander's SDIRK2); with ``explicit_rhs = 0``
ARS(2,2,2) is SDIRK2 (same stage equations); a step on a nonlinear model equals an independent
reference implementation with closed-form stage roots and re-evaluated (non-stiff) stage derivatives,
which checks the stage relation ``kI = (z - base)/(gamma dt)`` (design section 11, finding 3) and the
global stiff accuracy of ARS(2,2,2) (``z_3`` equals the weighted sum); the quadrature conditions
``sum_i b_i c_i^(p-1) = 1/p`` of both parts (exact up to the order, not beyond), which checks the stage
times; on the relaxation model ``x' = -y``, ``y' = x + (sin x - y)/eps`` ARS(2,2,2) stays within
``eps (pi/2 + 1/2)`` of ``y = sin x`` uniformly in ``eps`` (asymptotic preservation, Pareschi and Russo
2005), while a re-evaluated weighted sum leaves the manifold by about 4.7e6 eps (negative control) and
ARK3 is measured not AP; plus the D4 checklist (shapes and dtypes, vmap, jit versus eager, float32
preserved, ``check_grads``, no retracing, no tracer leaks, PyTree states, ``integrate``). Both injected
solvers are exercised. No reference-registry key is used (all values derived). Section 2.2 lists no
ValueError rule for the IMEX steppers (their only field is the injected solver, type-checked only),
so there is no ``test_invalid_config_raises`` here. Test models are local (design section 14).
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
from cfdlab.time.imex import IMEXARK3, IMEXARS222
from cfdlab.time.implicit import SDIRK2
from cfdlab.time.integrate import integrate
from cfdlab.time.tableaus import ARK3_EXPLICIT, ARK3_IMPLICIT, ARS222_EXPLICIT, ARS222_IMPLICIT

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
# Manifold deviation, in units of eps, that counts as "off the manifold" for the negative controls
# (a named threshold that defines "not asymptotic preserving", not an assertion tolerance).
OFF_MANIFOLD_FACTOR = 1.0e3

G2 = 1.0 - 1.0 / math.sqrt(2.0)
# Derived slow-manifold bound (design section 10, P02-C04): |y - sin x| <= eps (pi/2 + 1/2).
MANIFOLD_BOUND = math.pi / 2.0 + 0.5

_META = SolverMetadata(
    key="test.imex_local",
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
CLASSES = {"IMEXARS222": IMEXARS222, "IMEXARK3": IMEXARK3}
ORDERS = {"IMEXARS222": 2, "IMEXARK3": 3}
TABLEAUS = {"IMEXARS222": (ARS222_EXPLICIT, ARS222_IMPLICIT), "IMEXARK3": (ARK3_EXPLICIT, ARK3_IMPLICIT)}
# ARS(2,2,2) is globally stiffly accurate and returns its last stage; ARK3 forms the weighted sum.
STIFFLY_ACCURATE = {"IMEXARS222": True, "IMEXARK3": False}
# Per-step evaluation count e = explicit evaluations + 3 x implicit stage solves (design section 10).
EVALS = {"IMEXARS222": 9, "IMEXARK3": 13}
STAGES = {"IMEXARS222": 3, "IMEXARK3": 4}
NAMES = list(CLASSES)


def _n_ops(name):
    """Longest dependent chain of one step: ``8 e + 8``."""
    return 8 * EVALS[name] + 8


class SplitLinear(AbstractModel[jax.Array]):
    """Final test model (linear). ``y' = lam_e y + lam_i y`` with ``params["le"]``, ``params["li"]``."""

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
    """Final test model. ``y' = p t^(p-1)`` in the explicit or the implicit part, exact ``y0 + t^p - t0^p``."""

    metadata: ClassVar[SolverMetadata] = _META
    p: int = eqx.field(static=True)
    implicit: bool = eqx.field(static=True)

    def _forcing(self, s, t):
        tt = jnp.asarray(t, s.dtype)
        return jnp.full_like(s, self.p * tt ** (self.p - 1))

    def explicit_rhs(self, s, t, params):
        """Return the explicit part (the forcing unless ``implicit``)."""
        return jnp.zeros_like(s) if self.implicit else self._forcing(s, t)

    def implicit_rhs(self, s, t, params):
        """Return the implicit part (the forcing if ``implicit``)."""
        return self._forcing(s, t) if self.implicit else jnp.zeros_like(s)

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


class ForcedImplicitOnly(AbstractModel[jax.Array]):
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


class Relaxation(AbstractModel[jax.Array]):
    """Final test model (stiff relaxation). ``x' = -y``, ``y' = x + (sin x - y)/eps``; ``(-y, x)`` explicit."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return ``(-y, x)``."""
        return jnp.stack([-s[1], s[0]])

    def implicit_rhs(self, s, t, params):
        """Return ``(0, (sin x - y)/eps)``."""
        return jnp.stack([jnp.zeros_like(s[0]), (jnp.sin(s[0]) - s[1]) / params["eps"]])

    def max_stable_dt(self, s, params):
        """Return ``2 eps`` (unused)."""
        return 2.0 * jnp.asarray(params["eps"], s.dtype)

    def conserved_totals(self, s):
        """Return an empty array: nothing is conserved."""
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return the operation count per right-hand-side evaluation."""
        return 16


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


def _two_steps(stepper, model, y, t, dt, params):
    """Two steps from ``(y, t)``."""
    ss = stepper.init(model, y, t, dt, params)
    y, ss = stepper.step(model, y, ss, t, dt, params)
    y, ss = stepper.step(model, y, ss, t + dt, dt, params)
    return y


def _arrays(name):
    tab_e, tab_i = TABLEAUS[name]
    return (
        np.asarray(tab_e.a, dtype=float),
        np.asarray(tab_i.a, dtype=float),
        np.asarray(tab_e.b, dtype=float),
        np.asarray(tab_i.b, dtype=float),
        np.asarray(tab_e.c, dtype=float),
    )


def _additive_amplification(name, ze, zi):
    """Return ``R(z_e, z_i)`` and the summed-term round-off scale of one step on ``y' = (lam_e + lam_i) y``.

    Stage values ``Y = (I - z_e A_E - z_i A_I)^{-1} 1`` (``y0 = 1``), ``R = 1 + (z_e b_E + z_i b_I)^T Y``.
    Scale (contract amendment 11): ``max(|R|, 2 max_i |base_i|, T)`` with ``base_i = (1 - z_i aI_ii) Y_i``
    (a stage solved by a Newton step from ``base_i`` cancels terms of size ``|base_i|``) and, for the
    weighted-sum update of ARK3, the summed terms ``T = 1 + sum_i |bE_i z_e Y_i| + sum_i |bI_i| t_i`` with
    ``t_i = (|Y_i| + |base_i|)/aI_ii`` for an implicit stage (``dt kI_i = (z_i - base_i)/aI_ii``) and
    ``|z_i Y_i|`` for an explicit one.
    """
    ae, ai, be, bi, _ = _arrays(name)
    s = ae.shape[0]
    y = np.linalg.solve(np.eye(s) - ze * ae - zi * ai, np.ones(s))
    r = 1.0 + (ze * be + zi * bi) @ y
    diag = np.diag(ai)
    base = (1.0 - zi * diag) * y
    implicit = diag != 0.0
    scale = max(abs(r), 2.0 * float(np.max(np.abs(base[implicit]))))
    if not STIFFLY_ACCURATE[name]:
        ti = np.where(implicit, (np.abs(y) + np.abs(base)) / np.where(implicit, diag, 1.0), np.abs(zi * y))
        scale = max(scale, 1.0 + float(np.sum(np.abs(be * ze * y)) + np.sum(np.abs(bi) * ti)))
    return float(r), scale


def _forced_reference(name, y, t, dt, k, w, a):
    """Independent NumPy IMEX step on ``Forced`` with closed-form stage roots and re-evaluated derivatives.

    The implicit stage ``z - base + gamma dt a z^2 = 0`` has the root ``z = 2 base/(1 + sqrt(1 + 4 gamma dt a base))``
    (cancellation-free form); ``kI_i = -a z_i^2`` and ``kE_i = -k z_i + sin(w (t + c_i dt))`` are evaluated
    (non-stiff, so re-evaluation is accurate). Returns the last stage ``z_s`` and the weighted sum
    ``y + dt sum_i (bE_i kE_i + bI_i kI_i)``.
    """
    ae, ai, be, bi, c = _arrays(name)
    y = np.asarray(y, dtype=float)
    ke, ki = [], []
    z = y
    for i in range(ae.shape[0]):
        base = y + dt * sum(ae[i, j] * ke[j] + ai[i, j] * ki[j] for j in range(i))
        gdt = ai[i, i] * dt
        z = base if gdt == 0.0 else 2.0 * base / (1.0 + np.sqrt(1.0 + 4.0 * gdt * a * base))
        ke.append(-k * z + np.sin(w * (t + c[i] * dt)))
        ki.append(-a * z**2)
    weighted = y + dt * sum(be[i] * ke[i] + bi[i] * ki[i] for i in range(ae.shape[0]))
    return z, weighted


def _relaxation_reference_reevaluated(name, s, dt, eps):
    """NumPy IMEX step on ``Relaxation`` with exact stage solves but RE-EVALUATED stiff derivatives.

    The stage ``z - base - gamma dt (0, (sin z_x - z_y)/eps) = 0`` keeps ``z_x = base_x`` and gives
    ``z_y = (base_y + (gamma dt/eps) sin base_x)/(1 + gamma dt/eps)``; ``kI_i = (0, (sin z_x - z_y)/eps)``
    is re-evaluated and the step returns the weighted sum. This is the variant design section 11
    (finding 3) measured off the manifold; it is a negative control, not a model of the stepper.
    """
    ae, ai, be, bi, _ = _arrays(name)
    ke, ki = [], []
    for i in range(ae.shape[0]):
        base = s + dt * sum(ae[i, j] * ke[j] + ai[i, j] * ki[j] for j in range(i))
        gdt = ai[i, i] * dt
        z = base
        if gdt != 0.0:
            z = np.array([base[0], (base[1] + gdt / eps * np.sin(base[0])) / (1.0 + gdt / eps)])
        ke.append(np.array([-z[1], z[0]]))
        ki.append(np.array([0.0, (np.sin(z[0]) - z[1]) / eps]))
    return s + dt * sum(be[i] * ke[i] + bi[i] * ki[i] for i in range(ae.shape[0]))


def _linear_params(ze, zi, dt):
    return {"le": jnp.asarray(ze / dt), "li": jnp.asarray(zi / dt)}


@pytest.mark.parametrize("name", NAMES)
def test_is_final_stepper_with_classvar_order_and_injected_solver(name):
    """Contract section 3.4: each stepper implements AbstractTimeStepper, has a ClassVar order and one solver field."""
    stepper = _make(name)
    assert isinstance(stepper, AbstractTimeStepper)
    assert [f.name for f in dataclasses.fields(stepper)] == ["solver"]
    assert isinstance(stepper.solver, AbstractNonlinearSolver)
    assert type(stepper).order == ORDERS[name]
    assert "order" not in vars(stepper)


@pytest.mark.parametrize("name", NAMES)
def test_init_returns_none(name):
    """Both IMEX methods keep no stepper state (SState = None; no FSAL reuse of kI_4 in ARK3, section 3.4)."""
    assert _make(name).init(Forced(), _y0(), 0.0, 0.1, FORCED_PARAMS) is None


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    ("solver", "ze", "zi"),
    [
        ("newton", -0.6, -1.9),
        ("newton", 0.3, -0.4),
        ("newton", -1.2, 0.5),
        ("onestep", -0.6, -1.9),
        ("onestep", 0.4, 0.2),
        ("onestep", -0.5, -1.0e6),
    ],
)
def test_one_step_equals_additive_stability_function(name, solver, ze, zi):
    """One step on ``y' = lam_e y + lam_i y`` equals ``R(z_e, z_i) y0`` (additive RK, ARS 1997 section 2).

    ``R(z_e, z_i) = 1 + (z_e b_E + z_i b_I)^T (I - z_e A_E - z_i A_I)^{-1} 1`` from the tableaus, so the
    explicit part is advanced with ``A_E, b_E`` and the implicit part with ``A_I, b_I``. ``z_i = -1e6`` is a
    stiff implicit stage (OneStepNewton only, design section 5.1). Round-off: ``scale`` = the summed-term
    scale of ``_additive_amplification`` (contract amendment 11) times ``max |y0|``, ``n_ops = 8 s + 8``.
    """
    dt = 0.25
    y0 = _y0()
    y1, ss = _step(name, SplitLinear(), y0, 0.0, dt, _linear_params(ze, zi, dt), SOLVERS[solver])
    assert ss is None
    r, scale = _additive_amplification(name, ze, zi)
    defect = float(jnp.max(jnp.abs(y1 - r * y0)))
    label = f"{name}_{solver}_R(ze={ze},zi={zi})"
    n_ops = 8 * STAGES[name] + 8
    assert_roundoff(defect, scale=scale * float(jnp.max(jnp.abs(y0))), n_ops=n_ops, dtype="float64", label=label)


@pytest.mark.parametrize("part", ["explicit", "implicit"])
@pytest.mark.parametrize("z", [-2.5, -0.7, 0.3, 1.1])
def test_ars222_part_stability_functions(part, z):
    """ARS(2,2,2) parts have the literature stability functions (ARS 1997 section 2.6; Alexander 1977).

    Explicit part alone (``lam_i = 0``): ``1 + z + z^2/2`` (a second-order two-stage explicit RK).
    Implicit part alone (``lam_e = 0``): ``(1 + (1 - 2g) z)/(1 - g z)^2``, ``g = 1 - 1/sqrt(2)``.
    Round-off: ``scale = (sum_k |p_k||z|^k + |R| sum_k |q_k||z|^k)/|Q|`` times ``max |y0|``, ``n_ops = 32``.
    """
    dt = 0.5
    ze, zi = (z, 0.0) if part == "explicit" else (0.0, z)
    y0 = _y0()
    y1, _ = _step("IMEXARS222", SplitLinear(), y0, 0.0, dt, _linear_params(ze, zi, dt), ONESTEP)
    if part == "explicit":
        r = 1.0 + z + z**2 / 2.0
        scale = 1.0 + abs(z) + z**2 / 2.0
    else:
        q = (1.0 - G2 * z) ** 2
        r = (1.0 + (1.0 - 2.0 * G2) * z) / q
        scale = (1.0 + abs(1.0 - 2.0 * G2) * abs(z) + abs(r) * (1.0 + G2 * abs(z)) ** 2) / q
    defect = float(jnp.max(jnp.abs(y1 - r * y0)))
    label = f"ars222_{part}_R({z})"
    assert_roundoff(defect, scale=scale * float(jnp.max(jnp.abs(y0))), n_ops=32, dtype="float64", label=label)


@pytest.mark.parametrize("solver", list(SOLVERS))
def test_ars222_implicit_part_is_sdirk2(solver):
    """With ``explicit_rhs = 0`` ARS(2,2,2) is Alexander's SDIRK2 (ARS 1997 section 2.6).

    Its implicit tableau restricted to stages 2 and 3 is ``a = ((g, 0), (1 - g, g))``, ``c = (g, 1)``, the
    SDIRK2 tableau; the first (explicit) stage carries ``aI_i1 = 0``. Nonlinear time-dependent model, two
    steps against ``cfdlab.time.implicit.SDIRK2``. Round-off: ``scale = max |y2|``, ``n_ops = 2 (8 e + 8)``.
    """
    y0, t, dt = _y0(), 0.2, 0.3
    model = ForcedImplicitOnly()
    if solver == "onestep":
        model, params = SplitLinear(), {"le": jnp.asarray(0.0), "li": jnp.asarray(-1.7)}
    else:
        params = FORCED_PARAMS
    ars = _two_steps(_make("IMEXARS222", SOLVERS[solver]), model, y0, t, dt, params)
    sdirk = _two_steps(SDIRK2(solver=SOLVERS[solver]), model, y0, t, dt, params)
    n_ops = 2 * _n_ops("IMEXARS222")
    assert_array_roundoff(ars, sdirk, n_ops=n_ops, dtype="float64", label=f"ars222_is_sdirk2_{solver}")


@pytest.mark.parametrize("name", NAMES)
def test_stage_relation_matches_reevaluated_reference(name):
    """Design section 11 (finding 3): stage derivatives from ``(z - base)/(gamma dt)`` equal re-evaluated ones.

    On the non-stiff nonlinear ``Forced`` model (Newton to 1e-12) one step equals the NumPy reference
    with closed-form stage roots and re-evaluated ``kI = -a z^2``; ARS(2,2,2) is compared with the
    reference's last stage, ARK3 with its weighted sum. Round-off: ``scale = max |y1|``,
    ``n_ops = 8 e + 8``.
    """
    y0, t, dt = _y0(), 0.2, 0.3
    k, w, a = (float(FORCED_PARAMS[key]) for key in ("k", "w", "a"))
    y1, _ = _step(name, Forced(), y0, t, dt, FORCED_PARAMS)
    last, weighted = _forced_reference(name, np.asarray(y0), t, dt, k, w, a)
    ref = last if STIFFLY_ACCURATE[name] else weighted
    assert_array_roundoff(y1, ref, n_ops=_n_ops(name), dtype="float64", label=f"{name}_reference")


def test_ars222_returns_last_stage():
    """ARS(2,2,2) is globally stiffly accurate (ARS 1997): ``z_3 = y + dt sum_i (bE_i kE_i + bI_i kI_i)``.

    On ``Forced`` the reference's last stage and weighted sum agree at round-off (both last rows of
    ``a`` equal ``b``), and the stepper equals both. Round-off: ``scale = max |y1|``, ``n_ops = 8 e + 8``.
    """
    y0, t, dt = _y0(), 0.2, 0.3
    k, w, a = (float(FORCED_PARAMS[key]) for key in ("k", "w", "a"))
    last, weighted = _forced_reference("IMEXARS222", np.asarray(y0), t, dt, k, w, a)
    y1, _ = _step("IMEXARS222", Forced(), y0, t, dt, FORCED_PARAMS)
    n_ops = _n_ops("IMEXARS222")
    assert_array_roundoff(weighted, last, n_ops=n_ops, dtype="float64", label="ars222_last_eq_weighted")
    assert_array_roundoff(y1, last, n_ops=n_ops, dtype="float64", label="ars222_returns_last")


def _relaxation_deviations(name, eps, n):
    """Return ``max_n |y_n - sin x_n|`` over ``n`` steps of ``T = 1`` from ``(pi/2, 1)`` (OneStepNewton)."""
    stepper = _make(name, ONESTEP)
    params = {"eps": jnp.asarray(eps)}
    model = Relaxation()
    step = jax.jit(lambda s, t, dt: stepper.step(model, s, None, t, dt, params)[0])
    s, dt, worst = jnp.asarray([math.pi / 2.0, 1.0]), 1.0 / n, 0.0
    for j in range(n):
        s = step(s, jnp.asarray(j * dt), jnp.asarray(dt))
        worst = max(worst, abs(float(s[1]) - math.sin(float(s[0]))))
    return worst


@pytest.mark.parametrize("eps", [1.0e-2, 1.0e-6, 1.0e-12])
@pytest.mark.parametrize("n", [8, 32])
def test_ars222_stays_on_slow_manifold(eps, n):
    """Asymptotic preservation of ARS(2,2,2) on ``x' = -y``, ``y' = x + (sin x - y)/eps`` (ARS 1997).

    The slow manifold is ``y = sin x + eps (x + sin x cos x) + O(eps^2)`` and ``x + sin x cos x <= pi/2``
    on ``0 < x <= pi/2``, so ``|y_n - sin x_n| <= eps (pi/2 + 1/2)`` at every step, uniformly in ``eps``
    (design section 10, P02-C04; the gate test runs the full grid). Prototype ratios 1.85 (eps 1e-2,
    N 8), 1.53 to 1.57 (eps <= 1e-6). Plain inequality on the derived bound plus
    ``roundoff_atol(n_ops = 80 N, scale = 1)`` (``N e c`` with ``e = 5``, ``c = 16``).
    """
    worst = _relaxation_deviations("IMEXARS222", eps, n)
    allowed = eps * MANIFOLD_BOUND + roundoff_atol(80 * n, 1.0, "float64")
    assert worst <= allowed, f"deviation {worst:.3e} > {allowed:.3e} (eps={eps}, N={n})"


def test_reevaluated_weighted_sum_leaves_manifold():
    """Negative control for the stage relation (design section 11, finding 3) at ``eps = 1e-12``, ``N = 8``.

    The same ARS(2,2,2) stages with re-evaluated ``kI = (sin z_x - z_y)/eps`` and the weighted-sum update
    amplify round-off by ``1/eps``: prototype deviation 4.7e6 eps, above ``OFF_MANIFOLD_FACTOR`` times the
    AP bound, while the stepper stays below the bound (``test_ars222_stays_on_slow_manifold``).
    """
    eps, n = 1.0e-12, 8
    s, worst = np.asarray([math.pi / 2.0, 1.0]), 0.0
    for _ in range(n):
        s = _relaxation_reference_reevaluated("IMEXARS222", s, 1.0 / n, eps)
        worst = max(worst, abs(s[1] - math.sin(s[0])))
    assert worst > OFF_MANIFOLD_FACTOR * eps * MANIFOLD_BOUND


def test_ark3_is_not_asymptotic_preserving():
    """ARK3(2)4L[2]SA is not globally stiffly accurate, hence not AP (Kennedy and Carpenter 2003; section 3.4).

    Its explicit last row differs from ``b_E``, so the update leaves the manifold by an ``eps``-independent
    amount: prototype deviation 6.9e-5 at ``N = 64`` for every ``eps <= 1e-8`` (6.9e7 eps at 1e-12), above
    ``OFF_MANIFOLD_FACTOR`` times the AP bound. This records the measured limitation in the docstring.
    """
    eps = 1.0e-12
    assert _relaxation_deviations("IMEXARK3", eps, 64) > OFF_MANIFOLD_FACTOR * eps * MANIFOLD_BOUND


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("implicit", [False, True], ids=["explicit_part", "implicit_part"])
def test_quadrature_order_and_stage_times(name, implicit):
    """On ``y' = p t^(p-1)`` in one part the method is exact for ``p <= q`` and not for ``p = q + 1``.

    The quadrature conditions ``sum_i b_i c_i^(p-1) = 1/p`` (HNW I, section II.1) of the explicit and the
    implicit tableau fail if a stage is evaluated at the wrong time, so this checks ``t + c_i dt`` for
    both parts (``t = 0.3``, ``dt = 0.2``). Defects beyond the order (prototype): ARS(2,2,2) ``p = 3``
    -0.187 (explicit) and 0.020 (implicit) times ``dt^3``; ARK3 ``p = 4`` 1.4e-3 times ``dt^4``.
    Round-off: ``scale = (1 + (t + dt)^p + t^p)/min_i aI_ii`` (the stage division by ``gamma dt``),
    ``n_ops = 8 e + 4 p``.
    """
    t, dt, q = 0.3, 0.2, ORDERS[name]
    gamma_min = min(v for v in np.diag(np.asarray(TABLEAUS[name][1].a)) if v != 0.0)
    stepper = _make(name)
    for p in range(1, q + 2):
        model = Quadrature(p=p, implicit=implicit)
        y1, _ = stepper.step(model, jnp.asarray([1.0]), None, t, dt, {})
        exact = 1.0 + (t + dt) ** p - t**p
        scale = (1.0 + (t + dt) ** p + t**p) / gamma_min
        n_ops = 8 * EVALS[name] + 4 * p
        defect = float(y1[0]) - exact
        if p <= q:
            assert_roundoff(defect, scale=scale, n_ops=n_ops, dtype="float64", label=f"{name}_quad_p{p}_{implicit}")
        else:
            assert abs(defect) > NOT_EXACT_FACTOR * roundoff_atol(n_ops, scale, "float64")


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

    NewtonSolver differentiates by optimistix ImplicitAdjoint (nonlinear ``Forced``); OneStepNewton
    through its linear solve (exact on the linear model, design section 8).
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
    while-loop cache (contract amendment 12), so that solver cannot isolate a leak of the stepper code.
    """
    stepper = _make(name, ONESTEP)
    with jax.checking_leaks():
        out = jax.jit(lambda y: _two_steps(stepper, Forced(), y, 0.2, 0.1, FORCED_PARAMS))(_y0())
    assert out.shape == _y0().shape
    assert np.all(np.isfinite(np.asarray(out)))


@pytest.mark.parametrize("name", NAMES)
def test_integrate_equals_closed_form_power(name):
    """``integrate`` with n steps on the split linear equation gives ``R(z_e, z_i)^n y0``, n = 12.

    ``z_e = -0.2``, ``z_i = -0.3``. Round-off: ``scale`` = (the summed-term scale of one step)^n times
    ``max |y0|``, ``n_ops = n (8 e + 8)``.
    """
    n, dt, ze, zi = 12, 0.1, -0.2, -0.3
    rec = SnapshotRecorder(observables=(), every=n)
    y0 = _y0()
    params = _linear_params(ze, zi, dt)
    out, _ = integrate(SplitLinear(), _make(name), y0, t0=0.0, dt=dt, n_snapshots=1, recorder=rec, params=params)
    r, scale = _additive_amplification(name, ze, zi)
    defect = float(jnp.max(jnp.abs(out - r**n * y0)))
    n_ops = n * _n_ops(name)
    label = f"{name}_integrate_R^n"
    assert_roundoff(defect, scale=scale**n * float(jnp.max(jnp.abs(y0))), n_ops=n_ops, dtype="float64", label=label)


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
