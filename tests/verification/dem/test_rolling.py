"""P09-C09 sliding sphere: transition to rolling at the predicted time and velocity (derived; no reference key).

``sliding_sphere(n)``: a sphere ``R = 0.01``, density 2500, launched at ``v0 = 1`` without spin on the floor with
Coulomb friction ``mu = 0.3``, linear normal law at the equilibrium overlap ``delta_eq = m g / k_n`` (so ``F_n = m g``
at every step), ``k_t = (2/7) k_n`` and half-critical tangential damping. Derived here with SymPy: during sliding the
friction force is ``-mu m g`` and the torque ``a mu m g`` about the centre (lever arm ``a = R - delta_eq / 2``,
``I = (2/5) m R^2``), so the slip ``v - a omega`` falls linearly and vanishes at ``t* = v0 / (mu g (1 + m a^2 / I))``;
``m v a + I omega`` (angular momentum about the contact point) is conserved, so the rolling velocity is ``v* = v0 /
(1 + I / (m a^2))``; at ``a = R`` these are ``2 v0 / (7 mu g)`` and ``5 v0 / 7``. The arm correction (7.1e-4 relative
in ``t*``) is far above round-off, so the exact arm is used. The KDK step integrates constant accelerations exactly,
so every assertion is at round-off. ``ContactResult`` has no sliding flag for wall contacts, so the capped steps are
identified from the trial force of the Cundall-Strack spring rebuilt from the state, the predictors and the spring
before the step (``|F_trial| > mu max(F_n, 0)``, contract section 3.10). Contract: docs/design/phase-09.md section 8
(P09-C09).
"""

import functools
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from cfdlab.core.interfaces import Case
from cfdlab.dem.cases import sliding_sphere
from cfdlab.dem.contact import ContactModel
from cfdlab.dem.integrators import DEMKDK
from cfdlab.dem.models import LinearDEM
from cfdlab.testing.tolerances import ToleranceError, assert_positive, assert_roundoff

pytestmark = pytest.mark.verification

F64 = "float64"
LEVELS = [50, 100, 200]


@functools.cache
def _rolling_formulas() -> tuple[Any, Any]:
    """Derive ``t*(v0, mu, g, m, a, I)`` and ``v*(v0, m, a, I)`` of the sliding-to-rolling transition (SymPy)."""
    m, g, mu, v0, a, inertia, t, r = sp.symbols("m g mu v0 a I t R", positive=True)
    v = v0 - mu * g * t  # m dv/dt = -mu m g
    w = a * mu * m * g * t / inertia  # I domega/dt = a mu m g (torque of the friction force about the centre)
    t_star = sp.solve(sp.Eq(v - a * w, 0), t)[0]
    v_star = sp.simplify(v.subs(t, t_star))
    assert sp.simplify(t_star - v0 / (mu * g * (1 + m * a**2 / inertia))) == 0
    assert sp.simplify(v_star - v0 / (1 + inertia / (m * a**2))) == 0
    assert sp.diff(m * v * a + inertia * w, t) == 0  # angular momentum about the contact point
    rolling = {inertia: sp.Rational(2, 5) * m * r**2, a: r}
    assert sp.simplify(t_star.subs(rolling) - 2 * v0 / (7 * mu * g)) == 0
    assert sp.simplify(v_star.subs(rolling) - sp.Rational(5, 7) * v0) == 0
    return sp.lambdify((v0, mu, g, m, a, inertia), t_star), sp.lambdify((v0, m, a, inertia), v_star)


def _capped(model: Any, s_old: Any, x_new: Any, v_star: Any, w_star: Any, dt: Any, f_n: Any) -> Any:
    """Whether the floor spring of sphere 0 hit the Coulomb cap: ``|-k_t xi_trial - gamma_t v_t| > mu max(F_n, 0)``."""
    cm = model.contact
    n = jnp.asarray([0.0, 0.0, -1.0], x_new.dtype)
    arm = s_old.radius[0] - 0.5 * (s_old.radius[0] - x_new[0, 2])
    v_c = v_star[0] + jnp.cross(arm * w_star[0], n)
    v_t = v_c - jnp.dot(v_c, n) * n
    xi = s_old.xi_wall[0, 0]
    xi_trial = xi - jnp.dot(xi, n) * n + v_t * dt
    trial = -cm.k_t_linear * xi_trial - cm.gamma_t * v_t
    return jnp.linalg.norm(trial) > cm.mu * jnp.where(f_n[0, 0] > 0, f_n[0, 0], 0.0)


@eqx.filter_jit
def _scan(model: Any, s0: Any, dt: Any, n_steps: int, params: Any) -> Any:
    stepper = DEMKDK()
    st0 = stepper.init(model, s0, 0.0, dt, params)
    zero = jnp.zeros((), dt.dtype)
    res0 = model.forces(s0, s0.particles.velocities, s0.omega, zero, params)
    cap0 = _capped(model, s0, s0.particles.positions, s0.particles.velocities, s0.omega, zero, res0.wall_normal_force)

    def body(carry: Any, _: Any) -> Any:
        s, st, t = carry
        v_star = s.particles.velocities + dt * st.a
        w_star = s.omega + dt * st.alpha
        s_new, st_new = stepper.step(model, s, st, t, dt, params)
        moved = eqx.tree_at(lambda q: q.particles.positions, s, s_new.particles.positions)
        res = model.forces(moved, v_star, w_star, dt, params)
        cap = _capped(model, s, s_new.particles.positions, v_star, w_star, dt, res.wall_normal_force)
        return (s_new, st_new, t + dt), (
            s_new.particles.positions[0],
            s_new.particles.velocities[0],
            s_new.omega[0],
            cap,
        )

    _, out = jax.lax.scan(body, (s0, st0, zero), None, length=n_steps)
    first = (s0.particles.positions[0], s0.particles.velocities[0], s0.omega[0], cap0)
    return jax.tree.map(lambda a, b: jnp.concatenate([a[None], b]), first, out)


def _no_damping(case: Case) -> Case:
    """Return the same case with ``gamma_t = 0`` (negative control: the slip oscillates after the transition)."""
    cm = case.model.contact
    model = LinearDEM(
        contact=ContactModel(
            normal=cm.normal, mu=cm.mu, gamma_t=0.0, mu_r=cm.mu_r, k_t_linear=cm.k_t_linear, walls=cm.walls
        ),
        cap=1,
    )
    return Case(model, case.stepper, case.state0, case.params, case.dt, case.n_steps, case.objective)


@functools.cache
def _history(steps_per_period: int, damped: bool = True) -> tuple[Case, Any, dict[str, float]]:
    """Run ``sliding_sphere(steps_per_period)`` (or its undamped control); positions, velocities, spins, cap flags."""
    case = sliding_sphere(steps_per_period)
    case = case if damped else _no_damping(case)
    out = _scan(case.model, case.state0, jnp.asarray(case.dt, jnp.float64), case.n_steps, case.params)
    s0 = case.state0
    m, r = float(s0.mass[0]), float(s0.radius[0])
    g = -float(case.params["g"][2])
    d_eq = m * g / case.model.contact.normal.k_n
    a, inertia = r - d_eq / 2, float(s0.inertia[0])
    v0 = float(s0.particles.velocities[0, 0])
    t_fn, v_fn = _rolling_formulas()
    ref = {
        "m": m,
        "a": a,
        "I": inertia,
        "v0": v0,
        "t_star": float(t_fn(v0, case.model.contact.mu, g, m, a, inertia)),
        "v_star": float(v_fn(v0, m, a, inertia)),
    }
    return case, jax.tree.map(np.asarray, out), ref


def _ops(case: Case) -> int:
    return case.n_steps * case.model.ops_per_step()


@pytest.mark.parametrize("steps_per_period", [pytest.param(50, marks=pytest.mark.slow), 100, 200])
def test_transition_time(steps_per_period, record_property):
    """Sliding-to-rolling transition time t* = v0 / (mu g (1 + m a^2 / I)) (-> 2 v0 / (7 mu g) at a = R).

    The slip v_x - a omega_y on the capped steps is linear in t (constant Coulomb force -mu m g); its least-squares
    zero crossing equals t* at round-off (rigid-body mechanics of a sliding sphere; derived, no reference key).
    """
    case, (_, v, w, cap), ref = _history(steps_per_period)
    k = np.flatnonzero(cap)
    n_cap = int(k.size)
    assert_positive([n_cap - 2, int(np.count_nonzero(~cap))], scale=1.0, label="rolling:phases")
    assert_positive([1 - int(np.any(np.diff(k) != 1)) - int(k[0])], scale=1.0, label="rolling:capped_prefix")
    t = k * case.dt
    slip = v[k, 0] - ref["a"] * w[k, 1]
    c1, c0 = np.polyfit(t, slip, 1)
    t_fit = -c0 / c1
    resid = float(np.max(np.abs(c0 + c1 * t - slip)))
    record_property("t_star", ref["t_star"])
    record_property("t_fit", t_fit)
    record_property("n_capped_steps", n_cap)
    record_property("fit_residual", resid)
    assert_roundoff(
        abs(t_fit - ref["t_star"]), scale=ref["t_star"], n_ops=_ops(case), dtype=F64, label="rolling:t_star"
    )


@pytest.mark.parametrize("steps_per_period", LEVELS)
def test_final_velocity(steps_per_period, record_property):
    """Rolling velocity v* = v0 / (1 + I / (m a^2)) (-> 5 v0 / 7 at a = R) reached at 3 t* (contact-point momentum).

    Negative control: without tangential damping the slip oscillates after the transition and the same assertion
    raises.
    """
    case, (_, v, _, _), ref = _history(steps_per_period)
    err = abs(float(v[-1, 0]) - ref["v_star"])
    record_property("v_star", ref["v_star"])
    record_property("abs_error", err)
    assert_roundoff(err, scale=ref["v0"], n_ops=_ops(case), dtype=F64, label="rolling:v_star")
    case_u, (_, v_u, _, _), _ = _history(steps_per_period, damped=False)
    err_u = abs(float(v_u[-1, 0]) - ref["v_star"])
    record_property("abs_error_undamped", err_u)
    with pytest.raises(ToleranceError):
        assert_roundoff(err_u, scale=ref["v0"], n_ops=_ops(case_u), dtype=F64, label="rolling:v_star_undamped")


@pytest.mark.parametrize("steps_per_period", LEVELS)
def test_contact_angular_momentum(steps_per_period, record_property):
    """Angular momentum about the contact point, m v_x a + I omega_y, is conserved at round-off over the whole run.

    Friction acts at the contact point and the normal force passes through it (rigid-body mechanics; derived).
    """
    case, (_, v, w, _), ref = _history(steps_per_period)
    h = ref["m"] * v[:, 0] * ref["a"] + ref["I"] * w[:, 1]
    drift = float(np.max(np.abs(h - h[0])))
    scale = ref["m"] * ref["v0"] * ref["a"]
    record_property("drift", drift)
    record_property("scale", scale)
    assert_roundoff(drift, scale=scale, n_ops=_ops(case), dtype=F64, label="rolling:contact_angular_momentum")
