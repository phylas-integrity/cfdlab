"""P09-C08 DEM invariants: restitution order, Tsuji self-similarity, bounded energy, momentum, Coulomb cap.

Scoped exception to the ``registry.select(...)`` parametrize rule (docs/decisions/invariants.md, 2026-11-24 Phase 09
particle claims): the contact-law tests ``test_restitution_linear_order``,
``test_tsuji_restitution_velocity_independent``, ``test_frictionless_energy_bounded`` and ``test_coulomb_limit`` test
contact laws, not rows; ``test_momentum_roundoff[entry]`` parametrizes over ``registry.select(family="dem")`` (keys
starting ``dem.``). Contact events are located on the step bracket by the cubic Hermite interpolant of ``(delta,
d delta / dt)`` (contract section 2.2). ``ContactResult`` carries no rolling torque (amendment 5(d)), so
``test_coulomb_limit`` rebuilds ``M_r = -k_t R*^2 theta_r`` from the updated rolling spring (on the cap the spring is
``theta_r = -M_r / k_r``); it carries no sliding flag for wall contacts either, so the equality ``|F_t| = mu F_n`` is
checked on the flagged pair contacts and the inequality on pair and wall contacts. Contract: docs/design/phase-09.md
section 8 (P09-C08).
"""

import functools
import math
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array, Float

from cfdlab import registry
from cfdlab.core.interfaces import SolverMetadata
from cfdlab.dem.cases import elastic_box_gas, sliding_sphere, sphere_wall_impact
from cfdlab.dem.contact import (
    AbstractNormalLaw,
    ContactModel,
    HertzMindlin,
    LinearSpringDashpot,
    PlaneWall,
    damping_from_restitution,
    potential_energy,
    total_angular_momentum,
    total_momentum,
)
from cfdlab.dem.integrators import DEMKDK
from cfdlab.dem.models import AbstractDEMModel, HertzMindlinDEM, LinearDEM, hertz_contact_time, linear_contact_time
from cfdlab.testing.tolerances import (
    ToleranceError,
    assert_convergence_order,
    assert_positive,
    assert_roundoff,
    roundoff_atol,
)

pytestmark = pytest.mark.invariants

F64 = "float64"
FLOOR = PlaneWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
N_RESTITUTION = (50, 100, 200, 400)
N_TSUJI = (25, 50, 100, 200, 400)
N_ENERGY = (20, 40, 80, 160)
RUN_STEPS = 480  # 1.2 x the finest level: one contact plus free flight after release, for every level
DEM = tuple(e for e in registry.select(family="dem") if e.metadata.key.startswith("dem."))


def _observe_states(model: Any, s: Any, res: Any) -> Any:
    return s.particles.positions, s.particles.velocities


def _observe_energy(model: Any, s: Any, res: Any) -> Any:
    v, w = s.particles.velocities, s.omega
    ke = 0.5 * jnp.sum(s.mass * jnp.sum(v * v, axis=-1)) + 0.5 * jnp.sum(s.inertia * jnp.sum(w * w, axis=-1))
    return ke + potential_energy(s, model.contact)


def _observe_totals(model: Any, s: Any, res: Any) -> Any:
    x, v, w = s.particles.positions, s.particles.velocities, s.omega
    vn, xn, wn = (jnp.linalg.norm(a, axis=-1) for a in (v, x, w))
    return (
        total_momentum(s),
        total_angular_momentum(s),
        jnp.sum(s.mass * vn),
        jnp.sum(s.mass * xn * vn + s.inertia * wn),
        res.normal_force,
        res.sliding,
        res.tangential_force,
        res.theta_r,
        res.wall_normal_force,
        res.wall_tangential_force,
        s.particles.positions,
    )


@eqx.filter_jit
def _scan(model: Any, s0: Any, dt: Any, n_steps: int, params: Any, observe: Any) -> Any:
    """Run ``n_steps`` DEMKDK steps; per step, ``observe(model, state, contact result of that step)``.

    The contact result is the step's own force evaluation (positions ``x_{n+1}``, predictors ``v + dt a``,
    ``omega + dt alpha``, history before the step), re-evaluated here because ``DEMKDK.step`` returns only the state.
    """
    stepper = DEMKDK()
    st0 = stepper.init(model, s0, 0.0, dt, params)

    def body(carry: Any, _: Any) -> Any:
        s, st, t = carry
        v_star = s.particles.velocities + dt * st.a
        w_star = s.omega + dt * st.alpha
        s_new, st_new = stepper.step(model, s, st, t, dt, params)
        moved = eqx.tree_at(lambda q: q.particles.positions, s, s_new.particles.positions)
        res = model.forces(moved, v_star, w_star, dt, params)
        return (s_new, st_new, t + dt), observe(model, s_new, res)

    _, out = jax.lax.scan(body, (s0, st0, jnp.zeros((), dt.dtype)), None, length=n_steps)
    return out


def _run(model: Any, s0: Any, dt: float, n_steps: int, observe: Any, params: Any = None) -> Any:
    out = _scan(model, s0, jnp.asarray(dt, jnp.float64), n_steps, {} if params is None else params, observe)
    return jax.tree.map(np.asarray, out)


def _hermite(y0: float, y1: float, m0: float, m1: float, h: float) -> np.ndarray:
    return np.array([y0, h * m0, -3 * y0 + 3 * y1 - 2 * h * m0 - h * m1, 2 * y0 - 2 * y1 + h * m0 + h * m1])


def _root01(c: np.ndarray) -> float:
    p = np.polynomial.Polynomial(c)
    cand = [r.real for r in p.roots() if abs(r.imag) <= 1e-9 and -1e-9 <= r.real <= 1 + 1e-9]
    assert len(cand) == 1, cand
    s, dp = cand[0], p.deriv()
    for _ in range(3):
        s -= p(s) / dp(s)
    return float(s)


def wall_restitution(model: Any, v0: float, dt: float) -> float:
    """Return ``e_h = -v_out / v0`` of a sphere-wall impact (``R = m = 1``), ``v_out`` at the Hermite contact end."""
    s0, _ = sphere_wall_impact(v0)
    x, v = _run(model, s0, dt, RUN_STEPS, _observe_states)
    delta = np.concatenate([[0.0], 1.0 - x[:, 0, 2]])
    ddot = np.concatenate([[v0], -v[:, 0, 2]])
    k = int(np.flatnonzero((delta[:-1] > 0) & (delta[1:] <= 0))[-1])
    c = _hermite(delta[k], delta[k + 1], ddot[k], ddot[k + 1], dt)
    rate = float(np.polynomial.Polynomial(c).deriv()(_root01(c))) / dt
    return -rate / v0


class _ClippedLinear(AbstractNormalLaw):
    """Test-local negative control: the linear spring-dashpot clipped at zero, ``max(k_n delta + eta_n ddot, 0)``."""

    k_n: float = eqx.field(static=True)
    e: float = eqx.field(static=True)

    def force(self, delta: Any, delta_dot: Any, r_eff: Any, m_eff: Any) -> Float[Array, "..."]:
        eta = damping_from_restitution(self.e, self.k_n, 1.0) * jnp.sqrt(m_eff)
        f = self.k_n * delta + eta * delta_dot
        return jnp.where(f > 0, f, jnp.zeros_like(f))

    def potential(self, delta: Any, r_eff: Any) -> Float[Array, "..."]:
        return 0.5 * self.k_n * delta * delta

    def tangential_stiffness(self, delta: Any, r_eff: Any) -> Float[Array, "..."]:
        return jnp.full_like(delta, self.k_n)


class _ClippedDEM(AbstractDEMModel):
    """Test-local DEM model carrying ``_ClippedLinear`` (the row classes accept only their own laws)."""

    metadata: ClassVar[SolverMetadata] = LinearDEM.metadata
    contact: ContactModel
    cap: int = eqx.field(static=True)


def _wall_contact(law: Any, k_t: float | None) -> ContactModel:
    return ContactModel(normal=law, mu=0.0, gamma_t=0.0, mu_r=0.0, k_t_linear=k_t, walls=(FLOOR,))


def test_restitution_linear_order(record_property):
    """Linear spring-dashpot restitution e = exp(-pi zeta / sqrt(1 - zeta^2)) is reached at order 1 in dt.

    Sphere-wall impact (k_n = 1, e = 0.5, m = 1, v0 = 1, eta_n = damping_from_restitution(0.5, 1, 1)), dt =
    t_c,lin / n with t_c,lin = pi / sqrt(k/m - (eta/2m)^2) (Cundall and Strack 1979; derived restitution of the
    unclipped law). Order 1: the dashpot force jumps at onset and release. Negative control: the law clipped at zero
    stalls and the same order assertion raises (contract decision 5).
    """
    e, k_n = 0.5, 1.0
    eta = damping_from_restitution(e, k_n, 1.0)
    zeta = eta / (2.0 * math.sqrt(k_n))
    e_exact = math.exp(-math.pi * zeta / math.sqrt(1.0 - zeta * zeta))
    assert_roundoff(abs(e_exact - e), scale=e, n_ops=16, dtype=F64, label="restitution:closed_form")
    t_c = linear_contact_time(k_n, e, 1.0)
    record_property("t_c_lin", t_c)
    hs = [1.0 / n for n in N_RESTITUTION]
    model = LinearDEM(contact=_wall_contact(LinearSpringDashpot(k_n=k_n, e=e), 1.0), cap=1)
    errs = [abs(wall_restitution(model, 1.0, t_c / n) - e) for n in N_RESTITUTION]
    record_property("errs", errs)
    assert_convergence_order(hs, errs, expected=1.0, reference_abs=e, label="restitution:linear")
    clipped = _ClippedDEM(contact=_wall_contact(_ClippedLinear(k_n=k_n, e=e), 1.0), cap=1)
    errs_c = [abs(wall_restitution(clipped, 1.0, t_c / n) - e) for n in N_RESTITUTION]
    record_property("errs_clipped", errs_c)
    with pytest.raises(ToleranceError):
        assert_convergence_order(hs, errs_c, expected=1.0, reference_abs=e, label="restitution:clipped_control")


def test_tsuji_restitution_velocity_independent(record_property):
    """Hertz law with Tsuji damping (alpha_T = 0.5): restitution independent of impact speed (Tsuji et al. 1992).

    With dt = t_c(v0) / n the discrete impacts at v0 = 1 and 0.1 are exactly self-similar (overlap ~ v0^{4/5}, time
    ~ v0^{-1/5}, elastic and damping forces both ~ v0^{6/5}), so e(1) = e(0.1) to round-off at every n.
    """
    model = HertzMindlinDEM(contact=_wall_contact(HertzMindlin(E=2.0, nu_p=0.0, alpha_T=0.5), None), cap=1)
    for n in N_TSUJI:
        e_1, e_01 = (wall_restitution(model, v0, float(hertz_contact_time(1.0, 1.0, 1.0, v0)) / n) for v0 in (1.0, 0.1))
        record_property(f"e_n{n}", (e_1, e_01, abs(e_1 - e_01)))
        assert_roundoff(abs(e_1 - e_01), scale=e_1, n_ops=n * model.ops_per_step(), dtype=F64, label=f"tsuji:n{n}")


@pytest.mark.slow
def test_frictionless_energy_bounded(record_property):
    """Frictionless elastic Hertz gas in a box: energy error O(dt^2) and bounded (symplectic KDK, Hairer et al.).

    elastic_box_gas(8, 0) with six walls, E* = 1e3, alpha_T = 0, mu = 0, to T = 3 with dt = t_c / n (t_c the derived
    Hertz contact time at relative speed 3, R* = 0.05, m* = 0.5). E = KE + rotational KE + potential_energy. (a)
    max_t |E(t) - E(0)| converges at order 2; (b) its maximum over the second half of the run does not exceed that over
    the first half (no secular drift).
    """
    s0, walls = elastic_box_gas(8, 0)
    cm = ContactModel(
        normal=HertzMindlin(E=2e3, nu_p=0.0, alpha_T=0.0), mu=0.0, gamma_t=0.0, mu_r=0.0, k_t_linear=None, walls=walls
    )
    model = HertzMindlinDEM(contact=cm, cap=8)
    t_c = float(hertz_contact_time(1e3, 0.05, 0.5, 3.0))
    e0 = float(_observe_energy(model, s0, None))
    record_property("t_c", t_c)
    record_property("E0", e0)
    errs, firsts, seconds = [], [], []
    for n in N_ENERGY:
        dt = t_c / n
        n_steps = math.ceil(3.0 / dt)
        dev = np.abs(_run(model, s0, dt, n_steps, _observe_energy) - e0)
        half = n_steps // 2
        errs.append(float(np.max(dev)))
        firsts.append(float(np.max(dev[:half])))
        seconds.append(float(np.max(dev[half:])))
        atol = roundoff_atol(n_steps * model.ops_per_step(), e0, F64)
        assert_positive([firsts[-1] - seconds[-1] + atol], scale=e0, label=f"energy:bounded_n{n}")
    record_property("errs", errs)
    record_property("first_half", firsts)
    record_property("second_half", seconds)
    hs = [1.0 / n for n in N_ENERGY]
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=e0, label="energy:order")


@functools.cache
def _row_run(key: str) -> tuple[Any, Any, int]:
    """Smoke case of the DEM row ``key`` run 4 times its length: per-step totals and contact diagnostics."""
    entry = next(e for e in DEM if e.metadata.key == key)
    case = entry.smoke_case()
    n_steps = 4 * case.n_steps
    return case, _run(case.model, case.state0, case.dt, n_steps, _observe_totals, case.params), n_steps


@pytest.mark.slow
@pytest.mark.parametrize("entry", DEM, ids=lambda e: e.metadata.key)
def test_momentum_roundoff(entry, record_property):
    """Newton's third law for contact forces and torques: momentum and angular momentum conserved to round-off.

    The row's smoke case (8-sphere frictional cluster, rolling resistance on) run 4 times its length under DEMKDK;
    P = sum m v, L = sum (m x x v + I omega) (Cundall and Strack 1979; contract section 3.10).
    """
    case, out, n_steps = _row_run(entry.metadata.key)
    p, ang, sp, sl, f_n, sliding = out[0], out[1], out[2], out[3], out[4], out[5]
    s0 = case.state0
    p0, l0 = np.asarray(total_momentum(s0)), np.asarray(total_angular_momentum(s0))
    sp0 = float(np.sum(np.asarray(s0.mass) * np.linalg.norm(np.asarray(s0.particles.velocities), axis=-1)))
    x0, v0, w0 = (
        np.linalg.norm(np.asarray(a), axis=-1) for a in (s0.particles.positions, s0.particles.velocities, s0.omega)
    )
    sl0 = float(np.sum(np.asarray(s0.mass) * x0 * v0 + np.asarray(s0.inertia) * w0))
    n_contact = int(np.count_nonzero(f_n)) // 2
    n_sliding = int(np.count_nonzero(sliding)) // 2
    record_property("P0", p0.tolist())
    record_property("L0", l0.tolist())
    record_property("pair_contact_steps", n_contact)
    record_property("sliding_pair_steps", n_sliding)
    assert_positive([n_contact, n_sliding], scale=1.0, label=f"{entry.metadata.key}:nonvacuous")
    n_ops = n_steps * case.model.ops_per_step()
    dp = float(np.max(np.abs(p - p0)))
    dl = float(np.max(np.abs(ang - l0)))
    record_property("drift_P", dp)
    record_property("drift_L", dl)
    assert_roundoff(dp, scale=max(sp0, float(sp[-1])), n_ops=n_ops, dtype=F64, label=f"{entry.metadata.key}:momentum")
    assert_roundoff(dl, scale=max(sl0, float(sl[-1])), n_ops=n_ops, dtype=F64, label=f"{entry.metadata.key}:angular")


def _coulomb_run(name: str) -> tuple[Any, Any]:
    if name == "sliding_sphere":
        case = sliding_sphere()
        return case, _run(case.model, case.state0, case.dt, case.n_steps, _observe_totals, case.params)
    case, out, _ = _row_run(name)
    return case, out


def _pair_deltas(x: np.ndarray, radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Overlap ``R_i + R_j - |x_j - x_i|`` per step and pair (diagonal excluded) and ``R* = R_i R_j / (R_i + R_j)``."""
    dist = np.linalg.norm(x[:, None, :, :] - x[:, :, None, :], axis=-1)
    delta = radius[:, None] + radius[None, :] - dist
    delta[:, np.arange(radius.size), np.arange(radius.size)] = -np.inf
    return delta, radius[:, None] * radius[None, :] / (radius[:, None] + radius[None, :])


@pytest.mark.parametrize("name", ["dem.linear.kdk", "dem.hertz_mindlin.kdk", "sliding_sphere"])
def test_coulomb_limit(name, record_property):
    """Coulomb friction |F_t| <= mu max(F_n, 0) at every contact and step, with equality on sliding contacts.

    Cundall and Strack (1979) spring with the Luding (2008) cap; the rolling torque (Ai et al. 2011, type C without
    damper) obeys |M_r| <= mu_r R* max(F_n, 0), M_r = -k_t R*^2 theta_r rebuilt from the updated rolling spring.
    Runs: the frictional cluster of both DEM rows (smoke case, 4 times its length) and the sliding sphere.
    """
    case, out = _coulomb_run(name)
    cm = case.model.contact
    f_n, sliding, f_t, theta, wf_n, wf_t, x = out[4:]
    radius = np.asarray(case.state0.radius)
    delta, r_eff = _pair_deltas(x, radius)
    contact = delta > 0
    pos = np.where(f_n > 0, f_n, 0.0)
    ft = np.linalg.norm(f_t, axis=-1)
    margin = cm.mu * pos - ft + roundoff_atol(8, 1.0, F64) * cm.mu * np.abs(f_n)
    wall_pos = np.where(wf_n > 0, wf_n, 0.0)
    wall_ft = np.linalg.norm(wf_t, axis=-1)
    wall_margin = cm.mu * wall_pos - wall_ft + roundoff_atol(8, 1.0, F64) * cm.mu * np.abs(wf_n)
    m_pair = np.concatenate([margin[contact], wall_margin[wf_n != 0]])
    n_wall = int(np.count_nonzero(wf_n))
    record_property("pair_contact_steps", int(np.count_nonzero(contact)) // 2)
    record_property("wall_contact_steps", n_wall)
    scale = cm.mu * float(max(np.max(np.abs(f_n), initial=0.0), np.max(np.abs(wf_n), initial=0.0)))
    assert_positive(m_pair, scale=scale, label=f"coulomb:{name}:cap")
    flagged = sliding & contact
    record_property("sliding_pair_steps", int(np.count_nonzero(flagged)) // 2)
    if name != "sliding_sphere":
        lim = cm.mu * f_n[flagged]
        dev = np.abs(ft[flagged] - lim)
        k = int(np.argmax(dev / lim))
        record_property("sliding_rel_defect", float(dev[k] / lim[k]))
        assert_roundoff(float(dev[k]), scale=float(lim[k]), n_ops=16, dtype=F64, label=f"coulomb:{name}:on_cap")
        if cm.k_t_linear is None:
            d = jnp.asarray(np.where(contact, delta, 0.0))
            k_t = np.asarray(cm.normal.tangential_stiffness(d, jnp.broadcast_to(jnp.asarray(r_eff), d.shape)))
        else:
            k_t = np.full(delta.shape, cm.k_t_linear)
        m_r = k_t * r_eff**2 * np.linalg.norm(theta, axis=-1)
        lim_r = cm.mu_r * r_eff * pos
        m_margin = lim_r - m_r + roundoff_atol(8, 1.0, F64) * cm.mu_r * r_eff * np.abs(f_n)
        assert_positive(m_margin[contact], scale=cm.mu_r * float(np.max(r_eff * np.abs(f_n))), label=f"rolling:{name}")
    else:
        assert_positive([n_wall], scale=1.0, label="coulomb:sliding_sphere:nonvacuous")
