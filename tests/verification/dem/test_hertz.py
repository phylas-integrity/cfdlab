"""P09-C07 Hertz impact: peak overlap and contact time at order 2, force exponent 3/2 (reference ``johnson1985_hertz``).

The reference values are derived here with SymPy and mpmath (30 digits), never read from the registry: with
``k_H = (4/3) E* sqrt(R*)`` the energy integral ``m* v^2 / 2 + (2/5) k_H delta^{5/2} = m* v0^2 / 2`` (Hertz 1882,
p. 169) gives ``delta_max = (15 m* v0^2 / (16 E* sqrt(R*)))^{2/5}`` and ``t_c = 2 (delta_max / v0) int_0^1 (1 -
s^{5/2})^{-1/2} ds`` (Hertz 1882, p. 170) with the integral ``(2/5) B(2/5, 1/2) = Gamma(2/5) Gamma(1/2) / ((5/2)
Gamma(9/10))``, checked against mpmath quadrature. The simulated ``delta_max`` and ``t_c`` are located on the step
bracket by the cubic Hermite interpolant of ``(delta, d delta / dt)`` (contract section 2.2), whose error ``O(dt^4)``
is below the ``DEMKDK`` error, so the measured order is the stepper's. Contract: docs/design/phase-09.md section 8
(P09-C07).
"""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import mpmath
import numpy as np
import pytest
import sympy as sp

from cfdlab.dem.cases import sphere_wall_impact, two_sphere_collision
from cfdlab.dem.contact import ContactModel, HertzMindlin, LinearSpringDashpot, PlaneWall, total_momentum
from cfdlab.dem.integrators import DEMKDK
from cfdlab.dem.models import HertzMindlinDEM
from cfdlab.testing.tolerances import ToleranceError, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.verification

F64 = "float64"
N_WALL = (50, 100, 200, 400)
N_PAIR = (100, 200, 400)
FLOOR = PlaneWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
RUN_FACTOR = 1.2  # steps run per level: RUN_FACTOR * max(n) (contact plus free flight after release)


def _hertz_reference(r_eff: float, m_eff: float, e_star: float, v0: float) -> tuple[float, float]:
    """Derive ``(delta_max, t_c)`` of an elastic Hertz impact (Hertz 1882, pp. 169-170) with SymPy and mpmath."""
    d, v, m, r, e, v_0 = sp.symbols("delta v m R E v0", positive=True)
    k_h = sp.Rational(4, 3) * e * sp.sqrt(r)
    energy = m * v**2 / 2 + sp.Rational(2, 5) * k_h * d ** sp.Rational(5, 2) - m * v_0**2 / 2
    d_max = sp.solve(energy.subs(v, 0), d)[0]
    closed = (15 * m * v_0**2 / (16 * e * sp.sqrt(r))) ** sp.Rational(2, 5)
    assert sp.simplify(d_max / closed) == 1
    # t_c = 2 int_0^{d_max} d delta / v(delta), v = v0 sqrt(1 - (delta / d_max)^{5/2}); with delta = d_max s and
    # u = s^{5/2} the integral int_0^1 (1 - s^{5/2})^{-1/2} ds is (2/5) int_0^1 u^{-3/5} (1 - u)^{-1/2} du (Beta)
    beta_form = sp.Rational(2, 5) * sp.beta(sp.Rational(2, 5), sp.Rational(1, 2))
    gamma_form = (
        sp.gamma(sp.Rational(2, 5)) * sp.gamma(sp.Rational(1, 2)) / (sp.Rational(5, 2) * sp.gamma(sp.Rational(9, 10)))
    )
    assert sp.simplify(sp.expand_func(beta_form) - gamma_form) == 0
    mpmath.mp.dps = 30
    five_halves, two_fifths = mpmath.mpf(5) / 2, mpmath.mpf(2) / 5
    quad = mpmath.quad(lambda x: (1 - x**five_halves) ** -0.5, [0, 1])
    closed_mp = mpmath.gamma(two_fifths) * mpmath.gamma(0.5) / (five_halves * mpmath.gamma(mpmath.mpf(9) / 10))
    assert_roundoff(float(abs(quad - closed_mp)), scale=float(closed_mp), n_ops=64, dtype=F64, label="hertz:integral")
    vals = {m: m_eff, r: r_eff, e: e_star, v_0: v0}
    dm = sp.N(closed.subs(vals), 30)
    tc = sp.N(2 * dm / v0 * gamma_form, 30)
    return float(dm), float(tc)


def _wall_model(law: Any = None) -> HertzMindlinDEM:
    """Sphere-wall Hertz model: ``E* = 1`` (``E = 2``, ``nu_p = 0``), ``alpha_T = 0``, ``mu = 0``, the floor."""
    law = HertzMindlin(E=2.0, nu_p=0.0, alpha_T=0.0) if law is None else law
    cm = ContactModel(normal=law, mu=0.0, gamma_t=0.0, mu_r=0.0, k_t_linear=None, walls=(FLOOR,))
    return HertzMindlinDEM(contact=cm, cap=1)


def _pair_model() -> HertzMindlinDEM:
    cm = ContactModel(
        normal=HertzMindlin(E=2.0, nu_p=0.0, alpha_T=0.0), mu=0.0, gamma_t=0.0, mu_r=0.0, k_t_linear=None, walls=()
    )
    return HertzMindlinDEM(contact=cm, cap=2)


@eqx.filter_jit
def _scan(model: Any, s0: Any, dt: Any, n_steps: int) -> Any:
    stepper = DEMKDK()
    ss = stepper.init(model, s0, 0.0, dt, {})

    def body(carry: Any, _: Any) -> Any:
        s, st, t = carry
        s, st = stepper.step(model, s, st, t, dt, {})
        return (s, st, t + dt), (s.particles.positions, s.particles.velocities)

    _, hist = jax.lax.scan(body, (s0, ss, jnp.zeros((), dt.dtype)), None, length=n_steps)
    return hist


def _trajectory(model: Any, s0: Any, dt: float, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Positions and velocities at steps ``0..n_steps`` (initial state first), shapes ``(n_steps + 1, cap, 3)``."""
    x, v = _scan(model, s0, jnp.asarray(dt, jnp.float64), n_steps)
    x0, v0 = np.asarray(s0.particles.positions)[None], np.asarray(s0.particles.velocities)[None]
    return np.concatenate([x0, np.asarray(x)]), np.concatenate([v0, np.asarray(v)])


def _hermite(y0: float, y1: float, m0: float, m1: float, h: float) -> np.ndarray:
    """Coefficients ``c0..c3`` of the cubic Hermite interpolant ``p(s)``, ``s = (t - t_k) / h`` in ``[0, 1]``."""
    return np.array([y0, h * m0, -3 * y0 + 3 * y1 - 2 * h * m0 - h * m1, 2 * y0 - 2 * y1 + h * m0 + h * m1])


def _root01(c: np.ndarray) -> float:
    """Return the unique real root in ``[0, 1]`` of ``sum_k c_k s^k``, Newton-polished."""
    p = np.polynomial.Polynomial(c)
    cand = [r.real for r in p.roots() if abs(r.imag) <= 1e-9 and -1e-9 <= r.real <= 1 + 1e-9]
    assert len(cand) == 1, cand
    s, dp = cand[0], p.deriv()
    for _ in range(3):
        s -= p(s) / dp(s)
    return float(s)


def contact_events(delta: np.ndarray, ddot: np.ndarray, dt: float) -> tuple[float, float, float]:
    """Return ``(delta_max, t_c, ddot at t_c)`` from the Hermite peak and the Hermite root of the last bracket.

    ``delta`` and ``ddot`` are the samples at ``t_k = k dt`` from ``t = 0`` (contact start); the peak lies in the
    first bracket where ``ddot`` changes sign, the end in the last bracket where ``delta`` changes sign.
    """
    kp = int(np.flatnonzero((ddot[:-1] > 0) & (ddot[1:] <= 0))[0])
    c = _hermite(delta[kp], delta[kp + 1], ddot[kp], ddot[kp + 1], dt)
    s = _root01(np.polynomial.Polynomial(c).deriv().coef)
    d_max = float(np.polynomial.Polynomial(c)(s))
    ke = int(np.flatnonzero((delta[:-1] > 0) & (delta[1:] <= 0))[-1])
    c = _hermite(delta[ke], delta[ke + 1], ddot[ke], ddot[ke + 1], dt)
    s = _root01(c)
    rate = float(np.polynomial.Polynomial(c).deriv()(s)) / dt
    return d_max, (ke + s) * dt, rate


def wall_samples(x: np.ndarray, v: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Overlap ``R - z`` and its rate ``-v_z`` of sphere 0 against the floor ``z = 0``."""
    return radius - x[:, 0, 2], -v[:, 0, 2]


def pair_samples(x: np.ndarray, v: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Overlap ``2R - |x_1 - x_0|`` and its rate ``(v_0 - v_1) . n`` with ``n = (x_1 - x_0) / |x_1 - x_0|``."""
    d = x[:, 1] - x[:, 0]
    dist = np.linalg.norm(d, axis=-1)
    n = d / dist[:, None]
    return 2 * radius - dist, np.sum((v[:, 0] - v[:, 1]) * n, axis=-1)


def _order_errors(model: Any, s0: Any, sampler: Any, levels: tuple[int, ...], d_ref: float, t_ref: float) -> Any:
    n_run = math.ceil(RUN_FACTOR * max(levels))
    e_d, e_t, samples = [], [], []
    for n in levels:
        dt = t_ref / n
        x, v = _trajectory(model, s0, dt, n_run)
        delta, ddot = sampler(x, v, 1.0)
        d_h, t_h, _ = contact_events(delta, ddot, dt)
        e_d.append(abs(d_h - d_ref))
        e_t.append(abs(t_h - t_ref))
        samples.append((x, v, delta))
    return e_d, e_t, samples


def test_peak_overlap_and_contact_time_order(record_property):
    """Hertz impact on a wall: DEMKDK delta_max and t_c converge at order 2 (key johnson1985_hertz, derived).

    Sphere on a wall (R* = R = 1, m* = m = 1, E* = 1, v0 = 1) against Hertz's delta_max = (15 m* v0^2 / (16 E*
    sqrt(R*)))^{2/5} and t_c (Hertz 1882, pp. 169-170).
    """
    d_ref, t_ref = _hertz_reference(1.0, 1.0, 1.0, 1.0)
    record_property("delta_max_ref", d_ref)
    record_property("t_c_ref", t_ref)
    s0, _ = sphere_wall_impact(1.0)
    e_d, e_t, _ = _order_errors(_wall_model(), s0, wall_samples, N_WALL, d_ref, t_ref)
    record_property("errs_delta_max", e_d)
    record_property("errs_t_c", e_t)
    hs = [1.0 / n for n in N_WALL]
    assert_convergence_order(hs, e_d, expected=2.0, reference_abs=d_ref, label="hertz_wall:delta_max")
    assert_convergence_order(hs, e_t, expected=2.0, reference_abs=t_ref, label="hertz_wall:t_c")


def _slope(law: Any, deltas: np.ndarray) -> float:
    d = jnp.asarray(deltas, jnp.float64)
    one = jnp.ones_like(d)
    f = np.asarray(law.force(d, jnp.zeros_like(d), one, one))
    return float(np.polyfit(np.log(deltas), np.log(f), 1)[0])


def test_force_exponent(record_property):
    """Hertz force law F = k_H delta^{3/2}: log-log slope 3/2 (Hertz 1882 p. 169; key johnson1985_hertz).

    The slope of HertzMindlin.force is taken at fixed points and along a simulated contact; the linear law (slope 1)
    is the negative control.
    """
    _, t_ref = _hertz_reference(1.0, 1.0, 1.0, 1.0)
    s0, _ = sphere_wall_impact(1.0)
    x, v = _trajectory(_wall_model(), s0, t_ref / 100, math.ceil(RUN_FACTOR * max(N_WALL)))
    delta, _ = wall_samples(x, v, 1.0)
    deltas = np.concatenate([[1e-3, 1e-2, 1e-1], delta[delta > 0]])
    law = HertzMindlin(E=2.0, nu_p=0.0, alpha_T=0.0)
    p = _slope(law, deltas)
    record_property("slope_defect", abs(p - 1.5))
    record_property("n_samples", int(deltas.size))
    assert_roundoff(abs(p - 1.5), scale=1.5, n_ops=64, dtype=F64, label="hertz:exponent")
    p_lin = _slope(LinearSpringDashpot(k_n=1.0, e=1.0), deltas)
    with pytest.raises(ToleranceError):
        assert_roundoff(abs(p_lin - 1.5), scale=1.5, n_ops=64, dtype=F64, label="hertz:exponent_linear_control")


def test_two_sphere_collision(record_property):
    """Hertz head-on collision of two spheres: order 2 and momentum at round-off (key johnson1985_hertz).

    Equal spheres (R* = R / 2, m* = m / 2, E* = 1, relative speed 1): delta_max and t_c converge at order 2 to the
    Hertz formulas with the reduced quantities (Hertz 1882, pp. 169-170); total momentum stays at round-off.
    """
    d_ref, t_ref = _hertz_reference(0.5, 0.5, 1.0, 1.0)
    record_property("delta_max_ref", d_ref)
    record_property("t_c_ref", t_ref)
    model = _pair_model()
    s0 = two_sphere_collision(1.0)
    e_d, e_t, samples = _order_errors(model, s0, pair_samples, N_PAIR, d_ref, t_ref)
    record_property("errs_delta_max", e_d)
    record_property("errs_t_c", e_t)
    hs = [1.0 / n for n in N_PAIR]
    assert_convergence_order(hs, e_d, expected=2.0, reference_abs=d_ref, label="hertz_pair:delta_max")
    assert_convergence_order(hs, e_t, expected=2.0, reference_abs=t_ref, label="hertz_pair:t_c")
    m = np.asarray(s0.mass)
    p0 = np.asarray(total_momentum(s0))
    for n, (_, v, _) in zip(N_PAIR, samples, strict=True):
        drift = float(np.max(np.abs(np.einsum("i,kij->kj", m, v) - p0)))
        scale = float(max(np.sum(m * np.linalg.norm(v[0], axis=-1)), np.sum(m * np.linalg.norm(v[-1], axis=-1))))
        record_property(f"momentum_drift_n{n}", drift)
        assert_roundoff(
            drift, scale=scale, n_ops=n * model.ops_per_step(), dtype=F64, label=f"hertz_pair:momentum_n{n}"
        )
