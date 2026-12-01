"""P10-C05: derivatives with respect to turbulence-model coefficients (Phase 10 contract sections 6 and 8).

Law. Taylor's theorem: for the true directional derivative ``dJ`` of ``J`` at the coefficient vector ``c`` along
``d``, ``r0(h) = |J(c + h d) - J(c)| = O(h)`` and ``r1(h) = |J(c + h d) - J(c) - h dJ| = O(h^2)``; slope 2 of ``r1``
is the finite-difference statement and slope 1 of ``r0`` shows ``dJ != 0``. The coefficient vector is the row's
coefficient Module raveled with ``jax.flatten_util.ravel_pytree``; the direction is relative, ``d_i = c_i z_i`` with
``z = normal(key(0))`` (never chosen per row); ``h0 = select_h0`` (start condition ``h0 |dJ| / r1(h0) >= 10``,
``assert_positive``) and ``assert_taylor_slopes(step_sequence(h0), r0, r1, scale = |J(c)|)``.

Objectives (section 8 P10-C05):

- channel (``rans1d.channel.{sa,sst}.be``): ``J(c) = U_b``, the trapezoid bulk velocity ``(1/2) int_0^2 U dy`` of
  ``solve_channel`` at ``Re_tau = 178.12``, ``n = 33``, ``beta = 3``; ``dJ = jax.jvp`` through the steady state
  (forward implicit-function-theorem derivative of ``steady_state``). Amendments 13 and 16 make both rows ``jvp``
  only, so the reverse comparison ``<grad J, d>`` (mode ``vjp_implicit``) is not run and that mode must raise;
  convergence of the base solve is checked on ``max |F(s*)|`` against the Newton ``atol`` of the solve;
- decay (``rans0d.decay.*.rk4``): ``J(c) = n_h(c) = -ln(k(t2) / k(t1)) / ln((t2 + t0) / (t1 + t0))`` (section 8
  P10-C01) with RK4 at ``dt = 0.025``, ``t1 = 1.2``, ``t2 = 4.0`` from the smoke initial state and the exact
  ``t0(c) = n(c) k0 / (-dk/dt(0))`` (``n k0 / eps0`` for k-epsilon, ``1 / (beta omega0)`` for k-omega), in the
  three declared modes (``jvp``; ``jax.grad`` through ``integrate`` with ``checkpoint_inner`` False / True);
  plus the derived exponent derivatives ``d n / dC_e2 = -1 / (C_e2 - 1)^2`` and ``d (beta_star / beta)`` by
  ``jax.grad`` at round-off (``scale = |derivative|``, ``n_ops = 4``);
- LES (``les3d.{smagorinsky,wale}.etdrk4``): ``J(c)`` = kinetic energy after the smoke rollout (``N = 8``, ETDRK4,
  ``dt = 0.02``, 4 steps), derivative through ``integrate`` (``checkpoint_inner`` per mode);
- every mode outside a row's declared set raises ``ValueError`` in ``require_ad_mode``.

Every case is reached through ``require_ad_mode(entry, mode)``. No reference-registry key is used.

References
----------
- Farrell, P. E., Ham, D. A., Funke, S. W. and Rognes, M. E. (2013), Automated derivation of the adjoint of
  high-level transient finite element programs, SIAM J. Sci. Comput. 35, C369-C393. doi:10.1137/120873558
- Griewank, A. and Walther, A. (2008), Evaluating Derivatives, 2nd ed., SIAM. doi:10.1137/1.9780898717761
- Pope, S. B. (2000), Turbulent Flows, Cambridge University Press, section 10.4. doi:10.1017/CBO9780511840531
"""

import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from jax.flatten_util import ravel_pytree

from cfdlab import registry
from cfdlab.adjoint.steady_ift import model_residual
from cfdlab.adjoint.taylor import TaylorRecord, select_h0, step_sequence, taylor_remainders
from cfdlab.core.interfaces import ADMode, Case, SnapshotRecorder, SolverEntry
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.testing.tolerances import assert_positive, assert_roundoff, assert_taylor_slopes, observed_order
from cfdlab.time.integrate import integrate
from cfdlab.turbulence.rans.channel1d import (
    AbstractChannel1D,
    ChannelState,
    channel_params,
    default_guess,
    newton_atol,
    solve_channel,
)
from cfdlab.turbulence.rans.decay import AbstractHomogeneousDecay
from cfdlab.turbulence.rans.k_epsilon import KEpsilonCoefficients
from cfdlab.turbulence.rans.k_omega import KOmega2006Coefficients
from cfdlab.turbulence.rans.k_omega_sst import SSTCoefficients

pytestmark = pytest.mark.ad

ALL_MODES: tuple[ADMode, ...] = ("jvp", "vjp_unrolled", "vjp_checkpointed", "vjp_implicit")
DECAY_KEYS = ("rans0d.decay.keps.rk4", "rans0d.decay.sst.rk4", "rans0d.decay.komega2006.rk4")
CHANNEL_KEYS = ("rans1d.channel.sa.be", "rans1d.channel.sst.be")
LES_KEYS = ("les3d.smagorinsky.etdrk4", "les3d.wale.etdrk4")
TIME_MODES = frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})  # contract section 6, decay and LES rows
CHANNEL_MODES = frozenset({"jvp"})  # amendments 13 (SA) and 16 (SST)
RE_TAU = 178.12  # section 8 P10-C05
N_CHANNEL = 33
DT_DECAY, T1, T2 = 0.025, 1.2, 4.0  # section 8 P10-C01 finest level and the two sample times
N1 = round(T1 / DT_DECAY)  # 48 steps (integer at this dt)
N2 = round(T2 / DT_DECAY)  # 160 steps
SNAP = 4  # snapshot divisor of the Phase 05 schedule
EXPONENT_OPS = 4  # n = 1 / (C_e2 - 1) or beta_star / beta and its derivative: a handful of operations


def _key(entry: SolverEntry) -> str:
    return entry.metadata.key


def _rows(keys: tuple[str, ...]) -> list[SolverEntry]:
    return [e for e in registry.select() if _key(e) in keys]


def _direction(x0: jax.Array) -> jax.Array:
    """Relative direction ``d_i = c_i z_i``, ``z = normal(key(0))`` (section 8 P10-C05)."""
    return x0 * jax.random.normal(jax.random.key(0), x0.shape, dtype=x0.dtype)


def _taylor(label: str, j: Callable[[jax.Array], jax.Array], x0: jax.Array, d: jax.Array, dj: float) -> TaylorRecord:
    """Select ``h0`` on the ladder, evaluate the remainders, assert the start condition and both slopes."""
    h0 = select_h0(j, x0, d, dj)
    rec = taylor_remainders(j, x0, d, dj, step_sequence(h0))
    p0, p1 = observed_order(rec.hs, rec.r0)[0], observed_order(rec.hs, rec.r1)[0]
    print(f"{label}: J0 {rec.j0:.8g} dJ {dj:.6g} h0 {h0:g} ratio {rec.start_ratio:.4g} p0 {p0:.4f} p1 {p1:.4f}")
    print(f"{label}: r1 {[f'{r:.3e}' for r in rec.r1]}")
    assert_positive([rec.start_ratio - 10.0], scale=10.0, label=f"{label}:start_ratio")
    assert_taylor_slopes(rec.hs, rec.r0, rec.r1, scale=abs(rec.j0), label=f"{label} taylor")
    return rec


def _directional(j: Callable[[jax.Array], jax.Array], x0: jax.Array, d: jax.Array, mode: ADMode) -> float:
    """``dJ`` along ``d``: ``jax.jvp`` for ``jvp``, ``<jax.grad J, d>`` for the reverse modes."""
    if mode == "jvp":
        return float(jax.jit(lambda x, v: jax.jvp(j, (x,), (v,))[1])(x0, d))
    return float(jnp.vdot(jax.jit(jax.grad(j))(x0), d))


def test_coefficient_rows_declarations() -> None:
    """Contract section 6 with amendments 13 and 16: the declared AD modes of the coefficient rows.

    Decay and LES rows declare the three time-stepping modes; the SA and SST channel rows declare ``jvp`` only.
    """
    for key in DECAY_KEYS + LES_KEYS:
        assert registry.get(key).metadata.ad_modes == TIME_MODES, key
    for key in CHANNEL_KEYS:
        assert registry.get(key).metadata.ad_modes == CHANNEL_MODES, key


def _rollout(case: Case, state: Any, n: int, dt: float, params: Any, checkpoint_inner: bool) -> Any:
    """Return the final state after ``n`` steps of ``integrate`` on the Phase 05 schedule ``g = gcd(n, 4)``."""
    g = math.gcd(n, SNAP)
    final, _ = integrate(
        case.model,
        case.stepper,
        state,
        t0=0.0,
        dt=dt,
        n_snapshots=g,
        recorder=SnapshotRecorder((), n // g),
        params=params,
        checkpoint_inner=checkpoint_inner,
    )
    return final


def _decay_objective(case: Case, checkpoint_inner: bool) -> tuple[Callable[[jax.Array], jax.Array], jax.Array]:
    """``(J, c0)`` with ``J(c) = n_h(c)`` of section 8 P10-C01 at ``dt = 0.025`` (RK4 is autonomous here)."""
    model = case.model
    assert isinstance(model, AbstractHomogeneousDecay)
    s0 = case.state0
    x0, unravel = ravel_pytree(case.params["coeffs"])

    def objective(x: jax.Array) -> jax.Array:
        c = unravel(x)
        n = model.exact_exponent(c)
        t0 = n * s0[0] / (-model.closure.homogeneous_rates(s0, c)[0])
        s1 = _rollout(case, s0, N1, DT_DECAY, {"coeffs": c}, checkpoint_inner)
        s2 = _rollout(case, s1, N2 - N1, DT_DECAY, {"coeffs": c}, checkpoint_inner)
        return -jnp.log(s2[0] / s1[0]) / jnp.log((T2 + t0) / (T1 + t0))

    return objective, x0


def _exponent_derivatives(model: AbstractHomogeneousDecay, c: Any) -> list[tuple[str, float, float]]:
    """``(name, jax.grad value, derived value)`` of the exact exponent's coefficient derivatives (section 8)."""
    g = jax.grad(model.exact_exponent)(c)
    if isinstance(c, KEpsilonCoefficients):
        return [("dn/dC_e2", float(g.C_e2), float(-1.0 / (c.C_e2 - 1.0) ** 2))]
    if isinstance(c, SSTCoefficients):
        return [
            ("dn/dbeta_star", float(g.beta_star), float(1.0 / c.beta_2)),
            ("dn/dbeta_2", float(g.beta_2), float(-c.beta_star / c.beta_2**2)),
        ]
    assert isinstance(c, KOmega2006Coefficients)
    return [
        ("dn/dbeta_star", float(g.beta_star), float(1.0 / c.beta_0)),
        ("dn/dbeta_0", float(g.beta_0), float(-c.beta_star / c.beta_0**2)),
    ]


DECAY_CASES = [
    pytest.param(e, mode, id=f"{_key(e)}-{mode}") for e in _rows(DECAY_KEYS) for mode in sorted(e.metadata.ad_modes)
]


@pytest.mark.parametrize(("entry", "mode"), DECAY_CASES)
def test_decay_coefficient_gradient(entry: SolverEntry, mode: ADMode) -> None:
    """Taylor's theorem for ``dn_h / dc`` of homogeneous decay in the declared mode, plus the exact ``dn / dc``.

    ``n_h`` is the Pope 2000 section 10.4 exponent measured with RK4 at ``dt = 0.025``; the derivatives of the exact
    exponent are checked against their closed forms at round-off.
    """
    case = require_ad_mode(entry, mode)
    objective, x0 = _decay_objective(case, checkpoint_inner=mode == "vjp_checkpointed")
    d = _direction(x0)
    dj = _directional(objective, x0, d, mode)
    _taylor(f"{_key(entry)}-{mode}", jax.jit(objective), x0, d, dj)
    model = case.model
    assert isinstance(model, AbstractHomogeneousDecay)
    for name, got, want in _exponent_derivatives(model, case.params["coeffs"]):
        print(f"{_key(entry)} {name}: grad {got:.17g} derived {want:.17g} defect {abs(got - want):.3e}")
        assert_roundoff(got - want, scale=abs(want), n_ops=EXPONENT_OPS, dtype=x0.dtype, label=f"{_key(entry)} {name}")


def _bulk_velocity(model: AbstractChannel1D, s: ChannelState) -> jax.Array:
    """Trapezoid bulk velocity ``U_b = (1/2) int_0^2 U dy`` with the wall values ``U = 0``."""
    zero = jnp.zeros((1,), s.U.dtype)
    return 0.5 * jnp.trapezoid(jnp.concatenate([zero, s.U, zero]), model.grid.y.astype(s.U.dtype))


CHANNEL_CASES = [pytest.param(e, id=_key(e)) for e in _rows(CHANNEL_KEYS) if "jvp" in e.metadata.ad_modes]


@pytest.mark.slow  # measured 61 s (sa), 107 s (sst) loaded
@pytest.mark.parametrize("entry", CHANNEL_CASES)
def test_channel_coefficient_gradient(entry: SolverEntry) -> None:
    """Taylor's theorem for ``dU_b / dc`` of the steady channel, ``Re_tau = 178.12``, ``n = 33``, mode ``jvp``.

    ``jax.jvp`` gives the forward implicit-function-theorem derivative of ``steady_state``; the only declared mode is
    ``jvp`` (amendments 13 and 16). The base steady state meets the Newton criterion ``max |F(s*)| <= atol``.
    """
    require_ad_mode(entry, "jvp")
    model = entry.factory(N_CHANNEL)
    assert isinstance(model, AbstractChannel1D)
    params = channel_params(model, RE_TAU)
    x0, unravel = ravel_pytree(params["coeffs"])
    nu = params["nu"]

    def objective(x: jax.Array) -> jax.Array:
        return _bulk_velocity(model, solve_channel(model, {"nu": nu, "coeffs": unravel(x)}))

    s_star = solve_channel(model, params)
    res = model_residual(model)(s_star, params)
    res_max = max(float(jnp.max(jnp.abs(leaf))) for leaf in jax.tree.leaves(res))
    atol = newton_atol(model, default_guess(model, params), params)
    print(f"{_key(entry)}: max |F(s*)| {res_max:.3e} atol {atol:.3e}")
    assert_positive([atol - res_max], scale=atol, label=f"{_key(entry)}:newton_converged")
    d = _direction(x0)
    dj = float(jax.jvp(objective, (x0,), (d,))[1])
    _taylor(f"{_key(entry)}-jvp", objective, x0, d, dj)


def _les_objective(case: Case, checkpoint_inner: bool) -> tuple[Callable[[jax.Array], jax.Array], jax.Array]:
    """``(J, c0)``: kinetic energy after the smoke rollout as a function of the raveled coefficient set."""
    x0, unravel = ravel_pytree(case.params["coeffs"])

    def objective(x: jax.Array) -> jax.Array:
        final = _rollout(case, case.state0, case.n_steps, case.dt, {"coeffs": unravel(x)}, checkpoint_inner)
        return case.objective(final)

    return objective, x0


LES_CASES = [
    pytest.param(e, mode, id=f"{_key(e)}-{mode}") for e in _rows(LES_KEYS) for mode in sorted(e.metadata.ad_modes)
]


@pytest.mark.slow  # measured 23 to 39 s per case loaded
@pytest.mark.parametrize(("entry", "mode"), LES_CASES)
def test_les_coefficient_gradient(entry: SolverEntry, mode: ADMode) -> None:
    """Taylor's theorem for ``dE / dC`` (``C_s`` or ``C_w``) of the LES smoke rollout in the declared mode.

    ``E`` is the kinetic energy after 4 ETDRK4 steps; ``checkpoint_inner`` is True for ``vjp_checkpointed``.
    """
    case = require_ad_mode(entry, mode)
    objective, x0 = _les_objective(case, checkpoint_inner=mode == "vjp_checkpointed")
    d = _direction(x0)
    dj = _directional(objective, x0, d, mode)
    _taylor(f"{_key(entry)}-{mode}", jax.jit(objective), x0, d, dj)


UNDECLARED_CASES = [
    pytest.param(e, mode, id=f"{_key(e)}-{mode}")
    for e in registry.select()
    if e.metadata.family in ("rans", "les")
    for mode in ALL_MODES
    if mode not in e.metadata.ad_modes
]


@pytest.mark.parametrize(("entry", "mode"), UNDECLARED_CASES)
def test_undeclared_modes_raise(entry: SolverEntry, mode: ADMode) -> None:
    """KICKOFF rule: an undeclared AD mode raises a clear ``ValueError`` naming the key (``require_ad_mode``)."""
    with pytest.raises(ValueError, match=rf"{_key(entry)}: AD mode '{mode}' not declared"):
        require_ad_mode(entry, mode)
