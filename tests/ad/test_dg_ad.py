"""AD tier for the five DG registry rows: jvp, unrolled and checkpointed reverse mode (contract section 6).

Laws. Taylor's theorem: for the true directional derivative ``dJ`` of ``J`` at ``u0`` along ``du``,
``r0(h) = |J(u0 + h du) - J(u0)| = O(h)`` and ``r1(h) = |J(u0 + h du) - J(u0) - h dJ| = O(h^2)``
(``assert_taylor_slopes``, ``hs = h0 2^-k``, ``k = 0..4``, ``du = jax.random.normal(jax.random.key(0), u0.shape)``
for every row; ``h0 = 1e-4`` for the Burgers row, ``1e-3`` otherwise), with the start condition
``h0 |dJ| / r1(h0) >= 10`` asserted per row. Rematerialization changes memory, not values (Griewank and Walther
2000): the checkpointed gradient equals the unrolled one at round-off. Undeclared modes raise ``ValueError``
(KICKOFF rule). jvp-only rows (the TVB-limited Burgers and Euler rows) are checked with jvp alone.

``J(u0) = mean(integrate(case.model, case.stepper, u0, t0=0, dt=case.dt, n_snapshots=4, recorder=
SnapshotRecorder((), n // 4), params=case.params, checkpoint_inner=flag)[0]^2)`` (``cfdlab.dg.cases.dg_objective``)
with ``n = case.n_steps`` except for the Burgers row. Every test obtains its case through ``require_ad_mode``
(``cfdlab.registry.admodes``) and reaches the model only through that case.

Limiter inactivity (amendment 12(a)). A TVB limiter switch is not differentiable, so for each limited row the
number of TVB flags (every Runge-Kutta stage of ``LimitedSSPRK3``, every cell and component) is counted along the
unperturbed run and every perturbed run ``u0 + h du`` of the Taylor sequence and compared to zero. The Burgers
smoke run (32 steps, ``T = 0.48``) is not flag-free: measured with this file's counter, the first flag fires in
step 26 (from ``t = 0.375`` to ``t = 0.390``) for ``h = 0`` and for all five ``h`` of the sequence (11 flags in
total per run), because ``u''`` grows like ``(1 - t u0')^-3``. The Burgers AD test therefore runs to the final
time ``T = 24 dt = 0.36`` (24 steps, 4 snapshots of 6), before the first flag; the Euler row stays flag-free over
its full smoke run (8 steps, ``T = 0.128``; its jvp case is marked slow, 10.5 s under load). The flag counter
repeats the ``LimitedSSPRK3`` stages with ``model.limiter``; its final state is checked against ``J`` to
round-off, so it counts the flags of the run that ``J`` differentiates. Contract: docs/design/phase-07.md
section 6 and amendment 12(a). No reference-registry key is used.

References
----------
- A. Griewank, A. Walther, ACM TOMS 26, 19-45, 2000, doi:10.1145/347837.347846.
- B. Cockburn, C.-W. Shu, Math. Comp. 52 (1989) 411-435, doi:10.1090/S0025-5718-1989-0983311-4.
"""

from collections.abc import Callable
from typing import Any, get_args

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.core.interfaces import ADMode, Case
from cfdlab.dg.cases import dg_objective
from cfdlab.dg.stepping import AbstractLimitedModel
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.ad

MIN_STEP_RATIO = 10.0  # start condition h0 |dJ| / r1(h0) >= 10: the first-order term dominates the remainder
BURGERS = "dg1d.burgers.rusanov.tvb.p2.ssprk3"
PRE_FLAG_STEPS = {BURGERS: 24}  # measured first TVB flag in step 26 of the 32-step smoke run (module docstring)
H0 = {BURGERS: 1e-4}  # at 1e-3 the Rusanov max switches inside the step range (contract section 6)
EULER = "dg1d.euler.hllc.tvb.p2.ssprk3"
SLOW = {("jvp", EULER)}  # measured 10.5 s under load (flag counter compile for HLLC), over the 10 s unit budget
LEVELS = 5
ALL_MODES: tuple[ADMode, ...] = get_args(ADMode)


def _rows(mode: ADMode) -> list[Any]:
    """``pytest.param`` per DG row declaring ``mode``; ``slow`` for the pairs in ``SLOW``."""
    return [
        pytest.param(e, id=_key(e), marks=(pytest.mark.slow,) if (mode, _key(e)) in SLOW else ())
        for e in registry.select(family="dg", ad_mode=mode)
    ]


def _undeclared() -> list[tuple[Any, ADMode]]:
    return [(e, m) for e in registry.select(family="dg") for m in ALL_MODES if m not in e.metadata.ad_modes]


def _key(entry: Any) -> str:
    return entry.metadata.key


def _n_steps(case: Case, key: str) -> int:
    return PRE_FLAG_STEPS.get(key, case.n_steps)


def _steps(key: str) -> list[float]:
    h0 = H0.get(key, 1e-3)
    return [h0 * 2.0**-k for k in range(LEVELS)]


def _objective(case: Case, key: str, flag: bool) -> Callable[[Any], Any]:
    j = dg_objective(case.model, case.stepper, case.dt, _n_steps(case, key), case.params, checkpoint_inner=flag)
    return jax.jit(j)


def _direction(u0: Any) -> Any:
    return jax.random.normal(jax.random.key(0), u0.shape, dtype=u0.dtype)


def _flagged_rollout(case: Case, n_steps: int) -> Callable[[Any], tuple[Any, Any]]:
    """Return ``u0 -> (u(T), number of TVB flags)`` repeating the three ``LimitedSSPRK3`` stages (Cockburn-Shu 1989)."""
    model: Any = case.model
    dt, params = case.dt, case.params
    mesh = model.operator.mesh

    def euler(u: Any, t: Any) -> Any:
        return u + dt * (model.explicit_rhs(u, t, params) + model.implicit_rhs(u, t, params))

    def limit(u: Any) -> tuple[Any, Any]:
        out, flags = model.limiter(u, mesh)
        return out, jnp.sum(flags)

    def body(s: Any, i: Any) -> tuple[Any, Any]:
        t = i * dt
        u1, f1 = limit(euler(s, t))
        u2, f2 = limit(0.75 * s + 0.25 * euler(u1, t + dt))
        out, f3 = limit(s / 3.0 + 2.0 * euler(u2, t + 0.5 * dt) / 3.0)
        return out, f1 + f2 + f3

    def run(u0: Any) -> tuple[Any, Any]:
        s, counts = jax.lax.scan(body, u0, jnp.arange(n_steps))
        return s, jnp.sum(counts)

    return jax.jit(run)


def _assert_limiter_inactive(case: Case, key: str, j: Callable[[Any], Any], u0: Any, du: Any, hs: list[float]):
    """Limited rows: zero TVB flags along the unperturbed run and every perturbed run ``u0 + h du`` (amendment 12)."""
    if not isinstance(case.model, AbstractLimitedModel):
        return
    n = _n_steps(case, key)
    rollout = _flagged_rollout(case, n)
    for h in [0.0, *hs]:
        u = u0 + h * du
        s, n_flags = rollout(u)
        jh = float(j(u))
        assert_roundoff(
            float(jnp.mean(s**2)) - jh,
            scale=jh,
            n_ops=n * case.model.ops_per_step(),
            dtype="float64",
            label=f"{key}:counter_vs_J:h={h:.3e}",
        )
        print(f"{key}: h {h:.3e} steps {n} T {n * case.dt:.3f} TVB flags {int(n_flags)}")
        assert int(n_flags) == 0, f"{key}: {int(n_flags)} TVB flags at h = {h:.3e}"


def _taylor(j: Callable[[Any], Any], u0: Any, du: Any, dj: float, hs: list[float], label: str) -> None:
    j0 = float(j(u0))
    jh = [float(j(u0 + h * du)) for h in hs]
    r0 = [abs(v - j0) for v in jh]
    r1 = [abs(v - j0 - h * dj) for v, h in zip(jh, hs, strict=True)]
    ratio = hs[0] * abs(dj) / r1[0]
    p0 = float(np.polyfit(np.log(hs), np.log(r0), 1)[0])
    p1 = float(np.polyfit(np.log(hs), np.log(r1), 1)[0])
    print(f"{label}: J0 {j0:.6f} dJ {dj:.6e} p0 {p0:.4f} p1 {p1:.4f} r1 {r1[0]:.3e} .. {r1[-1]:.3e} ratio {ratio:.1f}")
    assert_positive([ratio - MIN_STEP_RATIO], scale=MIN_STEP_RATIO, label=f"{label}:start_ratio")
    assert_taylor_slopes(hs, r0, r1, scale=abs(j0), label=label)


@pytest.mark.parametrize("entry", _rows("jvp"))
def test_jvp_taylor(entry):
    """Forward mode is the true derivative: Taylor remainder slopes 1 and 2 with dJ = jvp(J) (Taylor's theorem).

    Limited rows also show zero TVB flags along every run of the sequence (the limiter is the identity there).
    """
    key = _key(entry)
    case = require_ad_mode(entry, "jvp")
    j = _objective(case, key, flag=False)
    u0 = case.state0
    du = _direction(u0)
    hs = _steps(key)
    dj = float(jax.jit(lambda u, v: jax.jvp(j, (u,), (v,))[1])(u0, du))
    _assert_limiter_inactive(case, key, j, u0, du, hs)
    _taylor(j, u0, du, dj, hs, f"{key}:jvp")


@pytest.mark.parametrize("entry", _rows("vjp_unrolled"))
def test_vjp_unrolled_taylor(entry):
    """Unrolled reverse mode is the true gradient: Taylor slopes 1 and 2 with dJ = <grad J, du> (Taylor's theorem).

    The declared jvp agrees with it to round-off: ``<grad J, du> = jvp(J)(du)`` (both are the same linear map).
    """
    key = _key(entry)
    case = require_ad_mode(entry, "vjp_unrolled")
    j = _objective(case, key, flag=False)
    u0 = case.state0
    du = _direction(u0)
    dj = float(jnp.vdot(jax.jit(jax.grad(j))(u0), du))
    _taylor(j, u0, du, dj, _steps(key), f"{key}:vjp_unrolled")
    require_ad_mode(entry, "jvp")  # the comparison uses the row's declared jvp
    dj_jvp = float(jax.jit(lambda u, v: jax.jvp(j, (u,), (v,))[1])(u0, du))
    print(f"{key}: |jvp - vjp| {abs(dj_jvp - dj):.3e}")
    assert_roundoff(
        dj_jvp - dj,
        scale=abs(dj),
        n_ops=4 * _n_steps(case, key) * case.model.ops_per_step(),
        dtype="float64",
        label=f"{key}:jvp_vs_vjp",
    )


@pytest.mark.parametrize("entry", _rows("vjp_checkpointed"))
def test_vjp_checkpointed(entry):
    """Checkpointed reverse mode through integrate: Taylor slopes, and equal to the unrolled gradient (Griewank 2000).

    ``assert_array_roundoff(g_ckpt, g_plain, n_ops = n_steps * 4 * ops_per_step)``.
    """
    key = _key(entry)
    case = require_ad_mode(entry, "vjp_checkpointed")
    j = _objective(case, key, flag=True)
    j_plain = _objective(case, key, flag=False)
    u0 = case.state0
    du = _direction(u0)
    g_ckpt = jax.jit(jax.grad(j))(u0)
    g_plain = jax.jit(jax.grad(j_plain))(u0)
    _taylor(j, u0, du, float(jnp.vdot(g_ckpt, du)), _steps(key), f"{key}:vjp_checkpointed")
    assert g_ckpt.shape == u0.shape
    diff = float(jnp.max(jnp.abs(g_ckpt - g_plain)))
    print(f"{key}: max|g_ckpt - g_plain| {diff:.3e} max|g| {float(jnp.max(jnp.abs(g_plain))):.4f}")
    assert_array_roundoff(
        np.asarray(g_ckpt),
        np.asarray(g_plain),
        n_ops=_n_steps(case, key) * 4 * case.model.ops_per_step(),
        dtype="float64",
        label=f"{key}:ckpt_vs_plain",
    )


@pytest.mark.parametrize(("entry", "mode"), _undeclared(), ids=lambda v: v if isinstance(v, str) else _key(v))
def test_undeclared_modes_raise(entry, mode):
    """KICKOFF rule: an AD mode the row does not declare raises ValueError naming the mode (require_ad_mode)."""
    with pytest.raises(ValueError, match=mode):
        require_ad_mode(entry, mode)
