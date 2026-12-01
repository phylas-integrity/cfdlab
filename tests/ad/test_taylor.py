"""AD tier for the twelve finite-volume rows: Taylor tests, checkpointing and declared modes (criterion P03-C11).

Laws. Taylor's theorem: for the true directional derivative ``dJ`` of ``J`` at ``u0`` along ``d``,
``r0(h) = |J(u0 + h d) - J(u0)| = O(h)`` and ``r1(h) = |J(u0 + h d) - J(u0) - h dJ| = O(h^2)``. Reverse rows
take ``dJ = <grad J, d>`` (``assert_taylor_slopes``); ``jvp``-only rows use forward mode only and assert
continuity (``r0`` order 1, ``assert_convergence_order``) and ``p1 - p0 >= MIN_REMAINDER_GAP`` (the first-order
remainder decays faster than the zeroth, so ``jvp`` is the derivative of the active smooth piece across the
limiter kinks). Rematerialization changes memory, not values (Griewank and Walther 2000): the checkpointed
gradient equals the unrolled one at round-off. Forward and reverse mode agree: ``jvp(J)(u0; d) = <grad J, d>``.
Undeclared modes raise ``ValueError`` (KICKOFF rule).

Every case obtains its ``Case`` from ``require_ad_mode(entry, mode)`` (``cfdlab.registry.admodes``) and reaches
the model only through it: ``case.objective`` (checkpointed, 4 snapshots of 4 SSPRK3 steps on the 64-cell
periodic smoke data) and ``unrolled_objective(case)``. Smooth direction (contract section 12.1):
``d_c(x) = sum_{m=1..3} a_{cm} sin(2 pi m x) + b_{cm} cos(2 pi m x)``, ``(a, b) = normal(key(0), (2, 3, ncomp))``;
``hs = 1e-4 / 2^k``, ``k = 0..4``. Contract: docs/design/phase-03.md, sections 8, 10 P03-C11 and 12.1. No
reference-registry key is used. Euler cases are ``slow`` (compile plus reverse passes, section 12.1).

References
----------
- Griewank, A. and Walther, A. (2000), Algorithm 799: Revolve, ACM Transactions on Mathematical Software 26,
  19-45. doi:10.1145/347837.347846
- Shu, C.-W. and Osher, S. (1988), Efficient implementation of essentially non-oscillatory shock-capturing
  schemes, Journal of Computational Physics 77, 439-471. doi:10.1016/0021-9991(88)90177-5
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.adjoint.realview import flatten_real
from cfdlab.adjoint.taylor import case_rollout, select_h0, step_sequence, taylor_remainders
from cfdlab.core.interfaces import Case, SolverEntry
from cfdlab.fsi.ale1d import ALEAcoustics1D
from cfdlab.fsi.base import FSIState
from cfdlab.fsi.coupling import COUPLING_ATOL, COUPLING_MAX_ITER
from cfdlab.fsi.rigid import SpringMountedRigidBody
from cfdlab.fsi.stepping import PartitionedFSIModel, PartitionedMidpoint
from cfdlab.fv.cases import unrolled_objective
from cfdlab.fv.models import FV1D_MODELS, AbstractFV1DModel
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.testing.tolerances import (
    assert_convergence_order,
    assert_positive,
    assert_roundoff,
    assert_taylor_slopes,
    observed_order,
)

pytestmark = pytest.mark.ad

MIN_REMAINDER_GAP = 0.5  # named threshold, not a tolerance: p1 - p0 of the jvp-only rows (smallest measured 0.622)
H0 = 1e-4
HS = [H0 / 2.0**k for k in range(5)]
N_MODES = 3
DTYPE = "float64"

# family "fv" also returns the Phase 05 row fv2d.ins.collocated.rhiechow (ad_modes none); the P03-C11 rows are
# the twelve FV1D_MODELS rows of contract section 9, so every selection is scoped to their keys
_FV1D_KEYS = frozenset(C.metadata.key for C in FV1D_MODELS)
ALL_FV = tuple(e for e in registry.select(family="fv") if e.metadata.key in _FV1D_KEYS)
REVERSE = tuple(e for e in registry.select(family="fv", ad_mode="vjp_checkpointed") if e.metadata.key in _FV1D_KEYS)
_REVERSE_KEYS = {e.metadata.key for e in REVERSE}
JVP_ONLY = tuple(e for e in ALL_FV if "jvp" in e.metadata.ad_modes and e.metadata.key not in _REVERSE_KEYS)


def _key(entry: SolverEntry) -> str:
    return entry.metadata.key


def _param(entry: SolverEntry) -> Any:
    """``pytest.param`` with the key as id, ``slow`` for the Euler rows."""
    marks = (pytest.mark.slow,) if entry.metadata.equations == "euler1d" else ()
    return pytest.param(entry, id=_key(entry), marks=marks)


def _model(case: Case) -> AbstractFV1DModel:
    model = case.model
    assert isinstance(model, AbstractFV1DModel)
    return model


def _smooth_direction(case: Case) -> jax.Array:
    """Return the three-mode Fourier direction of section 12.1, shape ``(n, ncomp)``."""
    u0 = jnp.asarray(case.state0)
    x = _model(case).scheme.grid.coordinates("cell")[:, 0]
    ab = jax.random.normal(jax.random.key(0), (2, N_MODES, u0.shape[1]), dtype=u0.dtype)
    m = jnp.arange(1, N_MODES + 1, dtype=u0.dtype)
    phase = 2.0 * jnp.pi * m[None, :] * x[:, None]
    d = jnp.sin(phase) @ ab[0] + jnp.cos(phase) @ ab[1]
    assert d.shape == u0.shape
    return d


def _remainders(j: Callable[[Any], Any], u0: Any, d: Any, dj: float) -> tuple[float, list[float], list[float]]:
    """Return ``J(u0)``, ``r0(h)`` and ``r1(h)`` over ``HS``."""
    j0 = float(j(u0))
    jh = [float(j(u0 + h * d)) for h in HS]
    r0 = [abs(v - j0) for v in jh]
    r1 = [abs(v - j0 - h * dj) for v, h in zip(jh, HS, strict=True)]
    return j0, r0, r1


@pytest.mark.parametrize("entry", [_param(e) for e in REVERSE])
def test_taylor_fv1d(entry: SolverEntry) -> None:
    """Taylor's theorem for the checkpointed reverse gradient (``vjp_checkpointed``, Griewank and Walther 2000).

    ``g = jax.grad(case.objective)(u0)``, ``dJ = <g, d>`` with the smooth direction ``d``:
    ``assert_taylor_slopes(hs, r0, r1, scale = |J(u0)|)`` (slopes 1 and 2 within ``ORDER_SLACK``).
    """
    case = require_ad_mode(entry, "vjp_checkpointed")
    j = jax.jit(case.objective)
    u0 = jnp.asarray(case.state0)
    d = _smooth_direction(case)
    g = jax.jit(jax.grad(case.objective))(u0)
    j0, r0, r1 = _remainders(j, u0, d, float(jnp.vdot(g, d)))
    print(f"{_key(entry)}: J0 {j0:.6f} p0 {observed_order(HS, r0)[0]:.3f} p1 {observed_order(HS, r1)} r1 {r1}")
    assert_taylor_slopes(HS, r0, r1, scale=abs(j0), label=f"{_key(entry)}:vjp_checkpointed taylor")


@pytest.mark.parametrize("entry", [_param(e) for e in REVERSE])
def test_checkpointed_equals_unrolled_fv1d(entry: SolverEntry) -> None:
    """Rematerialization changes memory, not values (Griewank and Walther 2000): equal gradients at round-off.

    ``require_ad_mode(entry, "vjp_unrolled")`` and ``(entry, "vjp_checkpointed")``; ``jax.grad`` of
    ``unrolled_objective(case)`` and of ``case.objective``: ``assert_roundoff(max |g_u - g_c|, scale = max |g_c|,
    n_ops = 16 ops_per_step)``.
    """
    case = require_ad_mode(entry, "vjp_unrolled")
    require_ad_mode(entry, "vjp_checkpointed")
    u0 = jnp.asarray(case.state0)
    g_u = np.asarray(jax.jit(jax.grad(unrolled_objective(case)))(u0))
    g_c = np.asarray(jax.jit(jax.grad(case.objective))(u0))
    assert g_u.shape == g_c.shape == u0.shape
    assert np.all(np.isfinite(g_c))
    assert_roundoff(
        float(np.max(np.abs(g_u - g_c))),
        scale=float(np.max(np.abs(g_c))),
        n_ops=case.n_steps * _model(case).ops_per_step(),
        dtype=DTYPE,
        label=f"{_key(entry)}:ckpt_vs_unrolled",
    )


@pytest.mark.parametrize("entry", [_param(e) for e in REVERSE])
def test_jvp_dot_vjp_fv1d(entry: SolverEntry) -> None:
    """Forward and reverse mode agree (adjoint identity ``<J'(u0) d, 1> = <grad J, d>``), white-noise ``d``.

    ``jax.jvp(case.objective, (u0,), (d,))`` against ``<jax.grad(case.objective)(u0), d>``, ``d`` from
    ``jax.random.key(1)``: ``assert_roundoff(scale = sum_i |g_i d_i|, n_ops = 16 ops_per_step)``.
    """
    case = require_ad_mode(entry, "jvp")
    require_ad_mode(entry, "vjp_checkpointed")
    u0 = jnp.asarray(case.state0)
    d = jax.random.normal(jax.random.key(1), u0.shape, dtype=u0.dtype)
    fwd = float(jax.jit(lambda u, v: jax.jvp(case.objective, (u,), (v,))[1])(u0, d))
    g = jax.jit(jax.grad(case.objective))(u0)
    gd = np.asarray(g * d)
    assert_roundoff(
        fwd - float(np.sum(gd)),
        scale=float(np.sum(np.abs(gd))),
        n_ops=case.n_steps * _model(case).ops_per_step(),
        dtype=DTYPE,
        label=f"{_key(entry)}:jvp_vs_vjp",
    )


@pytest.mark.parametrize("entry", [_param(e) for e in JVP_ONLY])
def test_jvp_taylor_remainders_fv1d(entry: SolverEntry) -> None:
    """Taylor remainders with the forward-mode derivative only (Taylor's theorem on the active smooth piece).

    ``dJ = jax.jvp(case.objective, (u0,), (d,))`` (no ``jax.grad``). Continuity across limiter kinks and the ENO3
    stencil choice: ``assert_convergence_order(hs, r0, expected = 1, reference_abs = |J(u0)|, n_ops_hint = 1)``;
    derivative of the active piece: ``p1 - p0 >= MIN_REMAINDER_GAP`` with ``p0, p1 = observed_order`` fits.
    """
    case = require_ad_mode(entry, "jvp")
    j = jax.jit(case.objective)
    u0 = jnp.asarray(case.state0)
    d = _smooth_direction(case)
    dj = float(jax.jit(lambda u, v: jax.jvp(case.objective, (u,), (v,))[1])(u0, d))
    j0, r0, r1 = _remainders(j, u0, d, dj)
    p0, local0 = observed_order(HS, r0)
    p1, local1 = observed_order(HS, r1)
    print(f"{_key(entry)}: J0 {j0:.6f} r0 {r0[-1]:.3e} p0 {p0:.3f} {local0} p1 {p1:.3f} {local1} gap {p1 - p0:.3f}")
    assert_convergence_order(
        HS, r0, expected=1.0, reference_abs=abs(j0), n_ops_hint=1, label=f"{_key(entry)}:jvp r0 continuity"
    )
    assert p1 - p0 >= MIN_REMAINDER_GAP, f"{_key(entry)}: p1 - p0 = {p1 - p0:.3f} < {MIN_REMAINDER_GAP} ({r1})"


UNDECLARED_CASES = [
    pytest.param(e, mode, id=f"{_key(e)}-{mode}") for e in JVP_ONLY for mode in ("vjp_unrolled", "vjp_checkpointed")
] + [pytest.param(e, "vjp_implicit", id=f"{_key(e)}-vjp_implicit") for e in ALL_FV]


@pytest.mark.parametrize(("entry", "mode"), UNDECLARED_CASES)
def test_undeclared_ad_modes_raise_fv1d(entry: SolverEntry, mode: Any) -> None:
    """Undeclared AD modes raise a clear ValueError naming the key (KICKOFF rule; ``require_ad_mode``)."""
    with pytest.raises(ValueError, match=rf"{_key(entry)}.*not declared"):
        require_ad_mode(entry, mode)


def test_row_sets_fv1d() -> None:
    """Section 8 declaration rule: 12 fv rows, 7 with reverse modes, 5 ``jvp``-only, 22 undeclared cases."""
    assert len(ALL_FV) == 12
    assert all(_key(e).startswith("fv1d.") for e in ALL_FV)
    assert len(REVERSE) == 7
    assert len(JVP_ONLY) == 5
    assert all("vjp_unrolled" in e.metadata.ad_modes for e in REVERSE)
    assert len(UNDECLARED_CASES) == 22


# P11-C01 (docs/design/phase-11.md sections 6 and 8, docs/decisions/adjoint.md decisions 1 to 3): Taylor sweep of
# every non-fv1d registry row with a reverse mode, one case per declared reverse mode, id "<key>-<mode>" (never
# containing "fv1d", so P03-C11's -k fv1d still selects exactly the Phase 03 tests above)
REVERSE_MODES = ("vjp_unrolled", "vjp_checkpointed", "vjp_implicit")
_CHECKPOINT_INNER = {"vjp_unrolled": False, "vjp_checkpointed": True, "vjp_implicit": False}
TAYLOR_PAIRS = tuple(
    (e, mode)
    for e in registry.ALL
    if not _key(e).startswith("fv1d.")
    for mode in REVERSE_MODES
    if mode in e.metadata.ad_modes
)


# file fast part measured 63.3 s idle (over the 60 s budget, gates.md); the slowest dg pairs, measured 4.8 to 5.0 s
# (dg1d upwind and dg2d unrolled, loaded 2026-11-26), are slow, with their checkpointed partners (2.3 and 4.6 s loaded:
# each absorbs its row's compile once the unrolled case is deselected)
SLOW_DG_PAIRS = frozenset(
    {
        ("dg1d.advection.upwind.p3.ssprk3", "vjp_unrolled"),
        ("dg1d.advection.upwind.p3.ssprk3", "vjp_checkpointed"),
        ("dg2d.advection.upwind.p2.ssprk3", "vjp_unrolled"),
        ("dg2d.advection.upwind.p2.ssprk3", "vjp_checkpointed"),
    }
)


def _registry_param(entry: SolverEntry, mode: str) -> Any:
    """``pytest.param`` with id ``<key>-<mode>``; ``slow`` for every non-dg row and the slowest dg pairs (measured)."""
    fast = entry.metadata.family == "dg" and (_key(entry), mode) not in SLOW_DG_PAIRS
    marks = () if fast else (pytest.mark.slow,)
    return pytest.param(entry, mode, id=f"{_key(entry)}-{mode}", marks=marks)


@pytest.mark.parametrize(("entry", "mode"), [_registry_param(e, m) for e, m in TAYLOR_PAIRS])
def test_taylor_registry(entry: SolverEntry, mode: Any) -> None:
    """Taylor's theorem (Farrell et al. 2013) for the reverse gradient of the generic objective of every row.

    ``(Phi, x0) = case_rollout(case, flag)`` (real view of the final state), ``J(x) = mean(Phi(x)^2) + <c, Phi(x)>``
    with ``c = normal(key(5)) / sqrt(M)``, white-noise direction ``d`` from ``key(0)``, ``dJ = <grad J(x0), d>``;
    ``h0 = select_h0`` on the ladder, start condition ``h0 |dJ| / r1(h0) >= 10`` (``assert_positive``), then
    ``assert_taylor_slopes(hs = h0 2^-k, r0, r1, scale = |J(x0)|)``.
    """
    case = require_ad_mode(entry, mode)
    phi, x0 = case_rollout(case, _CHECKPOINT_INNER[mode])
    m = int(jax.eval_shape(phi, x0).size)
    c = jax.random.normal(jax.random.key(5), (m,), dtype=x0.dtype) / float(np.sqrt(m))

    def objective(x: jax.Array) -> jax.Array:
        y = phi(x)
        return jnp.mean(y**2) + jnp.vdot(c, y)

    j = jax.jit(objective)
    d = jax.random.normal(jax.random.key(0), x0.shape, dtype=x0.dtype)
    dj = float(jnp.vdot(jax.jit(jax.grad(objective))(x0), d))
    h0 = select_h0(j, x0, d, dj)
    rec = taylor_remainders(j, x0, d, dj, step_sequence(h0))
    label = f"{_key(entry)}-{mode}"
    p0, p1 = observed_order(rec.hs, rec.r0)[0], observed_order(rec.hs, rec.r1)[0]
    print(f"{label}: J0 {rec.j0:.5g} dJ {dj:.5g} h0 {h0:g} ratio {rec.start_ratio:.4g} p0 {p0:.4f} p1 {p1:.4f}")
    assert_positive([rec.start_ratio - 10.0], scale=10.0, label=f"{label}:start_ratio")
    assert_taylor_slopes(rec.hs, rec.r0, rec.r1, scale=abs(rec.j0), label=f"{label} taylor")


def test_taylor_registry_pairs() -> None:
    """Section 8 P11-C01 count rule: the sweep has one case per declared reverse mode of every non-fv1d row.

    The pair count equals the count computed from metadata (printed; no silent drop), no id contains ``fv1d``,
    and the swept keys and the Phase 03 ``REVERSE`` keys partition the registry's reverse rows.
    """
    reverse_keys = {_key(e) for e in registry.ALL if any(m in e.metadata.ad_modes for m in REVERSE_MODES)}
    expected = sum(
        1 for e in registry.ALL if not _key(e).startswith("fv1d.") for m in REVERSE_MODES if m in e.metadata.ad_modes
    )
    swept_keys = {_key(e) for e, _ in TAYLOR_PAIRS}
    print(f"taylor sweep: {len(TAYLOR_PAIRS)} pairs over {len(swept_keys)} rows; reverse rows {len(reverse_keys)}")
    assert len(TAYLOR_PAIRS) == expected
    assert len({(_key(e), m) for e, m in TAYLOR_PAIRS}) == len(TAYLOR_PAIRS)
    assert not any("fv1d" in f"{_key(e)}-{m}" for e, m in TAYLOR_PAIRS)
    assert swept_keys.isdisjoint(_REVERSE_KEYS)
    assert swept_keys | _REVERSE_KEYS == reverse_keys


# P7F-C10 (docs/design/phase-7F.md sections 6 and 8, amendments 1 to 7): one coupled PartitionedMidpoint step of the
# fsi row with the section 6 Taylor coupling tolerances; ids and names contain "fsi" (selected by -k fsi), never
# "fv1d". The registry sweep above already covers "fsi1d...-vjp_implicit" (slow by its non-dg rule).
FSI_KEY = "fsi1d.acoustics.ale.piston.iqnils"
FSI_TAYLOR_RTOL = 1e-14  # section 6: coupling rtol of the Taylor test (R3: mismatch below r1 at h0 / 16)
FSI_TAYLOR_ATOL_FLOOR = 1e-30  # section 6: absolute coupling tolerance 1e-30 + 1e-14 x the interface scale
FSI_NEWTON_ITERS = 8  # monolithic Newton iterations (affine up to the mesh motion, eps = 1e-6: 2 or 3 suffice)


def _fsi_case() -> Case:
    return require_ad_mode(registry.get(FSI_KEY), "vjp_implicit")


def _fsi_tight_stepper(case: Case) -> PartitionedMidpoint:
    """Return the smoke stepper with the section 6 Taylor tolerances (interface scale: ``atol / COUPLING_ATOL``)."""
    stepper = case.stepper
    assert isinstance(stepper, PartitionedMidpoint)
    interface_scale = stepper.atol / COUPLING_ATOL
    return PartitionedMidpoint(
        accelerator=stepper.accelerator,
        adjoint_solver=stepper.adjoint_solver,
        rtol=FSI_TAYLOR_RTOL,
        atol=FSI_TAYLOR_ATOL_FLOOR + FSI_TAYLOR_RTOL * interface_scale,
        max_iter=COUPLING_MAX_ITER,
    )


def _fsi_step_map(case: Case) -> tuple[Callable[[jax.Array], jax.Array], jax.Array, Callable[[jax.Array], Any]]:
    """Real view ``Phi`` of one coupled step from ``case.state0``, its base point and the state ``unflatten``."""
    stepper = _fsi_tight_stepper(case)
    x0, unflatten = flatten_real(case.state0)

    def phi(x: jax.Array) -> jax.Array:
        s1, _ = stepper.step(case.model, unflatten(x), None, 0.0, case.dt, case.params)
        return flatten_real(s1)[0]

    return phi, x0, unflatten


def _fsi_objective(phi: Callable[[jax.Array], jax.Array], m: int, dtype: Any) -> Callable[[jax.Array], jax.Array]:
    """Phase 11 objective ``J(x) = mean(Phi(x)^2) + <c, Phi(x)>``, ``c = normal(key(5)) / sqrt(M)``."""
    c = jax.random.normal(jax.random.key(5), (m,), dtype=dtype) / float(np.sqrt(m))

    def objective(x: jax.Array) -> jax.Array:
        y = phi(x)
        return jnp.mean(y**2) + jnp.vdot(c, y)

    return objective


def test_taylor_fsi_coupled_step() -> None:
    """Taylor's theorem (Farrell et al. 2013) for the implicit-adjoint gradient of one coupled FSI step.

    ``case = require_ad_mode(get(FSI_KEY), "vjp_implicit")``; ``Phi`` = real view of one ``PartitionedMidpoint.step``
    from ``case.state0`` with the section 6 coupling tolerances (relative 1e-14, absolute 1e-30 + 1e-14 x the
    interface scale, R3); ``J(x) = mean(Phi^2) + <c, Phi>``, white-noise ``d`` from ``key(0)``,
    ``dJ = <grad J(x0), d>``;
    ``h0 = select_h0`` on the ladder, start condition ``h0 |dJ| / r1(h0) >= 10`` (``assert_positive``), then
    ``assert_taylor_slopes(hs = h0 2^-k, r0, r1, scale = |J(x0)|)``.
    """
    case = _fsi_case()
    phi, x0, _ = _fsi_step_map(case)
    objective = _fsi_objective(phi, int(x0.size), x0.dtype)
    j = jax.jit(objective)
    d = jax.random.normal(jax.random.key(0), x0.shape, dtype=x0.dtype)
    dj = float(jnp.vdot(jax.jit(jax.grad(objective))(x0), d))
    h0 = select_h0(j, x0, d, dj)
    rec = taylor_remainders(j, x0, d, dj, step_sequence(h0))
    p0, p1 = observed_order(rec.hs, rec.r0)[0], observed_order(rec.hs, rec.r1)[0]
    print(f"{FSI_KEY} step: J0 {rec.j0:.5g} dJ {dj:.5g} h0 {h0:g} ratio {rec.start_ratio:.4g} p0 {p0:.4f} p1 {p1:.4f}")
    assert_positive([rec.start_ratio - 10.0], scale=10.0, label=f"{FSI_KEY}:step start_ratio")
    assert_taylor_slopes(rec.hs, rec.r0, rec.r1, scale=abs(rec.j0), label=f"{FSI_KEY}:step taylor")


@pytest.mark.slow  # measured 9.6 s and 12.5 s loaded (2026-11-30); the step 23 idle re-time decides
def test_implicit_gradient_equals_monolithic_fsi() -> None:
    """Implicit function theorem: the coupled-step gradient equals the dense monolithic midpoint gradient.

    The monolithic step solves ``R(y; x) = 0`` jointly for ``y = (q^{n+1}, X^{n+1}, V^{n+1})`` (``N = 2n + 2``
    unknowns, the implicit midpoint rule of the ALE acoustics and the rigid piston written out in the test, Newton
    with dense Jacobians); its gradient is ``g_mono = -R_x^T R_y^{-T} grad_y J`` (float64 NumPy). The partitioned
    gradient is ``jax.grad`` through the interface implicit adjoint. Round-off with the monolithic condition number
    folded into the scale: ``assert_roundoff(max |g - g_mono|, scale = kappa_2(R_y) max |g_mono|, n_ops = N^3)``.
    """
    case = _fsi_case()
    phi, x0, unflatten = _fsi_step_map(case)
    m = int(x0.size)
    objective = _fsi_objective(phi, m, x0.dtype)
    g = np.asarray(jax.jit(jax.grad(objective))(x0))
    y, r_y, r_x = _fsi_monolithic_step(case, x0, unflatten)
    grad_y = np.asarray(jax.grad(_fsi_objective(lambda v: v, m, x0.dtype))(jnp.asarray(y)))
    g_mono = -r_x.T @ np.linalg.solve(r_y.T, grad_y)
    kappa = float(np.linalg.cond(r_y))
    n = int(y.size)
    state_defect = float(np.max(np.abs(np.asarray(jax.jit(phi)(x0)) - y)))
    defect = float(np.max(np.abs(g - g_mono)))
    print(f"{FSI_KEY}: N {n} kappa {kappa:.4g} |g_mono| {np.max(np.abs(g_mono)):.4g} defect {defect:.3e}")
    print(f"{FSI_KEY}: forward max |Phi(x0) - y_mono| {state_defect:.3e}, max |y| {np.max(np.abs(y)):.4g}")
    assert g.shape == g_mono.shape == x0.shape
    assert np.all(np.isfinite(g))
    assert_roundoff(
        defect,
        scale=kappa * float(np.max(np.abs(g_mono))),
        n_ops=n**3,
        dtype=DTYPE,
        label=f"{FSI_KEY}:implicit_vs_monolithic_grad",
    )


def _fsi_monolithic_residual(
    model: PartitionedFSIModel, dt: float, y: jax.Array, x: jax.Array, unflatten: Callable[[jax.Array], Any]
) -> jax.Array:
    """Monolithic implicit midpoint residual ``R(y; x)`` of the piston (contract sections 3.4 and 3.12), real view.

    Fluid: ``|K|^{n+1} q^{n+1} - |K|^n q^n + dt (G_{i+1/2} - G_{i-1/2})(q^{n+1/2}) = 0``, ``G = (A - w I) q_f``,
    nodes ``(L_0 + X) j / n``, ``w = (X_j^{n+1} - X_j^n) / dt``, faces: wall ``(p_1, 0)``, interior average, piston
    ``(p_N, w_b)``, ``w_b = (X^{n+1} - X^n) / dt``. Piston: ``X^{n+1} - X^n - dt V^{n+1/2} = 0`` and
    ``m (V^{n+1} - V^n) - dt (p_N^{n+1/2} - k X^{n+1/2} - c V^{n+1/2}) = 0``.
    """
    fluid, rigid = model.fluid, model.structure
    assert isinstance(fluid, ALEAcoustics1D)
    assert isinstance(rigid, SpringMountedRigidBody)
    s0, s1 = unflatten(x), unflatten(y)
    q0, q1 = s0.fluid, s1.fluid
    x_0, v_0 = s0.structure[0][0], s0.structure[1][0]
    x_1, v_1 = s1.structure[0][0], s1.structure[1][0]
    frac = jnp.arange(fluid.n_cells + 1, dtype=x.dtype) / fluid.n_cells
    nodes0, nodes1 = (fluid.length0 + x_0) * frac, (fluid.length0 + x_1) * frac
    w = (nodes1 - nodes0) / dt
    w_b = (x_1 - x_0) / dt
    qm = 0.5 * (q0 + q1)
    zero = jnp.zeros((), dtype=x.dtype)
    qf = jnp.concatenate(
        [jnp.stack([qm[0, 0], zero])[None], 0.5 * (qm[:-1] + qm[1:]), jnp.stack([qm[-1, 0], w_b])[None]], axis=0
    )
    flux = jnp.stack([fluid.rho * fluid.c**2 * qf[:, 1], qf[:, 0] / fluid.rho], axis=1) - w[:, None] * qf
    k0, k1 = (nodes0[1:] - nodes0[:-1])[:, None], (nodes1[1:] - nodes1[:-1])[:, None]
    r_fluid = k1 * q1 - k0 * q0 + dt * (flux[1:] - flux[:-1])
    x_m, v_m = 0.5 * (x_0 + x_1), 0.5 * (v_0 + v_1)
    r_x = x_1 - x_0 - dt * v_m
    r_v = rigid.mass * (v_1 - v_0) - dt * (qm[-1, 0] - rigid.stiffness * x_m - rigid.damping * v_m)
    return flatten_real(FSIState(fluid=r_fluid, structure=(r_x[None], r_v[None])))[0]


def _fsi_monolithic_step(
    case: Case, x0: jax.Array, unflatten: Callable[[jax.Array], Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dense monolithic midpoint step: Newton on ``R(y; x0) = 0`` from ``y = x0``; returns ``y``, ``R_y``, ``R_x``."""
    model = case.model
    assert isinstance(model, PartitionedFSIModel)
    dt = float(case.dt)

    def residual(y: jax.Array, x: jax.Array) -> jax.Array:
        return _fsi_monolithic_residual(model, dt, y, x, unflatten)

    jac_y = jax.jit(jax.jacfwd(residual, argnums=0))
    res = jax.jit(residual)
    y = np.asarray(x0)
    for _ in range(FSI_NEWTON_ITERS):
        y = y - np.linalg.solve(np.asarray(jac_y(jnp.asarray(y), x0)), np.asarray(res(jnp.asarray(y), x0)))
    yj = jnp.asarray(y)
    print(f"{FSI_KEY}: monolithic Newton residual max |R| {float(jnp.max(jnp.abs(res(yj, x0)))):.3e}")
    return y, np.asarray(jac_y(yj, x0)), np.asarray(jax.jacfwd(residual, argnums=1)(yj, x0))
