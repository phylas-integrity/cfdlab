"""AD tier for the lattice Boltzmann registry rows: jvp, unrolled and checkpointed reverse mode (contract section 6).

Laws. Taylor's theorem: for the true directional derivative ``dJ`` of ``J`` at ``f0`` along ``df``,
``r0(h) = |J(f0 + h df) - J(f0)| = O(h)`` and ``r1(h) = |J(f0 + h df) - J(f0) - h dJ| = O(h^2)``
(``assert_taylor_slopes``, ``hs = h0 2^-k``, ``k = 0..4``, ``df`` from ``jax.random.key(0)``), with the start
condition ``h0 |dJ| / r1(h0) >= 10`` asserted per row (``assert_positive``). ``h0 = 1e-3`` for the BGK, TRT and MRT
rows (contract section 6 table, fixed, never retried); the contract's ``h0 = 1e-5`` for KBC (risk Q6) has no case,
because the two KBC rows declare no AD mode (Phase 08 amendment 9, the pre-registered Q6 fallback) and must refuse
every mode. Rematerialization changes memory, not values (Griewank and Walther 2000): the checkpointed gradient
equals the unrolled one at round-off; forward and reverse mode agree at round-off. Undeclared modes raise
``ValueError`` naming the mode (KICKOFF rule).

``J(f0) = mean(integrate(model, stepper, f0, t0 = 0, dt = 1, n_snapshots = 4, recorder = SnapshotRecorder((), 2),
params = {}, checkpoint_inner = flag)[0]^2)``, built by ``cfdlab.lbm.cases.lbm_objective`` from the smoke case (8
steps). Every test obtains its case through ``require_ad_mode`` (``cfdlab.registry.admodes``) and reaches the model
only through that case. Contract: docs/design/phase-08.md section 6. No reference-registry key is used (all
expected values are derived).

References
----------
- A. Griewank, A. Walther, ACM TOMS 26, 19-45, 2000, doi:10.1145/347837.347846.
"""

from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.core.interfaces import ADMode, Case
from cfdlab.lbm.cases import lbm_objective
from cfdlab.lbm.models import AbstractLatticeBoltzmannModel
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.ad

H0 = 1e-3  # contract section 6: BGK, TRT and MRT rows (the KBC h0 = 1e-5 has no declared mode, amendment 9)
MIN_STEP_RATIO = 10.0  # start condition h0 |dJ| / r1(h0) >= 10: the first-order term dominates
DECLARED: list[ADMode] = ["jvp", "vjp_unrolled", "vjp_checkpointed"]
UNDECLARED: list[ADMode] = ["none", "vjp_implicit"]
KBC_KEYS = ["lbm.d2q9.kbc", "lbm.d3q27.kbc"]
OUTER = 4  # n_snapshots of the objective (8 steps = 4 x 2)


# Cases measured above 10 s in any loaded run (step 15 chunk runs and fast-part run): marked slow by measurement.
SLOW = {
    "jvp": {"lbm.d2q9.bgk", "lbm.d2q9.trt", "lbm.d3q19.bgk", "lbm.d3q19.trt", "lbm.d3q27.bgk", "lbm.d3q27.trt"},
    "vjp_unrolled": {"lbm.d3q19.bgk", "lbm.d3q19.trt", "lbm.d3q27.bgk", "lbm.d3q27.trt"},
    "vjp_checkpointed": {
        "lbm.d2q9.bgk",
        "lbm.d2q9.trt",
        "lbm.d3q19.bgk",
        "lbm.d3q19.trt",
        "lbm.d3q27.bgk",
        "lbm.d3q27.trt",
    },
}


def _rows(mode: ADMode) -> list[Any]:
    return list(registry.select(family="lbm", ad_mode=mode))


def _cases(mode: ADMode) -> list[Any]:
    """Return the rows declaring ``mode`` as pytest params, ``slow`` where measured above 10 s."""
    return [pytest.param(e, id=_key(e), marks=[pytest.mark.slow] if _key(e) in SLOW[mode] else []) for e in _rows(mode)]


def _key(entry: Any) -> str:
    return entry.metadata.key


def _steps() -> list[float]:
    return [H0 * 2.0**-k for k in range(5)]


def _objective(case: Case, flag: bool) -> Callable[[Any], Any]:
    model = cast(AbstractLatticeBoltzmannModel, case.model)  # every family='lbm' row builds an LBM model
    return jax.jit(lbm_objective(model, case.stepper, case.params, case.n_steps, checkpoint_inner=flag))


def _direction(f0: Any) -> Any:
    return jax.random.normal(jax.random.key(0), f0.shape, dtype=f0.dtype)


def _n_ops(case: Case) -> int:
    """``8 ops_per_step``: the rollout's step count times the per-step operation count (contract section 6)."""
    return case.n_steps * case.model.ops_per_step()


def _taylor(j: Callable[[Any], Any], f0: Any, df: Any, dj: float, label: str) -> None:
    hs = _steps()
    j0 = float(j(f0))
    jh = [float(j(f0 + h * df)) for h in hs]
    r0 = [abs(v - j0) for v in jh]
    r1 = [abs(v - j0 - h * dj) for v, h in zip(jh, hs, strict=True)]
    ratio = hs[0] * abs(dj) / r1[0]
    p0 = float(np.polyfit(np.log(hs), np.log(r0), 1)[0])
    p1 = float(np.polyfit(np.log(hs), np.log(r1), 1)[0])
    print(f"{label}: J0 {j0:.6f} p0 {p0:.4f} p1 {p1:.4f} r1 {r1[0]:.3e} .. {r1[-1]:.3e} h0|dJ|/r1 {ratio:.0f}")
    assert_positive([ratio - MIN_STEP_RATIO], scale=MIN_STEP_RATIO, label=f"{label}:step_ratio")
    assert_taylor_slopes(hs, r0, r1, scale=abs(j0), label=label)


@pytest.mark.parametrize("entry", _cases("jvp"))
def test_jvp_taylor(entry):
    """Forward mode is the true derivative: Taylor remainder slopes 1 and 2 with dJ = jvp(J) (Taylor's theorem)."""
    case = require_ad_mode(entry, "jvp")
    j = _objective(case, flag=False)
    f0 = case.state0
    df = _direction(f0)
    dj = float(jax.jit(lambda f, v: jax.jvp(j, (f,), (v,))[1])(f0, df))
    _taylor(j, f0, df, dj, f"{_key(entry)}:jvp")


@pytest.mark.parametrize("entry", _cases("vjp_unrolled"))
def test_vjp_unrolled_taylor(entry):
    """Unrolled reverse mode is the true gradient (Taylor's theorem; transposition of the JVP).

    Taylor slopes 1 and 2 with dJ = <grad J, df>, and the reverse directional derivative equals the forward one at
    round-off.
    """
    case = require_ad_mode(entry, "vjp_unrolled")
    j = _objective(case, flag=False)
    f0 = case.state0
    df = _direction(f0)
    dj = float(jnp.vdot(jax.jit(jax.grad(j))(f0), df))
    _taylor(j, f0, df, dj, f"{_key(entry)}:vjp_unrolled")
    dj_fwd = float(jax.jit(lambda f, v: jax.jvp(j, (f,), (v,))[1])(f0, df))
    print(f"{_key(entry)}: |jvp - vjp| {abs(dj_fwd - dj):.3e} |dJ| {abs(dj):.3e} n_ops {_n_ops(case)}")
    assert_roundoff(
        abs(dj_fwd - dj), scale=abs(dj), n_ops=_n_ops(case), dtype="float64", label=f"{_key(entry)}:jvp_vs_vjp"
    )


@pytest.mark.parametrize("entry", _cases("vjp_checkpointed"))
def test_vjp_checkpointed(entry):
    """Checkpointed reverse mode through integrate is the true gradient (Griewank and Walther 2000).

    Taylor slopes 1 and 2, and equal to the unrolled gradient at round-off (rematerialization changes memory, not
    values).
    """
    case = require_ad_mode(entry, "vjp_checkpointed")
    j = _objective(case, flag=True)
    j_plain = _objective(case, flag=False)
    f0 = case.state0
    df = _direction(f0)
    g_ckpt = jax.jit(jax.grad(j))(f0)
    g_plain = jax.jit(jax.grad(j_plain))(f0)
    _taylor(j, f0, df, float(jnp.vdot(g_ckpt, df)), f"{_key(entry)}:vjp_checkpointed")
    assert g_ckpt.shape == f0.shape
    gap = float(jnp.max(jnp.abs(g_ckpt - g_plain)))
    print(f"{_key(entry)}: max|g_ckpt - g_plain| {gap:.3e} max|g| {float(jnp.max(jnp.abs(g_plain))):.3e}")
    assert_array_roundoff(
        np.asarray(g_ckpt),
        np.asarray(g_plain),
        n_ops=_n_ops(case),
        dtype="float64",
        label=f"{_key(entry)}:ckpt_vs_plain",
    )


@pytest.mark.parametrize("mode", UNDECLARED)
@pytest.mark.parametrize("entry", registry.select(family="lbm"), ids=_key)
def test_undeclared_modes_raise(entry, mode):
    """Undeclared AD modes raise a clear ValueError naming the mode (KICKOFF rule; cfdlab.registry.admodes)."""
    with pytest.raises(ValueError, match=mode):
        require_ad_mode(entry, mode)


@pytest.mark.parametrize("mode", DECLARED)
@pytest.mark.parametrize("key", KBC_KEYS)
def test_kbc_rows_refuse(key, mode):
    """KBC rows refuse every AD mode (Phase 08 amendment 9, Q6 fallback; KICKOFF "undeclared modes raise").

    The KBC rows declare no AD mode, so require_ad_mode refuses each mode the other rows declare, naming it.
    """
    entry = registry.get(key)
    assert entry.metadata.ad_modes == frozenset()
    assert entry not in _rows(mode)
    with pytest.raises(ValueError, match=mode):
        require_ad_mode(entry, mode)


def test_every_non_kbc_row_is_covered():
    """Every non-KBC LBM row has AD cases (contract section 6 with amendment 9).

    The parametrized cases cover exactly the seven BGK, TRT and MRT rows for each declared mode, so no row silently
    drops out of the Taylor tests.
    """
    expected = sorted(_key(e) for e in registry.select(family="lbm") if _key(e) not in KBC_KEYS)
    assert len(expected) == 7
    for mode in DECLARED:
        assert sorted(_key(e) for e in _rows(mode)) == expected
