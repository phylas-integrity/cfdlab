"""Registry rows of the Phase 10 turbulence models (contract docs/design/phase-10.md sections 4, 6 and 16 R1).

Identity rule: each row's metadata is the model class's own ``metadata`` ClassVar and the row's factory builds that
class. Counts are taken over ``family = "rans"`` (and later ``"les"``) rows only, never ``len(ALL)``
(docs/decisions/interfaces.md, shape of ``ALL``). Serial writers: step 6 creates the file with the three decay
rows; steps 7, 8 and 14 append their rows to ``ROWS`` and the expected sets.

Risk R1 (section 16, pre-registered for step 6): the P11-C01 Taylor sweep perturbs the smoke state by ``h0 d`` with
``d = normal(key(0))`` on the real view and ``h0`` a rung of ``H0_LADDER``; the smallest positive part over the
smoke run must exceed ``h0 max |d|`` at the largest rung, so no rung drives ``k``, ``eps`` or ``omega`` through 0.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.adjoint.taylor import H0_LADDER
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.testing.invariants import CATALOG, invariant_cases, run_case
from cfdlab.testing.tolerances import assert_positive
from cfdlab.time.explicit import RK4
from cfdlab.turbulence.rans.decay import DECAY_ROWS, AbstractHomogeneousDecay, KEpsilonDecay, KOmega2006Decay, SSTDecay

pytestmark = pytest.mark.unit

POPE = "10.1017/CBO9780511840531"
ROWS = [
    ("rans0d.decay.keps.rk4", KEpsilonDecay, ("10.1016/0045-7825(74)90029-2", POPE), (1.0, 1.0)),
    ("rans0d.decay.sst.rk4", SSTDecay, ("10.2514/3.12149", POPE), (1.0, 1.0 / 0.09)),
    ("rans0d.decay.komega2006.rk4", KOmega2006Decay, ("10.2514/1.36541", POPE), (1.0, 1.0 / 0.09)),
]
IDS = [r[0] for r in ROWS]
DECAY_CLAIMS = frozenset({"positivity", "dt_independence"})
DECAY_AD = frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
CHANNEL_KEYS = ("rans1d.channel.laminar.be", "rans1d.channel.sa.be", "rans1d.channel.sst.be")  # steps 7 and 8
RANS_KEYS = frozenset(IDS) | frozenset(CHANNEL_KEYS)
SMOKE_BUDGET_S = 10.0  # KICKOFF D1 time budget, not a tolerance
SWEEP_KEY = 0  # tests/ad/test_taylor.py: white-noise direction from key(0) on the real view


def _decay():
    return tuple(e for e in registry.select(family="rans") if e.metadata.key.startswith("rans0d.decay."))


def test_rans_rows_are_the_expected_set():
    """Section 8: the family 'rans' rows are exactly the expected key set, each key once; decay rows in order."""
    rans = registry.keys(registry.select(family="rans"))
    assert frozenset(rans) == RANS_KEYS
    assert len(set(rans)) == len(rans)
    assert registry.keys(_decay()) == tuple(IDS)
    assert _decay() == DECAY_ROWS


@pytest.mark.parametrize(("key", "cls", "refs", "state0"), ROWS, ids=IDS)
def test_decay_row_metadata(key, cls, refs, state0):
    """Identity rule and section 4: rans/rans0d, orders (None, 4), claims, AD modes, float64, DOIs, no oracle."""
    entry = registry.get(key)
    m = entry.metadata
    assert m is cls.metadata
    assert (m.key, m.family, m.equations) == (key, "rans", "rans0d")
    assert (m.space_order, m.time_order) == (None, RK4.order)
    assert m.invariants == DECAY_CLAIMS
    assert m.invariants <= set(CATALOG)
    assert m.ad_modes == DECAY_AD
    assert m.dtypes_verified == frozenset({"float64"})
    assert m.references == refs
    assert m.gpl_oracles == ()
    assert entry.refine is None
    assert type(entry.factory()) is cls


@pytest.mark.parametrize(("key", "cls", "refs", "state0"), ROWS, ids=IDS)
def test_decay_smoke_case(key, cls, refs, state0):
    """Amendment 12 smoke case: state0, RK4, dt 0.1, 10 steps (T = 1), default coefficients, 0.5 sum s^2; < 10 s."""
    t0 = time.perf_counter()
    case = registry.get(key).smoke_case()
    final = run_case(case)
    value = case.objective(final)
    value.block_until_ready()
    elapsed = time.perf_counter() - t0
    print(f"{key}: smoke {elapsed:.2f} s")
    assert elapsed < SMOKE_BUDGET_S, f"{key}: {elapsed:.2f} s"
    model = case.model
    assert type(model) is cls
    assert isinstance(model, AbstractHomogeneousDecay)
    assert isinstance(case.stepper, RK4)
    assert (case.dt, case.n_steps) == (0.1, 10)
    assert case.state0.dtype == jnp.float64
    assert np.array_equal(np.asarray(case.state0), np.asarray(state0))
    assert type(case.params["coeffs"]) is type(model.closure.default_coefficients())
    assert float(case.objective(case.state0)) == 0.5 * (state0[0] ** 2 + state0[1] ** 2)
    assert bool(jnp.isfinite(value))
    assert value.shape == ()


@pytest.mark.parametrize("key", IDS)
def test_undeclared_mode_raises(key):
    """Section 6: vjp_implicit is not declared by the decay rows and require_ad_mode refuses it."""
    with pytest.raises(ValueError, match="not declared"):
        require_ad_mode(registry.get(key), "vjp_implicit")


def test_generated_case_count():
    """Section 7.2: the decay claims generate 6 CATALOG cases (3 rows x positivity, dt_independence)."""
    cases = invariant_cases(_decay())
    assert len(cases) == 6
    assert {inv for _, inv in cases} == DECAY_CLAIMS


@pytest.mark.parametrize("key", IDS)
def test_sweep_step_inside_positive_margin(key):
    """Risk R1: min over the smoke run of the positive parts exceeds max(H0_LADDER) max |d| (d from key(0))."""
    case = registry.get(key).smoke_case()
    model = case.model
    assert isinstance(model, AbstractHomogeneousDecay)
    s, mins = case.state0, [float(jnp.min(case.state0))]
    for _ in range(case.n_steps):
        s = run_case(case, state0=s, n_steps=1)
        mins.append(float(jnp.min(model.positive_parts(s))))
    mu = min(mins)
    d = jax.random.normal(jax.random.key(SWEEP_KEY), case.state0.shape, dtype=case.state0.dtype)
    step = max(H0_LADDER) * float(jnp.max(jnp.abs(d)))
    print(f"{key}: mu {mu:.6g} h0_max max|d| {step:.6g} margin {mu / step:.4g}")
    assert_positive([mu - step], scale=mu, label=f"{key}:sweep_margin")


@pytest.mark.parametrize("mode", ["vjp_implicit", "vjp_unrolled", "vjp_checkpointed"])
def test_sst_channel_reverse_modes_undeclared(mode):
    """Amendment 16 (human ruling): the SST channel row is jvp only; require_ad_mode refuses every reverse mode."""
    with pytest.raises(ValueError, match="not declared"):
        require_ad_mode(registry.get("rans1d.channel.sst.be"), mode)
