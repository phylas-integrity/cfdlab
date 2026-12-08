"""Positivity of density and pressure for the registered Euler rows (criterion P03-C07).

A scheme is positivity preserving when ``rho > 0`` and ``p > 0`` in every cell for all time, given positive
initial data (Einfeldt, Munz, Roe and Sjogreen 1991). Checked through ``CATALOG["positivity"]`` on Toro's test 2
(the 1-2-3 problem: two strong rarefactions leaving a near-vacuum centre) for the three rows that claim
``positivity``; the Roe row, which is not positivity preserving (Einfeldt et al. 1991), is the negative control
that shows the check can fail.

The contract is docs/design/phase-03.md, section 10 P03-C07 (gate ``-k euler1d``). The initial states are read
from the reference registry, ``KEY = "toro2009_table4_1"`` (amendment 11, step R record: no substitute key).
That key is UNVERIFIED; the tests that call ``reference()`` carry ``slow`` (docs/decisions/fv.md item vii) and
raise ``UnverifiedReference`` until it is VERIFIED.

References
----------
- Toro, E. F. (2009), Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., Springer, section 4.3.3.
  doi:10.1007/b79761
- Einfeldt, B., Munz, C. D., Roe, P. L. and Sjogreen, B. (1991), On Godunov-type methods near low densities,
  Journal of Computational Physics 92, 273-295. doi:10.1016/0021-9991(91)90211-3
"""

import dataclasses
import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.bc.ghost import Extrapolate, Periodic
from cfdlab.compressible.cases import SMOKE_GAMMA, SMOKE_GAS_CONSTANT, fixed_dt_case
from cfdlab.compressible.models import AbstractCompressibleModel, Euler2DHLLCMUSCLVanLeerZS
from cfdlab.compressible.problems import double_rarefaction_state, sedov_state, vortex_cell_averages
from cfdlab.compressible.semidiscrete import FiniteVolumeND
from cfdlab.core import interfaces
from cfdlab.core.interfaces import Case, SolverEntry
from cfdlab.fv.cases import riemann_case
from cfdlab.fv.models import FV1D_MODELS, AbstractFV1DModel
from cfdlab.testing import tolerances
from cfdlab.testing.invariants import CATALOG
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import ToleranceError
from cfdlab.time.explicit import ForwardEuler
from cfdlab.time.implicit import BackwardEuler
from cfdlab.time.integrate import integrate
from cfdlab.turbulence.rans.channel1d import (
    AbstractChannel1D,
    ChannelState,
    _newton,
    channel_params,
    default_guess,
    make_channel,
    newton_atol,
)
from cfdlab.turbulence.rans.decay import AbstractHomogeneousDecay

pytestmark = pytest.mark.invariants

KEY = "toro2009_table4_1"
TORO_TEST = 2
ENTRIES = registry.select(equations="euler1d", invariant="positivity")
IDS = [e.metadata.key for e in ENTRIES]
EXPECTED_KEYS = {
    "fv1d.euler.rusanov.pc.ssprk3",
    "fv1d.euler.hll.muscl_minmod.ssprk3",
    "fv1d.euler.hllc.muscl_superbee.ssprk3",
}
ROE_KEY = "fv1d.euler.roe_harten.muscl_vanleer.ssprk3"
CLASSES: dict[str, type[AbstractFV1DModel]] = {C.metadata.key: C for C in FV1D_MODELS}
X0 = 0.5
T_END = 0.15
CFL = 0.5
GAMMA = 1.4
MAX_STEPS_TO_FAILURE = 2


def _toro_test2_states() -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Return primitive ``(rho, u, p)`` left and right states of the test-2 row of ``KEY`` (section 13 schema)."""
    t = np.atleast_2d(reference(KEY).value)
    rows = t[t[:, 0] == TORO_TEST]
    assert rows.shape[0] == 1, f"{KEY}: expected exactly one row with test == {TORO_TEST}, got {rows.shape[0]}"
    row = rows[0]
    return row[1:4], row[4:7]


def _case(key: str, n: int) -> Case:
    left, right = _toro_test2_states()
    return riemann_case(
        CLASSES[key], jnp.asarray(left), jnp.asarray(right), n=n, x0=X0, t_end=T_END, cfl=CFL, gamma=GAMMA
    )


@pytest.mark.reference_blocked  # reads an UNVERIFIED reference key (BLOCKERS.md)
@pytest.mark.slow
@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_positivity_euler1d_toro_test2(entry: SolverEntry) -> None:
    """Positivity (Einfeldt et al. 1991) on Toro 2009 test 2, reference key ``toro2009_table4_1``, ``n = 100``.

    ``riemann_case(n = 100, x0 = 0.5, t_end = 0.15, cfl = 0.5, gamma = 1.4)``; ``CATALOG["positivity"]`` asserts
    the minimum of ``(rho, p)`` over cells is finite and ``> 0`` initially and after every step.
    """
    CATALOG["positivity"](entry, _case(entry.metadata.key, 100))


@pytest.mark.reference_blocked  # reads an UNVERIFIED reference key (BLOCKERS.md)
@pytest.mark.slow
@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_positivity_euler1d_toro_test2_n400(entry: SolverEntry) -> None:
    """Positivity (Einfeldt et al. 1991) on Toro 2009 test 2, reference key ``toro2009_table4_1``, ``n = 400``."""
    CATALOG["positivity"](entry, _case(entry.metadata.key, 400))


def _bad(model: AbstractFV1DModel, u: Any) -> bool:
    """Return True if ``u`` has a non-finite entry or a density or pressure ``<= 0``."""
    parts = np.asarray(model.positive_parts(u))
    return bool(not np.all(np.isfinite(np.asarray(u))) or not np.all(np.isfinite(parts)) or np.min(parts) <= 0.0)


@pytest.mark.reference_blocked  # reads an UNVERIFIED reference key (BLOCKERS.md)
@pytest.mark.slow
def test_roe_euler1d_loses_positivity_toro_test2() -> None:
    """Negative control (Einfeldt et al. 1991: Roe is not positivity preserving), key ``toro2009_table4_1``.

    The Roe row on Toro 2009 test 2 at ``n = 100``: (a) ``CATALOG["positivity"]`` raises ``ToleranceError``;
    (b) an eager step-by-step run reaches a state with a non-finite entry or ``rho <= 0`` or ``p <= 0`` within the
    first 2 steps, and that condition holds at the first such step.
    """
    entry = registry.get(ROE_KEY)
    assert "positivity" not in entry.metadata.invariants
    case = _case(ROE_KEY, 100)
    with pytest.raises(ToleranceError):
        CATALOG["positivity"](entry, case)
    model = case.model
    assert isinstance(model, AbstractFV1DModel)
    assert not _bad(model, case.state0), "initial state must be positive"
    u, ss = case.state0, case.stepper.init(model, case.state0, 0.0, case.dt, case.params)
    first_bad = None
    for k in range(1, MAX_STEPS_TO_FAILURE + 1):
        u, ss = case.stepper.step(model, u, ss, (k - 1) * case.dt, case.dt, case.params)
        if _bad(model, u):
            first_bad = k
            break
    assert first_bad is not None, f"{ROE_KEY}: rho, p stayed positive for {MAX_STEPS_TO_FAILURE} steps"


def test_positivity_rows_euler1d_are_the_expected_set() -> None:
    """Registry claim set (contract section 9): exactly the three PC/MUSCL Rusanov, HLL, HLLC rows claim positivity.

    A row cannot drop or gain the ``positivity`` claim silently; the Roe and WENO-Z Euler rows do not claim it.
    """
    assert set(IDS) == EXPECTED_KEYS
    assert len(IDS) == len(EXPECTED_KEYS)


# ---------------------------------------------------------------------------------------------------------------
# Phase 04, criterion P04-C08 (docs/design/phase-04.md section 12, gate ``-k compressible``). The row is selected by
# key, ``registry.get(ZS_KEY)``, never by the claimed invariant (section 14.4), and every test calls
# ``CATALOG["positivity"]`` directly. Configurations are problem definitions chosen by the contract, not reference
# values; no Toro table is read (section 1 decision 5). References: Zhang, X. and Shu, C.-W. (2010), On positivity-
# preserving high order discontinuous Galerkin schemes for compressible Euler equations on rectangular meshes, J.
# Comput. Phys. 229, 8918-8934, doi:10.1016/j.jcp.2010.08.016; Toro (2009), chapter 4, doi:10.1007/b79761; Taylor,
# G. I. (1950), The formation of a blast wave by a very intense explosion I, Proc. R. Soc. A 201, 159-174,
# doi:10.1098/rspa.1950.0049; Sedov, L. I. (1959), Similarity and Dimensional Methods in Mechanics (no DOI); Shu,
# C.-W. (1998), doi:10.1007/BFb0096355 (isentropic vortex).
# ---------------------------------------------------------------------------------------------------------------

ZS_KEY = "fv2d.compressible.euler.hllc.muscl_vanleer_zs.ssprk3"
C08_ENTRIES = (registry.get(ZS_KEY),)
C08_IDS = [e.metadata.key for e in C08_ENTRIES]
C08_CFL = 0.4
VACUUM_SPEED = 5.0
VACUUM_T_END = 0.15
VACUUM_CELLS = (100, 8)
SEDOV_SHAPE = (64, 64)
SEDOV_HALF_WIDTH = 1.5
SEDOV_ENERGY = 1.0
SEDOV_AMBIENT_P = 1e-10
SEDOV_T_END = 0.5
VORTEX_N = 64
VORTEX_LENGTH = 10.0
VORTEX_T_END = 2.0
VORTEX_N_GAUSS = 4


class _UnlimitedZSModel(AbstractCompressibleModel):
    """Test-local row: the ``ZS_KEY`` scheme with ``positivity = None`` (the negative control of P04-C08).

    Final; not registered (module outside ``cfdlab``). ``components`` is the ``ZS_KEY`` row's with ``positivity``
    off, so ``__check_init__`` accepts a scheme without the limiter; the metadata drops the ``positivity`` claim.
    """

    metadata = dataclasses.replace(
        Euler2DHLLCMUSCLVanLeerZS.metadata,
        key=ZS_KEY + ".unlimited_test_local",
        invariants=Euler2DHLLCMUSCLVanLeerZS.metadata.invariants - {"positivity"},
    )
    components = dataclasses.replace(Euler2DHLLCMUSCLVanLeerZS.components, positivity=False)
    scheme: FiniteVolumeND


class _Activity(interfaces.AbstractObservable):
    """Test-local observable: ``scheme.positivity_activity(s, t, params)``, the active ``(cell, axis)`` count."""

    name = "positivity_activity"
    units = "1"
    scheme: FiniteVolumeND

    def __call__(self, s: Any, t: Any, params: Any) -> Any:
        return self.scheme.positivity_activity(s, t, params)


class _MinParts(interfaces.AbstractObservable):
    """Test-local observable: ``min`` over cells of ``(rho, p)`` (``positive_parts``), for the logged minimum."""

    name = "min_positive_parts"
    units = "1"
    scheme: FiniteVolumeND

    def __call__(self, s: Any, t: Any, params: Any) -> Any:
        return jnp.min(self.scheme.law.positive_parts(s))


def _unlimited(model: AbstractCompressibleModel) -> AbstractCompressibleModel:
    """Return the same scheme with ``positivity = None`` (``eqx.tree_at``), wrapped in ``_UnlimitedZSModel``."""
    scheme = eqx.tree_at(lambda s: s.positivity, model.scheme, None)
    return _UnlimitedZSModel(scheme=scheme)


def _with_model(case: Case, model: AbstractCompressibleModel) -> Case:
    """Return ``case`` with ``model`` swapped in (same state, stepper, ``dt``, steps, params; objective unused)."""
    return dataclasses.replace(case, model=model)


def _vacuum_case(entry: SolverEntry, axis: int) -> Case:
    """Double rarefaction along ``axis`` on ``[0, 1]^2``: 100 cells along ``axis``, 8 across, ``Extrapolate``."""
    shape = VACUUM_CELLS if axis == 0 else VACUUM_CELLS[::-1]
    model = entry.factory(
        shape=shape,
        lower=(0.0, 0.0),
        upper=(1.0, 1.0),
        rules=((Extrapolate(), Extrapolate()), (Extrapolate(), Extrapolate())),
        gamma=SMOKE_GAMMA,
        gas_constant=SMOKE_GAS_CONSTANT,
    )
    assert isinstance(model, AbstractCompressibleModel)
    u0 = double_rarefaction_state(
        model.scheme.law.eos, model.scheme.grid, axis=axis, speed=VACUUM_SPEED, rho=1.0, p=1.0
    )
    return fixed_dt_case(model, u0, t_end=VACUUM_T_END, cfl=C08_CFL)


def _activity_series(case: Case) -> tuple[np.ndarray[Any, Any], float]:
    """Return ``positivity_activity`` at the start of every step and at the end (``n_steps + 1`` integers).

    Also returns the minimum of ``(rho, p)`` over cells, the initial state and every step (logged, not asserted).
    """
    model = case.model
    assert isinstance(model, AbstractCompressibleModel)
    obs = (_Activity(scheme=model.scheme), _MinParts(scheme=model.scheme))
    run = eqx.filter_jit(
        lambda u: integrate(
            model,
            case.stepper,
            u,
            t0=0.0,
            dt=case.dt,
            n_snapshots=case.n_steps,
            recorder=interfaces.SnapshotRecorder(obs, every=1),
            params=case.params,
            checkpoint_inner=False,
        )
    )
    _, (series, mins) = run(case.state0)
    a0 = np.asarray(obs[0](case.state0, 0.0, case.params))
    m0 = float(np.asarray(obs[1](case.state0, 0.0, case.params)))
    return np.concatenate([a0[None], np.asarray(series)]).astype(int), min(m0, float(np.min(np.asarray(mins))))


def _final_state(case: Case) -> np.ndarray[Any, Any]:
    """Return the state after ``case.n_steps`` steps (one compiled ``integrate``, no snapshots kept)."""
    model = case.model
    run = eqx.filter_jit(
        lambda u: integrate(
            model,
            case.stepper,
            u,
            t0=0.0,
            dt=case.dt,
            n_snapshots=1,
            recorder=interfaces.SnapshotRecorder((), case.n_steps),
            params=case.params,
            checkpoint_inner=False,
        )[0]
    )
    return np.asarray(run(case.state0))


def _bad_compressible(model: AbstractCompressibleModel, u: Any) -> bool:
    """Return True if ``u`` has a non-finite entry or a density or pressure ``<= 0``."""
    parts = np.asarray(model.positive_parts(u))
    return bool(not np.all(np.isfinite(np.asarray(u))) or not np.all(np.isfinite(parts)) or np.min(parts) <= 0.0)


def test_positivity_rows_compressible_are_the_expected_set() -> None:
    """Selection of P04-C08 (contract section 12): the parametrization is exactly ``{ZS_KEY}``, selected by key.

    Pins the key set of this file's compressible parametrization, not the claim set, so the criterion cannot run
    empty if section 14.4 drops the ``positivity`` claim; ``ZS_KEY`` reconstructs conservative variables.
    """
    assert set(C08_IDS) == {ZS_KEY}
    assert len(C08_IDS) == 1
    assert Euler2DHLLCMUSCLVanLeerZS.components.positivity
    assert Euler2DHLLCMUSCLVanLeerZS.components.variables == "conservative"


@pytest.mark.slow  # measured 180-287 s under load (amendment 13: re-timed idle before the gate)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("entry", C08_ENTRIES, ids=C08_IDS)
def test_positivity_compressible_near_vacuum(entry: SolverEntry, axis: int) -> None:
    """Positivity (Zhang and Shu 2010) on a near-vacuum double rarefaction along ``axis`` (Toro 2009, chapter 4).

    ``[0, 1]^2``, 100 cells along ``axis``, 8 across, ``Extrapolate`` sides, ``rho = p = 1``, ``v_axis = -5`` for
    ``x_axis < 1/2`` and ``+5`` otherwise, ``t_end = 0.15``, ``cfl = 0.4`` (``fixed_dt_case``). The no-vacuum
    condition ``2 |v| = 10 < 2 (c_L + c_R) / (gamma - 1) = 11.83`` (pressure positivity condition, Toro 2009,
    chapter 4) is computed and asserted, so the exact star state is positive but small. ``CATALOG["positivity"]``
    asserts ``min (rho, p) > 0`` at every step (``scale = max |positive_parts(state0)| = 1``); the recorded
    ``positivity_activity`` must be positive at some step (the limiter is exercised). No reference key.
    """
    gamma = SMOKE_GAMMA
    c = math.sqrt(gamma * 1.0 / 1.0)
    bound = 2.0 * (c + c) / (gamma - 1.0)
    assert bound > 2.0 * VACUUM_SPEED, f"vacuum would form: 2|v| = {2.0 * VACUUM_SPEED} >= {bound}"
    case = _vacuum_case(entry, axis)
    CATALOG["positivity"](entry, case)
    activity, min_parts = _activity_series(case)
    assert activity.shape == (case.n_steps + 1,)
    n_active = int(np.count_nonzero(activity))
    print(
        f"{entry.metadata.key} near-vacuum axis={axis}: bound {bound:.4f}, steps {case.n_steps}, "
        f"min(rho, p) {min_parts:.4e}, active steps {n_active}, max pairs {int(activity.max())}"
    )
    assert n_active > 0, f"{entry.metadata.key}: limiter never active on the near-vacuum case (axis {axis})"


@pytest.mark.slow  # measured 160 s under load (amendment 13: re-timed idle before the gate)
@pytest.mark.parametrize("entry", C08_ENTRIES, ids=C08_IDS)
def test_positivity_compressible_sedov(entry: SolverEntry) -> None:
    """Positivity (Zhang and Shu 2010) on the Sedov-Taylor point blast (Taylor 1950; Sedov 1959, no DOI).

    ``[-1.5, 1.5]^2``, ``(64, 64)`` cells, ``Extrapolate`` sides, ``rho = 1``, ``v = 0``, ambient ``p = 1e-10``
    (above the ``eps = 1e-13`` floor of section 7), ``E_0 = 1`` in the four centre cells, ``t_end = 0.5``,
    ``cfl = 0.4``: ``CATALOG["positivity"]`` passes. Limiter activity is logged, not asserted (open question Q10):
    on this configuration the limited row stays positive, but not because of the limiter (prototype activity 0 at
    every step; the unlimited scheme stays positive too). The near-vacuum cases are what show the limiter is needed
    (activity asserted there; the unlimited scheme is non-finite after step 1). No reference key.
    """
    w = SEDOV_HALF_WIDTH
    model = entry.factory(
        shape=SEDOV_SHAPE,
        lower=(-w, -w),
        upper=(w, w),
        rules=((Extrapolate(), Extrapolate()), (Extrapolate(), Extrapolate())),
        gamma=SMOKE_GAMMA,
        gas_constant=SMOKE_GAS_CONSTANT,
    )
    assert isinstance(model, AbstractCompressibleModel)
    u0 = sedov_state(model.scheme.law.eos, model.scheme.grid, energy=SEDOV_ENERGY, ambient_pressure=SEDOV_AMBIENT_P)
    case = fixed_dt_case(model, u0, t_end=SEDOV_T_END, cfl=C08_CFL)
    CATALOG["positivity"](entry, case)
    activity, min_parts = _activity_series(case)
    print(
        f"{entry.metadata.key} sedov: steps {case.n_steps}, min(rho, p) {min_parts:.4e}, "
        f"active steps {int(np.count_nonzero(activity))}, max pairs {int(activity.max())}"
    )


@pytest.mark.slow  # measured 127 s under load (amendment 13: re-timed idle before the gate)
def test_unlimited_scheme_loses_positivity_compressible() -> None:
    """Negative control (Zhang and Shu 2010): conservative MUSCL van Leer with HLLC and no limiter loses positivity.

    The ``ZS_KEY`` scheme with ``positivity = None`` (``eqx.tree_at``, test-local ``_UnlimitedZSModel``) on the
    near-vacuum case ``axis = 0``: (a) ``CATALOG["positivity"]`` raises ``ToleranceError``; (b) an eager step-by-step
    run reaches a non-finite entry or ``rho <= 0`` or ``p <= 0`` within the first ``MAX_STEPS_TO_FAILURE = 2``
    steps. Logged for context: the primitive-variable row stays positive on this case (prototype 1.72e-3).
    """
    entry = registry.get(ZS_KEY)
    limited = _vacuum_case(entry, 0)
    assert isinstance(limited.model, AbstractCompressibleModel)
    model = _unlimited(limited.model)
    assert model.scheme.positivity is None
    case = _with_model(limited, model)
    with pytest.raises(ToleranceError):
        CATALOG["positivity"](entry, case)
    assert not _bad_compressible(model, case.state0), "initial state must be positive"
    u, ss = case.state0, case.stepper.init(model, case.state0, 0.0, case.dt, case.params)
    first_bad = None
    for k in range(1, MAX_STEPS_TO_FAILURE + 1):
        u, ss = case.stepper.step(model, u, ss, (k - 1) * case.dt, case.dt, case.params)
        if _bad_compressible(model, u):
            first_bad = k
            break
    assert first_bad is not None, f"unlimited {ZS_KEY}: rho, p stayed positive for {MAX_STEPS_TO_FAILURE} steps"
    prim_key = "fv2d.compressible.euler.hllc.muscl_vanleer.ssprk3"
    prim = _vacuum_case(registry.get(prim_key), 0)
    _, prim_min = _activity_series(prim)
    print(f"unlimited {ZS_KEY}: first bad step {first_bad}; {prim_key} near-vacuum min(rho, p) {prim_min:.4e}")


def _vortex_case(entry: SolverEntry) -> Case:
    """Build the P04-C02 isentropic vortex on the periodic ``[0, 10]^2``, ``N = 64``, ``T = 2``, ``cfl = 0.4``."""
    n = VORTEX_N
    model = entry.factory(
        shape=(n, n),
        lower=(0.0, 0.0),
        upper=(VORTEX_LENGTH, VORTEX_LENGTH),
        rules=((Periodic(), Periodic()), (Periodic(), Periodic())),
        gamma=SMOKE_GAMMA,
        gas_constant=SMOKE_GAS_CONSTANT,
    )
    assert isinstance(model, AbstractCompressibleModel)
    u0 = vortex_cell_averages(model.scheme.law.eos, model.scheme.grid, 0.0, n_gauss=VORTEX_N_GAUSS)
    return fixed_dt_case(model, u0, t_end=VORTEX_T_END, cfl=C08_CFL)


def _assert_inactive_and_equal(entry: SolverEntry, case: Case, tag: str) -> None:
    """Assert zero activity at every step and limited == unlimited final state at round-off."""
    model = case.model
    assert isinstance(model, AbstractCompressibleModel)
    activity, _ = _activity_series(case)
    assert activity.shape == (case.n_steps + 1,)
    assert int(np.count_nonzero(activity)) == 0, f"{entry.metadata.key} {tag}: limiter active, {activity.max()}"
    limited = _final_state(case)
    unlimited = _final_state(_with_model(case, _unlimited(model)))
    assert np.all(np.isfinite(limited)), f"{entry.metadata.key} {tag}: non-finite state"
    diff = float(np.max(np.abs(limited - unlimited)))
    print(f"{entry.metadata.key} {tag}: steps {case.n_steps}, max |limited - unlimited| {diff:.3e}")
    tolerances.assert_array_roundoff(
        limited,
        unlimited,
        n_ops=case.n_steps * model.ops_per_step(),
        dtype="float64",
        label=f"{entry.metadata.key}:{tag} limited vs unlimited",
    )


@pytest.mark.slow  # measured 237 s under load (amendment 13: re-timed idle before the gate)
@pytest.mark.parametrize("entry", C08_ENTRIES, ids=C08_IDS)
def test_limiter_inactive_on_smooth_flow_compressible(entry: SolverEntry) -> None:
    """The Zhang-Shu limiter is inactive on smooth admissible flow (Zhang and Shu 2010, section 3).

    The P04-C02 isentropic vortex (Shu 1998) at ``N = 64``, ``T = 2``: ``positivity_activity == 0`` at every step
    (recorder observable), and the final state equals the run with ``positivity = None`` at round-off
    (``assert_array_roundoff``, ``n_ops = n_steps x ops_per_step``; not bitwise, because the two programs are
    compiled separately, section 15 finding 11). Also on the row's one-step smoke case. No reference key.
    """
    _assert_inactive_and_equal(entry, entry.smoke_case(), "smoke")
    _assert_inactive_and_equal(entry, _vortex_case(entry), "vortex N=64")


# ---------------------------------------------------------------------------------------------------------------
# Phase 10, criterion P10-C02 (docs/design/phase-10.md section 8, gate ``-k rans``). Every id below contains
# ``rans``; the rows are selected by key and ``CATALOG["positivity"]`` runs on each smoke case whatever section 7.3
# decides. The ``nu_t >= 0`` part of the criterion (amendment A4) is recorded here with a test-local observable:
# channel walls exactly 0, interior ``nu_t > 0``; decay ``nu_t = C_mu k^2 / eps`` or ``k / omega`` > 0. The SST row
# claims positivity only (amendment 16); the SA and SST rows are jvp only (amendments 13 and 16), which does not
# affect these forward checks. References: Spalart, P. R. and Allmaras, S. R. (1992), AIAA paper 92-0439,
# doi:10.2514/6.1992-439; Menter, F. R. (1994), AIAA J. 32, 1598-1605, doi:10.2514/3.12149; Launder, B. E. and
# Spalding, D. B. (1974), doi:10.1016/0045-7825(74)90029-2; Wilcox, D. C. (2008), doi:10.2514/1.36541; Kelley, C. T.
# and Keyes, D. E. (1998), doi:10.1137/S0036142996304796 (pseudo-transient continuation).
# ---------------------------------------------------------------------------------------------------------------

RANS_DECAY_KEYS = ("rans0d.decay.keps.rk4", "rans0d.decay.sst.rk4", "rans0d.decay.komega2006.rk4")
RANS_CHANNEL_KEYS = ("rans1d.channel.sa.be", "rans1d.channel.sst.be")
RANS_KEYS = RANS_DECAY_KEYS + RANS_CHANNEL_KEYS
RANS_ENTRIES = tuple(registry.get(k) for k in RANS_KEYS)
# Channel smoke cases measured 26 s (SA) and 33 s (SST) on the loaded laptop: slow by measurement.
RANS_SMOKE_PARAMS = [
    pytest.param(e, id=e.metadata.key, marks=(pytest.mark.slow,) if e.metadata.key in RANS_CHANNEL_KEYS else ())
    for e in RANS_ENTRIES
]
RANS_TRANSIENT_RE = 180.0
RANS_TRANSIENT_N = 65
RANS_TRANSIENT_BETA = 3.0
RANS_NEG_DT_FACTOR = 4.0
RANS_NEG_MAX_STEPS = 4


class _RansChannelNuT(interfaces.AbstractObservable):
    """Test-local observable: ``eddy_viscosity`` of a channel model at all ``n + 1`` nodes (walls included)."""

    name = "rans_channel_nu_t"
    units = "1"
    model: AbstractChannel1D

    def __call__(self, s: Any, t: Any, params: Any) -> Any:
        return self.model.eddy_viscosity(s, params)


class _RansDecayNuT(interfaces.AbstractObservable):
    """Test-local observable: the closure's ``nu_t`` of a decay state, ``S^2 = 0`` and ``d = inf`` (homogeneous).

    k-epsilon gives ``C_mu k^2 / eps``; SST (``a_1 k / max(a_1 omega, S F2)`` with ``S = 0``) and Wilcox 2006
    (``k / omega_hat``, ``omega_hat = omega`` at ``S = 0``) give ``k / omega``.
    """

    name = "rans_decay_nu_t"
    units = "1"
    model: AbstractHomogeneousDecay

    def __call__(self, s: Any, t: Any, params: Any) -> Any:
        q = s[:, None]
        zero = jnp.zeros((1,), s.dtype)
        far = jnp.full((1,), jnp.inf, s.dtype)
        return self.model.closure.eddy_viscosity(q, zero, far, jnp.zeros((), s.dtype), params["coeffs"])[0]


def _rans_series(case: Case, obs: tuple[interfaces.AbstractObservable, ...]) -> list[np.ndarray[Any, Any]]:
    """Return each observable at the initial state and after every step of ``case`` (leading axis ``n_steps + 1``)."""
    run = eqx.filter_jit(
        lambda u: integrate(
            case.model,
            case.stepper,
            u,
            t0=0.0,
            dt=case.dt,
            n_snapshots=case.n_steps,
            recorder=interfaces.SnapshotRecorder(obs, every=1),
            params=case.params,
            checkpoint_inner=False,
        )
    )
    _, series = run(case.state0)
    out: list[np.ndarray[Any, Any]] = []
    for o, ys in zip(obs, series, strict=True):
        first = np.asarray(o(case.state0, 0.0, case.params), float)
        out.append(np.concatenate([first[None], np.asarray(ys, float)]))
    return out


class _RansMinParts(interfaces.AbstractObservable):
    """Test-local observable: ``min`` of ``positive_parts`` (``k``, ``eps`` / ``omega``, ``nu~``), for the log."""

    name = "rans_min_positive_parts"
    units = "1"
    model: Any

    def __call__(self, s: Any, t: Any, params: Any) -> Any:
        return jnp.min(self.model.positive_parts(s))


@pytest.mark.parametrize("entry", RANS_SMOKE_PARAMS)
def test_positivity_rans_smoke(entry: SolverEntry) -> None:
    """Realizability of RANS closures (``k, eps, omega, nu~ > 0`` and ``nu_t >= 0``) on the row's smoke case.

    ``CATALOG["positivity"](entry, entry.smoke_case())`` (``min`` of the positive parts finite and ``> 0`` at
    every step, ``assert_positive``). Then one recorded rerun: channel rows assert ``eddy_viscosity`` at both wall
    nodes ``== 0`` exactly at every step and ``assert_positive`` on the interior values (``scale = max nu_t``);
    decay rows assert ``nu_t = C_mu k^2 / eps`` (k-epsilon) or ``k / omega`` (k-omega closures) ``> 0`` the same
    way (contract amendment A4). Spalart and Allmaras 1992; Menter 1994; Launder and Spalding 1974; Wilcox 2008.
    """
    key = entry.metadata.key
    case = entry.smoke_case()
    CATALOG["positivity"](entry, case)
    model = case.model
    if isinstance(model, AbstractChannel1D):
        mins, nut = _rans_series(case, (_RansMinParts(model=model), _RansChannelNuT(model=model)))
        assert nut.shape == (case.n_steps + 1, model.grid.n + 1)
        np.testing.assert_array_equal(nut[:, 0], np.zeros(case.n_steps + 1))
        np.testing.assert_array_equal(nut[:, -1], np.zeros(case.n_steps + 1))
        interior = nut[:, 1:-1]
    else:
        assert isinstance(model, AbstractHomogeneousDecay)
        mins, nut = _rans_series(case, (_RansMinParts(model=model), _RansDecayNuT(model=model)))
        assert nut.shape == (case.n_steps + 1,)
        interior = nut
    print(
        f"{key} smoke: steps {case.n_steps}, min positive part {float(np.min(mins)):.4e}, "
        f"min nu_t {float(np.min(interior)):.4e}, max nu_t {float(np.max(interior)):.4e}"
    )
    tolerances.assert_positive(mins, scale=float(np.max(np.abs(mins))), label=f"{key}:rans_min_positive_parts")
    tolerances.assert_positive(interior, scale=float(np.max(np.abs(interior))), label=f"{key}:rans_nu_t")


def _rans_ladder_record(model: AbstractChannel1D, params: Any) -> tuple[np.ndarray[Any, Any], ...]:
    """Run the ``solve_channel`` pseudo-time ladder step by step from ``default_guess``, recording every step.

    Same stepper as ``solve_channel``: ``BackwardEuler`` with the section 3.4 Newton (zero relative tolerance,
    absolute tolerance ``newton_atol`` at the guess, 8 steps, ``DenseLU``) over ``model.pseudo_dts``. Returns, with
    the guess first, the minimum of the positive parts, the two wall ``nu_t`` values and the interior minimum of
    ``nu_t``.
    """
    s0 = default_guess(model, params)
    stepper = BackwardEuler(_newton(newton_atol(model, s0, params)))
    dts = jnp.asarray(model.pseudo_dts, s0.U.dtype)

    def probe(s: ChannelState) -> tuple[Any, ...]:
        nut = model.eddy_viscosity(s, params)
        return jnp.min(model.positive_parts(s)), nut[0], nut[-1], jnp.min(nut[1:-1])

    def body(s: ChannelState, dt: Any) -> tuple[ChannelState, tuple[Any, ...]]:
        s1 = stepper.step(model, s, None, 0.0, dt, params)[0]
        return s1, probe(s1)

    _, series = eqx.filter_jit(lambda s: jax.lax.scan(body, s, dts))(s0)
    first = probe(s0)
    return tuple(
        np.concatenate([np.asarray(f, float)[None], np.asarray(y, float)]) for f, y in zip(first, series, strict=True)
    )


@pytest.mark.slow  # measured 20 s (sa) and 25 s (sst) on the loaded laptop
@pytest.mark.parametrize("kind", ["sa", "sst"])
def test_positivity_rans_channel_transient(kind: str) -> None:
    """Realizability along pseudo-transient continuation (Kelley and Keyes 1998) of the SA and SST channels.

    ``make_channel(kind, n = 65, beta = 3)`` at ``Re_tau = 180``: the full ``solve_channel`` ladder (``PSEUDO_DTS``
    for SA, ``SST_PSEUDO_DTS`` for SST, amendment 14) is run step by step; at the guess and after every pseudo step
    the minimum of the positive parts (``nu~``; ``k``, ``omega``) is finite and ``> 0`` (``assert_positive``,
    scale its maximum), ``nu_t`` at both walls is exactly 0 and the interior minimum of ``nu_t`` is ``> 0``.
    Spalart and Allmaras 1992; Menter 1994.
    """
    model = make_channel(kind, RANS_TRANSIENT_N, RANS_TRANSIENT_BETA)
    params = channel_params(model, RANS_TRANSIENT_RE)
    mins, wall0, wall1, nut_min = _rans_ladder_record(model, params)
    n_rec = len(model.pseudo_dts) + 1
    assert mins.shape == (n_rec,)
    print(
        f"rans {kind} ladder Re_tau {RANS_TRANSIENT_RE} n {RANS_TRANSIENT_N}: steps {n_rec - 1}, "
        f"min positive part {float(np.min(mins)):.4e} (final {float(mins[-1]):.4e}), "
        f"min interior nu_t {float(np.min(nut_min)):.4e}"
    )
    np.testing.assert_array_equal(wall0, np.zeros(n_rec))
    np.testing.assert_array_equal(wall1, np.zeros(n_rec))
    tolerances.assert_positive(mins, scale=float(np.max(np.abs(mins))), label=f"rans_{kind}_ladder_positive_parts")
    tolerances.assert_positive(nut_min, scale=float(np.max(np.abs(nut_min))), label=f"rans_{kind}_ladder_nu_t")


def _rans_bad(model: AbstractChannel1D, s: ChannelState) -> bool:
    """Return True if ``s`` has a non-finite entry or a positive part ``<= 0``."""
    parts = np.asarray(model.positive_parts(s), float)
    finite = np.all(np.isfinite(np.asarray(s.U))) and np.all(np.isfinite(parts))
    return bool(not finite or np.min(parts) <= 0.0)


@pytest.mark.slow  # measured 13.6 s on the loaded laptop
def test_rans_negative_control_loses_positivity() -> None:
    """Negative control: forward Euler beyond the explicit diffusion limit loses ``nu~ > 0`` (SA channel).

    The ``rans1d.channel.sa.be`` smoke model and state (``n = 33``, ``beta = 3``, ``Re_tau = 180``, default guess)
    with ``ForwardEuler`` at ``dt = 4 dt_D``, ``dt_D = min_i (y_{i+1} - y_i)^2 / (2 max(nu + nu~))`` from the state
    (the explicit diffusion limit, von Neumann), 4 steps: (a) ``CATALOG["positivity"]`` raises ``ToleranceError``;
    (b) an eager step-by-step run reaches a non-finite entry or ``nu~ <= 0`` within the 4 steps. Pre-registered: if
    it does not, the check would be vacuous on this data and the step stops.
    """
    entry = registry.get("rans1d.channel.sa.be")
    smoke = entry.smoke_case()
    model = smoke.model
    assert isinstance(model, AbstractChannel1D)
    s0 = smoke.state0
    assert not _rans_bad(model, s0), "initial state must be positive"
    nu = float(smoke.params["nu"])
    dy = np.diff(np.asarray(model.grid.y, float))
    dt_d = float(np.min(dy * dy)) / (2.0 * (nu + float(np.max(np.asarray(s0.q)))))
    dt = RANS_NEG_DT_FACTOR * dt_d
    case = dataclasses.replace(smoke, stepper=ForwardEuler(), dt=dt, n_steps=RANS_NEG_MAX_STEPS)
    with pytest.raises(ToleranceError):
        CATALOG["positivity"](entry, case)
    s, ss = s0, case.stepper.init(model, s0, 0.0, dt, case.params)
    first_bad = None
    for k in range(1, RANS_NEG_MAX_STEPS + 1):
        s, ss = case.stepper.step(model, s, ss, (k - 1) * dt, dt, case.params)
        if _rans_bad(model, s):
            first_bad = k
            break
    print(f"rans negative control: dt_D {dt_d:.4e}, dt {dt:.4e}, first bad step {first_bad}")
    assert first_bad is not None, f"SA forward Euler at {RANS_NEG_DT_FACTOR} dt_D stayed positive for 4 steps"


def test_positivity_rows_rans_are_the_expected_set() -> None:
    """Registry claim set (contract sections 4 and 8): the five ``rans`` rows that claim positivity, by key.

    The three decay rows and the SA and SST channel rows claim ``positivity``; the laminar channel row does not
    (it has no turbulence variable). The parametrization of this file is the same key set.
    """
    claimed = {e.metadata.key for e in registry.select(family="rans", invariant="positivity")}
    assert claimed == set(RANS_KEYS)
    assert {e.metadata.key for e in RANS_ENTRIES} == set(RANS_KEYS)
    assert len(RANS_ENTRIES) == len(RANS_KEYS) == 5
    assert "positivity" not in registry.get("rans1d.channel.laminar.be").metadata.invariants
