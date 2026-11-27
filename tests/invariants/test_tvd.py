"""TVD limiters and the TVD property of MUSCL plus SSPRK3 on linear advection (criterion P03-C03).

Each limiter ``phi(r)`` of ``cfdlab.fv.reconstruction.limiters`` lies in the second-order TVD region of
Sweby (1984): ``phi(r) = 0`` for ``r <= 0`` and ``max(0, min(r, 1)) <= phi(r) <= max(0, min(2r, 1),
min(r, 2))``, ``phi <= min(2r, 2)``, ``phi(1) = 1``. With it the forward-Euler MUSCL update of
``u_t + u_x = 0`` (upwind Rusanov flux ``F = u_L``) is incremental with ``C_{i-1/2} = nu (1 + (phi(r_i)/r_i -
phi(r_{i-1}))/2) in [0, 2 nu]``, so it is TVD for ``nu <= 1/2`` (Harten 1983 lemma); SSPRK3 is a convex
combination of forward Euler steps (SSP coefficient 1, Gottlieb, Shu and Tadmor 2001) and inherits it. The
periodic total variation is ``TV(u) = sum_i |u_{(i+1) mod n} - u_i|`` as in P02-C03 (tests/invariants/test_ssp.py).
The unlimited Fromm slope ``phi = (1 + r)/2`` leaves the region and the scheme is not TVD (negative controls).

The contract is docs/design/phase-03.md, section 10 P03-C03. Scoped exception to the ``registry.select``
parametrize rule ("Phase 03 scoped exceptions", docs/decisions/invariants.md): the file parametrizes over the
limiter classes and CFL numbers and builds its scheme from ``LinearAdvection(a = 1)``, ``MUSCL(limiter)`` and
``Rusanov``. No reference-registry key is used (every expected value is derived).

References
----------
- Sweby, P. K. (1984), High resolution schemes using flux limiters for hyperbolic conservation laws, SIAM
  Journal on Numerical Analysis 21, 995-1011. doi:10.1137/0721062
- Harten, A. (1983), High resolution schemes for hyperbolic conservation laws, Journal of Computational
  Physics 49, 357-393. doi:10.1016/0021-9991(83)90136-5
- Gottlieb, S., Shu, C.-W. and Tadmor, E. (2001), Strong stability-preserving high-order time discretization
  methods, SIAM Review 43, 89-112. doi:10.1137/S003614450036757X
"""

import functools
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from jaxtyping import Array, Float

from cfdlab.bc.ghost import GhostBC, Periodic
from cfdlab.core.interfaces import AbstractModel, AbstractObservable, SnapshotRecorder, SolverMetadata
from cfdlab.fv.laws import LinearAdvection
from cfdlab.fv.reconstruction.limiters import MC, AbstractLimiter, Minmod, Superbee, VanLeer
from cfdlab.fv.reconstruction.muscl import MUSCL
from cfdlab.fv.riemann.fluxes import Rusanov
from cfdlab.fv.semidiscrete import FiniteVolume1D
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.strategies import periodic_step_fields
from cfdlab.testing.tolerances import assert_roundoff, roundoff_atol
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.invariants

DTYPE = "float64"
NEGATIVE_CONTROL_FACTOR = 1000
LIMITERS: dict[str, AbstractLimiter] = {"minmod": Minmod(), "vanleer": VanLeer(), "superbee": Superbee(), "mc": MC()}
LIMITER_IDS = list(LIMITERS)
FIXED_R = (-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 1e6)
SWEBY_N_OPS = 4
SLOPE_N_OPS = 8
SSPRK3_STAGES = 3
WIND = 1.0
N_STEP_FIELD = 64
MAX_JUMPS = 4
STEP_FIELD_CFL = 0.5
STEP_FIELD_STEPS = 40
N_PULSES = 100
PULSE_STEPS = 100
PULSE_CFLS = (0.25, 0.5)
TV_PULSES = 3.0  # 1 + 1 + 0.5 + 0.5: the four jumps of the two pulses
FROMM_R = 10.0
FROMM_CFL = 0.25
# Smallest nonzero difference magnitude drawn for the slope test: XLA on CPU flushes subnormals (amendment 6).
MIN_DIFF = 1e-300


def _superbee(r: float) -> float:
    """Test-local upper boundary of the Sweby region, ``max(0, min(2r, 1), min(r, 2))``."""
    return max(0.0, min(2.0 * r, 1.0), min(r, 2.0))


class _Fromm(AbstractLimiter):
    """Test-local unlimited Fromm slope ``phi(r) = (1 + r)/2``, ``slope(a, b) = (a + b)/2`` (not TVD)."""

    def phi(self, r: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        return 0.5 * (1.0 + r)

    def slope(self, a: Float[Array, "*pts"], b: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        return 0.5 * (a + b)


class _StateObservable(AbstractObservable):
    """Test-local observable returning the state itself, so ``integrate`` stacks every step."""

    name: ClassVar[str] = "state"
    units: ClassVar[str] = "1"

    def __call__(self, s: Any, t: Any, params: Any) -> Any:
        return s


class _LocalMUSCLAdvection(AbstractModel[Any]):
    """Test-local MUSCL plus Rusanov model of ``u_t + u_x = 0`` over ``FiniteVolume1D`` (not a registry row)."""

    metadata: ClassVar[SolverMetadata] = SolverMetadata(
        key="local.advection1d.rusanov.muscl.ssprk3",
        family="fv",
        equations="advection1d",
        ad_modes=frozenset({"jvp"}),
        space_order=2,
        time_order=3,
        invariants=frozenset(),
        dtypes_verified=frozenset({"float64"}),
        references=(),
    )
    scheme: FiniteVolume1D

    def explicit_rhs(self, s: Any, t: Any, params: Any) -> Any:
        return self.scheme.rhs(s, t, params)

    def implicit_rhs(self, s: Any, t: Any, params: Any) -> Any:
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Any, params: Any) -> Any:
        return self.scheme.h / self.scheme.max_wave_speed(s)

    def conserved_totals(self, s: Any) -> Any:
        return self.scheme.totals(s)

    def ops_per_step(self) -> int:
        return self.scheme.ops_per_step()


def _model(limiter: AbstractLimiter, n: int) -> _LocalMUSCLAdvection:
    """Return ``LinearAdvection(1)``, ``MUSCL(limiter)``, ``Rusanov``, conservative variables, ``n`` periodic cells."""
    scheme = FiniteVolume1D(
        law=LinearAdvection(WIND),
        reconstruction=MUSCL(limiter),
        flux=Rusanov(),
        grid=UniformGrid(shape=(n,), lower=(0.0,), upper=(1.0,), halo=2),
        bc=GhostBC(rules=((Periodic(), Periodic()),), order=2),
        variables="conservative",
    )
    return _LocalMUSCLAdvection(scheme=scheme)


@functools.cache
def _runner(limiter_name: str, n: int, cfl: float, n_steps: int) -> Any:
    """Return a jitted ``u0 -> (u^0, ..., u^{n_steps})`` of SSPRK3 with ``dt = cfl h / a`` (one compile per key)."""
    limiter = _Fromm() if limiter_name == "fromm" else LIMITERS[limiter_name]
    model = _model(limiter, n)
    dt = cfl * model.scheme.h / WIND
    recorder = SnapshotRecorder((_StateObservable(),), every=1)

    @jax.jit
    def run(u0: jax.Array) -> jax.Array:
        _, (states,) = integrate(
            model,
            SSPRK3(),
            u0,
            t0=0.0,
            dt=dt,
            n_snapshots=n_steps,
            recorder=recorder,
            params={},
            checkpoint_inner=False,
        )
        return jnp.concatenate([u0[None], states], axis=0)

    return run


def _tv(u: np.ndarray) -> float:
    """Return the periodic total variation ``sum_i |u_{(i+1) mod n} - u_i|`` of a ``(n, 1)`` state."""
    v = u[:, 0]
    return float(np.sum(np.abs(np.roll(v, -1) - v)))


def _tv_increases(states: np.ndarray) -> list[tuple[float, float]]:
    """Return per step ``(TV(u^{k+1}) - TV(u^k), scale)`` with the summed magnitudes of both totals."""
    v = states[:, :, 0]
    tv = np.sum(np.abs(np.roll(v, -1, axis=1) - v), axis=1)
    mag = np.sum(np.abs(np.roll(v, -1, axis=1)) + np.abs(v), axis=1)
    return [(float(tv[k + 1] - tv[k]), float(mag[k + 1] + mag[k])) for k in range(v.shape[0] - 1)]


def _assert_tvd(states: np.ndarray, label: str) -> None:
    """Assert ``max(TV(u^{k+1}) - TV(u^k), 0)`` is round-off at every step (``n_ops = 4 x 3 + n``)."""
    assert np.all(np.isfinite(states)), f"{label}: non-finite state"
    n_ops = 4 * SSPRK3_STAGES + states.shape[1]
    for k, (increase, scale) in enumerate(_tv_increases(states)):
        assert_roundoff(max(increase, 0.0), scale=scale, n_ops=n_ops, dtype=DTYPE, label=f"{label} step {k + 1}")


def _two_pulses(n: int) -> jax.Array:
    """Return the P02-C03 two pulses ``1`` on ``(0.25, 0.5)``, ``0.5`` on ``(0.6, 0.8)``, 0 elsewhere, ``(n, 1)``."""
    x = (jnp.arange(n, dtype=jnp.float64) + 0.5) / n
    u = jnp.where((x > 0.25) & (x < 0.5), 1.0, jnp.where((x > 0.6) & (x < 0.8), 0.5, 0.0))
    return u[:, None]


def _check_sweby(limiter_name: str, r: float) -> None:
    """Assert the Sweby-region conditions of ``LIMITERS[limiter_name]`` at one ratio ``r``."""
    phi = float(LIMITERS[limiter_name].phi(jnp.asarray(r, jnp.float64)))
    if r <= 0.0:
        assert phi == 0.0, f"{limiter_name}: phi({r!r}) = {phi!r}, expected exactly 0 for r <= 0"
        return
    violations = {
        "phi <= min(2r, 2)": max(phi - min(2.0 * r, 2.0), 0.0),
        "phi >= 0": max(-phi, 0.0),
        "phi >= minmod": max(max(0.0, min(r, 1.0)) - phi, 0.0),
        "phi <= superbee": max(phi - _superbee(r), 0.0),
    }
    for name, v in violations.items():
        assert_roundoff(v, scale=2.0 + abs(r), n_ops=SWEBY_N_OPS, dtype=DTYPE, label=f"{limiter_name} {name}, r={r!r}")


@pytest.mark.parametrize("limiter_name", LIMITER_IDS)
@given(r=st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False))
@example(r=FIXED_R[0])
@example(r=FIXED_R[1])
@example(r=FIXED_R[2])
@example(r=FIXED_R[3])
@example(r=FIXED_R[4])
@example(r=FIXED_R[5])
@example(r=FIXED_R[6])
def test_limiter_in_sweby_region(limiter_name: str, r: float) -> None:
    """Sweby (1984) second-order TVD region: ``phi = 0`` for ``r <= 0``, minmod <= phi <= superbee, phi <= min(2r, 2).

    Law: a limiter in this region makes the MUSCL scheme TVD and second order (Sweby 1984, Harten 1983).
    For ``r <= 0`` exact zero; for ``r > 0`` each violation is ``assert_roundoff`` with ``scale = 2 + |r|``,
    ``n_ops = 4``; ``phi(1) = 1`` at round-off (``scale = 1``, ``n_ops = 4``). Hypothesis on
    ``r in [-1e6, 1e6]`` plus the fixed points ``-1, 0, 0.5, 1, 2, 3, 1e6``. No reference key.
    """
    _check_sweby(limiter_name, r)
    phi1 = float(LIMITERS[limiter_name].phi(jnp.asarray(1.0, jnp.float64)))
    assert_roundoff(phi1 - 1.0, scale=1.0, n_ops=SWEBY_N_OPS, dtype=DTYPE, label=f"{limiter_name} phi(1) = 1")


def _diffs() -> st.SearchStrategy[float]:
    """Differences in ``[-1e6, 1e6]`` that are 0 or at least ``MIN_DIFF`` in magnitude."""
    return st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False).filter(lambda x: x == 0.0 or abs(x) >= MIN_DIFF)


@pytest.mark.parametrize("limiter_name", LIMITER_IDS)
@given(a=_diffs().filter(lambda x: x != 0.0), b=_diffs())
def test_slope_matches_phi(limiter_name: str, a: float, b: float) -> None:
    """Equivalence of the slope and Sweby forms: ``slope(a, b) = phi(b/a) a`` (Sweby 1984).

    Law: with ``r = b/a`` the MUSCL slope of backward difference ``a`` and forward difference ``b`` is
    ``phi(r) a``. ``assert_roundoff`` with ``scale = |a| + |b|``, ``n_ops = 8``. Hypothesis on nonzero ``a``
    and ``b`` in ``[-1e6, 1e6]`` (magnitudes below 1e-300 excluded: XLA on CPU flushes subnormals). No
    reference key.
    """
    lim = LIMITERS[limiter_name]
    s = float(lim.slope(jnp.asarray(a, jnp.float64), jnp.asarray(b, jnp.float64)))
    via_phi = float(lim.phi(jnp.asarray(b / a, jnp.float64))) * a
    assert_roundoff(
        s - via_phi,
        scale=abs(a) + abs(b),
        n_ops=SLOPE_N_OPS,
        dtype=DTYPE,
        label=f"{limiter_name} slope, a={a!r}, b={b!r}",
    )


def test_unlimited_slope_leaves_sweby_region() -> None:
    """Negative control: the Fromm slope ``phi = (1 + r)/2`` violates ``phi <= min(2r, 2)`` (Sweby 1984).

    Law: at ``r = 10``, ``phi = 5.5`` and the violation ``5.5 - 2 = 3.5`` is at least
    ``NEGATIVE_CONTROL_FACTOR x roundoff_atol(4, 12, float64)`` (``scale = 2 + |r| = 12``), so the Sweby check
    above would fire on an unlimited slope. No reference key.
    """
    phi = float(_Fromm().phi(jnp.asarray(FROMM_R, jnp.float64)))
    violation = max(phi - min(2.0 * FROMM_R, 2.0), 0.0)
    threshold = NEGATIVE_CONTROL_FACTOR * roundoff_atol(SWEBY_N_OPS, 2.0 + abs(FROMM_R), DTYPE)
    assert violation >= threshold, f"Fromm violation {violation:.3e} below {threshold:.3e}"
    assert violation == 3.5, f"Fromm violation {violation!r}, expected 5.5 - 2 = 3.5"


@pytest.mark.parametrize("limiter_name", LIMITER_IDS)
@given(u0=periodic_step_fields(n=N_STEP_FIELD, max_steps=MAX_JUMPS))
def test_tvd_step_advection(limiter_name: str, u0: np.ndarray) -> None:
    """Harten (1983) lemma plus SSP (Gottlieb, Shu and Tadmor 2001): MUSCL(limiter) + SSPRK3 is TVD at ``nu = 1/2``.

    Law: with a Sweby limiter the forward-Euler MUSCL update of ``u_t + u_x = 0`` has incremental coefficients
    in ``[0, 2 nu]``, TVD for ``nu <= 1/2``; SSPRK3 (SSP coefficient 1) inherits it. ``n = 64`` periodic cells,
    initial data ``periodic_step_fields(64, 4)``, 40 steps at ``cfl = 0.5``; every step
    ``assert_roundoff(max(TV(u^{k+1}) - TV(u^k), 0), scale = sum_i (|u^{k+1}_{i+1}| + |u^{k+1}_i| + |u^k_{i+1}| +
    |u^k_i|), n_ops = 4 x 3 + n)``. No reference key.
    """
    run = _runner(limiter_name, N_STEP_FIELD, STEP_FIELD_CFL, STEP_FIELD_STEPS)
    states = np.asarray(run(jnp.asarray(u0, jnp.float64)))
    assert states.shape == (STEP_FIELD_STEPS + 1, N_STEP_FIELD, 1)
    _assert_tvd(states, f"{limiter_name} step field")


@pytest.mark.parametrize("cfl", PULSE_CFLS)
@pytest.mark.parametrize("limiter_name", LIMITER_IDS)
def test_tvd_two_pulses(limiter_name: str, cfl: float) -> None:
    """Harten (1983) lemma plus SSP: MUSCL(limiter) + SSPRK3 keeps the two-pulse TV non-increasing at ``nu <= 1/2``.

    Law: as above, on the P02-C03 two pulses (``n = 100``, ``TV(u0) = 3`` exactly), 100 steps at
    ``cfl in (0.25, 0.5)``, same per-step ``assert_roundoff``. No reference key.
    """
    u0 = _two_pulses(N_PULSES)
    states = np.asarray(_runner(limiter_name, N_PULSES, cfl, PULSE_STEPS)(u0))
    assert _tv(states[0]) == TV_PULSES, f"TV(u0) = {_tv(states[0])!r}, expected exactly 3"
    _assert_tvd(states, f"{limiter_name} two pulses, cfl={cfl}")


def test_unlimited_scheme_not_tvd() -> None:
    """Negative control: the unlimited Fromm scheme (``phi = (1 + r)/2``) is not TVD (Sweby 1984; Harten 1983).

    Law: outside the Sweby region the incremental coefficients can be negative, so TV grows near the
    pulse edges. Two pulses, ``cfl = 0.25``, 100 steps: the largest per-step increase is at least
    ``NEGATIVE_CONTROL_FACTOR`` times its round-off tolerance (``n_ops = 4 x 3 + n``). No reference key.
    """
    states = np.asarray(_runner("fromm", N_PULSES, FROMM_CFL, PULSE_STEPS)(_two_pulses(N_PULSES)))
    assert np.all(np.isfinite(states))
    increase, scale = max(_tv_increases(states), key=lambda pair: pair[0])
    tol = roundoff_atol(4 * SSPRK3_STAGES + N_PULSES, scale, DTYPE)
    assert increase >= NEGATIVE_CONTROL_FACTOR * tol, (
        f"Fromm largest TV increase {increase:.3e} below {NEGATIVE_CONTROL_FACTOR} x tolerance {tol:.3e}"
    )
