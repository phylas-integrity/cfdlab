"""Shock position and speed of the registered Burgers rows (criterion P03-C09).

Riemann data ``u_L = 1``, ``u_R = 0`` at ``x0 = 0.25`` on ``[0, 1]`` with ``Extrapolate`` sides form a single
shock moving at the Rankine-Hugoniot speed ``s = (f(u_L) - f(u_R)) / (u_L - u_R) = 1/2``, ``f(u) = u^2/2``,
computed here from the law's flux (derived, no registry key). A conservative scheme with consistent boundary
fluxes ``F(u, u) = f(u)`` moves the mass centroid at ``s`` exactly (Lax and Wendroff 1960); its discrete
travelling wave moves at ``s`` and its profile is offset by ``O(h)`` (Jennings 1974). A non-conservative upwind
scheme keeps the shock at rest (Hou and LeFloch 1994), the negative control.

The contract is docs/design/phase-03.md, section 10 P03-C09, with its C09 tolerances (speed fit ``scale = 4``,
``n_ops = n_steps``; N = 200 excluded from the speed test as implementation-sensitive). ``t_end = 1``,
``dt = 0.4 h``, levels N = 200, 400, 800, 1600 with ``n_steps = 2.5 N`` and 20 snapshots.

References
----------
- Lax, P. and Wendroff, B. (1960), Systems of conservation laws, Communications on Pure and Applied Mathematics
  13, 217-237. doi:10.1002/cpa.3160130205
- Jennings, G. (1974), Discrete shocks, Communications on Pure and Applied Mathematics 27, 25-37.
  doi:10.1002/cpa.3160270103
- Hou, T. Y. and LeFloch, P. G. (1994), Why nonconservative schemes converge to wrong solutions: error analysis,
  Mathematics of Computation 62, 497-530. doi:10.1090/S0025-5718-1994-1201068-0
"""

import functools
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.core.interfaces import AbstractModel, AbstractObservable, SnapshotRecorder, SolverEntry, SolverMetadata
from cfdlab.fv.laws import Burgers
from cfdlab.fv.models import AbstractFV1DModel
from cfdlab.testing.tolerances import assert_convergence_order, assert_roundoff, roundoff_atol
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.verification

# family "fv": the contract's select(equations = "burgers1d") also returns the Phase 06 row spectral.burgers1d
ENTRIES = registry.select(family="fv", equations="burgers1d")
IDS = [e.metadata.key for e in ENTRIES]
U_L, U_R = 1.0, 0.0
X0 = 0.25
T_END = 1.0
LENGTH = 1.0
DT_OVER_H = 0.4
N_SNAPSHOTS = 20
LEVELS = (200, 400, 800, 1600)
SPEED_LEVELS = (400, 800, 1600)
SPEED_SCALE = 2.0 * LENGTH / (T_END / 2.0)
NEGATIVE_CONTROL_FACTOR = 1000
NEGATIVE_CONTROL_N = 400
DTYPE = "float64"


class _StateObservable(AbstractObservable):
    """Test-local observable returning the state itself, so ``integrate`` stacks every snapshot."""

    name: ClassVar[str] = "state"
    units: ClassVar[str] = "1"

    def __call__(self, s: Any, t: Any, params: Any) -> Any:
        return s


def _rh_speed() -> float:
    """Return ``s = (f(u_L) - f(u_R)) / (u_L - u_R)`` from the ``Burgers`` flux."""
    f = Burgers().flux
    fl, fr = (float(np.asarray(f(jnp.asarray([[u]])))[0, 0]) for u in (U_L, U_R))
    return (fl - fr) / (U_L - U_R)


def _run(model: AbstractModel[Any], n: int) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Return snapshot times and states ``(20, n)`` of the step data, ``dt = 0.4 h``, ``n_steps = 2.5 n``."""
    n_steps = round(T_END / (DT_OVER_H / n))
    every = n_steps // N_SNAPSHOTS
    assert every * N_SNAPSHOTS == n_steps
    assert every % 5 == 0
    dt = T_END / n_steps
    x = (np.arange(n) + 0.5) / n
    u0 = jnp.asarray(np.where(x < X0, U_L, U_R))[:, None]
    run = jax.jit(
        lambda u: integrate(
            model,
            SSPRK3(),
            u,
            t0=0.0,
            dt=dt,
            n_snapshots=N_SNAPSHOTS,
            recorder=SnapshotRecorder((_StateObservable(),), every=every),
            params={},
            checkpoint_inner=False,
        )[1][0]
    )
    states = np.asarray(run(u0))[:, :, 0]
    assert states.shape == (N_SNAPSHOTS, n)
    assert np.all(np.isfinite(states))
    times = T_END * np.arange(1, N_SNAPSHOTS + 1) / N_SNAPSHOTS
    return times, states


@functools.cache
def _row_run(key: str, n: int) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], int]:
    """Return ``(times, states, n_ops_per_step)`` of the registered row ``key`` at ``n`` cells (cached)."""
    model = registry.get(key).factory(n=n, boundary="extrapolate")
    assert isinstance(model, AbstractFV1DModel)
    times, states = _run(model, n)
    return times, states, model.ops_per_step()


def _crossing(u: np.ndarray[Any, Any], n: int) -> float:
    """Return the rightmost crossing of ``(u_L + u_R)/2``, linearly interpolated between the bracketing cells."""
    level = 0.5 * (U_L + U_R)
    idx = np.flatnonzero((u[:-1] >= level) & (u[1:] < level))
    assert idx.size > 0, "no crossing of the mid level"
    i = int(idx[-1])
    x_i = (i + 0.5) / n
    return x_i + (u[i] - level) / (u[i] - u[i + 1]) / n


def _speed_fit(times: np.ndarray[Any, Any], states: np.ndarray[Any, Any], n: int) -> float:
    """Return the least-squares slope of the crossing positions over ``t_k >= t_end / 2``."""
    sel = np.arange(1, N_SNAPSHOTS + 1) >= N_SNAPSHOTS // 2
    xc = np.array([_crossing(states[k], n) for k in np.flatnonzero(sel)])
    return float(np.polyfit(times[sel], xc, 1)[0])


@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_mass_centroid_moves_at_rh_speed(entry: SolverEntry) -> None:
    """Discrete conservation (Lax and Wendroff 1960): the mass centroid moves at the Rankine-Hugoniot speed.

    ``x_m(t) = (h sum_i u_i - u_R L) / (u_L - u_R)`` equals ``x0 + s t`` at every snapshot, levels N = 200..1600:
    ``assert_roundoff(max_k |x_m(t_k) - x0 - s t_k|, scale = 1, n_ops = n_steps x ops_per_step)``.
    """
    s = _rh_speed()
    for n in LEVELS:
        times, states, ops = _row_run(entry.metadata.key, n)
        x_m = (np.sum(states, axis=1) / n - U_R * LENGTH) / (U_L - U_R)
        n_steps = round(T_END / (DT_OVER_H / n))
        assert_roundoff(
            float(np.max(np.abs(x_m - X0 - s * times))),
            scale=1.0,
            n_ops=n_steps * ops,
            dtype=DTYPE,
            label=f"{entry.metadata.key}:mass centroid N={n}",
        )


@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_shock_speed_rankine_hugoniot(entry: SolverEntry) -> None:
    """Rankine-Hugoniot speed (Lax and Wendroff 1960; Jennings 1974): fitted crossing speed equals ``s = 1/2``.

    Least-squares slope of the rightmost mid-level crossing over ``t_k >= t_end / 2``, levels N = 400, 800, 1600
    (N = 200 excluded, contract C09: transient of the discrete travelling wave):
    ``assert_roundoff(s_fit - s, scale = 2 L / W = 4, n_ops = n_steps)``.
    """
    s = _rh_speed()
    for n in SPEED_LEVELS:
        times, states, _ = _row_run(entry.metadata.key, n)
        n_steps = round(T_END / (DT_OVER_H / n))
        assert_roundoff(
            abs(_speed_fit(times, states, n) - s),
            scale=SPEED_SCALE,
            n_ops=n_steps,
            dtype=DTYPE,
            label=f"{entry.metadata.key}:shock speed N={n}",
        )


@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_crossing_position_converges(entry: SolverEntry) -> None:
    """Discrete shock profile (Jennings 1974): the crossing offset ``|x_c(t_end) - x0 - s t_end|`` is ``O(h)``.

    Levels N = 200..1600; ``assert_convergence_order(expected = 1, reference_abs = 1, n_ops_hint = 4000)``.
    """
    s = _rh_speed()
    errs = []
    for n in LEVELS:
        _, states, _ = _row_run(entry.metadata.key, n)
        errs.append(abs(_crossing(states[-1], n) - X0 - s * T_END))
    assert_convergence_order(
        [1.0 / n for n in LEVELS],
        errs,
        expected=1.0,
        reference_abs=1.0,
        label=f"{entry.metadata.key}:crossing offset",
        dtype=DTYPE,
        n_ops_hint=round(T_END / (DT_OVER_H / LEVELS[-1])),
    )


class _NonConservativeBurgers(AbstractModel[Any]):
    """Test-local non-conservative upwind Burgers model ``u_t = -u (u_i - u_{i-1}) / h`` (not a registry row)."""

    metadata: ClassVar[SolverMetadata] = SolverMetadata(
        key="local.burgers1d.nonconservative_upwind.ssprk3",
        family="fv",
        equations="burgers1d",
        ad_modes=frozenset({"jvp"}),
        space_order=1,
        time_order=3,
        invariants=frozenset(),
        dtypes_verified=frozenset({"float64"}),
        references=(),
    )
    n: int = 1

    def explicit_rhs(self, s: Any, t: Any, params: Any) -> Any:
        left = jnp.concatenate([s[:1], s[:-1]], axis=0)
        return -s * (s - left) * self.n

    def implicit_rhs(self, s: Any, t: Any, params: Any) -> Any:
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Any, params: Any) -> Any:
        return 1.0 / (self.n * jnp.max(jnp.abs(s)))

    def conserved_totals(self, s: Any) -> Any:
        return jnp.sum(s, axis=0) / self.n

    def ops_per_step(self) -> int:
        return 9 * self.n


def test_nonconservative_scheme_has_wrong_speed() -> None:
    """Negative control (Hou and LeFloch 1994): ``u_t = -u (u_i - u_{i-1})/h`` keeps the shock at rest.

    N = 400, same data and fit as the speed test: ``|s_fit - s|`` exceeds ``NEGATIVE_CONTROL_FACTOR`` times the
    speed tolerance ``roundoff_atol(n_steps, 4)``.
    """
    n = NEGATIVE_CONTROL_N
    times, states = _run(_NonConservativeBurgers(n=n), n)
    miss = abs(_speed_fit(times, states, n) - _rh_speed())
    tol = roundoff_atol(round(T_END / (DT_OVER_H / n)), SPEED_SCALE, DTYPE)
    assert miss > NEGATIVE_CONTROL_FACTOR * tol, f"non-conservative speed error {miss:.3e} not visible (tol {tol:.3e})"
