"""P09-C06 vortex invariants: circulation and linear impulse of the vortex rows, angular impulse rate (section 8).

Every ``registry.select(family="vortex")`` row runs its smoke case 5 times its length; each entry of
``conserved_totals`` drifts at round-off (linear invariants are exact for every Runge-Kutta method; the M4'
partition of unity makes VIC remeshing conserve ``sum Gamma``). Negative control: the PSE exchange preserves the
impulse only on symmetric lattices, so the perturbed smoke lattice does not conserve it. The angular impulse
identity ``d/dt sum Gamma (|x|^2 + 2 sigma^2) = 4 nu sum Gamma`` of core spreading is checked semi-discretely.
Contract: docs/design/phase-09.md sections 3.9 and 8 (P09-C06). No reference-registry key (derived identities).
"""

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.core.interfaces import SnapshotRecorder, SolverEntry
from cfdlab.testing.tolerances import ToleranceError, assert_roundoff
from cfdlab.time.integrate import integrate
from cfdlab.vortex.blobs import BlobState, linear_impulse, total_circulation
from cfdlab.vortex.cases import make_gaussian_blobs, smoke_lattice

pytestmark = pytest.mark.verification

ROWS = tuple(e for e in registry.select(family="vortex") if e.metadata.key.startswith("vortex."))
LENGTH_FACTOR = 5
SLOW_ROWS = frozenset({"vortex.blobs.gaussian.rk4", "vortex.vic.m4.rk4"})  # measured 13.6 s and 17.2 s (loaded laptop)


def _key(e: SolverEntry) -> str:
    return e.metadata.key


def _run(case, n_steps: int) -> BlobState:
    s, _ = integrate(
        case.model,
        case.stepper,
        case.state0,
        t0=0.0,
        dt=case.dt,
        n_snapshots=LENGTH_FACTOR,
        recorder=SnapshotRecorder((), n_steps // LENGTH_FACTOR),
        params=case.params,
    )
    return s


def _magnitudes(s: BlobState) -> tuple[float, float]:
    """``sum |Gamma|`` and ``sum |Gamma| |x|`` over active slots."""
    a = np.asarray(s.particles.active)
    g = np.abs(np.asarray(s.gamma))[a]
    x = np.asarray(s.particles.positions)[a]
    return float(g.sum()), float(np.sum(g * np.linalg.norm(x, axis=1)))


def test_rows_present():
    """The vortex family has the three section 4 rows (blobs, PSE, VIC)."""
    assert sorted(_key(e) for e in ROWS) == [
        "vortex.blobs.gaussian.rk4",
        "vortex.pse.gaussian.rk4",
        "vortex.vic.m4.rk4",
    ]


@pytest.mark.parametrize(
    "entry",
    [pytest.param(e, marks=pytest.mark.slow) if _key(e) in SLOW_ROWS else e for e in ROWS],
    ids=_key,
)
def test_circulation_and_impulse(entry, record_property):
    """Circulation (and, for blobs, linear impulse) are conserved to round-off: linear invariants of every RK method."""
    case = entry.smoke_case()
    n_steps = LENGTH_FACTOR * case.n_steps
    s0 = case.state0
    s1 = _run(case, n_steps)
    t0, t1 = np.asarray(case.model.conserved_totals(s0)), np.asarray(case.model.conserved_totals(s1))
    g0, gx0 = _magnitudes(s0)
    g1, gx1 = _magnitudes(s1)
    scale = max(g0, g1, gx0, gx1)
    n_ops = n_steps * case.model.ops_per_step()
    for i in range(t0.shape[0]):
        drift = float(abs(t1[i] - t0[i]))
        record_property(f"total{i}", float(t0[i]))
        record_property(f"drift{i}", drift)
        assert_roundoff(drift, scale=scale, n_ops=n_ops, dtype="float64", label=f"{_key(entry)}.total{i}")
    record_property("scale", scale)
    assert abs(float(t0[0])) > 0.5 * g0  # non-vacuous: net circulation of the lattice (1.22 of 1.24)
    if _key(entry) == "vortex.pse.gaussian.rk4":
        d_imp = float(np.max(np.abs(np.asarray(linear_impulse(s1) - linear_impulse(s0)))))
        record_property("pse_impulse_drift", d_imp)
        with pytest.raises(ToleranceError):
            assert_roundoff(d_imp, scale=scale, n_ops=n_ops, dtype="float64", label="pse_impulse_negative_control")


@pytest.mark.slow
def test_angular_impulse_rate(record_property):
    """Core spreading: d/dt sum Gamma (|x|^2 + 2 sigma^2) = 4 nu sum Gamma semi-discretely (antisymmetric pairs)."""
    model = make_gaussian_blobs()
    s = smoke_lattice(model.cap)
    r = model.explicit_rhs(s, 0.0, {})
    a = s.particles.active
    g = jnp.where(a, s.gamma, 0.0)
    x, u = s.particles.positions, r.particles.positions
    rate = float(jnp.sum(2.0 * g * jnp.sum(x * u, axis=1) + 2.0 * g * r.sigma2))
    expected = float(4.0 * model.nu * total_circulation(s))
    scale = float(
        jnp.sum(2.0 * jnp.abs(g) * jnp.linalg.norm(x, axis=1) * jnp.linalg.norm(u, axis=1))
        + 4.0 * model.nu * jnp.sum(jnp.abs(g))
    )
    record_property("rate", rate)
    record_property("expected", expected)
    assert abs(expected) > 0.0
    assert_roundoff(abs(rate - expected), scale=scale, n_ops=20 * model.cap, dtype="float64", label="angular_rate")
