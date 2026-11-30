"""P09-C06 vortex pairs: translation speed of a counter-rotating pair, RK4 order of a co-rotating pair (section 8).

A blob pair induces on each blob the velocity ``Gamma / (2 pi d) (1 - exp(-d^2 / (2 sigma^2)))`` of the Gaussian
core (Leonard 1980), perpendicular to the separation. Opposite circulations translate uniformly (each blob's velocity
is constant, so RK4 is exact up to round-off); equal circulations rotate rigidly at ``Omega = Gamma (1 - exp(-d^2 /
(2 sigma^2))) / (pi d^2)``, and the position error after one revolution converges at the RK4 order 4. Contract:
docs/design/phase-09.md section 8 (P09-C06). No reference-registry key (derived values). ``FloatRK4`` is the classical
RK4 tableau (Phase 02 ``RK4`` cannot step a ``BlobState``; revision 5).
"""

import math

import numpy as np
import pytest

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, assert_convergence_order
from cfdlab.time.integrate import integrate
from cfdlab.vortex.blobs import BlobState, GaussianBlobs
from cfdlab.vortex.cases import corotating_pair, counter_rotating_pair
from cfdlab.vortex.stepping import FloatRK4

pytestmark = pytest.mark.verification

D, SIGMA, GAMMA = 1.0, 0.1, 1.0


def _core() -> float:
    return -math.expm1(-(D * D) / (2.0 * SIGMA * SIGMA))


def _run(s0: BlobState, dt: float, n_steps: int) -> np.ndarray:
    model = GaussianBlobs(sigma=SIGMA, nu=0.0, cap=2)
    s, _ = integrate(
        model,
        FloatRK4(),
        s0,
        t0=0.0,
        dt=dt,
        n_snapshots=1,
        recorder=SnapshotRecorder((), n_steps),
        params={},
    )
    return np.asarray(s.particles.positions)


@pytest.mark.slow
def test_counter_rotating_pair_translates(record_property):
    """Counter-rotating pair translates at U = Gamma (1 - exp(-d^2/(2 sigma^2))) / (2 pi d); RK4 exact (uniform)."""
    u = GAMMA * _core() / (2.0 * math.pi * D)
    dt, n_steps = 0.05, 200
    s0 = counter_rotating_pair(D, SIGMA, GAMMA)
    x0 = np.asarray(s0.particles.positions)
    x1 = _run(s0, dt, n_steps)
    shift = np.array([u * dt * n_steps, 0.0])
    record_property("U", u)
    record_property("err", float(np.max(np.abs(x1 - (x0 + shift)))))
    assert_array_roundoff(x1, x0 + shift, n_ops=200 * 4 * 40, dtype="float64", label="pair_translation")
    record_property("wrong_direction_miss", float(np.max(np.abs(x1 - (x0 - shift)))))
    with pytest.raises(ToleranceError):
        assert_array_roundoff(x1, x0 - shift, n_ops=200 * 4 * 40, dtype="float64", label="pair_translation_sign")


@pytest.mark.slow
def test_corotating_pair_rotation_order(record_property):
    """Co-rotating pair: error after one revolution at Omega = Gamma (1 - exp(-d^2/(2 sigma^2)))/(pi d^2) is O(dt^4)."""
    omega = GAMMA * _core() / (math.pi * D * D)
    period = 2.0 * math.pi / omega
    s0 = corotating_pair(D, SIGMA, GAMMA)
    x0 = np.asarray(s0.particles.positions)
    ns = (32, 64, 128, 256)
    errs = [float(np.max(np.abs(_run(s0, period / n, n) - x0))) for n in ns]
    record_property("Omega", omega)
    record_property("errs", errs)
    assert_convergence_order([1.0 / n for n in ns], errs, expected=4.0, reference_abs=0.5, label="corotating_rk4")
