"""Entropic stabilisation: KBC stays bounded where BGK diverges on an under-resolved shear layer (P08-C07).

Benchmark: the Minion and Brown (1997) double periodic shear layer (``double_shear_layer_state``, ``u0 = 0.04``,
``kappa = 80``, ``delta = 0.05``) on a ``64 x 64`` periodic D2Q9 box at ``Re = u0 N / nu = 3e4`` (``nu = 8.53e-5``,
``tau = 1/2 + 3 nu = 0.500256``), run for two convective times ``2 N / u0 = 3200`` steps through ``integrate`` with
16 snapshots of 200 steps. The recorder holds ``max |u|``, ``min rho``, ``min f`` and the total mass per snapshot.

Law checked: BGK (Bhatnagar, Gross and Krook 1954) has no nonlinear stability mechanism as ``tau -> 1/2``, so the
under-resolved layer blows up; KBC (Karlin, Bosch and Chikatamarla 2014; Bosch, Chikatamarla and Karlin 2015)
chooses the higher-order relaxation ``gamma`` from the entropy estimate and stays bounded at the same resolution
and viscosity. A control at ``Re = 1e4`` shows the configuration is not pathological for BGK.

Divergence indicator (contract revision 2, review-1 ruling): per snapshot ``k``, ``D_k = 1`` if any recorded value
is non-finite or ``max |u| > 10 u0``, else 0, computed in NumPy with ``numpy.isfinite`` first so no non-finite
value reaches a tolerance helper; the gate is the finite sign condition ``max_k D_k - 0.5 > 0``. Positivity of
``f`` is a measured diagnostic of this run, not a scheme guarantee (contract section 7). Rows come from
``registry.select(family="lbm")`` by key. No reference key (configuration values only). Contract
docs/design/phase-08.md section 8 P08-C07.

References
----------
- Minion, M. L. and Brown, D. L. (1997). Performance of under-resolved two-dimensional incompressible flow
  simulations, II. J. Comput. Phys. 138, 734-765. doi:10.1006/jcph.1997.5843
- Bhatnagar, P. L., Gross, E. P. and Krook, M. (1954). A model for collision processes in gases. Phys. Rev. 94,
  511-525. doi:10.1103/PhysRev.94.511
- Karlin, I. V., Bosch, F. and Chikatamarla, S. S. (2014). Gibbs' principle for the lattice-kinetic theory of fluid
  dynamics. Phys. Rev. E 90, 031302(R). doi:10.1103/PhysRevE.90.031302
- Bosch, F., Chikatamarla, S. S. and Karlin, I. V. (2015). Entropic multirelaxation lattice Boltzmann models for
  turbulent flows. Phys. Rev. E 92, 043309. doi:10.1103/PhysRevE.92.043309
"""

from typing import Any, ClassVar

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.core.interfaces import AbstractObservable, SnapshotRecorder, SolverEntry
from cfdlab.lbm import cases
from cfdlab.lbm.lattices import Lattice, macroscopic
from cfdlab.lbm.models import AbstractLatticeBoltzmannModel, LatticeBoltzmannStep
from cfdlab.testing.tolerances import assert_positive, assert_roundoff
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.unit

N = 64
U0 = 0.04
RE_HIGH = 3e4
RE_LOW = 1e4
EVERY = 200
N_SNAPSHOTS = 16  # 3200 steps = two convective times 2 N / u0
BLOWUP_FACTOR = 10.0  # D_k = 1 when max |u| > 10 u0
BOUND_FACTOR = 2.0  # bounded means max |u| < 2 u0
DTYPE = "float64"


def _entry(key: str) -> SolverEntry:
    """Return the registry row with this key."""
    (entry,) = [e for e in registry.select(family="lbm") if e.metadata.key == key]
    return entry


def _tau(reynolds: float) -> float:
    """Return ``tau = 1/2 + 3 nu`` with ``nu = u0 N / Re`` (``c_s^2 = 1/3``)."""
    return 0.5 + 3.0 * U0 * N / reynolds


class _MaxSpeed(AbstractObservable):
    """Test-local observable: ``max |u|`` over the grid."""

    name: ClassVar[str] = "max_speed"
    units: ClassVar[str] = "1"
    lattice: Lattice

    def __call__(self, s: Any, t: Any, params: Any) -> Any:
        _, u = macroscopic(self.lattice, s)
        return jnp.max(jnp.sqrt(jnp.sum(u * u, axis=-1)))


class _MinDensity(AbstractObservable):
    """Test-local observable: ``min rho`` over the grid."""

    name: ClassVar[str] = "min_rho"
    units: ClassVar[str] = "1"

    def __call__(self, s: Any, t: Any, params: Any) -> Any:
        return jnp.min(jnp.sum(s, axis=-1))


class _MinPopulation(AbstractObservable):
    """Test-local observable: ``min f`` over grid and velocities."""

    name: ClassVar[str] = "min_f"
    units: ClassVar[str] = "1"

    def __call__(self, s: Any, t: Any, params: Any) -> Any:
        return jnp.min(s)


class _Mass(AbstractObservable):
    """Test-local observable: total mass ``sum f``."""

    name: ClassVar[str] = "mass"
    units: ClassVar[str] = "1"

    def __call__(self, s: Any, t: Any, params: Any) -> Any:
        return jnp.sum(s)


def _run(key: str, reynolds: float) -> tuple[AbstractLatticeBoltzmannModel, np.ndarray[Any, Any], dict[str, Any]]:
    """Run the shear layer on the row ``key`` at ``reynolds``; return the model, ``f(0)`` and the recorded arrays."""
    model = _entry(key).factory(shape=(N, N), tau=_tau(reynolds))
    assert isinstance(model, AbstractLatticeBoltzmannModel)
    lat: Lattice = model.lattice
    f0 = cases.double_shear_layer_state(lat, N, u0=U0, kappa=80, delta=0.05)
    recorder = SnapshotRecorder((_MaxSpeed(lat), _MinDensity(), _MinPopulation(), _Mass()), EVERY)
    _, snaps = integrate(
        model,
        LatticeBoltzmannStep(),
        f0,
        t0=0.0,
        dt=1.0,
        n_snapshots=N_SNAPSHOTS,
        recorder=recorder,
        params={},
        checkpoint_inner=False,
    )
    names = ("max_speed", "min_rho", "min_f", "mass")
    rec = {name: np.asarray(a, dtype=np.float64) for name, a in zip(names, snaps, strict=True)}
    return model, np.asarray(f0), rec


def _divergence_indicator(rec: dict[str, Any]) -> np.ndarray[Any, Any]:
    """Return ``D_k`` (0/1 floats): 1 if any recorded value at snapshot ``k`` is non-finite or ``max |u| > 10 u0``.

    ``numpy.isfinite`` is applied first; the speed comparison only sees finite values (zero elsewhere), so the
    result is always finite.
    """
    finite = np.ones(N_SNAPSHOTS, dtype=bool)
    for a in rec.values():
        finite &= np.isfinite(a)
    speed = np.where(finite, rec["max_speed"], 0.0)
    return np.where(~finite | (speed > BLOWUP_FACTOR * U0), 1.0, 0.0)


def test_bgk_diverges(record_property: Any) -> None:
    """BGK (Bhatnagar-Gross-Krook) diverges on the under-resolved Minion-Brown shear layer at Re = 3e4, N = 64.

    Finite 0/1 indicator ``D_k`` per snapshot; ``max_k D_k - 0.5 > 0`` asserted (contract P08-C07).
    """
    _, _, rec = _run("lbm.d2q9.bgk", RE_HIGH)
    d = _divergence_indicator(rec)
    assert np.all(np.isfinite(d)), "divergence indicator must be finite"
    hits = np.flatnonzero(d > 0.5)
    first_step = int((hits[0] + 1) * EVERY) if hits.size else -1
    record_property("first_divergent_step", first_step)
    print(f"BGK Re=3e4: D_k = {d.astype(int).tolist()}, first divergent snapshot at step {first_step}")
    assert_positive([float(np.max(d)) - 0.5], scale=1.0, label="bgk_diverges.max_D_minus_half")


def test_kbc_stays_bounded(record_property: Any) -> None:
    """KBC entropic collision (Karlin-Bosch-Chikatamarla) stays bounded on the same shear layer and conserves mass.

    ``2 u0 - max |u| > 0`` at every snapshot, ``min f > 0`` (diagnostic of this run) and mass at round-off.
    """
    model, f0, rec = _run("lbm.d2q9.kbc", RE_HIGH)
    m = rec["max_speed"]
    record_property("kbc_max_speed", float(np.max(m)))
    record_property("kbc_min_f", float(np.min(rec["min_f"])))
    print(f"KBC Re=3e4: max_k max|u| = {np.max(m):.4g}, min_k min f = {np.min(rec['min_f']):.4g}")
    assert_positive(BOUND_FACTOR * U0 - m, scale=U0, label="kbc_bounded.2u0_minus_max_speed")
    assert_positive([float(np.min(rec["min_f"]))], scale=float(np.max(f0)), label="kbc_bounded.min_f")
    m0 = float(np.sum(f0))
    assert_roundoff(
        float(rec["mass"][-1]) - m0,
        scale=m0,
        n_ops=EVERY * N_SNAPSHOTS * model.ops_per_step(),
        dtype=DTYPE,
        label="kbc_bounded.mass",
    )


def test_bgk_stable_at_lower_re(record_property: Any) -> None:
    """Control: BGK stays bounded on the Minion-Brown shear layer at Re = 1e4 (the setup is not pathological).

    ``2 u0 - max |u| > 0`` at every snapshot (fails on any non-finite entry).
    """
    _, _, rec = _run("lbm.d2q9.bgk", RE_LOW)
    m = rec["max_speed"]
    record_property("bgk_low_re_max_speed", float(np.max(m)))
    print(f"BGK Re=1e4: max_k max|u| = {np.max(m):.4g}")
    assert_positive(BOUND_FACTOR * U0 - m, scale=U0, label="bgk_low_re.2u0_minus_max_speed")
