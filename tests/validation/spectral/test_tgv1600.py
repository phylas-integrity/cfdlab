"""Taylor-Green vortex at Re = 1600: dissipation rate against the HiOCFD spectral DNS (criterion P06-C09).

Benchmark checked: the incompressible Taylor-Green vortex (Brachet et al. 1983) at ``Re = 1600``
(``nu = 1/1600``) on ``[0, 2 pi)^3`` from ``u = sin x cos y cos z``, ``v = -cos x sin y cos z``,
``w = 0``, HiOCFD workshop case C3.5. The kinetic-energy dissipation rate ``eps(t) = nu <|omega|^2>``
(``= -dE/dt`` for a solenoidal field) of ``RotationalNS3D`` (N = 256, two-thirds dealiasing,
``ETDRK4(16, 1.0)``, Kassam and Trefethen 2005, ``dt = 1e-3``, T = 20, recorded every 0.05 by
``integrate``) is compared with the 512^3 dealiased pseudo-spectral reference file
spectral_Re1600_512.gdiag: the peak value (``hiocfd_tgv1600.peak_dissipation``), the peak time
(``hiocfd_tgv1600.peak_time``) and the max-norm deviation of the series from the reference series
interpolated linearly to our snapshot times (``hiocfd_tgv1600.series``). Each assertion uses
``assert_within_band`` with the band and band kind of its own registry leaf; no band is written here
(amendment 10: the conductor sets the three bands when P06-C09 is scheduled; while a band is nan the
test fails before the run).

The contract is docs/design/phase-06.md, section 8 P06-C09; build step 20. Env gpu: deselected
locally (``-m "not gpu"``) and run from scripts/vast/queue.txt on Vast.ai; a 256^3 run is not a
laptop job, so no CPU run of this file is made.

References
----------
- M. E. Brachet, D. I. Meiron, S. A. Orszag, B. G. Nickel, R. H. Morf, U. Frisch, J. Fluid Mech. 130,
  411-452, 1983, doi:10.1017/S0022112083001159.
- A.-K. Kassam, L. N. Trefethen, SIAM J. Sci. Comput. 26, 1214-1233, 2005, doi:10.1137/S1064827502410633.
- HiOCFD workshop, case C3.5 (Taylor-Green vortex Re = 1600), reference data
  https://cfd.ku.edu/hiocfd/spectral_Re1600_512.gdiag.
"""

import math

import numpy as np
import pytest

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.spectral.dealias import Dealiasing
from cfdlab.spectral.fourier import FourierGrid
from cfdlab.spectral.ns3d import DissipationRate3D, RotationalNS3D, taylor_green_state
from cfdlab.testing.provenance import Reference, reference
from cfdlab.testing.tolerances import assert_within_band
from cfdlab.time.exponential import ETDRK4
from cfdlab.time.integrate import integrate

pytestmark = [pytest.mark.validation, pytest.mark.gpu, pytest.mark.slow]

N = 256
NU = 1.0 / 1600.0
DT = 1.0e-3
T_END = 20.0
RECORD_EVERY = 0.05
LEAVES = ("series", "peak_dissipation", "peak_time")


def run_dissipation(n: int, dt: float, t_end: float, record_every: float) -> tuple[np.ndarray, np.ndarray]:
    """Return snapshot times and ``eps(t)`` of the Taylor-Green run (snapshots after each record interval)."""
    every = round(record_every / dt)
    n_snapshots = round(t_end / (every * dt))
    grid = FourierGrid(shape=(n, n, n), lower=(0.0,) * 3, upper=(2 * math.pi,) * 3)
    model = RotationalNS3D(grid, Dealiasing("two_thirds"), nu=NU)
    stepper = ETDRK4(linear=model.linear_part(), n_points=16, radius=1.0)
    recorder = SnapshotRecorder((DissipationRate3D(grid, nu=NU),), every)
    _, (eps,) = integrate(
        model,
        stepper,
        taylor_green_state(grid),
        t0=0.0,
        dt=dt,
        n_snapshots=n_snapshots,
        recorder=recorder,
        params={},
        checkpoint_inner=False,
    )
    times = dt * every * np.arange(1, n_snapshots + 1)
    return times, np.asarray(eps, dtype=np.float64)


def test_tgv1600_dissipation_matches_hiocfd():
    """Benchmark: TGV Re 1600 ``eps(t)`` peak value, peak time and series against the HiOCFD 512^3 DNS."""
    refs: dict[str, Reference] = {leaf: reference(f"hiocfd_tgv1600.{leaf}") for leaf in LEAVES}
    unset = [leaf for leaf, r in refs.items() if not math.isfinite(r.band)]
    assert not unset, f"hiocfd_tgv1600 bands not set (amendment 10, conductor sets them before C09 runs): {unset}"
    times, eps = run_dissipation(N, DT, T_END, RECORD_EVERY)
    assert np.all(np.isfinite(eps))
    k = int(np.argmax(eps))
    table = np.asarray(refs["series"].value, dtype=np.float64)
    inside = times <= table[-1, 0]
    deviation = float(np.max(np.abs(eps[inside] - np.interp(times[inside], table[:, 0], table[:, 1]))))
    for leaf, value, target in (
        ("peak_dissipation", float(eps[k]), float(refs["peak_dissipation"].value)),
        ("peak_time", float(times[k]), float(refs["peak_time"].value)),
        ("series", deviation, 0.0),
    ):
        r = refs[leaf]
        assert_within_band(value, ref=target, band=r.band, band_kind=r.band_kind, label=f"hiocfd_tgv1600.{leaf}")
