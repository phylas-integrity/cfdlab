"""Dam-break surge-front arrival times against Martin and Moyce 1952 (criterion P09-C05).

Benchmark checked: the collapse of a rectangular liquid column, ``n^2 = 2`` (height ``2a`` on a semi-base ``a``,
plane symmetry), Martin and Moyce 1952, Table 2 (p. 317), the a = 2 1/4 in. mean column. Contract
docs/design/phase-09.md section 8 P09-C05 as corrected by docs/decisions/phase09-contract-amendments.md item 4:
the source tabulates the dimensionless arrival time ``T = n t (g/a)^(1/2) = t (2 g / a)^(1/2)`` at fixed front
positions ``Z = z / a``, so the comparison is ``T_h(Z)`` against ``T_ref(Z)`` at the tabulated ``Z``.

Configuration (``dam_break_state(na, free_slip=True)``, human ruling 2026-11-26): column ``a x 2a`` (``a = 1``) in
the corner of a tank ``4a x 2.5a``, the left wall at ``x = 0`` being the plane of symmetry; 3 layers of free-slip
``DummyWall`` particles, ``dx = a / na``, ``h = 1.3 dx``, ``g = 1``, ``c0 = 10 sqrt(2 g a)``, ``DeltaWCSPH``
(Wendland C2, ``alpha = 0.1``, ``delta = 0.1``, ``nu = 0``), hydrostatic initial density, ``PredictorKDK`` with
``dt = 0.25 h / c0``. The front ``Z = front_position / a`` is sampled every ``K = round(0.25 sqrt(a / (2 g)) / dt)``
steps (``Delta T`` about 0.25) up to release time ``T = 3`` (section 10 item 12), before the front meets the far
wall at ``Z = 4``.

Arrival time: ``t_h(Z)`` is the first crossing of ``Z`` by the sampled history, linear in time between the two
neighbouring samples. Normalisation (the source's, footnote to Table 2): ``T_h(Z) = sqrt(2 g / a) (t_h(Z) -
t_h(1.44)) + 1.19``, so ``T = 1.19`` at ``Z = 1.44`` in every run, as in the experiment (the release instant is not
the time origin). Rows gated (amendment 17): the spread rows ``Z = 1.22, 1.89, 2.33, 2.78, 3.22, 3.67``, where the
two published series give a spread band; the normalisation row (``T_h = 1.19`` by construction) and the spread rows
beyond the simulated range (``Z = 4.11, 5.00, 5.89``) are not gated. Every other simulated row (``Z = 1.11``, the
gate-affected row, and the reading-precision rows) is logged with ``record_property``, not gated. Band: the per-row
``band`` column of ``reference("martin_moyce1952")`` (``band_kind = "proposed"``, from the source alone, amendment
4); nothing here chooses a band.

References
----------
- Martin, J. C. and Moyce, W. J. (1952). An experimental study of the collapse of liquid columns on a rigid
  horizontal plane. Phil. Trans. R. Soc. A 244, 312-324. doi:10.1098/rsta.1952.0006
- Molteni, D. and Colagrossi, A. (2009). A simple procedure to improve the pressure evaluation in hydrodynamic
  context using the SPH. Comput. Phys. Commun. 180, 861-872. doi:10.1016/j.cpc.2008.12.004
- Adami, S., Hu, X. Y. and Adams, N. A. (2012). A generalized wall boundary condition for smoothed particle
  hydrodynamics. J. Comput. Phys. 231, 7057-7075. doi:10.1016/j.jcp.2012.05.005
"""

import math
from typing import Any, ClassVar

import equinox as eqx
import numpy as np
import pytest
from jaxtyping import Array, Float, ScalarLike

from cfdlab.core.interfaces import AbstractObservable, SnapshotRecorder
from cfdlab.particles.kdk import PredictorKDK
from cfdlab.sph.cases import dam_break_state, front_position
from cfdlab.sph.delta_sph import DeltaWCSPH
from cfdlab.sph.kernels import WendlandC2
from cfdlab.sph.walls import SPHState
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import assert_roundoff, assert_within_band
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.validation

KEY = "martin_moyce1952"
Z_NORM, T_NORM = 1.44, 1.19  # Table 2 footnote: T normalized at Z = 1.44 (T = 1.19 in every run)
SAMPLE_DT_UNITS = 0.25  # samples every 0.25 sqrt(a / (2 g)) (contract P09-C05)
GATED_Z = (1.22, 1.89, 2.33, 2.78, 3.22, 3.67)  # amendment 17: reachable spread rows, normalisation row excluded
T_END = 3.0  # release-time T of the last sample (section 10 item 12; the front meets the far wall near T = 3.3)
ALPHA, DELTA = 0.1, 0.1
C_PAIR = 120  # flops of one pair interaction (the rows' ops_pair)


class _Front(AbstractObservable):
    """``front_position(s, floor_y=0, dx) / a`` (``a = 1``): the surge front ``Z`` of section 3.8."""

    name: ClassVar[str] = "front_position"
    units: ClassVar[str] = "a"
    dx: float = eqx.field(static=True)

    def __call__(self, s: SPHState, t: ScalarLike, params: Any) -> Float[Array, ""]:
        return front_position(s, floor_y=0.0, dx=self.dx)


def _arrival_times(t: np.ndarray, z: np.ndarray, z_targets: np.ndarray) -> np.ndarray:
    """First crossing time of each ``Z`` by the sampled history ``z(t)``, linear in time between samples.

    ``nan`` where ``Z <= z[0]`` or ``Z > max z`` (outside the simulated range).
    """
    out = np.full(z_targets.shape, np.nan)
    for i, zt in enumerate(z_targets):
        if not z[0] < zt <= z.max():
            continue
        k = int(np.argmax(z >= zt))  # first sample at or past the target; k >= 1 since z[0] < zt
        w = (zt - z[k - 1]) / (z[k] - z[k - 1])
        out[i] = t[k - 1] + w * (t[k] - t[k - 1])
    return out


def _normalise(t_arr: np.ndarray, t_norm: float, *, g: float, a: float) -> np.ndarray:
    """Source normalisation: ``T = sqrt(2 g / a) (t - t(Z = 1.44)) + 1.19``."""
    return math.sqrt(2.0 * g / a) * (t_arr - t_norm) + T_NORM


def _simulate(na: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Run the P09-C05 dam break; return sample times, front history ``Z`` (including ``t = 0``), any overflow."""
    s0, cfg = dam_break_state(na, free_slip=True)
    g, a, dx, dt = 1.0, cfg["a"], cfg["dx"], cfg["dt"]
    model = DeltaWCSPH(
        kernel=WendlandC2(ndim=2),
        eos=cfg["eos"],
        spec=cfg["spec"],
        h=cfg["h"],
        cap=s0.rho.shape[0],
        alpha=ALPHA,
        delta=DELTA,
        wall=cfg["wall"],
        ops_pair=C_PAIR,
    )
    every = round(SAMPLE_DT_UNITS * math.sqrt(a / (2.0 * g)) / dt)
    n_snap = math.ceil(T_END / (every * dt * math.sqrt(2.0 * g / a)) - 1e-9)
    obs = _Front(dx=dx)
    run = eqx.filter_jit(
        lambda s: integrate(
            model,
            PredictorKDK(),
            s,
            t0=0.0,
            dt=dt,
            n_snapshots=n_snap,
            recorder=SnapshotRecorder((obs,), every),
            params={"g": cfg["g"]},
        )
    )
    s1, (z,) = run(s0)
    t = np.arange(n_snap + 1) * every * dt
    z = np.concatenate([[float(obs(s0, 0.0, {}))], np.asarray(z)]) / a
    overflow = bool(s1.nl_overflow) or bool(s1.particles.overflow)
    return t, z, overflow


def test_arrival_time_interpolation_hand_values():
    """Martin and Moyce's T(Z) axis: first crossing, linear in time between samples, and the T = 1.19 normalisation."""
    t = np.array([0.0, 1.0, 2.0, 3.0])
    z = np.array([1.0, 1.2, 1.6, 1.5])
    got = _arrival_times(t, z, np.array([1.1, 1.4, 1.6, 1.0, 1.7]))
    for value, expect in zip(got[:3], (0.5, 1.5, 2.0), strict=True):
        assert_roundoff(abs(value - expect), scale=expect, n_ops=4, dtype="float64", label="arrival_hand")
    assert np.isnan(got[3:]).all()  # Z = 1.0 is the initial front, Z = 1.7 is never reached
    tn = _normalise(np.array([0.7, 1.2]), 0.7, g=1.0, a=1.0)
    assert_roundoff(abs(tn[0] - T_NORM), scale=T_NORM, n_ops=4, dtype="float64", label="norm_row")
    expect = T_NORM + 0.5 * math.sqrt(2.0)
    assert_roundoff(abs(tn[1] - expect), scale=expect, n_ops=4, dtype="float64", label="norm_shift")


def test_reference_table_normalisation_row():
    """Martin and Moyce 1952 Table 2 footnote: the tabulated a = 2 1/4 in. mean has T = 1.19 at Z = 1.44."""
    tab = np.asarray(reference(KEY).value)
    assert tab.shape == (25, 3)
    row = tab[np.argmin(np.abs(tab[:, 1] - Z_NORM))]
    assert_roundoff(abs(row[1] - Z_NORM), scale=Z_NORM, n_ops=1, dtype="float64", label="norm_z")
    assert_roundoff(abs(row[0] - T_NORM), scale=T_NORM, n_ops=1, dtype="float64", label="norm_t")


@pytest.mark.known_shortfall  # P09-C05 withdrawn by human ruling (docs/decisions/gates.md)
@pytest.mark.slow
@pytest.mark.parametrize("na", [20, 40], ids=["na20", "na40"])
def test_dam_break_front_arrival(na, record_property):
    """Martin and Moyce 1952 Table 2 (n^2 = 2), free-slip wall: T_h(Z) within the per-row band at the spread rows."""
    ref = reference(KEY)
    tab = np.asarray(ref.value)
    t_ref, z_ref, band = tab[:, 0], tab[:, 1], tab[:, 2]
    assert all(np.count_nonzero(z_ref == z) == 1 for z in GATED_Z)  # every gated Z is a tabulated row
    t, z, overflow = _simulate(na)
    assert not overflow  # sticky neighbour-list / container overflow would invalidate the run
    assert z[0] < Z_NORM <= z.max()  # the normalisation row is reached
    t_norm = float(_arrival_times(t, z, np.array([Z_NORM]))[0])
    t_h = _normalise(_arrival_times(t, z, z_ref), t_norm, g=1.0, a=1.0)
    gated = [i for i in range(z_ref.size) if z_ref[i] in GATED_Z]
    logged = [i for i in range(z_ref.size) if np.isfinite(t_h[i]) and i not in gated and z_ref[i] != Z_NORM]

    def table(idx: list[int]) -> dict[str, tuple[float, float, float]]:
        return {f"{z_ref[i]:g}": (float(t_h[i]), float(t_ref[i]), float(band[i])) for i in idx}

    record_property(f"{KEY}:na={na}:gated(Z: T_h, T_ref, band)", table(gated))
    record_property(f"{KEY}:na={na}:logged(Z: T_h, T_ref, band)", table(logged))
    print(f"martin_moyce1952 na={na}: Z, T_h, T_ref, |dT|, band, gated")
    for i in sorted(gated + logged):
        dt_abs = abs(t_h[i] - t_ref[i])
        print(f"  {z_ref[i]:5.2f} {t_h[i]:7.4f} {t_ref[i]:5.2f} {dt_abs:7.4f} {band[i]:6.3f} {i in gated}")
    assert all(np.isfinite(t_h[i]) for i in gated)  # every gated row is reached by T_END
    for i in gated:
        assert_within_band(
            float(t_h[i]),
            ref=float(t_ref[i]),
            band=float(band[i]),
            label=f"{KEY}:na={na}:Z={z_ref[i]:g}",
            band_kind=ref.band_kind,
        )
