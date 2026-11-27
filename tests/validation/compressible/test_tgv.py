"""Compressible Taylor-Green vortex at Re = 1600: dissipation rate against the benchmark's reference (P04-C10).

Benchmark checked: the compressible Taylor-Green vortex (Brachet et al. 1983; DeBonis 2013), HiOCFD problem C3.5, at
``Re = 1600``, ``M_0 = 0.10``, ``Pr = 0.71``, ``gamma = 1.4``, on the periodic box ``[0, 2 pi)^3`` with
``L = V_0 = rho_0 = 1``. Row ``fv3d.compressible.ns.hllc.muscl_vanleer.ssprk3`` (``cfl = 0.4``, ``T = 20``,
recorded every 0.1). Quantities: ``E_k(t) = (1 / (rho_0 Omega)) int rho |v|^2 / 2`` (the cell mean of
``|m|^2 / (2 rho)``) and the dissipation rate ``eps(t) = -dE_k/dt`` (C3.5 section 4), here by second-order
central differences of the recorded ``E_k`` (one-sided second order at the ends, ``numpy.gradient``).

Reference (human ruling, docs/decisions/references.md "P04-C10 reference"; Phase 04 amendment 10): the reference
C3.5 section 9 itself names, the incompressible dealiased pseudo-spectral 512^3 solution spectral_Re1600_512.gdiag,
read as the leaves ``tgv_compressible_reference.series`` (columns t, Ek, eps), ``.peak_dissipation`` and
``.peak_time``. The compressibility gap is measured, not absorbed into the band. With ``d(Ma, N)`` the absolute
deviation of the computed ``eps`` history from the reference, at the peak (``|max eps - peak_dissipation|``) and as
the max norm over ``t in [0, 20]`` (reference interpolated linearly to our snapshot times):

- (b) on ``N = 256``, ``d(0.10) / d(0.05)`` lies in ``[3, 5]`` (Ma^2 scaling gives 4);
- (c) ``d(0.10, N)`` decreases strictly over ``N = 64, 128, 256`` and ``d(0.10, 256) - g <= 0.5 g`` with
  ``g = (4/3) (d(0.10, 256) - d(0.05, 256))`` (from ``d = C Ma^2 + e_h``, ``e_h`` shared by the two Mach runs);
- pass band: ``d_peak(0.10, 256) <= 1.5 g_peak``, band_kind "proposed", by ``assert_within_band`` on ``d_peak``
  about 0 (``d_peak >= 0``, so the two-sided band is the one-sided rule).

(b) and (c) are asserted for both metrics (peak and max norm); the band only for the peak. The ``E_k`` max-norm
deviation and the peak time deviation are logged, not asserted. Every quantity goes to artifacts/test_metrics.jsonl.
On the first GPU-queue run the conductor freezes the measured ``g_peak`` and band into the ruling entry; later runs
compare against the frozen value (the freeze-on-first-run rule of the same entry).

Mach number: the row factory (contract section 9.3 ``make_model``) has no Mach parameter; ``M_0`` enters only
through the initial data, ``p_0 = rho_0 V_0^2 / (gamma M_0^2)`` and ``T_0 = p_0 / (R rho_0)``, built here, with
``mu = 1 / 1600`` unchanged (``Re = rho_0 V_0 L / mu`` does not depend on ``M_0``).

Initial data, from case_c3.5.pdf (https://cfd.ku.edu/hiocfd/case_c3.5.pdf, sha256
8497332831fef0ab04d9e394d114a97e2db4ceccc1c998cbc46cd677fde9909e, sections 1 and 3), verbatim: "u = V0 sin(x/L)
cos(y/L) cos(z/L), v = -V0 cos(x/L) sin(y/L) cos(z/L), w = 0, p = p0 + rho0 V0^2/16 (cos(2x/L) + cos(2y/L))
(cos(2z/L) + 2)"; "Re = rho0 V0 L / mu"; "gamma = cp/cv = 1.4"; "Pr = mu cp / kappa = 0.71"; "M0 = V0/c0 = 0.10,
where c0 is the speed of sound corresponding to the temperature T0 = p0 / (R rho0)"; "the initial density field is
taken as rho = p / (R T0)". The case box ``[-pi L, pi L]^3`` holds the same ``2 pi`` periodic flow as
``[0, 2 pi)^3``.

Until the provenance auditor's split leaves are VERIFIED, ``reference`` raises ``UnverifiedReference`` and P04-C10
stays reference-blocked; the run also needs the step 9 row, built through the registry. Env gpu: deselected locally
(``-m "not gpu"``), run from scripts/vast/queue.txt on Vast.ai. The pure helpers are unit-tested in
tests/unit/compressible/test_tgv_checks.py.

References
----------
- M. E. Brachet, D. I. Meiron, S. A. Orszag, B. G. Nickel, R. H. Morf, U. Frisch, J. Fluid Mech. 130,
  411-452, 1983, doi:10.1017/S0022112083001159.
- J. DeBonis, Solutions of the Taylor-Green vortex problem using high-resolution explicit finite difference
  methods, AIAA paper 2013-0382, 2013, doi:10.2514/6.2013-382.
- HiOCFD workshop, Problem C3.5, Direct Numerical Simulation of the Taylor-Green Vortex at Re = 1600,
  https://cfd.ku.edu/hiocfd/case_c3.5.pdf (no DOI).
"""

import itertools
import math
from collections.abc import Sequence
from typing import ClassVar

import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array, Float, ScalarLike

from cfdlab.bc.ghost import Periodic
from cfdlab.compressible.eos import IdealGas, primitive_to_conserved
from cfdlab.core.interfaces import AbstractObservable, Params, SnapshotRecorder
from cfdlab.registry import get
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import (
    _log,  # pyright: ignore[reportPrivateUsage]  # why: tolerances has no public record helper for logged-only quantities
    assert_within_band,
)
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3

pytestmark = [pytest.mark.validation, pytest.mark.gpu, pytest.mark.slow]

KEY = "fv3d.compressible.ns.hllc.muscl_vanleer.ssprk3"
REF_KEY = "tgv_compressible_reference"
GAMMA = 1.4
PRANDTL = 0.71
MU = 1.0 / 1600.0
CFL = 0.4
T_END = 20.0
RECORD_EVERY = 0.1
MACHS = (0.10, 0.05)  # (Ma_hi, Ma_lo) of check (b)
GRIDS = (64, 128, 256)  # check (c) levels at Ma 0.10; Ma 0.05 runs on the last

# Ruling constants, docs/decisions/references.md "P04-C10 reference" (human decision, 2026-11-23):
RATIO_LOW = 3.0  # check (b): d(0.10) / d(0.05) >= 3
RATIO_HIGH = 5.0  # check (b): d(0.10) / d(0.05) <= 5
GRID_PART_FRACTION = 0.5  # check (c): d(0.10, 256) - g <= 0.5 g
PEAK_BAND_FACTOR = 1.5  # pass rule: d_peak(0.10, 256) <= 1.5 g_peak (band_kind "proposed")
BAND_KIND = "proposed"


def dissipation_from_energy(times: np.ndarray, ek: np.ndarray) -> np.ndarray:
    """Return ``eps = -dE_k/dt`` by second-order differences (``numpy.gradient``, edge_order 2).

    Raises ValueError for mismatched lengths, fewer than 3 samples or non-increasing times.
    """
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(ek, dtype=np.float64)
    if t.ndim != 1 or t.shape != e.shape:
        raise ValueError(f"times and ek must be 1D of equal length, got {t.shape} and {e.shape}")
    if t.size < 3:
        raise ValueError(f"need at least 3 samples, got {t.size}")
    if not np.all(np.diff(t) > 0.0):
        raise ValueError("times must be strictly increasing")
    return -np.gradient(e, t, edge_order=2)


def peak_deviation(eps: np.ndarray, peak_ref: float) -> float:
    """Return ``d_peak = |max eps - peak_ref|``, the absolute deviation at the dissipation peak."""
    return abs(float(np.max(eps)) - float(peak_ref))


def max_deviation(
    times: np.ndarray, values: np.ndarray, ref_t: np.ndarray, ref_values: np.ndarray, *, t_max: float
) -> float:
    """Return ``max |values - interp(ref)|`` over our samples in ``[0, t_max]`` inside the reference range.

    Raises ValueError when no sample lies in the window.
    """
    t = np.asarray(times, dtype=np.float64)
    inside = (t >= max(0.0, float(ref_t[0]))) & (t <= min(t_max, float(ref_t[-1])))
    if not np.any(inside):
        raise ValueError("no computed sample inside [0, t_max] and the reference time range")
    ref = np.interp(t[inside], ref_t, ref_values)
    return float(np.max(np.abs(np.asarray(values, dtype=np.float64)[inside] - ref)))


def compressibility_term(d_hi: float, d_lo: float, mach_hi: float, mach_lo: float) -> float:
    """Return ``g = Ma_hi^2 (d_hi - d_lo) / (Ma_hi^2 - Ma_lo^2)``, the measured ``C Ma_hi^2`` of ``d = C Ma^2 + e_h``.

    For ``Ma = 0.10, 0.05`` this is the ruling's ``g = (4/3) (d(0.10) - d(0.05))``. Raises ValueError unless
    ``Ma_hi > Ma_lo > 0``.
    """
    if not (mach_hi > mach_lo > 0.0):
        raise ValueError(f"need Ma_hi > Ma_lo > 0, got {mach_hi}, {mach_lo}")
    return mach_hi**2 * (d_hi - d_lo) / (mach_hi**2 - mach_lo**2)


def ratio_check(d_hi: float, d_lo: float) -> bool:
    """Check (b): ``RATIO_LOW <= d(0.10) / d(0.05) <= RATIO_HIGH`` (written without division)."""
    return d_lo > 0.0 and RATIO_LOW * d_lo <= d_hi <= RATIO_HIGH * d_lo


def monotone_check(ds: Sequence[float]) -> bool:
    """Check (c), first part: ``d`` strictly decreasing over the grid sequence. Raises ValueError below 2 levels."""
    if len(ds) < 2:
        raise ValueError(f"need at least 2 levels, got {len(ds)}")
    return all(b < a for a, b in itertools.pairwise(ds))


def grid_part_check(d_fine: float, g: float) -> bool:
    """Check (c), second part: ``d(0.10, 256) - g <= GRID_PART_FRACTION g``. Raises ValueError for ``g < 0``."""
    if g < 0.0:
        raise ValueError(f"g must be non-negative, got {g}")
    return d_fine - g <= GRID_PART_FRACTION * g


def peak_band(g_peak: float) -> float:
    """Return the pass band ``PEAK_BAND_FACTOR g_peak``. Raises ValueError for ``g_peak < 0``."""
    if g_peak < 0.0:
        raise ValueError(f"g_peak must be non-negative, got {g_peak}")
    return PEAK_BAND_FACTOR * g_peak


def peak_check(d_peak: float, g_peak: float) -> bool:
    """Pass rule: ``d_peak(0.10, 256) <= PEAK_BAND_FACTOR g_peak``."""
    return d_peak <= peak_band(g_peak)


class KineticEnergy(AbstractObservable):
    """``E_k = mean_cells |m|^2 / (2 rho)``: the C3.5 integral over a uniform periodic grid with ``rho_0 = 1``."""

    name: ClassVar[str] = "kinetic_energy"
    units: ClassVar[str] = "rho_0 V_0^2"

    def __call__(self, s: Float[Array, "*n ncomp"], t: ScalarLike, params: Params) -> Float[Array, ""]:
        """Return the cell mean of ``|m|^2 / (2 rho)`` for conserved ``(rho, m_1..m_3, E)``."""
        return jnp.mean(jnp.sum(s[..., 1:-1] ** 2, axis=-1) / (2.0 * s[..., 0]))


def taylor_green_state(eos: IdealGas, n: int, mach: float) -> Float[Array, "n n n 5"]:
    """Conserved C3.5 initial data at ``x_i = (i + 1/2) 2 pi / n``, ``p_0 = 1 / (gamma Ma^2)``, ``T_0 = p_0``."""
    c = (jnp.arange(n, dtype=jnp.float64) + 0.5) * (2.0 * math.pi / n)
    x, y, z = jnp.meshgrid(c, c, c, indexing="ij")
    p0 = 1.0 / (GAMMA * mach**2)
    t0 = p0
    u = jnp.sin(x) * jnp.cos(y) * jnp.cos(z)
    v = -jnp.cos(x) * jnp.sin(y) * jnp.cos(z)
    w = jnp.zeros_like(u)
    p = p0 + (jnp.cos(2.0 * x) + jnp.cos(2.0 * y)) * (jnp.cos(2.0 * z) + 2.0) / 16.0
    return primitive_to_conserved(eos, jnp.stack((p / t0, u, v, w, p), axis=-1))


def run_kinetic_energy(n: int, mach: float) -> tuple[np.ndarray, np.ndarray]:
    """Return times ``0, 0.1, ..., 20`` and ``E_k(t)`` of the row on ``[0, 2 pi)^3`` (dt fixed a priori)."""
    eos = IdealGas(GAMMA, 1.0)
    model = get(KEY).factory(
        shape=(n, n, n),
        lower=(0.0,) * 3,
        upper=(2.0 * math.pi,) * 3,
        rules=((Periodic(), Periodic()),) * 3,
        gamma=GAMMA,
        gas_constant=1.0,
        mu=MU,
        prandtl=PRANDTL,
    )
    state0 = taylor_green_state(eos, n, mach)
    dt_max = float(model.max_stable_dt(state0, {}))
    every = math.ceil(RECORD_EVERY / (CFL * dt_max))
    n_snapshots = round(T_END / RECORD_EVERY)
    _, (ek,) = integrate(
        model,
        SSPRK3(),
        state0,
        t0=0.0,
        dt=RECORD_EVERY / every,
        n_snapshots=n_snapshots,
        recorder=SnapshotRecorder((KineticEnergy(),), every),
        params={},
        checkpoint_inner=False,
    )
    ek0 = float(KineticEnergy()(state0, 0.0, {}))
    times = RECORD_EVERY * np.arange(n_snapshots + 1)
    return times, np.concatenate(([ek0], np.asarray(ek, dtype=np.float64)))


def test_tgv_dissipation_compressibility_gap_and_band():
    """Benchmark: HiOCFD C3.5 TGV Re 1600 ``eps(t)`` vs the C3.5-named spectral DNS, Ma^2 checks (b), (c), P04-C10."""
    series = reference(f"{REF_KEY}.series")
    ref_peak = reference(f"{REF_KEY}.peak_dissipation")
    ref_peak_time = reference(f"{REF_KEY}.peak_time")
    table = np.asarray(series.value, dtype=np.float64)
    ref_t, ref_ek, ref_eps = table[:, 0], table[:, 1], table[:, 2]
    ma_hi, ma_lo = MACHS
    runs = [(ma_hi, n) for n in GRIDS] + [(ma_lo, GRIDS[-1])]
    d_peak: dict[tuple[float, int], float] = {}
    d_max: dict[tuple[float, int], float] = {}
    for mach, n in runs:
        times, ek = run_kinetic_energy(n, mach)
        assert np.all(np.isfinite(ek)), f"E_k(t) has non-finite entries (Ma {mach}, N {n})"
        eps = dissipation_from_energy(times, ek)
        d_peak[mach, n] = peak_deviation(eps, float(ref_peak.value))
        d_max[mach, n] = max_deviation(times, eps, ref_t, ref_eps, t_max=T_END)
        _log(
            {
                "kind": "p04_c10_run",
                "label": f"{REF_KEY}.Ma{mach}.N{n}",
                "d_peak": d_peak[mach, n],
                "ref_abs": abs(float(ref_peak.value)),
                "d_max_eps": d_max[mach, n],
                "d_max_ek": max_deviation(times, ek, ref_t, ref_ek, t_max=T_END),
                "ref_abs_ek": float(np.max(np.abs(ref_ek))),
                "peak_time": float(times[int(np.argmax(eps))]),
                "ref_peak_time": float(ref_peak_time.value),
            }
        )
    fine = GRIDS[-1]
    failures: list[str] = []
    g_peak = float("nan")
    for metric, d in (("peak", d_peak), ("max", d_max)):
        d_hi, d_lo = d[ma_hi, fine], d[ma_lo, fine]
        g = compressibility_term(d_hi, d_lo, ma_hi, ma_lo)
        if metric == "peak":
            g_peak = g
        levels = [d[ma_hi, n] for n in GRIDS]
        ok_b = ratio_check(d_hi, d_lo)
        ok_mono = monotone_check(levels)
        ok_grid = g >= 0.0 and grid_part_check(d_hi, g)
        _log(
            {
                "kind": "p04_c10_checks",
                "label": f"{REF_KEY}.{metric}",
                "d_hi": d_hi,
                "d_lo": d_lo,
                "ratio": d_hi / d_lo if d_lo > 0.0 else float("inf"),
                "ratio_window": [RATIO_LOW, RATIO_HIGH],
                "g": g,
                "grid_part": d_hi - g,
                "grid_part_bound": GRID_PART_FRACTION * g,
                "levels": levels,
                "ok_b": ok_b,
                "ok_monotone": ok_mono,
                "ok_grid_part": ok_grid,
            }
        )
        if not ok_b:
            failures.append(f"{metric}: check (b) ratio {d_hi:.4g} / {d_lo:.4g} outside [{RATIO_LOW}, {RATIO_HIGH}]")
        if not ok_mono:
            failures.append(f"{metric}: check (c) not decreasing over N {GRIDS}: {levels}")
        if not ok_grid:
            failures.append(f"{metric}: check (c) grid part {d_hi - g:.4g} > {GRID_PART_FRACTION} g, g = {g:.4g}")
    assert not failures, "; ".join(failures)
    assert_within_band(
        d_peak[ma_hi, fine], ref=0.0, band=peak_band(g_peak), band_kind=BAND_KIND, label=f"{REF_KEY}.peak_dissipation"
    )
