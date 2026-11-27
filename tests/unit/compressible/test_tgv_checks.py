"""Unit tests of the P04-C10 check helpers in tests/validation/compressible/test_tgv.py.

Law checked: the compressibility-gap model of the P04-C10 ruling (docs/decisions/references.md, "P04-C10
reference"; Phase 04 amendment 10), ``d(Ma, N) = C Ma^2 + e_h(N)`` with ``e_h`` shared by the two Mach runs, so
``g = Ma_hi^2 (d_hi - d_lo) / (Ma_hi^2 - Ma_lo^2)`` (``(4/3) (d(0.10) - d(0.05))``) recovers ``C Ma_hi^2`` exactly;
check (b) ``d(0.10) / d(0.05) in [3, 5]``; check (c) ``d(0.10, N)`` decreasing over N and
``d(0.10, 256) - g <= 0.5 g``; pass band ``d_peak <= 1.5 g_peak``. Synthetic histories carry a known
``C Ma^2 + e_h`` structure; each predicate also gets a case where it must fail. The helpers are float64 NumPy
post-processing (no JAX tracing), so the jit, vmap and gradient items of the checklist do not apply.
"""

import importlib.util
import pathlib
from types import ModuleType

import numpy as np
import pytest

from cfdlab.testing.tolerances import assert_roundoff

pytestmark = pytest.mark.unit


def _load_validation_module() -> ModuleType:
    path = pathlib.Path(__file__).resolve().parents[2] / "validation" / "compressible" / "test_tgv.py"
    spec = importlib.util.spec_from_file_location("p04_c10_tgv_validation", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tgv = _load_validation_module()

T = np.linspace(0.0, 20.0, 201)
EPS_REF = 0.0125 * np.exp(-(((T - 9.0) / 2.5) ** 2)) + 0.002  # a smooth peaked synthetic eps(t), peak 0.0145 at t = 9
C_PEAK = 0.4  # synthetic C in d = C Ma^2 + e_h
E_H = {64: 8e-4, 128: 3e-4, 256: 1e-4}  # synthetic shared grid parts


def _synthetic_d(mach: float, n: int) -> float:
    return C_PEAK * mach**2 + E_H[n]


def test_dissipation_from_energy_exact_on_quadratic():
    """Central differences are exact on quadratics: ``E_k = 1 - a t - b t^2`` gives ``eps = a + 2 b t``."""
    a, b = 0.01, 3e-4
    eps = tgv.dissipation_from_energy(T, 1.0 - a * T - b * T**2)
    assert eps.shape == T.shape
    assert eps.dtype == np.float64
    defect = float(np.max(np.abs(eps - (a + 2.0 * b * T))))
    assert_roundoff(defect, scale=a + 2.0 * b * 20.0, n_ops=200, dtype="float64", label="eps_quadratic")


def test_dissipation_from_energy_rejects_bad_input():
    """Invalid configuration: mismatched lengths, fewer than 3 samples or non-increasing times raise ValueError."""
    with pytest.raises(ValueError, match="equal length"):
        tgv.dissipation_from_energy(T, T[:-1])
    with pytest.raises(ValueError, match="at least 3"):
        tgv.dissipation_from_energy(T[:2], T[:2])
    with pytest.raises(ValueError, match="strictly increasing"):
        tgv.dissipation_from_energy(T[::-1], T)


def test_peak_deviation_hand_value():
    """``d_peak = |max eps - eps_peak_ref|``: a series shifted by +0.003 deviates by 0.003 at the peak."""
    d = tgv.peak_deviation(EPS_REF + 0.003, float(EPS_REF.max()))
    assert_roundoff(d - 0.003, scale=0.003, n_ops=4, dtype="float64", label="peak_dev")


def test_max_deviation_hand_value_and_window():
    """Max norm over ``t in [0, t_max]`` of ``|eps - interp(ref)|``; samples past t_max are excluded."""
    bump = np.where(T > 15.0, 0.01, 0.0) + np.where(T == 5.0, 0.002, 0.0)
    table = np.column_stack((T, EPS_REF))
    d_all = tgv.max_deviation(T, EPS_REF + bump, table[:, 0], table[:, 1], t_max=20.0)
    d_window = tgv.max_deviation(T, EPS_REF + bump, table[:, 0], table[:, 1], t_max=10.0)
    assert_roundoff(d_all - 0.01, scale=0.01, n_ops=8, dtype="float64", label="max_dev_all")
    assert_roundoff(d_window - 0.002, scale=0.002, n_ops=8, dtype="float64", label="max_dev_window")


def test_max_deviation_rejects_empty_window():
    """Invalid configuration: no computed sample inside the reference range and ``[0, t_max]`` raises ValueError."""
    with pytest.raises(ValueError, match="no computed sample"):
        tgv.max_deviation(T + 30.0, EPS_REF, T, EPS_REF, t_max=20.0)


def test_compressibility_term_recovers_c_ma2():
    """``g = (4/3) (d(0.10) - d(0.05))`` equals ``C (0.10)^2`` exactly on ``d = C Ma^2 + e_h``."""
    g = tgv.compressibility_term(_synthetic_d(0.10, 256), _synthetic_d(0.05, 256), 0.10, 0.05)
    assert_roundoff(g - C_PEAK * 0.01, scale=C_PEAK * 0.01, n_ops=8, dtype="float64", label="g_exact")
    factor = tgv.compressibility_term(1.0, 0.0, 0.10, 0.05)
    assert_roundoff(factor - 4.0 / 3.0, scale=4.0 / 3.0, n_ops=8, dtype="float64", label="g_factor")


def test_compressibility_term_rejects_bad_machs():
    """Invalid configuration: ``Ma_hi <= Ma_lo`` or a non-positive Mach number raises ValueError."""
    with pytest.raises(ValueError, match="Ma_hi > Ma_lo"):
        tgv.compressibility_term(1.0, 0.5, 0.05, 0.10)
    with pytest.raises(ValueError, match="Ma_hi > Ma_lo"):
        tgv.compressibility_term(1.0, 0.5, 0.10, 0.0)


def test_ratio_check_passes_on_ma2_and_fails_on_ratio_2():
    """Check (b): Ma^2 scaling with a small shared grid part gives a ratio near 4 (pass); a ratio of 2 fails."""
    d10, d05 = _synthetic_d(0.10, 256), _synthetic_d(0.05, 256)
    assert tgv.ratio_check(d10, d05)
    assert not tgv.ratio_check(2.0 * d05, d05)
    assert not tgv.ratio_check(6.0 * d05, d05)
    assert tgv.ratio_check(tgv.RATIO_LOW * d05, d05)
    assert tgv.ratio_check(tgv.RATIO_HIGH * d05, d05)


def test_monotone_check_passes_decreasing_and_fails_non_monotone():
    """Check (c), first part: ``d(0.10, N)`` strictly decreasing over N = 64, 128, 256; a rise fails."""
    assert tgv.monotone_check([_synthetic_d(0.10, n) for n in (64, 128, 256)])
    assert not tgv.monotone_check([5e-3, 6e-3, 4e-3])
    assert not tgv.monotone_check([5e-3, 5e-3, 4e-3])
    with pytest.raises(ValueError, match="at least 2"):
        tgv.monotone_check([1.0])


def test_grid_part_check_passes_small_and_fails_large_grid_part():
    """Check (c), second part: ``d(0.10, 256) - g <= 0.5 g`` holds for ``e_h = 0.25 g`` and fails for ``e_h = g``."""
    g = C_PEAK * 0.01
    assert tgv.grid_part_check(_synthetic_d(0.10, 256), g)
    assert tgv.grid_part_check(g + tgv.GRID_PART_FRACTION * g, g)
    assert not tgv.grid_part_check(2.0 * g, g)
    with pytest.raises(ValueError, match="non-negative"):
        tgv.grid_part_check(1.0, -1.0)


def test_peak_band_and_check():
    """Pass rule: band ``1.5 g_peak``; ``d_peak = g + e_h`` with ``e_h = 0.25 g`` passes, ``d_peak = 1.6 g`` fails."""
    g = C_PEAK * 0.01
    assert_roundoff(tgv.peak_band(g) - 1.5 * g, scale=g, n_ops=2, dtype="float64", label="band")
    assert tgv.peak_check(_synthetic_d(0.10, 256), g)
    assert not tgv.peak_check(1.6 * g, g)
    with pytest.raises(ValueError, match="non-negative"):
        tgv.peak_band(-g)


def test_ruling_constants():
    """The ruling constants (docs/decisions/references.md "P04-C10 reference"): [3, 5], 0.5 and 1.5."""
    assert (tgv.RATIO_LOW, tgv.RATIO_HIGH) == (3.0, 5.0)
    assert tgv.GRID_PART_FRACTION == 0.5
    assert tgv.PEAK_BAND_FACTOR == 1.5
    assert tgv.MACHS == (0.10, 0.05)
    assert tgv.GRIDS == (64, 128, 256)
    assert 1.0 + tgv.GRID_PART_FRACTION == tgv.PEAK_BAND_FACTOR
