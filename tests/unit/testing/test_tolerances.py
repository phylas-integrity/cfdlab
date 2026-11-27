"""Unit tests for cfdlab.testing.tolerances (criterion P00-C07)."""

import json

import numpy as np
import pytest

from cfdlab.testing import tolerances as tol

pytestmark = pytest.mark.unit


@pytest.fixture
def metrics(tmp_path, monkeypatch):
    """Redirect the metrics log to a temporary file."""
    path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("CFDLAB_METRICS", str(path))
    return path


def _records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_unit_roundoff_ieee():
    """IEEE 754 binary64/binary32 unit round-off is 2^-53 / 2^-24 (Higham 2002, Table 2.1)."""
    assert tol.unit_roundoff("float64") == 2.0**-53
    assert tol.unit_roundoff(np.float32) == 2.0**-24


def test_gamma_formula_and_domain():
    """gamma_n = n u / (1 - n u) (Higham 2002, Lemma 3.1); undefined for n u >= 1."""
    u = 2.0**-53
    assert tol.gamma(7, "float64") == 7 * u / (1 - 7 * u)
    with pytest.raises(ValueError, match="bound undefined"):
        tol.gamma(2**24, "float32")


def test_roundoff_atol_clamps_zero_scale():
    """A zero scale falls back to the smallest normal number, so atol stays positive."""
    assert tol.roundoff_atol(1, 0.0, "float64") == tol.C_ROUNDOFF * tol.gamma(1, "float64") * np.finfo(np.float64).tiny


def test_assert_roundoff_pass_fail_and_log(metrics):
    """Defects at the gamma_n bound pass, ten times larger fail; both log absolute magnitudes."""
    atol = tol.roundoff_atol(10, 2.0, "float64")
    tol.assert_roundoff(atol, scale=2.0, n_ops=10, dtype="float64", label="at_bound")
    with pytest.raises(tol.ToleranceError, match="defect"):
        tol.assert_roundoff(10 * atol, scale=2.0, n_ops=10, dtype="float64", label="over")
    recs = _records(metrics)
    assert [r["ok"] for r in recs] == [True, False]
    assert recs[1]["abs"] == 10 * atol
    assert recs[1]["ref_abs"] == 2.0
    assert recs[1]["tol"] == atol


def test_assert_array_roundoff(metrics):
    """Max-norm defect relative to max |b|: an ulp-level perturbation passes, 1e-6 fails."""
    b = np.linspace(1.0, 2.0, 5)
    tol.assert_array_roundoff(np.nextafter(b, 3.0), b, n_ops=1, dtype="float64", label="ulp")
    with pytest.raises(tol.ToleranceError):
        tol.assert_array_roundoff(b + 1e-6, b, n_ops=1, dtype="float64", label="big")


def test_observed_order_exact_power_law():
    """log-log slope of err = C h^p is p, globally and locally."""
    hs = [0.1, 0.05, 0.025, 0.0125]
    slope, local = tol.observed_order(hs, [3.0 * h**2 for h in hs])
    tol.assert_roundoff(slope - 2.0, scale=2.0, n_ops=64, dtype="float64", label="slope")
    for p in local:
        tol.assert_roundoff(p - 2.0, scale=2.0, n_ops=64, dtype="float64", label="local")


def test_convergence_order_pass(metrics):
    """Exact second-order errors pass with expected=2."""
    hs = [2.0**-k for k in range(3, 8)]
    tol.assert_convergence_order(hs, [h**2 for h in hs], expected=2.0, reference_abs=1.0, label="p2")
    rec = _records(metrics)[-1]
    assert rec["ok"] is True
    assert rec["dropped"] == []


def test_convergence_order_wrong_order_fails():
    """Second-order errors fail when fourth order is claimed."""
    hs = [2.0**-k for k in range(3, 8)]
    with pytest.raises(tol.ToleranceError, match="observed order"):
        tol.assert_convergence_order(hs, [h**2 for h in hs], expected=4.0, reference_abs=1.0, label="p4")


def test_convergence_order_unsorted_input():
    """Level order does not matter: levels are sorted by h before fitting."""
    hs = [2.0**-k for k in (5, 3, 7, 4, 6)]
    tol.assert_convergence_order(hs, [h**3 for h in hs], expected=3.0, reference_abs=1.0, label="unsorted")


def test_convergence_order_plateau_exclusion(metrics):
    """Levels below 100 x the round-off floor are dropped and logged; the rest still fit."""
    hs = [2.0**-k for k in range(2, 6)] + [2.0**-10, 2.0**-11]
    errs = [h**4 for h in hs[:4]] + [1e-16, 1e-16]
    tol.assert_convergence_order(hs, errs, expected=4.0, reference_abs=1.0, label="plateau")
    assert _records(metrics)[-1]["dropped"] == [2.0**-10, 2.0**-11]


def test_convergence_order_too_few_levels():
    """Fewer than MIN_LEVELS asymptotic levels is an error, not a pass."""
    hs = [0.1, 0.05, 0.025]
    with pytest.raises(tol.ToleranceError, match="only 2 levels"):
        tol.assert_convergence_order(hs, [1e-2, 1e-3, 1e-16], expected=2.0, reference_abs=1.0, label="few")


def test_convergence_order_non_monotone_fails():
    """A non-monotone error sequence fails even if the fitted slope is right."""
    hs = [0.1, 0.05, 0.025, 0.0125, 0.00625]
    errs = [h**2 for h in hs]
    errs[2], errs[3] = errs[3] * 1.01, errs[2]
    with pytest.raises(tol.ToleranceError, match="monotone=False"):
        tol.assert_convergence_order(hs, errs, expected=2.0, reference_abs=1.0, label="nonmono")


def test_exponential_convergence(metrics):
    """Err = exp(-N/2) is log-linear in N (spectral accuracy); growing errors fail."""
    ns = [4, 8, 12, 16, 20]
    tol.assert_exponential_convergence(ns, [np.exp(-0.5 * n) for n in ns], reference_abs=1.0, label="exp")
    assert _records(metrics)[-1]["ok"] is True
    with pytest.raises(tol.ToleranceError, match="rate"):
        tol.assert_exponential_convergence(ns, [np.exp(0.1 * n) for n in ns], reference_abs=1.0, label="grow")
    with pytest.raises(tol.ToleranceError, match="fewer than"):
        tol.assert_exponential_convergence(ns, [1e-17] * 5, reference_abs=1.0, label="floor")


def test_taylor_slopes(metrics):
    """Taylor remainders: |J(u+h du) - J(u)| = O(h), minus the gradient term = O(h^2)."""
    hs = [1e-2 / 2**k for k in range(5)]
    tol.assert_taylor_slopes(hs, [3 * h for h in hs], [5 * h**2 for h in hs], scale=1.0, label="ok")
    with pytest.raises(tol.ToleranceError, match="Taylor slopes"):
        tol.assert_taylor_slopes(hs, [3 * h for h in hs], [5 * h for h in hs], scale=1.0, label="bad_grad")
    with pytest.raises(tol.ToleranceError, match="round-off floor"):
        tol.assert_taylor_slopes(hs, [3 * h for h in hs], [1e-17] * 5, scale=1.0, label="floor")
    assert [r["ok"] for r in _records(metrics)] == [True, False, False]


def test_within_band(metrics):
    """|value - ref| <= band passes; outside fails; band_kind is logged."""
    tol.assert_within_band(1.05, ref=1.0, band=0.1, label="in", band_kind="published")
    with pytest.raises(tol.ToleranceError, match="outside"):
        tol.assert_within_band(1.2, ref=1.0, band=0.1, label="out", band_kind="proposed")
    assert _records(metrics)[-1]["band_kind"] == "proposed"


def test_statistical():
    """Sample mean of N(0, 1) draws (seed 0, n=1000) is within 5 SE of 0 and far from 1."""
    s = np.random.default_rng(0).normal(size=1000)
    tol.assert_statistical(s, target=0.0, label="mean0")
    with pytest.raises(tol.ToleranceError, match="SE"):
        tol.assert_statistical(s, target=1.0, label="mean1")


def test_log_records_test_id(metrics):
    """Every record carries the pytest node id of the test that made it."""
    tol.assert_within_band(0.0, ref=0.0, band=0.0, label="id", band_kind="published")
    assert _records(metrics)[-1]["test"].endswith("test_log_records_test_id")


def test_assert_positive_passes_and_logs(metrics):
    """Sign condition of an admissible Euler state (Toro 2009 ch. 3): strictly positive finite values pass."""
    tol.assert_positive(np.array([3.0, 1.0e-300, 2.0]), scale=3.0, label="pos.ok")
    rec = _records(metrics)[-1]
    assert rec["kind"] == "positive"
    assert rec["ok"] is True
    assert rec["min"] == 1.0e-300
    assert rec["argmin"] == 1
    assert rec["n_nonfinite"] == 0
    assert rec["ref_abs"] == 3.0
    assert rec["label"] == "pos.ok"


@pytest.mark.parametrize(
    ("values", "vmin", "argmin", "n_nonfinite"),
    [
        ([1.0, 0.0, 2.0], 0.0, 1, 0),
        ([1.0, -7.38e-3, 2.0], -7.38e-3, 1, 0),
        ([1.0, np.nan, 2.0], 1.0, 0, 1),
        ([1.0, np.inf, 2.0], 1.0, 0, 1),
        ([1.0, -np.inf, 2.0], -np.inf, 1, 1),
    ],
    ids=["zero", "negative", "nan", "inf", "neg-inf"],
)
def test_assert_positive_fails_on_zero_negative_and_nonfinite(metrics, values, vmin, argmin, n_nonfinite):
    """Zero, negative, NaN and inf entries fail; NaN is never skipped by the minimum (Perthame and Shu 1996)."""
    with pytest.raises(tol.ToleranceError, match=r"pos.bad"):
        tol.assert_positive(np.array(values), scale=2.0, label="pos.bad")
    rec = _records(metrics)[-1]
    assert rec["ok"] is False
    assert rec["min"] == vmin
    assert rec["argmin"] == argmin
    assert rec["n_nonfinite"] == n_nonfinite


@pytest.mark.parametrize("values", [[], [np.nan, np.nan]], ids=["empty", "all-nan"])
def test_assert_positive_empty_and_all_nan_fail_with_nan_record(metrics, values):
    """Empty input and all-NaN input fail with ToleranceError (no NumPy error escapes) and log min = nan."""
    with pytest.raises(tol.ToleranceError, match=r"pos.none"):
        tol.assert_positive(np.array(values, float), scale=1.0, label="pos.none")
    rec = _records(metrics)[-1]
    assert rec["ok"] is False
    assert np.isnan(rec["min"])
    assert rec["argmin"] == -1


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_golden_tolerances_atol_is_roundoff_atol_of_own_scale(metrics, dtype):
    """Forward error bound per golden column (Higham 2002, Lemma 3.1).

    atol is C gamma(n_ops) scale_column and rtol is zero.
    """
    scales = {"rho_min": 1.0, "p_min": 0.25, "E_total": 350.0, "zero_field": 0.0}
    out = tol.golden_tolerances(scales, n_ops=1000, dtype=dtype)
    assert list(out) == list(scales)
    tiny = float(np.finfo(np.dtype(dtype)).tiny)
    for column, scale in scales.items():
        assert out[column] == {"atol": tol.roundoff_atol(1000, scale, dtype), "rtol": 0.0}
        assert out[column]["atol"] == tol.C_ROUNDOFF * tol.gamma(1000, dtype) * max(scale, tiny)
    assert out["rho_min"]["atol"] < out["E_total"]["atol"]
    assert out["zero_field"]["atol"] > 0.0


def test_golden_tolerances_logs_one_record_per_column(metrics):
    """Every tolerance handed to num_regression is logged (kind golden_tol, label, atol, n_ops, ref_abs, dtype)."""
    out = tol.golden_tolerances({"a": 2.0, "b": 0.5}, n_ops=64, dtype=np.float32)
    recs = [r for r in _records(metrics) if r["kind"] == "golden_tol"]
    assert [r["label"] for r in recs] == ["a", "b"]
    for rec in recs:
        assert rec["atol"] == out[rec["label"]]["atol"]
        assert rec["n_ops"] == 64
        assert rec["dtype"] == "float32"
    assert [r["ref_abs"] for r in recs] == [2.0, 0.5]


@pytest.mark.parametrize(
    "scales",
    [{}, {"a": 1.0, "b": float("nan")}, {"a": float("inf")}, {"a": 1.0, "b": -1.0e-3}],
    ids=["empty", "nan", "inf", "negative"],
)
def test_golden_tolerances_rejects_bad_scales(metrics, scales):
    """An empty mapping or a non-finite or negative scale raises ValueError before any record is logged."""
    with pytest.raises(ValueError, match=r"golden_tolerances"):
        tol.golden_tolerances(scales, n_ops=10, dtype="float64")
    assert not metrics.exists()
