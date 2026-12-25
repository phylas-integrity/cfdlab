"""Unit tests for cfdlab.testing.tolerances (criterion P00-C07)."""

import json
import time
from fractions import Fraction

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


# ---------------------------------------------------------------------------------------------------------------
# Mutation-hardening tests: every log record is checked field by field, each at-the-boundary comparison is pinned,
# and the dtype / float-coercion arguments are exercised with inputs on which a dropped argument changes the result.
# ---------------------------------------------------------------------------------------------------------------


def _core(rec):
    """Return a log record without its volatile fields (test id, wall-clock time)."""
    return {k: v for k, v in rec.items() if k not in ("test", "time")}


def _ols(x, y):
    """Closed-form least squares: slope, intercept and R^2 of y against x (independent of np.polyfit)."""
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / sxx
    icpt = my - slope * mx
    ss_res = sum((b - (slope * a + icpt)) ** 2 for a, b in zip(x, y, strict=True))
    ss_tot = sum((b - my) ** 2 for b in y)
    return slope, icpt, 1.0 - ss_res / ss_tot


class _Near:
    """Equality up to the round-off bound of n_ops operations on values of size ``scale`` (tolerances.roundoff_atol)."""

    def __init__(self, ref, scale=1.0, n_ops=1000):
        self.ref = np.asarray(ref, float)
        self.atol = tol.roundoff_atol(n_ops, max(scale, float(np.max(np.abs(self.ref)))), "float64")

    def __eq__(self, other):
        other = np.asarray(other, float)
        return other.shape == self.ref.shape and bool(np.all(np.abs(other - self.ref) <= self.atol))

    __hash__ = None  # type: ignore[assignment]  # why: comparison helper, never hashed

    def __repr__(self):
        return f"_Near({self.ref.tolist()}, atol={self.atol:.3e})"


def _all_floats(values):
    return all(type(v) is float for v in values)


def test_metrics_path_default_is_artifacts_file_in_cwd(tmp_path, monkeypatch):
    """Without CFDLAB_METRICS the log goes to artifacts/test_metrics.jsonl, spelled exactly so (lower case)."""
    monkeypatch.delenv("CFDLAB_METRICS", raising=False)
    monkeypatch.chdir(tmp_path)
    assert tol._metrics_path().parts == ("artifacts", "test_metrics.jsonl")
    tol._log({"a": 1})
    assert [p.name for p in tmp_path.iterdir()] == ["artifacts"]
    assert [p.name for p in (tmp_path / "artifacts").iterdir()] == ["test_metrics.jsonl"]


def test_log_creates_nested_parents_and_appends_twice(tmp_path, monkeypatch):
    """The log creates missing parent directories (parents=True) and tolerates an existing one (exist_ok=True)."""
    path = tmp_path / "a" / "b" / "m.jsonl"
    monkeypatch.setenv("CFDLAB_METRICS", str(path))
    tol._log({"i": 1})
    tol._log({"i": 2})
    assert [r["i"] for r in _records(path)] == [1, 2]


def test_log_test_field_is_first_token_of_pytest_current_test(metrics, monkeypatch):
    """The test id is the text before the first single space; split on any whitespace would cut it earlier."""
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "t.py::case\t[a b] (call)")
    tol._log({})
    # Derived: "t.py::case\t[a" is the part before the first " " (the tab is not a separator for split(" ")).
    assert _records(metrics)[-1]["test"] == "t.py::case\t[a"


def test_log_test_field_empty_without_pytest_current_test(metrics, monkeypatch):
    """With PYTEST_CURRENT_TEST unset the id is the empty string (not None, not a placeholder)."""
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    tol._log({})
    assert _records(metrics)[-1]["test"] == ""


def test_log_time_field_and_json_coercion(metrics):
    """Each record has a float wall-clock 'time' and numpy scalars are serialised via float()."""
    t0 = time.time()
    tol._log({"f32": np.float32(0.5), "i64": np.int64(3)})
    t1 = time.time()
    rec = _records(metrics)[-1]
    assert t0 <= rec["time"] <= t1
    assert rec["f32"] == 0.5
    assert rec["i64"] == 3.0
    assert set(rec) == {"test", "time", "f32", "i64"}


def test_log_caller_fields_override_defaults(metrics):
    """Caller-supplied keys win over the default 'test' and 'time' (record is built defaults first)."""
    tol._log({"test": "mine", "time": -1.0})
    rec = _records(metrics)[-1]
    assert rec["test"] == "mine"
    assert rec["time"] == -1.0


def test_assert_roundoff_record_float32_exact(metrics):
    """float32 bound: defect 5e-6 passes at scale 2, n_ops 10 (bound 10 gamma_10 2, about 1.2e-5) and is logged in full.

    The float64 bound for the same call is ~4e-14, so a dropped dtype argument would fail this call.
    """
    tol.assert_roundoff(5e-6, scale=2.0, n_ops=10, dtype=np.float32, label="f32")
    assert _core(_records(metrics)[-1]) == {
        "kind": "roundoff",
        "label": "f32",
        "abs": 5e-6,
        "ref_abs": 2.0,
        "tol": tol.roundoff_atol(10, 2.0, "float32"),
        "n_ops": 10,
        "dtype": "float32",
        "ok": True,
    }
    with pytest.raises(tol.ToleranceError, match=r"f32bad: \|defect\|=1\.000e-04 > atol=[0-9]\.192e-05"):
        tol.assert_roundoff(1e-4, scale=2.0, n_ops=10, dtype=np.float32, label="f32bad")


def test_assert_array_roundoff_passes_dtype_and_label(metrics):
    """Array defect 1e-6 against max|b| = 4 is under the float32 bound (~2.4e-6) but over the float64 one."""
    b = np.array([1.0, 2.0, 4.0])
    a = b + np.array([0.0, 1e-6, 0.5e-6])
    tol.assert_array_roundoff(a, b, n_ops=1, dtype="float32", label="arr")
    rec = _core(_records(metrics)[-1])
    assert rec["label"] == "arr"
    assert rec["dtype"] == "float32"
    assert rec["ref_abs"] == 4.0
    assert rec["tol"] == tol.roundoff_atol(1, 4.0, "float32")
    assert rec["abs"] == _Near(1e-6)
    assert rec["ok"] is True


def test_observed_order_accepts_exact_rationals():
    """Fractions are coerced to float before log (an object array would break np.log): err = h^2 gives slope 2."""
    hs = np.array([Fraction(1, 2), Fraction(1, 4), Fraction(1, 8)], dtype=object)
    errs = np.array([h**2 for h in hs], dtype=object)
    slope, local = tol.observed_order(hs, errs)
    assert slope == _Near(2.0)
    assert local == _Near([2.0, 2.0])


def test_convergence_order_record_float32_with_three_levels(metrics):
    """Int inputs, float32, reference 2e4, three kept levels: every logged field is checked.

    Derived: h = 8, 4, 2, 1 with err = h^2 = 64, 16, 4, 1. The float32 floor is 100 * 10 * gamma_1(float32) * 2e4
    ~ 1.19, so err 1 (h = 1) is dropped and exactly MIN_LEVELS = 3 remain; their slope is exactly 2. The
    float64 floor (~2e-3) would keep all four, so a dropped dtype changes 'dropped', and n_ops_hint defaults to 1.
    """
    hs, errs = np.array([1, 8, 2, 4]), np.array([1, 64, 4, 16])
    tol.assert_convergence_order(hs, errs, expected=2.0, reference_abs=2e4, label="rec", dtype=np.float32)
    rec = _core(_records(metrics)[-1])
    assert _all_floats(rec["hs"])
    assert _all_floats(rec["errs"])
    assert rec == {
        "kind": "order",
        "label": "rec",
        "hs": [8.0, 4.0, 2.0, 1.0],
        "errs": [64.0, 16.0, 4.0, 1.0],
        "ref_abs": 2e4,
        "floor": 100.0 * tol.roundoff_atol(1, 2e4, "float32"),
        "dropped": [1.0],
        "expected": 2.0,
        "dtype": "float32",
        "observed": _Near(2.0),
        "local": _Near([2.0, 2.0]),
        "monotone": True,
        "ok": True,
    }


def test_convergence_order_error_exactly_at_floor_is_dropped(metrics):
    """An error equal to the floor is not asymptotic (strict >): it is dropped and the other four still fit."""
    floor = 100.0 * tol.roundoff_atol(1, 1.0, "float64")
    hs = [0.5, 0.25, 0.125, 0.0625, 0.03125]
    errs = [h**2 for h in hs[:4]] + [floor]
    tol.assert_convergence_order(hs, errs, expected=2.0, reference_abs=1.0, label="atfloor")
    rec = _records(metrics)[-1]
    assert rec["floor"] == floor
    assert rec["dropped"] == [0.03125]


def test_convergence_order_too_few_levels_record(metrics):
    """The failing record is complete: ok False and the reason string, with the sorted data and the floor."""
    hs = [0.1, 0.05, 0.025]
    errs = [1e-2, 1e-3, 1e-16]
    with pytest.raises(tol.ToleranceError, match=r"few: only 2 levels above round-off floor 1\.110e-13"):
        tol.assert_convergence_order(hs, errs, expected=2.0, reference_abs=1.0, label="few")
    assert _core(_records(metrics)[-1]) == {
        "kind": "order",
        "label": "few",
        "hs": hs,
        "errs": errs,
        "ref_abs": 1.0,
        "floor": 100.0 * tol.roundoff_atol(1, 1.0, "float64"),
        "dropped": [0.025],
        "expected": 2.0,
        "dtype": "float64",
        "ok": False,
        "reason": "too few asymptotic levels",
    }


def test_convergence_order_equal_consecutive_errors_not_monotone(metrics):
    """Errors [4, 2, 2, 1] at h = 8, 4, 2, 1 are flat once, so not strictly decreasing.

    Derived: with x = log h = ln2 (3, 2, 1, 0) and y = log err = ln2 (2, 1, 1, 0), slope = Sxy/Sxx = 3/5 = 0.6,
    so expected = 0.6 is met exactly and only the monotonicity condition can fail.
    """
    with pytest.raises(tol.ToleranceError, match="monotone=False"):
        tol.assert_convergence_order(
            np.array([8, 4, 2, 1]), np.array([4, 2, 2, 1]), expected=0.6, reference_abs=1.0, label="flat"
        )
    rec = _records(metrics)[-1]
    assert rec["observed"] == _Near(0.6)
    assert rec["monotone"] is False
    assert rec["ok"] is False


def test_convergence_order_slack_is_inclusive(metrics, monkeypatch):
    """|p - expected| equal to ORDER_SLACK passes (<=): the slack is set to the observed deviation itself."""
    hs, errs = np.array([8, 4, 2, 1]), np.array([1000, 300, 100, 20])
    p, _ = tol.observed_order([8.0, 4.0, 2.0, 1.0], [1000.0, 300.0, 100.0, 20.0])
    monkeypatch.setattr(tol, "ORDER_SLACK", abs(p - 4.0))
    tol.assert_convergence_order(hs, errs, expected=4.0, reference_abs=1.0, label="edge")
    assert _records(metrics)[-1]["ok"] is True


def test_convergence_order_failure_message_rounds_local_slopes_to_three_places():
    """Local slopes are log2 of the successive error ratios 10/3, 3, 5 = 1.7370, 1.5850, 2.3219 -> 3 places."""
    with pytest.raises(tol.ToleranceError) as exc:
        tol.assert_convergence_order(
            np.array([8, 4, 2, 1]), np.array([1000, 300, 100, 20]), expected=4.0, reference_abs=1.0, label="msg"
        )
    assert "(local [1.737, 1.585, 2.322])" in str(exc.value)
    assert "expected 4.0 +/- 0.15, monotone=True" in str(exc.value)


def test_exponential_convergence_record_float32(metrics):
    """Int ns, float32: floor 100 * gamma_1 * 1 = 5.96e-5 keeps errs 1, 0.1, 0.01, 8e-5 and drops 1e-7.

    The float64 floor (1.1e-13) would keep 1e-7 too and the n=2 floor (1.19e-4) would drop 8e-5, so either changes
    the fit. Expected rate, intercept-free R^2 come from the closed-form least squares on (n, ln err) for n = 1..4.
    """
    ns = np.array([1, 2, 3, 4, 5])
    errs = [1.0, 0.1, 0.01, 8e-5, 1e-7]
    tol.assert_exponential_convergence(ns, errs, reference_abs=1.0, label="e32", dtype="float32")
    slope, _, r2 = _ols([1.0, 2.0, 3.0, 4.0], [float(np.log(e)) for e in errs[:4]])
    assert _core(_records(metrics)[-1]) == {
        "kind": "exp_order",
        "label": "e32",
        "ns": [1.0, 2.0, 3.0, 4.0, 5.0],
        "errs": errs,
        "rate": _Near(slope),
        "r2": _Near(r2),
        "ok": True,
    }


def test_exponential_convergence_exactly_three_levels_and_integer_inputs(metrics):
    """Int ns and errs: exactly MIN_LEVELS = 3 kept levels is enough; err = 10^(4-n) has rate -ln 10 and R^2 1."""
    tol.assert_exponential_convergence(np.array([1, 2, 3]), np.array([100, 10, 1]), reference_abs=1.0, label="ints")
    rec = _core(_records(metrics)[-1])
    assert _all_floats(rec["ns"])
    assert _all_floats(rec["errs"])
    assert rec["rate"] == _Near(-np.log(10.0))
    assert rec["r2"] == _Near(1.0)
    assert rec["ok"] is True


def test_exponential_convergence_error_at_floor_is_dropped(metrics):
    """An error exactly equal to the floor is dropped (strict >), leaving the clean rate -0.5 over n = 4, 8, 12."""
    floor = 100.0 * tol.roundoff_atol(1, 1.0, "float64")
    ns = [4, 8, 12, 16]
    errs = [float(np.exp(-0.5 * n)) for n in ns[:3]] + [floor]
    tol.assert_exponential_convergence(ns, errs, reference_abs=1.0, label="atfloor")
    rec = _records(metrics)[-1]
    assert rec["rate"] == _Near(-0.5)
    assert rec["r2"] == _Near(1.0)


def test_exponential_convergence_too_few_levels_record(metrics):
    """The failing record carries kind, label, the data and ok False; message cites the floor."""
    ns, errs = [1, 2, 3, 4], [1.0, 0.5, 1e-17, 1e-18]
    with pytest.raises(tol.ToleranceError, match=r"few: fewer than 3 levels above floor 1\.110e-13"):
        tol.assert_exponential_convergence(ns, errs, reference_abs=1.0, label="few")
    assert _core(_records(metrics)[-1]) == {
        "kind": "exp_order",
        "label": "few",
        "ns": [1.0, 2.0, 3.0, 4.0],
        "errs": errs,
        "ok": False,
    }


def test_exponential_convergence_r2_formula_and_boundary(metrics, monkeypatch):
    """Noisy data with hand-derived fit: n = 0..3, ln err = (0, -1, -1, -2).

    Derived: mean n 1.5, mean y -1, Sxy = -3, Sxx = 5, so slope = -0.6 and intercept = -0.1; residuals
    (0.1, -0.3, 0.3, -0.1) give SS_res = 0.2, SS_tot = 2, R^2 = 0.9 < 0.95, so the call fails. An R^2 exactly at
    MIN_R2_EXP then passes (>=).
    """
    ns = [0, 1, 2, 3]
    errs = [1.0, float(np.exp(-1.0)), float(np.exp(-1.0)), float(np.exp(-2.0))]
    with pytest.raises(tol.ToleranceError, match=r"rate -6\.000e-01, R\^2 0\.900"):
        tol.assert_exponential_convergence(ns, errs, reference_abs=1.0, label="noisy")
    rec = _core(_records(metrics)[-1])
    assert rec["rate"] == _Near(-0.6)
    assert rec["r2"] == _Near(0.9)
    assert rec["ok"] is False
    monkeypatch.setattr(tol, "MIN_R2_EXP", rec["r2"])
    tol.assert_exponential_convergence(ns, errs, reference_abs=1.0, label="noisy_edge")
    assert _records(metrics)[-1]["ok"] is True


def test_exponential_convergence_zero_slope_fails(metrics, monkeypatch):
    """A fit with slope exactly 0 must fail (slope < 0, not slope <= 0).

    The data (n = -1, 0, 1 with errs 0.5, 0.25, 0.5) have least-squares slope 0 in exact arithmetic, but np.polyfit
    returns about +-1e-17 depending on the platform LAPACK (it passed on Windows and failed on Linux CI). The fit is
    therefore pinned to exactly (0, ln 0.5) so that only the strict comparison decides. R^2 is then negative; the R^2
    threshold is lowered below it so that it does not decide.
    """
    real_polyfit = np.polyfit

    def exact_flat_fit(x, y, deg):
        assert deg == 1
        _ = real_polyfit(x, y, deg)
        return np.array([0.0, float(np.log(0.5))])

    monkeypatch.setattr(tol.np, "polyfit", exact_flat_fit)
    monkeypatch.setattr(tol, "MIN_R2_EXP", -10.0)
    with pytest.raises(tol.ToleranceError, match="rate"):
        tol.assert_exponential_convergence([-1, 0, 1], [0.5, 0.25, 0.5], reference_abs=1.0, label="flat")
    assert _records(metrics)[-1]["rate"] == 0.0


@pytest.mark.parametrize(
    ("value", "n"),
    [(1e-2, 4), (2.2e-7, 5), (2.401025280511816e-12, 5)],
    ids=["exact_zero_variance", "mean_rounds_r2_0p8", "mean_rounds_passed_before"],
)
def test_exponential_convergence_identical_errors_fail(metrics, value, n):
    """Identical kept errors show no decay and must fail with ToleranceError (docs/decisions/tolerances.md, 2026-12-24).

    Before the fix, four errors of 1e-2 raised ZeroDivisionError (R^2 = 0/0), and when ln(err).mean() rounds off the
    common value the total sum of squares is of order 1e-29: five errors of 2.2e-7 gave R^2 0.80, and five of
    2.401025280511816e-12 gave R^2 1.0 with slope about -1e-16 and passed.
    """
    with pytest.raises(tol.ToleranceError, match="flat"):
        tol.assert_exponential_convergence(list(range(1, n + 1)), [value] * n, reference_abs=1.0, label="flat")
    rec = _records(metrics)[-1]
    assert rec["r2"] == 0.0
    assert rec["ok"] is False


def test_exponential_convergence_identical_errors_fail_on_flat_check_alone(metrics, monkeypatch):
    """With MIN_R2_EXP lowered to -10 the R^2 test cannot reject, so only the flat check decides."""
    monkeypatch.setattr(tol, "MIN_R2_EXP", -10.0)
    with pytest.raises(tol.ToleranceError, match="flat"):
        tol.assert_exponential_convergence(
            [1, 2, 3, 4, 5], [2.401025280511816e-12] * 5, reference_abs=1.0, label="flat"
        )
    assert _records(metrics)[-1]["ok"] is False


def test_taylor_record_float32_and_floor_scaling(metrics):
    """Int hs/r0, float32, scale 3e4: floor = 100 * 10 * gamma_1(float32) * 3e4 ~ 1.79, n_ops = 1 (not 2: 3.58).

    Derived: r1 = (256, 64, 16, 3, 1.2) at h = 16, 8, 4, 2, 1. 1.2 is below the float32 floor and is dropped
    (float64 would keep it); 3 sits between the n=1 and n=2 floors and is kept. p1 is the closed-form slope of
    ln r1 on ln h over the four kept points; p0 = 1 for r0 = h.
    """
    hs, r0, r1 = np.array([16, 8, 4, 2, 1]), np.array([16, 8, 4, 2, 1]), [256.0, 64.0, 16.0, 3.0, 1.2]
    tol.assert_taylor_slopes(hs, r0, r1, scale=3e4, label="t32", dtype="float32")
    p1, _, _ = _ols([float(np.log(h)) for h in hs[:4]], [float(np.log(r)) for r in r1[:4]])
    rec = _core(_records(metrics)[-1])
    assert _all_floats(rec["hs"])
    assert _all_floats(rec["r0"])
    assert rec == {
        "kind": "taylor",
        "label": "t32",
        "hs": [16.0, 8.0, 4.0, 2.0, 1.0],
        "r0": [16.0, 8.0, 4.0, 2.0, 1.0],
        "r1": r1,
        "p0": _Near(1.0),
        "p1": _Near(p1),
        "scale": 3e4,
        "ok": True,
    }
    assert abs(p1 - 2.0) > 0.1  # the kept deviating point is what makes the floor test discriminating


def test_taylor_integer_first_order_remainder(metrics):
    """Int r1 is coerced to float in the log: hs = (8, 4, 2, 1), r0 = h, r1 = h^2 gives p0 = 1, p1 = 2."""
    tol.assert_taylor_slopes(
        np.array([8, 4, 2, 1]), np.array([8, 4, 2, 1]), np.array([64, 16, 4, 1]), scale=1.0, label="ints"
    )
    rec = _core(_records(metrics)[-1])
    assert _all_floats(rec["r1"])
    assert rec["p1"] == _Near(2.0)


def test_taylor_level_at_floor_dropped_and_three_levels_enough(metrics):
    """r1 = (5h^2 x3, floor, 1e-17): only the first three exceed the floor (strict >), and three suffice."""
    floor = 100.0 * tol.roundoff_atol(1, 1.0, "float64")
    hs = [1e-2 / 2**k for k in range(5)]
    r1 = [5 * h**2 for h in hs[:3]] + [floor, 1e-17]
    tol.assert_taylor_slopes(hs, [3 * h for h in hs], r1, scale=1.0, label="edge")
    rec = _records(metrics)[-1]
    assert rec["ok"] is True
    assert rec["p1"] == _Near(2.0)


def test_taylor_too_few_levels_record(metrics):
    """The failing record is complete, with ok False, and the message names the floor."""
    hs = [1e-2 / 2**k for k in range(4)]
    r0, r1 = [3 * h for h in hs], [5 * h**2 for h in hs[:2]] + [1e-17, 1e-18]
    with pytest.raises(tol.ToleranceError, match=r"few: first-order remainder hits round-off floor 1\.110e-13"):
        tol.assert_taylor_slopes(hs, r0, r1, scale=1.0, label="few")
    assert _core(_records(metrics)[-1]) == {"kind": "taylor", "label": "few", "hs": hs, "r0": r0, "r1": r1, "ok": False}


def test_taylor_slack_inclusive_for_zeroth_order(metrics, monkeypatch):
    """r0 = h^1.5 has p0 = 1.5; with ORDER_SLACK = |p0 - 1| the zeroth-order check passes at equality (<=)."""
    hs = [1e-2 / 2**k for k in range(5)]
    r0 = [h**1.5 for h in hs]
    p0, _ = tol.observed_order(hs, r0)
    monkeypatch.setattr(tol, "ORDER_SLACK", abs(p0 - 1.0))
    tol.assert_taylor_slopes(hs, r0, [5 * h**2 for h in hs], scale=1.0, label="edge0")
    assert _records(metrics)[-1]["ok"] is True


def test_taylor_slack_inclusive_for_first_order(metrics, monkeypatch):
    """r1 = h^2.5 has p1 = 2.5; with ORDER_SLACK = |p1 - 2| the first-order check passes at equality (<=)."""
    hs = [1e-2 / 2**k for k in range(5)]
    r1 = [h**2.5 for h in hs]
    p1, _ = tol.observed_order(hs, r1)
    monkeypatch.setattr(tol, "ORDER_SLACK", abs(p1 - 2.0))
    tol.assert_taylor_slopes(hs, [3 * h for h in hs], r1, scale=1.0, label="edge1")
    assert _records(metrics)[-1]["ok"] is True


def test_within_band_records_are_complete(metrics):
    """Pass and fail records carry label, value, ref, band, band_kind and ok; the message lists value, ref, band."""
    tol.assert_within_band(1.05, ref=1.0, band=0.1, label="in", band_kind="published")
    with pytest.raises(tol.ToleranceError, match=r"out: value 1\.2 outside 1 \+/- 0\.1 \(proposed\)"):
        tol.assert_within_band(1.2, ref=1.0, band=0.1, label="out", band_kind="proposed")
    assert [_core(r) for r in _records(metrics)] == [
        {"kind": "band", "label": "in", "value": 1.05, "ref": 1.0, "band": 0.1, "band_kind": "published", "ok": True},
        {"kind": "band", "label": "out", "value": 1.2, "ref": 1.0, "band": 0.1, "band_kind": "proposed", "ok": False},
    ]


def test_statistical_record_boundary_and_sign(metrics):
    """Samples (2, 2, 2, -2) with N_SIGMA = 5.

    Derived: mean 1, deviations (1, 1, 1, -3), sum of squares 12, sample std sqrt(12/3) = 2,
    SE = 2 / sqrt(4) = 1. Target 6 sits exactly N_SIGMA * SE = 5 from the mean, so it passes (<=); target -4
    is 5 away only when the sign of the mean is respected; 6.5 is 5.5 SE away and fails.
    """
    s = [2.0, 2.0, 2.0, -2.0]
    tol.assert_statistical(s, target=6.0, label="edge")
    tol.assert_statistical(s, target=-4.0, label="edge_neg")
    with pytest.raises(tol.ToleranceError, match=r"far: mean 1 vs target 6\.5, SE 1, n=4"):
        tol.assert_statistical(s, target=6.5, label="far")
    base = {"kind": "stat", "n": 4, "mean": 1.0, "se": 1.0}
    assert [_core(r) for r in _records(metrics)] == [
        {**base, "label": "edge", "target": 6.0, "ok": True},
        {**base, "label": "edge_neg", "target": -4.0, "ok": True},
        {**base, "label": "far", "target": 6.5, "ok": False},
    ]
    # target + mean = 7 would exceed 5 SE: a sign flip on the mean is caught by the first two calls.


def test_statistical_accepts_exact_rationals():
    """Rationals are coerced to float64 before the moments are taken."""
    tol.assert_statistical([Fraction(2), Fraction(2), Fraction(2), Fraction(-2)], target=6.0, label="frac")


def test_positive_single_element_passes(metrics):
    """A one-element array is admissible (size > 0, not > 1); rationals are coerced to float."""
    tol.assert_positive([Fraction(1, 3)], scale=1.0, label="one")
    rec = _core(_records(metrics)[-1])
    assert rec["min"] == _Near(1.0 / 3.0)
    assert rec["argmin"] == 0
    assert rec["ok"] is True


def test_golden_tolerances_empty_message():
    """The empty-mapping error names the problem."""
    with pytest.raises(ValueError, match=r"^golden_tolerances: scales is empty$"):
        tol.golden_tolerances({}, n_ops=1, dtype="float64")


def test_convergence_order_sorts_numeric_string_levels():
    """Levels given as numeric strings are coerced to float before sorting (unary minus is undefined on strings)."""
    hs = np.array(["0.25", "0.5", "0.125", "0.0625"])
    errs = [0.0625, 0.25, 0.015625, 0.00390625]  # h^2 for each h above
    tol.assert_convergence_order(hs, errs, expected=2.0, reference_abs=1.0, label="strs")
