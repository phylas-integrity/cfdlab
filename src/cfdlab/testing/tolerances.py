"""Single source of numerical tolerances.

Every helper logs absolute magnitudes to artifacts/test_metrics.jsonl so no conclusion
rests on a ratio alone. Round-off bounds follow Higham, Accuracy and Stability of
Numerical Algorithms, 2nd ed. (2002), gamma_n = n u / (1 - n u).
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import time
from collections.abc import Sequence
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

# Runtime-checkable aliases (the jaxtyping/beartype import hook checks every call in cfdlab;
# numpy.typing.ArrayLike and DTypeLike are not reliably checkable, see docs/decisions/tolerances.md).
DType: TypeAlias = str | type | np.dtype[Any]
FloatSeq: TypeAlias = Sequence[float] | NDArray[Any]
IntSeq: TypeAlias = Sequence[int] | NDArray[Any]

C_ROUNDOFF = 10.0  # safety constant on gamma_n bounds
ORDER_SLACK = 0.15  # allowed |p_obs - p_design|
MIN_LEVELS = 3  # asymptotic levels required for an order fit
PLATEAU_FACTOR = 100.0  # errors below this many round-off floors are excluded from fits
N_SIGMA = 5.0  # statistical tests: |mean - target| <= N_SIGMA * SE
MIN_R2_EXP = 0.95  # exponential-convergence fit quality


class ToleranceError(AssertionError):
    """Raised when a tolerance assertion fails; message carries absolute magnitudes."""


def _metrics_path() -> pathlib.Path:
    return pathlib.Path(os.environ.get("CFDLAB_METRICS", "artifacts/test_metrics.jsonl"))


def _log(record: dict[str, Any]) -> None:
    path = _metrics_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"test": os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0], "time": time.time(), **record}
    with path.open("a") as fh:
        fh.write(json.dumps(record, default=float) + "\n")


def unit_roundoff(dtype: DType) -> float:
    """Return the unit round-off u = eps / 2 of ``dtype`` (Higham 2002, eq. 2.5)."""
    return float(np.finfo(np.dtype(dtype)).eps) / 2.0


def gamma(n: int, dtype: DType) -> float:
    """Return gamma_n = n u / (1 - n u) (Higham 2002, Lemma 3.1); raise ValueError if n u >= 1."""
    nu = n * unit_roundoff(dtype)
    if nu >= 1.0:
        raise ValueError(f"n*u = {nu} >= 1: bound undefined for n={n}")
    return nu / (1.0 - nu)


def roundoff_atol(n_ops: int, scale: float, dtype: DType, c: float = C_ROUNDOFF) -> float:
    """Return the absolute round-off tolerance ``c * gamma(n_ops) * max(abs(scale), tiny)``."""
    return c * gamma(n_ops, dtype) * max(abs(float(scale)), float(np.finfo(np.dtype(dtype)).tiny))


def assert_roundoff(defect: float, *, scale: float, n_ops: int, dtype: DType, label: str) -> None:
    """Assert ``abs(defect)`` is at round-off level for a computation of n_ops operations on values of size scale."""
    atol = roundoff_atol(n_ops, scale, dtype)
    ok = abs(float(defect)) <= atol
    _log(
        {
            "kind": "roundoff",
            "label": label,
            "abs": abs(float(defect)),
            "ref_abs": abs(float(scale)),
            "tol": atol,
            "n_ops": n_ops,
            "dtype": str(np.dtype(dtype)),
            "ok": ok,
        }
    )
    if not ok:
        raise ToleranceError(
            f"{label}: |defect|={abs(float(defect)):.3e} > atol={atol:.3e} (scale={scale:.3e}, n_ops={n_ops})"
        )


def assert_array_roundoff(a: Any, b: Any, *, n_ops: int, dtype: DType, label: str) -> None:
    """Assert ``max(abs(a - b))`` is at round-off level relative to ``max(abs(b))``."""
    a, b = np.asarray(a), np.asarray(b)
    assert_roundoff(float(np.max(np.abs(a - b))), scale=float(np.max(np.abs(b))), n_ops=n_ops, dtype=dtype, label=label)


def observed_order(hs: FloatSeq, errs: FloatSeq) -> tuple[float, list[float]]:
    """Return the least-squares slope of log(err) against log(h) and the local slopes."""
    lh, le = np.log(np.asarray(hs, float)), np.log(np.asarray(errs, float))
    slope = float(np.polyfit(lh, le, 1)[0])
    local = [float((le[i + 1] - le[i]) / (lh[i + 1] - lh[i])) for i in range(len(hs) - 1)]
    return slope, local


def assert_convergence_order(
    hs: FloatSeq,
    errs: FloatSeq,
    *,
    expected: float,
    reference_abs: float,
    label: str,
    dtype: DType = "float64",
    n_ops_hint: int = 1,
) -> None:
    """Assert observed order within ORDER_SLACK of expected over >= MIN_LEVELS asymptotic levels."""
    order = np.argsort(-np.asarray(hs, float))
    hs_a, er_a = np.asarray(hs, float)[order], np.asarray(errs, float)[order]
    floor = PLATEAU_FACTOR * roundoff_atol(n_ops_hint, reference_abs, dtype)
    keep = er_a > floor
    rec = {
        "kind": "order",
        "label": label,
        "hs": hs_a.tolist(),
        "errs": er_a.tolist(),
        "ref_abs": reference_abs,
        "floor": floor,
        "dropped": hs_a[~keep].tolist(),
        "expected": expected,
        "dtype": str(np.dtype(dtype)),
    }
    if keep.sum() < MIN_LEVELS:
        _log({**rec, "ok": False, "reason": "too few asymptotic levels"})
        raise ToleranceError(f"{label}: only {int(keep.sum())} levels above round-off floor {floor:.3e}")
    p, local = observed_order(hs_a[keep], er_a[keep])
    monotone = bool(np.all(np.diff(er_a[keep]) < 0))
    ok = abs(p - expected) <= ORDER_SLACK and monotone
    _log({**rec, "observed": p, "local": local, "monotone": monotone, "ok": ok})
    if not ok:
        raise ToleranceError(
            f"{label}: observed order {p:.3f} (local {np.round(local, 3).tolist()}), "
            f"expected {expected} +/- {ORDER_SLACK}, monotone={monotone}, errs={er_a.tolist()}"
        )


def assert_exponential_convergence(
    ns: IntSeq, errs: FloatSeq, *, reference_abs: float, label: str, dtype: DType = "float64"
) -> None:
    """Assert log(err) decreases linearly in N (spectral accuracy) above the round-off floor."""
    ns_a, er_a = np.asarray(ns, float), np.asarray(errs, float)
    floor = PLATEAU_FACTOR * roundoff_atol(1, reference_abs, dtype)
    keep = er_a > floor
    if keep.sum() < MIN_LEVELS:
        _log({"kind": "exp_order", "label": label, "ns": ns_a.tolist(), "errs": er_a.tolist(), "ok": False})
        raise ToleranceError(f"{label}: fewer than {MIN_LEVELS} levels above floor {floor:.3e}")
    x, y = ns_a[keep], np.log(er_a[keep])
    flat = bool(np.ptp(y) == 0)  # identical kept errors: no decay, and R^2 would be 0/0 (docs/decisions/tolerances.md)
    fit: NDArray[np.float64] = np.polyfit(x, y, 1)
    slope, icpt = float(fit[0]), float(fit[1])
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 0.0 if flat or ss_tot == 0 else 1 - float(np.sum((y - (slope * x + icpt)) ** 2)) / ss_tot
    ok = not flat and slope < 0 and r2 >= MIN_R2_EXP
    _log(
        {
            "kind": "exp_order",
            "label": label,
            "ns": ns_a.tolist(),
            "errs": er_a.tolist(),
            "rate": float(slope),
            "r2": float(r2),
            "ok": ok,
        }
    )
    if not ok:
        raise ToleranceError(f"{label}: rate {slope:.3e}, R^2 {r2:.3f}; errs={er_a.tolist()}")


def assert_taylor_slopes(
    hs: FloatSeq, r0: FloatSeq, r1: FloatSeq, *, scale: float, label: str, dtype: DType = "float64"
) -> None:
    """Taylor test: zeroth-order remainder slope 1, first-order remainder slope 2."""
    floor = PLATEAU_FACTOR * roundoff_atol(1, scale, dtype)
    h, a0, a1 = np.asarray(hs, float), np.asarray(r0, float), np.asarray(r1, float)
    k1 = a1 > floor
    if k1.sum() < MIN_LEVELS:
        _log({"kind": "taylor", "label": label, "hs": h.tolist(), "r0": a0.tolist(), "r1": a1.tolist(), "ok": False})
        raise ToleranceError(f"{label}: first-order remainder hits round-off floor {floor:.3e}; increase h")
    p0, _ = observed_order(h, a0)
    p1, _ = observed_order(h[k1], a1[k1])
    ok = abs(p0 - 1) <= ORDER_SLACK and abs(p1 - 2) <= ORDER_SLACK
    _log(
        {
            "kind": "taylor",
            "label": label,
            "hs": h.tolist(),
            "r0": a0.tolist(),
            "r1": a1.tolist(),
            "p0": p0,
            "p1": p1,
            "scale": scale,
            "ok": ok,
        }
    )
    if not ok:
        raise ToleranceError(f"{label}: Taylor slopes p0={p0:.3f} (want 1), p1={p1:.3f} (want 2); r1={a1.tolist()}")


def assert_within_band(value: float, *, ref: float, band: float, label: str, band_kind: str) -> None:
    """Assert ``abs(value - ref) <= band`` for a registry value.

    band_kind is 'published' or 'proposed' (from the registry entry).
    """
    ok = abs(float(value) - ref) <= band
    _log(
        {
            "kind": "band",
            "label": label,
            "value": float(value),
            "ref": ref,
            "band": band,
            "band_kind": band_kind,
            "ok": ok,
        }
    )
    if not ok:
        raise ToleranceError(f"{label}: value {value:.6g} outside {ref:.6g} +/- {band:.3g} ({band_kind})")


def assert_statistical(samples: Any, *, target: float, label: str) -> None:
    """Assert ``abs(mean - target) <= N_SIGMA`` standard errors of the sample mean."""
    s = np.asarray(samples, float)
    mean, se = float(s.mean()), float(s.std(ddof=1) / math.sqrt(s.size))
    ok = abs(mean - target) <= N_SIGMA * se
    _log({"kind": "stat", "label": label, "n": int(s.size), "mean": mean, "se": se, "target": target, "ok": ok})
    if not ok:
        raise ToleranceError(f"{label}: mean {mean:.6g} vs target {target:.6g}, SE {se:.3g}, n={s.size}")


def assert_positive(values: Any, *, scale: float, label: str) -> None:
    """Assert every value is finite and ``min(values) > 0`` (a sign condition, no tolerance).

    NaN and inf entries fail and are never skipped; empty input fails. The log record carries the closest approach
    to zero (``min`` is the nanmin, or nan when no entry is a number), its flat index and the count of non-finite
    entries, with ``ref_abs = scale`` (docs/decisions/tolerances.md, Phase 03 entry).
    """
    v = np.asarray(values, float).ravel()
    finite = np.isfinite(v)
    n_nonfinite = int(v.size - int(np.count_nonzero(finite)))
    numeric = ~np.isnan(v)
    if np.any(numeric):
        idx = np.flatnonzero(numeric)
        k = int(idx[int(np.argmin(v[idx]))])
        vmin, argmin = float(v[k]), k
    else:
        vmin, argmin = float("nan"), -1
    ok = v.size > 0 and n_nonfinite == 0 and vmin > 0.0
    _log(
        {
            "kind": "positive",
            "label": label,
            "min": vmin,
            "argmin": argmin,
            "n_nonfinite": n_nonfinite,
            "ref_abs": float(scale),
            "ok": ok,
        }
    )
    if not ok:
        raise ToleranceError(
            f"{label}: min {vmin:.6g} at {argmin}, {n_nonfinite} non-finite of {v.size}, scale {float(scale):.3g}"
        )


def golden_tolerances(scales: dict[str, float], *, n_ops: int, dtype: DType) -> dict[str, dict[str, float]]:
    """Return per-column pytest-regressions tolerances ``{column: {"atol": ..., "rtol": 0.0}}`` for a golden.

    Each ``atol`` is ``roundoff_atol(n_ops, scales[column], dtype)``, the forward error bound of ``n_ops``
    floating-point operations on values of that column's size (Higham 2002, Lemma 3.1); ``rtol`` is 0. Each scale
    is the measured magnitude of its field (its maximum absolute value in the run, computed by the test), so a small
    field is not compared with the tolerance of a large one. The helper asserts nothing itself; it logs one record
    per column (kind "golden_tol": label, atol, n_ops, ref_abs = scale, dtype) so every tolerance it hands out
    reaches artifacts/test_metrics.jsonl (docs/decisions/tolerances.md, Phase 04 entry).

    Raises
    ------
    ValueError
        If ``scales`` is empty or any scale is non-finite or negative (checked before anything is logged).
    """
    if not scales:
        raise ValueError("golden_tolerances: scales is empty")
    bad = {column: scale for column, scale in scales.items() if not math.isfinite(float(scale)) or float(scale) < 0.0}
    if bad:
        raise ValueError(f"golden_tolerances: non-finite or negative scales {bad}")
    out: dict[str, dict[str, float]] = {}
    for column, scale in scales.items():
        atol = roundoff_atol(n_ops, scale, dtype)
        _log(
            {
                "kind": "golden_tol",
                "label": column,
                "atol": atol,
                "n_ops": n_ops,
                "ref_abs": float(scale),
                "dtype": str(np.dtype(dtype)),
            }
        )
        out[column] = {"atol": atol, "rtol": 0.0}
    return out
