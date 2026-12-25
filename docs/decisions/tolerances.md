# Tolerance decisions

Changes to `src/cfdlab/testing/tolerances.py` need an entry here that cites theory and is marked
APPROVED-BY-VERIFIER by the verifier. protect-paths.sh and guard_tests.py enforce this.

## 2026-11-16 Phase 0: initial policy (KICKOFF Appendix C3 and D4)

| Constant | Value | Basis |
| --- | --- | --- |
| C_ROUNDOFF | 10.0 | safety factor on gamma_n = n u / (1 - n u) (Higham 2002, Lemma 3.1) |
| ORDER_SLACK | 0.15 | allowed absolute deviation of the observed order |
| MIN_LEVELS | 3 | asymptotic levels required for an order fit |
| PLATEAU_FACTOR | 100.0 | levels with errors below 100 x the round-off floor are excluded and logged |
| N_SIGMA | 5.0 | statistical tests: mean within 5 standard errors |
| MIN_R2_EXP | 0.95 | quality of the log-linear fit for spectral convergence |

The Phase 0 file is the verbatim Appendix C3 module plus type annotations, docstrings and
`float(...)` conversions required by pyright strict and the jaxtyping/beartype hook (tooling.md).
No constant, comparison or formula differs from C3.

## 2026-11-20 Phase 03: assert_positive (additive helper, no existing helper or constant changed)

| Helper | Assertion | Basis |
| --- | --- | --- |
| assert_positive(values, *, scale, label) | every value finite and min(values) > 0 | sign condition of the Euler equations (density and pressure of an admissible state, Toro 2009 ch. 3; positivity-preserving schemes, Perthame and Shu 1996, doi:10.1007/s002110050187); no tolerance: a negative pressure of any size makes the sound speed undefined, and NaN or inf fails |

The helper only adds a check and a log record (kind "positive": label, min, argmin, n_nonfinite, ref_abs = scale,
ok), so the magnitude of the closest approach to zero reaches artifacts/test_metrics.jsonl like every other float
assertion. C_ROUNDOFF, ORDER_SLACK, MIN_LEVELS, PLATEAU_FACTOR, N_SIGMA, MIN_R2_EXP and the existing helpers are
unchanged. Tests: tests/unit/testing/test_tolerances.py (positive passes; zero, negative, NaN, inf and empty input
fail; the record is logged with these fields).

APPROVED-BY-VERIFIER: "APPROVED: The T1 entry for assert_positive adds a check without loosening anything, its semantics hold up, it matches contract section 14 word for word apart from the date, and the DOI points to Perthame and Shu." (verifier, step T stage i, 2026-11-20; code re-checked in stage iv)

## 2026-11-23 Phase 04: golden_tolerances (additive helper, no existing helper or constant changed)

| Helper | Returns | Basis |
| --- | --- | --- |
| golden_tolerances(scales, *, n_ops, dtype) | per column {"atol": C_ROUNDOFF gamma(n_ops) scale_column, "rtol": 0} for
  pytest-regressions | a golden records a deterministic computation; rerunning it with the same code and pinned
  stack reproduces each field up to the forward error bound of n_ops floating-point operations on values of that
  field's size (Higham 2002, Lemma 3.1; the round-off policy of TESTING_STANDARDS); any algorithmic change moves
  the values by far more and goes through scripts/regen_golden.py with a reason |

The helper adds no assertion of its own; num_regression compares and reports. It logs every tolerance it hands
out, so the magnitudes reach artifacts/test_metrics.jsonl. Tests: tests/unit/testing/test_tolerances.py (each atol
equals roundoff_atol of its own scale, rtol is 0, one record per column, ValueError cases).

APPROVED-BY-VERIFIER: "APPROVED: The T1 golden_tolerances entry matches contract section 17 word for word apart from the date, only adds and loosens nothing, holds up semantically, and its helper and tests implement exactly that spec as a pure append; the tests catch every realistic mutant." (verifier, step T stage i, 2026-11-24; code re-checked in stage iv: 15 of 16 mutants killed)

## 2026-12-24 assert_exponential_convergence: identical kept errors fail with ToleranceError (no constant changed)

Human authorization 2026-12-24. When every error kept above the round-off floor is identical, the R^2 of the fit of
ln(err) on N is 0/0: the total sum of squares is exactly 0 and the helper raised ZeroDivisionError instead of
ToleranceError (four errors of 1e-2), or, when y.mean() rounds away from the common value, a total sum of squares of
order 1e-29 gave an R^2 set by rounding alone (0.80 for five errors of 2.2e-7, -0.14 for seven of 3.3e-5) with a
slope of order -1e-16, so the R^2 threshold decided by chance: five errors of 2.401025280511816e-12 (above the
floor) gave R^2 1.0 and passed, a sequence that does not converge at all.

| Change | Assertion | Basis |
| --- | --- | --- |
| flat = (np.ptp(ln err_kept) == 0); r2 = 0.0 when flat or the total sum of squares is 0; ok also requires not flat | identical kept errors are a failure with a log record (rate, r2 0.0, ok false) and ToleranceError | exponential (spectral) convergence means ln err decreases linearly in N (Trefethen 2000, Spectral Methods in MATLAB, ch. 4; Canuto et al. 2006, ch. 5); constant error shows no decrease, so it can never satisfy the law, and the zero-variance case is decided exactly on the data, not through a rounded mean |

This tightens only: every input that passed before and is not flat still passes with the same rate and R^2; flat
inputs, which previously crashed or could pass by rounding, now fail. MIN_R2_EXP, MIN_LEVELS, PLATEAU_FACTOR and the
other helpers are unchanged. Tests: tests/unit/testing/test_tolerances.py (identical kept errors raise
ToleranceError with a record r2 0.0, ok false; identical errors whose mean rounds off the common value also fail,
including the five errors of 2.401025280511816e-12 that passed before; one flat case runs with MIN_R2_EXP lowered
to -10 so that the flat check alone decides).

APPROVED-BY-VERIFIER: "APPROVED: The change only tightens. Over 200,000 random cases no failing input starts passing, and every non-flat input keeps a bit-identical rate, R^2 and ok. The entry's numbers reproduce exactly, and both proposed tests kill a full revert." (verifier, 2026-12-24; its two recommendations, the false pass and a test with MIN_R2_EXP lowered, are applied above)
