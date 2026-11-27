# Phase 06 contract amendments

## 2026-11-19 Step 0 and wave A: conductor rulings

1. Section 3.10 GLL Newton stopping rule: a node stops when its update is exactly zero, or when the update is
   below 16 ulp of 1 and no longer shrinking. "Until the update is exactly zero" never terminates for p >= 3 (the
   update cycles at 1.6e-17 to 9.5e-17); nodes agree with NumPy legroots to 3.3e-15 or better.
2. P06-C01 Chebyshev derivative test: the test series is evaluated with exact integer phases (as section 10 item 1
   does for Fourier); the exact derivative still comes from chebder. Evaluating the reference with chebval let its
   own rounding dominate (ratio 0.42 vs 0.218 in the contract); measured worst 0.085 after the change.
3. Section 10 Parseval: the contract's "ratios at most 8.6e-5" is a contract arithmetic slip; with the specified
   n_ops its own 4.4e-16 defect gives about 0.015 at shape (8,), which is what is measured. No change to the test.
4. `helmholtz_solve` raises ValueError for sigma <= 0 and `legendre` for p < 0 (rules implied by the docstrings).
5. `ShenDirichletBasis.solve` raises ValueError for sigma < 0 (by analogy with ChebyshevDirichletProblem);
   `SEMMesh` rejects `lower`/`upper` whose length differs from `ndim`. `SEMMesh.measure` evaluates
   `gll_nodes_weights` under `jax.ensure_compile_time_eval()` so it works inside `eqx.filter_jit`; later SEM steps
   that call it inside a trace do the same.
6. `PoiseuilleChannel.solve(dpdx: ScalarLike, ...)`: widened from `float` so `check_grads` (section 6 AD table) can
   trace it under the beartype hook; the output takes the dtype of `dpdx`. The section 6 table's "vjp_implicit
   w.r.t. f" for this function means w.r.t. `dpdx` (the forcing). `rollout_objective` raises ValueError for
   `n_snapshots < 1` and `every < 1`. `FourierChebyshevGrid` accepts only location "node" (ValueError otherwise,
   as `FourierGrid`).
7. tests/verification/spectral/test_exponential.py keeps its name although tests/unit/time/test_exponential.py
   exists: phase_gates.json (human-owned) names that path for P06-C02, pytest runs with --import-mode=importlib
   (both collect; 71 tests), and the repo already has the same pattern (test_orders.py in fd and time verification).
   The unique-basename rule applies to new non-gate test files. `orr_sommerfeld.py` builds its matrices with the
   private float64 builders `_matrix_np` / `_gauss_lobatto_nodes` (public functions cast to the default JAX float);
   `critical_point` raises ValueError naming `re_bracket` when the bracket has no sign change.
8. Step 10 rulings. (a) Section 3.9: the smoke-case objective calls `integrate(..., checkpoint_inner=True)` directly
   (as the section 5 import table allows); `rollout_objective` declares a real-field input, which the beartype hook
   rejects for the complex coefficient state. (b) The steady_state non-vacuity perturbation is the section 4 random
   vorticity generator (seed 4) at amplitude 1e-3 of the peak vorticity (moves by 5.5 and fails the check). (c) The
   N = 16 mean-momentum defect 6.4e-14 vs the contract's 2.8e-14 (factor 2.3, at about 1e-6 of tolerance, same scale)
   needs no change: the factor-2 rule flags implementation divergence, and the scales match exactly. (d) `cases.py`
   exports `random_vorticity2d`, `random_velocity3d` and `spectral_objective` (step 14 uses the random fields);
   Kolmogorov `kf` is a mode number along y; forcing and laminar state come from float64 NumPy `rfft2`.
9. Step 19 (tests/ad/test_spectral_ad.py), section 6 Taylor steps: the direction stays `jax.random.key(0)` for every
   row (choosing another key would tune the test to pass). The step sequence must start where the first-order term
   dominates: h0 |dJ| / r1(h0) >= 10. For `spectral.ins3d.rotational` that ratio is 2.66 at h0 = 1e-3 (p0 = 0.848,
   p1 = 2.000, r1 3.55e-7 to 1.39e-9, matching the contract), so that row uses `hs = 1e-4 * 2^-k` (ratio about 26;
   p0 = 0.9876, p1 = 2.000; r1 far above its 3.4e-14 floor). The other four rows keep `hs = 1e-3 * 2^-k`; the test
   asserts the >= 10 condition per row so the step choice is checked, not assumed.
10. Step P (merge of wt/p6p): `orszag1971_re_c` = 5772.22 is VERIFIED from the abstract of Orszag, JFM 50 (1971)
    689-703, read at doi:10.1017/S0022112071002842 ("it is found that the critical Reynolds number is 5772·22"); the
    abstract is primary text of the article; band 0.005 (half the last printed digit, published). The full text was
    not openly readable. P06-C07 computes Re_c itself in the standard plane-Poiseuille convention (half-width,
    centreline velocity), so a convention mismatch would show as a failure, not be hidden. `hiocfd_tgv1600` leaves
    (`series`, `peak_dissipation` = 0.012857528187, `peak_time` = 8.97) are VERIFIED from the HiOCFD1 reference file
    spectral_Re1600_512.gdiag (cfd.ku.edu, named by case C3.5 section 9; the HOW4 page links no data file). No source
    states a band, so their bands stay nan with band_kind "proposed" until P06-C09 (gpu, pending) is scheduled; the
    conductor sets them in an amendment then, before any comparison runs. src/cfdlab/references/data/.gitattributes
    (`*.csv -text`) keeps each CSV's bytes, and so its sha256, stable under the repo's text=auto/autocrlf (the
    protected .gitattributes is the root file).
11. Step 20: the Phase 00 seed line `06 P06-C09 tests/validation/spectral/test_tgv1600.py` in scripts/vast/queue.txt
    already queues C09 (run_queue.sh adds `-m gpu`), so no second line is appended (the file is append-only and a
    duplicate would run C09 twice under one id). tests/validation/spectral/test_orr_sommerfeld.py keeps the
    phase_gates.json path although tests/unit/spectral/test_orr_sommerfeld.py exists (same ruling as item 7). Step 17
    adds a sign check that the growth rate is below 0 at alpha_c +/- 0.01 (minimum of the neutral curve). Measured
    Re_c(N = 48) = 5772.221690515, alpha_c = 1.0205475; |Re_c - 5772.22| = 1.69e-3 inside the published band 0.005.
