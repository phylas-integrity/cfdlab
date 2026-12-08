# Progress (append-only)

## 2026-11-16 Phase 00 / initializer session
- Commits: see `git log --oneline` (00/* commits of 2026-11-16).
- Environment: Windows 11, Git Bash (GNU bash 5.2.37 msys), no CUDA, no Docker. jq 1.8.2, uv 0.13.8,
  CPython 3.13.1, jax 0.12.0.1 (cpu backend), equinox 0.13.8, lineax 0.1.1, optimistix 0.1.0,
  jaxtyping 0.3.11, beartype 0.23.1.
- Command: `uv run pytest -m "not slow and not gpu and not network and not openfoam" -x -q` -> 142 passed.
- Evidence (float64, CPU; all from artifacts/test_metrics.jsonl):
  - integrate + RK4 on u' = -0.7 u: observed order 4.030 (local 4.053, 4.026, 4.013) over
    dt = 0.125..0.015625, errs 2.74e-07 .. 6.28e-11 (|u0|max = 1.5, floor 1.67e-13, none dropped).
  - checkpointed vs plain gradient: abs 0.0 (ref_abs 117.7, tol 5.35e-10, n_ops 4096).
  - jvp vs <grad, v>: abs 7.1e-15 (ref_abs 24.8, tol 2.26e-10).
  - scan vs Python loop of jitted steps: bitwise equal (jnp.array_equal), linear and cubic decay.
  - reverse-mode memory, CubicDecay, 2000 unknowns: checkpointed = n_snap + every + 2 states in all
    5 configurations (66 states for 32 x 32 = 1024 steps), plain 4225 states.
  - dt_independence check, RK4 on linear decay: observed 4.033 (local 4.044, 4.022), errs 7.37e-08 ..
    2.75e-10, level 0.0125 (1.71e-11) dropped below floor 1.50e-10. Mislabeled Euler: 1.026 -> FAIL.
  - Identity model: conservation and translation defects 0.0 (tols 5.7e-12, 5.3e-13).
  - Hook matrix (A13c): 167 cases (protect 4 path forms x mixed case x 4 project forms, real jq and
    CRLF shim; stop-gate dirty / red / active / no-jq; format-py backslash path) all as specified.
- Verifier: pending (gate review after settings.json commit).
- Hypotheses tested this session:
  - H1 confirmed: D2 integrate with jax.checkpoint on the step only stores one carry per step
    (1057 states for 1024 steps). Fixed by also checkpointing the inner segment (decisions/integrate.md).
  - Probe refuted: LinearDecay shows 0 saved states (linear in u, no residuals); switched to CubicDecay.
  - H2 confirmed: `from __future__ import annotations` turns eqx.AbstractVar into ordinary fields
    (dataclasses.fields(AbstractGrid) == ['ndim', 'shape', 'halo']). Fixed (decisions/interfaces.md).
  - H3 confirmed: RK4 on CubicDecay from dt = 0.1 is pre-asymptotic (local slopes 5.9, 2.5, 3.7); a test
    passed for the wrong reason at fitted order 3.87. Test now uses LinearDecay.
  - Equinox strict=True: measured to be a no-op in 0.13.8; not used.
  - jq CRLF: native jq emits CRLF, but Git Bash $(...) already strips the trailing CR, so the original
    hooks would not have failed open under Git Bash (correction recorded in decisions/deps.md).
  - protect-paths fails open on unparseable JSON (proposal in BLOCKERS.md; hook kept verbatim).
  - An 814 s run of 25 hook/doc tests was not reproducible (docs test 14 s, fast hook tests 19 s);
    treated as transient machine load, unexplained.
- Next step: restart Claude Code in C:\Users\visha\dev\cfdlab, confirm /hooks and /agents, then Phase 01 contract.

## 2026-11-16 Phase 00 / correction to commit messages
- Commits: 556c35b, f5a3745
- Command: `uv run pytest <group> --collect-only -q -m "not slow"` and `-m slow`
- Evidence: 556c35b says "44 passed"; the group (tests/unit/time, test_invariants.py, test_strategies.py) has 42 tests.
  f5a3745 says "63 fast passed + 144 slow"; tests/harness has 57 fast + 146 slow tests. History is not rewritten.
- Verifier: n/a
- Hypotheses tested this session: none
- Next step: commit settings.json, run gate.py --check 00

## 2026-11-16 Phase 00 / gate review 1: verifier FAIL and fixes
- Commits: (this commit)
- Command: verifier reran `gate.py --check 00` -> 11/11 PASS; guard 0 findings; fast tier 141 passed.
- Verifier: FAIL. Blocking: the registry-generated invariant test of Appendix C7 was missing
  (tests/invariants held only .gitkeep). Non-blocking: invariants.md overstated the dt_independence
  levels (3 used, finest 1.71e-11 dropped below floor 1.50e-10); CubicDecay missing from __all__;
  uv 0.6.12 on PATH (BLOCKERS ENV-uv-anaconda); protect-paths fails open on unparseable JSON
  (BLOCKERS); CRLF-shim tests discriminate only under POSIX bash.
- Fixes: tests/invariants/test_generated_invariants.py parametrized over
  invariant_cases(registry.ALL + fixtures.HARNESS_ENTRIES) -> 3 generated cases (toy.identity x
  conservation, steady_state, translation) plus a coverage meta-test, 4 passed;
  `empty_parameter_set_mark = "fail_at_collect"` (verified: an empty parametrize gives
  "Empty parameter set in 'test_e'", a collection error); invariants.md corrected; __all__ fixed.
- Hypotheses tested: the first fast-tier rerun failed at collection. Cause: basename clash between
  tests/unit/testing/test_invariants.py and tests/invariants/test_invariants.py (each passes alone).
  Fixed by renaming the latter to test_generated_invariants.py.
- Next step: rerun gate.py --check 00 and gate review 2.

## 2026-11-17 Phase 00 / gate passed
- Commits: 9a1ff80 (tag gate-00), b865281, 9265c5f, 29eee38
- Command: `uv run python scripts/gate.py --check 00` -> P00-C01..C11 PASS, GATE 00 PASS (rerun by the verifier).
- Evidence: fast tier 145 passed / 146 deselected (slow hook matrix, init, docs); guard 0 findings;
  ruff, format (108 files) and pyright strict clean; per-criterion magnitudes in the 2026-11-16 entry.
- Verifier: review 1 FAIL (missing registry-generated invariant tests), review 2 PASS at 9265c5f.
  Remaining non-blocking notes: Identity harness entries only show the pipeline runs (checks are
  tested to fail in unit tests); the CRLF-shim cases discriminate only under POSIX bash; BLOCKERS
  ENV-uv-anaconda and HARNESS-protect-paths-parse-error stay open.
- Hypotheses tested this session: see the 2026-11-16 entries (H1, H2, H3, strict no-op, CRLF correction).
- Next step: fix ENV-uv-anaconda (admin), restart Claude Code in C:\Users\visha\dev\cfdlab, confirm
  /hooks (3 hook events) and /agents (6 agents), test a blocked phase_gates.json edit, then the Phase 01 contract.

## 2026-11-17 Phase 01 / build in parallel worktrees (in progress)
- Commits so far: contract b5f54ae (CONTRACT-OK after 3 verifier reviews), 50fb6fc, then merges effee13 (step 0 IC-1),
  501079b (1 fd.weights), fe8b89a (2 grids.uniform), 1715e74 (15 verification.mms), b9c7c75 (0b importlib mode),
  5732e78 (4 staggered), a882e02 (3 stretched), 681e08e (5 chebyshev), 52e0095 (Wave A review fixes).
- Command: fast tier after the last merge -> 474 passed, 146 deselected; pyright 0; guard 0.
- Evidence: Fornberg weights exact in Fraction arithmetic vs sympy.finite_diff_weights; grid closure defects <= 3.9e-14
  (tol 2.5e-12); Clenshaw-Curtis exactness 4.4e-16 (tol 1.1e-14); review fixes tightened every MMS tolerance (n=40 LU
  residual tol 4.6e-12 -> 4.2e-13, defect 4.4e-16).
- Correction: commit cf57cf5 says "sphinx -W rc=0" but the build failed (rc=1, "Duplicate explicit target name" from
  numbered footnotes in grids/chebyshev.py and grids/stretched.py). Fixed in the next commit; history is not rewritten.
- Hypotheses tested: ruff 0.17.5 formats Markdown code blocks (confirmed; b5f54ae failed ruff format --check);
  named jaxtyping dims bind across tuple elements (confirmed by the step 2 worker; contract switched to " _").
- Next step: merge step 6, launch steps 19a, 19b, 20; steps 7, 8, 9 in flight.

## 2026-11-18 Phase 01 / build complete, gate check PASS, verifier pending
- Commits: all 25 contract steps merged (worktree branches wt/s00..s22 plus three review-fix rounds
  52e0095, review B, e9f2bae); conductor commits for exports, NOTICE, API pages and amendments.
- Command: `uv run python scripts/gate.py --check 01` at e9f2bae -> P01-C01..C09 PASS, GATE 01 PASS.
  Fast tier at e9f2bae: 1186 passed, 157 deselected (8 min 13 s under load); pyright 0; guard 0.
- Evidence (float64, CPU):
  - C01 grids: closure defects <= 3.9e-14 (tol 2.5e-12); Clenshaw-Curtis exactness 4.4e-16.
  - C02 field: pytree through jit/vmap/grad; mismatched locations raise (23 passed).
  - C03 BCs: no-slip net wall flux 0 to 6.3e-17 (tol 1.0e-14 to 2.8e-13); Neumann 4.0e-15 (tol 1.9e-12).
  - C04 closures: 18 Poisson MMS combinations at design order, e.g. 1D p6 ND 5.924, 2D p6 DN 5.972.
  - C05 orders: 15 schemes within 0.15, e.g. central d1 p6 5.978, compact p6 5.999, upwind q3 2.999.
  - C06 exactness: worst defect 6% of tolerance; degree above p fails by 7e5 to 6e10 x the 1000x floor.
  - C07 symbols: analytic vs measured 2.7e-15; upwind Re(-d sigma) <= 0, strict on (0, pi].
  - C08 mimetic: div curl 1.4e-14 (tol 2.9e-12); Laplacian symmetry 0; A 1 = 0.
  - C09 2D MMS: observed 2.011 and 3.971 (levels 16..48); solve residual 1.2e-12 vs tol 6.2e-8.
- Corrections: cf57cf5 claimed sphinx rc=0 but failed (fixed c863e30); 22465a2 introduced an import
  cycle (bc.ghost -> fd init -> fd.derivative) that broke C03/C04/C09 in the gate dry run (fixed eabb7e8,
  guarded by tests/unit/test_import_order.py); the fixes-C branch commit subject garbles its count
  (true count 194 passed across its three files).
- Hypotheses tested: ruff formats Markdown (confirmed); named jaxtyping dims bind across tuples
  (confirmed); free_stream passes bitwise for any Jacobian (confirmed, negative control added);
  six parallel workers saturate this laptop (confirmed: runs went from minutes to hours, two stalls),
  throttled to 3 workers with module-only tests.
- Verifier: pending.
- Next step: verifier gate review of phase 01.

## 2026-11-18 Phase 01 / gate review 1: verifier FAIL and fixes
- Commits: (this commit)
- Command: verifier reran `gate.py --check 01` at 56231f3 -> 9/9 PASS; guard 0; fast tier 1186 passed; sphinx -W rc=0.
- Verifier: FAIL. Blocking: test_convective_outflow_rate_order used reference_abs = K c = 2.4 instead of the
  contract's sum|w| max|u| / h_finest, which lowered the plateau floor 265x and kept the p=6 n=256 level in the
  fit without a recorded amendment. Also: a test docstring and a decisions line still called free_stream the
  discrete GCL, which amendment 9 says it is not.
- Fixes: contract reference_abs applied (p=6 now 5.901 on 3 levels, n=256 dropped and logged); both texts corrected;
  amendment 11 recorded.
- Next step: rerun gate.py --check 01 and gate review 2.

## 2026-11-18 Phase 01 / gate review 2: verifier FAIL and fix
- Verifier: FAIL at f2e683c. Review-1 fixes confirmed. New blocking finding from a full section-10 scan: the C04 solve
  residual was asserted only for 2D ND at the first three levels (dates from ea70cd0; missed in review 1).
- Fix: residual asserted at every level of all 18 closure cases (amendment 12): 81 records, 39 in 2D, worst 2D
  4.33e-13 vs tol 8.82e-10. tests/verification/bc/test_closure_order.py: 30 passed.
- Next step: gate.py --check 01 and gate review 3.

## 2026-11-18 Phase 01 / gate passed
- Commits: tag gate-01 (mark commit), verifier PASS at 604fd88 after reviews 1 (FAIL), 2 (FAIL), 3 (PASS).
- Command: `uv run python scripts/gate.py --check 01` -> P01-C01..C09 PASS, GATE 01 PASS (rerun by the verifier).
- Evidence: fast tier 1186 passed / 157 deselected; guard 0; pyright 0; sphinx -W rc=0. Per-criterion magnitudes are in
  the "build complete" entry above. Review fixes: C03 outflow order now uses the contract reference_abs (p=6 5.901 on
  3 levels); C04 residual checked at every level of all 18 cases (worst 2D 4.33e-13 vs 8.82e-10).
- Verifier: PASS (review 3), no open issues.
- Hypotheses tested: see the Phase 01 entries above.
- Next step: Phase 02 contract (time integrators and solvers); fix ENV-uv-anaconda (admin) and restart Claude Code
  from C:\Users\visha\dev\cfdlab so the hooks and named agents load.

## 2026-11-19 Phase 02 / gate passed
- Commits: tag gate-02 (mark commit 4787c83), verifier PASS at 18b5f5c after reviews 1 (FAIL), 2 (FAIL), 3 (PASS).
- Command: `uv run python scripts/gate.py --check 02` -> P02-C01..C12 PASS, GATE 02 PASS (rerun by the verifier).
- Evidence: fast tier 2469 passed / 223 deselected at 1ae03e7; harness 209 passed; guard 0, self-test 14/14;
  pyright 0; sphinx -W rc=0. Stability defects <= 0.009 of tolerance, RK4 imaginary limit -4.4e-16 off 2 sqrt(2);
  checkpointed vs plain gradients for all 18 steppers <= 4.4e-16 (bounds ~1e-11), Taylor slopes 1.00 / 2.00;
  implicit-solve AD slopes 0.996-1.001 / 1.997-2.001; JFNK Bratu order 1.98; metrics finest errors 4-7x above floor.
- Review 1 (3 reviewers): 7 findings, 6 fixed with regression tests (residual_norm under stop_gradient everywhere,
  Jacobi dtype, FFT operator structure check, backward_jaxpr error test), 1 ruled configuration (amendment 22).
- Verifier review 1: FAIL (P02-C02 reference undecided; vjp_checkpointed tested only for RK4) -> 25 checkpoint tests.
  Review 2: FAIL (blocked criterion cannot be marked). Human standing rules 1-3 (docs/decisions/gates.md): RK4 limit
  VERIFIED by derivation; gate.py gains passed_with_blocks, block kinds, --unblock. Review 3: PASS.
- Errors: dd0f8d7 (mine) put a Thm 2.2 passage in the quote of an UNVERIFIED key without running the harness tests;
  the fast tier caught it (test_shipped_registry_seed_is_unverified) and 2ad9587 fixed it. Process fix: run
  tests/harness after any registry edit.
- Next step: Phase 03 and Phase 05 contracts (revision 2 in progress), then Phases 06, 07, 08, 09, 11.

## 2026-11-20 Phase 06 / gate passed (spectral and spectral element)
- Commits: tag gate-06; contract CONTRACT-OK after 3 verifier reviews (abac676); verifier gate PASS on review 1.
- Command: `uv run python scripts/gate.py --check 06` -> P06-C01..C08 PASS (rerun by the verifier); P06-C09 (gpu)
  pending, queued in scripts/vast/queue.txt.
- Evidence: Fourier 1D/2D exponential rates -0.755/-0.749 (R^2 0.999); Chebyshev/Shen -0.570/-0.551; SEM Poisson
  rates -1.28 to -1.72 (R^2 >= 0.996); C04 SSPRK3 drift orders 2.961 to 2.994 with aliased controls failing;
  Re_c(N=48) = 5772.22169 vs Orszag 5772.22 +/- 0.005; Exponax oracle 2.4e-14; spectral AD Taylor p0 0.988-1.0005,
  p1 2.000-2.0005; 5 registry rows with conservation, dt_independence, steady_state.
- Review: 1 finding (Orr-Sommerfeld eigensolve cast to the default JAX dtype) fixed with a test that fails on the old
  code. Amendments 1-11 (docs/decisions/phase06-contract-amendments.md).
- References: orszag1971_re_c VERIFIED (abstract, primary text); hiocfd_tgv1600 split into 3 leaves, VERIFIED from
  the HiOCFD reference file; bands set when C09 is scheduled.
- Errors: two workers skipped tests-first on model steps (failing-first evidence produced afterwards; briefs now
  require it before implementation).
- Next step: Phases 03 and 05 builds continue; Phase 07/08/09/11 contracts.

## 2026-11-23 Phase 03 / gate passed_with_blocks (1D hyperbolic finite volume)
- Commits: tag gate-03; contract CONTRACT-OK after 6 verifier reviews (91860b1); verifier gate PASS on review 1.
- Command: `uv run python scripts/gate.py --check 03` -> GATE 03 PASS (rerun by the verifier); P03-C02..C06, C08..C11
  pass; P03-C01 and P03-C07 blocked with kind reference (toro2009_table4_1/4_2 UNVERIFIED; BLOCKERS.md).
- Evidence: reconstruction orders WENO5-JS 5.001, WENO5-Z 4.999, ENO3 2.997, MUSCL 1.998, PC 0.999; TVD and
  Riemann-flux properties at round-off with negative controls; Harten fix orders 1.040/1.026; conservation drift
  <= 1.1e-14; von Neumann symbols vs SymPy <= 7e-15; Burgers shock speed margin >= 279, offset order 1.000; Sod
  order 1.019; AD Taylor p1 1.997-2.000, 22 undeclared-mode cases raise. Fast tier 4217 passed at 7e10203 (wall
  clock inflated by laptop sleep).
- Review: 1 finding (cells/check_padded untested) fixed. Source defects found by gate tests and fixed: HLL underflow
  (divide before multiply). Amendments 1-18 (docs/decisions/phase03-contract-amendments.md).
- To unblock C01/C07: a library read of Toro 2009, 3rd ed., Tables 4.1 and 4.2 (pp. 129-130).
- Next step: Phase 04 (depends on 03) contract; Phase 05 build continues.

## 2026-11-24 Phase 04 / step B: generated-invariants budget proof (idle, contract section 14.3): ACCEPTED
- Setup: test-local copies of `AbstractCompressibleModel`, the five final rows, `make_model` and `smoke_case`
  (sections 9.1-9.3, 14.2: one SSPRK3 step, (16, 16) / (4, 4, 4), cfl 0.4, generic data, J objective) on main's
  `FiniteVolumeND` (step 8), run through main's step-H `run_case` and `CATALOG` by a scratch driver parametrized as
  tests/invariants/test_generated_invariants.py (21 cases). Not registered, not committed (code kept for step 9).
- Method: gates.md quiet window, Phase 05 amendment 25 harness (retime.py, REPO = this worktree): one discarded
  warm-up, 3 fresh-process repeats, CPU load (%) before/after each run, accepted only at <= 5 % wall spread
  (rows 1, 3, 5 rerun: first spreads 16.4, 8.1, 18.2 %, then 6.4 % for row 5, then accepted). No other agent ran.
- Per case, each row alone in a fresh process, in pytest order (max of 3 repeats, s; compile included):

| Row | conservation | free_stream | positivity | rotation_reflection | translation | Row sum (3 repeats) | Spread | Load before/after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 fv2d euler | 1.914 | 0.119 | | 0.161 | 0.032 | 2.17 / 2.22 / 2.10 | 2.5 % | 17/24, 19/17, 18/16 |
| 2 fv2d euler zs | 2.083 | 0.140 | 1.294 | 0.182 | 0.034 | 3.55 / 3.60 / 3.70 | 0.5 % | 17/1, 22/5, 1/12 |
| 3 fv3d euler | 2.187 | 0.112 | | 0.234 | 0.038 | 2.55 / 2.53 / 2.53 | 2.8 % | 13/19, 10/1, 5/3 |
| 4 fv2d ns | 2.312 | 0.116 | | 0.167 | 0.033 | 2.40 / 2.62 / 2.27 | 1.6 % | 11/7, 2/2, 2/14 |
| 5 fv3d ns | 2.682 | 0.116 | | 0.236 | 0.053 | 3.01 / 3.03 / 3.01 | 2.7 % | 15/11, 7/2, 1/10 |

- Sum over the 21 new cases: 13.62 / 14.01 / 13.68 s (rows cold in separate processes, the conservative bound);
  all five rows in one process (as in the generated file): 10.16 / 10.67 / 10.19 s (wall 14.16 / 14.62 / 14.23 s,
  spread 3.3 %, load 15/1, 2/15, 12/12). Largest case 2.68 s (row 5 conservation, first compile of its program).
- Baseline, same session: tests/invariants/test_generated_invariants.py on main's 53 generated cases plus the meta-test, wall 39.11 / 40.28 /
  40.16 s (spread 3.0 %, load 15/12, 19/14, 12/0), summed case time 33.11 / 34.19 / 34.18 s.
- Acceptance (section 14.3): every case <= 10 s (max 2.68 s) and sum <= 15 s (max 14.01 s): ACCEPTED; the section 14.4
  reduction is not triggered, and all five rows keep conservation, translation, free_stream and rotation_reflection
  (row 2 also positivity).
- Next step: conductor records the outcome as a Phase 04 contract amendment; verifier review; then step 9.

## gate-07 (2026-11-24): Phase 07 FEM and DG passed
- `gate.py --check 07`: GATE 07 PASS, C01 to C08 on CPU (no gpu, no reference block). Verifier gate review: PASS (all
  criteria test their text; amendments 1-13 loosen nothing; spot reruns 17 passed: C04 ratios 0.0004 to 0.0043,
  Nitsche variable kappa 0.0001 to 0.0014, PSPG lam_max 9.42 to 9.60).
- Idle re-time (amendment 13): tests/unit/fem 305.5 to 308.4 s (1.0 % spread), no test over 8 s; P07-C03 cases
  3.3 to 3.4 s; the 7 DG generated cases add 3.3 s.
- References: zhong1996_solcx.solcx and .solkz VERIFIED by derivation (rule 1).

## gate-04 (2026-11-26): Phase 04 multi-D compressible Euler and Navier-Stokes passed
- `gate.py --check 04`: GATE 04 PASS, C01 to C09 on CPU; C10 (compressible TGV, gpu) pending on the GPU queue.
- Verifier gate review: PASS (criteria test their text; amendments 1-19 loosen nothing; spot reruns pass: DMR
  golden without a write, free-stream and symmetry negative controls, acoustic Fromm derivation and first-order
  break).
- Notable: C06 amplitude order 3 derived in the test (amendment 17); generated-invariants budget remedy of section
  14.4 applied after a same-session idle re-time (amendment 19); DMR golden via ndarrays_regression (amendment 18).

## gate-11 (2026-11-26): Phase 11 adjoint and UQ passed
- `gate.py --check 11`: GATE 11 PASS, C01 to C08 on CPU (no reference keys; every expected value derived in the
  tests). Verifier gate review: PASS after one round (a bool-leaf unit test and a docstring fixed in ef345aa).
- Registry-wide P11-C01 sweeps now cover the Phase 08 and 09 rows: the seven non-KBC LBM rows pass; the KBC rows
  (pre-registered Phase 08 fallback) and the delta-SPH reverse modes (Phase 09 amendment 16) are withdrawn claims.
- Not installed: the `uq` extra (blackjax, numpyro); `run_nuts` stays a Phase 2 item.

## 08/S (2026-11-28): cavity step counts, D2Q9 TRT row, magic = 3/16 (PARTIAL: 5 of 9 runs)
- Rule: `res = max |u^{N+1} - u^N| / u_lid x n / u_lid` at the state after N steps; target `res <= 0.5 STEADY_TOL`
  (5e-9); checked every `ceil(n / (10 u_lid))` steps, so N is the first check below the margin. Loaded laptop (load
  about 7 on 8 cores, two runs at a time); wall includes the first compile. Logs, checkpoints and the script are
  under artifacts/p08_stepS/ (not committed).

| Re | n | u_lid | tau | steps N | T | res | wall s | mass drift |
|---|---|---|---|---|---|---|---|---|
| 100 | 32 | 0.1 | 0.596 | 21728 | 67.9 | 4.90e-9 | 32.6 | 2.1e-9 |
| 100 | 64 | 0.1 | 0.692 | 38848 | 60.7 | 4.94e-9 | 94.7 (a) | 1.3e-8 |
| 100 | 64 | 0.05 | 0.596 | 82176 | 64.2 | 4.97e-9 | 185.9 | 3.1e-8 |
| 100 | 64 | 0.025 | 0.548 | 173312 | 67.7 | 4.95e-9 | 568.5 | 7.2e-8 |
| 1000 | 64 | 0.1 | 0.5192 | 113088 | 176.7 | 4.98e-9 | 148.3 | 5.0e-8 |
| 100 | 128 | 0.1 | 0.596 | not run yet | | | | |
| 1000 | 128 | 0.1 | 0.5384 | running: T = 93, res 6.3e-6 | | | 1114 so far (a) | |
| 1000 | 64 | 0.05 | 0.5096 | running: T = 117, res 3.0e-7 | | | 288 so far | |
| 1000 | 64 | 0.025 | 0.5048 | not run yet | | | | |

- S2 status: every finished run reached the margin, none diverged. Re 100 at n = 32 needs T = 67.9 (above the
  prototype's T = 60). Every Re 100 count is above the Phase 05 S2 budget T = 40 and below twice that budget (T = 80).
  The conductor rules which budget applies. Re 1000 n = 64 (T = 176.7) is inside T = 250.
- (a) At about 18:16 two runs (Re 100 n = 64 and Re 1000 n = 128) stopped silently with no traceback (cause
  unknown) and were resumed from their checkpoints. Their wall times include the steps that were redone.

## gate-05 (2026-11-30): Phase 05 incompressible, Boussinesq and immersed boundaries passed with blocks
- `gate.py --check 05`: GATE 05 PASS; C07 (ghia1982) and C11 (chandrasekhar1961 rigid-rigid) reference-blocked; C09
  gpu pending. C08 (DFG 2D-1) uses option b, exact CG forcing, by human ruling, which waives S1 (i) and (ii); D/h = 80
  confirmation c_D 5.57757 (amendments 28, 29).
- Verifier: FAIL on the unreported S1 (ii), then PASS after the 2026-11-30 human ruling. Open, non-blocking: the
  Couette calibration (r_d/h = 0.42) and the D/h = 80 run are recorded in amendments but not reproducible from a
  committed script.
- Unblocks 7F steps 14, 16 and 19 to 22 (KICKOFF rule 6).

## gate-08 (2026-12-02): Phase 08 lattice Boltzmann passed with blocks
- `gate.py --check 08`: GATE 08 PASS; C08 (Ghia 1982 cavity comparison) reference-blocked. Steady cavity at the
  amendment 10 pinned counts, Mach-gap ratio 4.007 (Re 100) and 3.999 (Re 1000).
- Verifier: PASS. Amendment 9's evidence corrected in amendment 11 (KBC rows declare no AD modes by conductor ruling).

## gate-12 (2026-12-02): Phase 12 ROM and ML passed
- `gate.py --check 12`: GATE 12 PASS, C01 to C08 on CPU. Verifier: PASS (frozen thresholds, seeds and step counts
  confirmed). Recorded shortfall outside the gate: DeepONet training ratio 9.01 against 10 (`known_shortfall`, human
  ruling 2026-12-02); the autoencoder setup selection is disclosed in amendment 11.

## gate-10 (2026-12-02): Phase 10 turbulence passed with blocks
- `gate.py --check 10` re-run on 131baf4 after amendment 18: GATE 10 PASS; C01 (decay exponents vs Pope 2000 and
  Wilcox 2008) reference-blocked; C02 to C07 pass. Verifier: FAIL on the first run (evidence predated amendment 18),
  then PASS on the re-check. SA and SST channel rows forward-only and SST positivity-only by human ruling; SST leaves
  C04 by pre-registered fallback; dynamic LES smoke case has a positive dynamic coefficient (amendment 18).

## gate-09 (2026-12-02): Phase 09 SPH, vortex, DEM, CFD-DEM passed with blocks
- GATE 09 PASS on the re-check at 82bfea6. C05 (dam break) withdrawn as a measured limitation by human ruling; C11
  (Richardson-Zaki, Wen-Yu) reference-blocked. Verifier: FAIL on the first run (C04 missing two contract test files),
  then PASS after test_taylor_green_sph.py and test_isph_divergence.py were added.

## gate-13 (2026-12-02): Phase 13 benchmark harness and distribution passed
- GATE 13 PASS: benchmark provenance for all registry rows, pooch sha256 fetch, shard_map gradient on 4 host devices,
  clean wheel install (disclosed unit subset), docs build. Verifier: PASS.

## gate-7F (2026-12-07): Phase 7F fluid-structure interaction passed with withdrawals
- GATE 7F PASS: C01 interface, C02 energy, C04 piston, C05 coupling stability, C06 ALE free stream, C10 AD pass.
  Withdrawn by human rulings as measured limitations: C03 added mass (immersed-boundary effective added mass 1.25 m_a
  at D/h 24), C07 and C08 Turek-Hron (bands need GPU-scale grids). C09 gpu pending. Verifier: PASS.

## gate-15 (2026-12-08): Phase 15 edge deployment passed
- GATE 15 PASS: C01 export, C02 IREE, C03 TFLite, C04 precision report over the 35-row deployed set (18 fv, 5 dg,
  9 lbm, 3 rans0d); exclusions and their measured failures are in docs/decisions/deploy.md. Worst float32 error is
  1.53e-6 of the reference scale; the test-local 1e-3 acceptance check is accepted by human ruling 2026-12-08.
  Verifier: PASS after two record rounds (scope note, ruling, margin comment).
