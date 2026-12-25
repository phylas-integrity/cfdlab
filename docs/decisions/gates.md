# Gate rules: human standing rules of 2026-11-19

Recorded by the conductor on the human's instruction of 2026-11-19 (after verifier review 2 of gate 02). These
rules are human decisions; the conductor applies them without asking again.

## Rule 1: derivable reference values

A reference value that follows analytically from a formula read in a primary source (stability limits, decay
exponents, rolling transitions, ellipse rotation, added-mass frequencies, critical values from a closed-form
dispersion relation) is VERIFIED by derivation. The registry entry records:

- `status = "VERIFIED"` and `method = "derived"`;
- `source` and `locator` of the source formula (for example Hairer and Wanner II, Theorem 2.2, the RK4 stability
  polynomial);
- the SymPy derivation as `quote`, and the exact result as `value`.

The test derives the value itself and never reads the stored number. `scripts/guard_tests.py` accepts such
entries because its registry check requires only quote, locator and a finite value for VERIFIED entries; this is
covered by `tests/harness/test_guard_selftest.py::test_registry_check_accepts_derived_entry`. The Phase 0 seed test
(`tests/harness/test_provenance.py::test_shipped_registry_seed_is_unverified`) lists every key that has left the
seed state in `VERIFIED_KEYS` with its method ("derived" or "tabulated") and checks each one fully (method,
quote, finite value or sha256-checked table, `reference()` returns it); keys added after the seed go in
`ADDED_KEYS`, seed keys split into sub-keys in `SPLIT_KEYS`. The leaf key set must match exactly, and every other
key must still be in the seed state. A registry change that verifies or adds a key updates these sets in the same
commit (conductor or provenance-auditor), so the harness stays green on the success path of every rule.

First application: `hairer_wanner_rk4_imag_limit` (P02-C02), value 2 sqrt(2) = 2.8284271247461903 from
|R(iy)|^2 - 1 = y^6 (y^2 - 8) / 576.

## Rule 2: inaccessible tabulated values

For tabulated benchmark values (Toro, Ghia, Turek-Hron and similar), try open primary sources first: the
authors' official benchmark pages, arXiv versions, Featflow, Oden data. If none is readable, the entry stays
UNVERIFIED and the criterion is blocked with a BLOCKERS.md entry and `gate.py --block NN CID --kind reference`.

## Rule 3: passed_with_blocks dependency rule

The human authorized this change to the human-owned `scripts/gate.py`.

- `gate.py --block NN CID --reason R --kind reference|other` records `block_kind`. Kind `reference` is accepted
  only if the criterion has at least one reference key that is missing from the registry or not VERIFIED, and
  (as for every block) BLOCKERS.md names the criterion. The default kind is `other`.
- `gate.py --check NN` passes when every CPU criterion passes or is reference-blocked (a reference-blocked test may
  fail; its line is labelled "blocked: unverified reference").
- `gate.py --mark NN` (still requiring a verifier PASS and green dependencies) refuses if any criterion is blocked
  for a non-reference reason, if a reference-blocked criterion's keys are now all VERIFIED (lift it with
  `gate.py --unblock NN CID` and rerun --check), or if its BLOCKERS.md entry is gone. Otherwise it sets
  `status = "passed_with_blocks"` when any criterion is reference-blocked, else `"passed"`. Reference-blocked
  criteria stay `passes = false`, blocked, without evidence.
- A `passed_with_blocks` phase counts as green for dependencies when all its non-passing CPU criteria are
  reference-blocked. Blocks of kind `other` (failing code, bad numerics) keep blocking dependents.
- `gate.py --status` shows the phase state, and blocked criteria stay counted in the blocked column;
  `--all-cpu-resolved` and the KICKOFF end condition still list them.
- `gate.py --unblock NN CID` lifts a block of either kind.
- A criterion's reference key that was split into sub-keys (a registry container without its own `status`)
  counts as VERIFIED only when every leaf under it is VERIFIED, so `phase_gates.json` keeps the original key
  names and rule 3 still detects stale blocks (2026-11-19, Phase 05 contract review 3).

Harness tests: `tests/harness/test_gate_script.py` (reference block needs an UNVERIFIED key, passed_with_blocks is
green for dependents, non-reference blocks keep dependents red, stale block and unblock, BLOCKERS entry needed at
mark). `guard_tests.py --self-test` still reports 14 / 14.

## Quiet window for idle timings (human, 2026-11-23)

When the running agents finish, no new agents start until step B (Phase 04) and every pending idle re-timing have
run. Each timing records CPU load before and after in its evidence. A timing with more than 5% run-to-run spread over
3 repeats means the machine was not idle and is rerun, not accepted. Then step 9 and the gates continue. Reporting:
only at phase gates or when a block falls outside the standing rules.
Application (conductor, 2026-11-24): the Phase 05 and 07 re-timings ran first with no agent running (Phase 05
amendment 25, Phase 07 amendment 13). Phase 04 step B is a worker step by contract (section 14.3: test-local copies of
the five classes must be written before they can be timed), so it runs as the only agent on the machine; it is step
B itself, not new work alongside it. Its timings use the same harness rules (3 fresh-process repeats, CPU load before
and after, rerun above 5 % spread).

## Human rulings of 2026-11-25
- Guard fix (human-authorized): scripts/guard_tests.py skips files that are not .py, .toml or .md before
  `read_text()` (it crashed on the binary golden tests/regression/_golden/test_double_mach/fields.npz); no check
  changed. Binary goldens stay protected by test_hooks and regen_golden.py.
- OQ15' (Phase 09): `wen_yu1966` is added to P09-C11's reference_keys. Human-authorized `gate.py --add-key NN CID KEY`
  (append-only) was added for this; the provenance auditor verifies the key from the 1966 source or C11 stays
  reference-blocked under rule 2.
- P05-C08: option b (exact CG forcing) is selected with a pre-registered D/h = 80 confirmation: c_D inside
  5.58 +/- 0.01 at D/h = 40 and 80 and |c_D(80) - c_D(40)| < 0.01; this replaces S1 (i) for this case; P05-C09
  follows (Phase 05 amendment 27).
- Timing: the idle-window rule stands (the human pauses indexing); on the human's 2-hour priority of the same day the
  conductor runs builds in parallel and moves every idle timing to one final quiet window.
- Faster path (human, 2026-11-26, "speed"): each remaining contract (7F, 10, 12, and Phase 09 revision 5) gets one
  verifier pass; the architect closes that pass's gaps and the build starts without a second review (further defects
  become build-time amendments). Phases 13 and 15 have no contract: workers build directly from KICKOFF_FULL.md and
  phase_gates.json, and the gate review checks them. Unchanged: no loosened tolerance, no skipped or weakened test,
  references only via reference(), an independent verifier at every gate.
- P09-C05 dam break (human, 2026-11-26): bring a free-slip wall into Phase 09 and compare only the 10 Martin and Moyce
  rows (Z = 1.22 to 5.89) where the two published series give a spread band; the gate-affected Z = 1.11 row and the
  reading-precision rows are logged, not gated. Fixed before any new run; the kind-other block is lifted once the
  rebuilt test passes.
- KICKOFF rule 6 exception (human, 2026-11-26): Phases 7F and 10 may build their steps that do not use the unconfirmed
  Phase 05 drag code before Phase 05 is green; nothing in 7F or 10 is marked until Phase 05 passes.

### Contract test basenames (conductor ruling, 2026-11-28)
Contracts for 7F, 10 and 12 name per-package `test_base.py` files (tests/unit/fsi, turbulence/rans, turbulence/les)
that repeat tests/unit/incompressible/test_base.py. Following the Phase 04 amendment 5 precedent, the contract names
are kept: pytest runs with `--import-mode=importlib`, which collects same-basename files in different directories.
The unique-basename rule in the worker briefs yields to the contract for these files.

### Phase 09 C04 and C05 human rulings (2026-11-28)
- P09-C05 (dam break): one more pre-registered attempt. Add the Adami, Hu and Adams 2012 extrapolated wall velocity
  to the continuity sum of the free-slip dummy wall, bands and gated rows (amendment 17) unchanged, at na20 and
  na40. If any gated row still fails, C05 is withdrawn from the Phase 09 gate and recorded as a known limitation
  with the measured late arrivals (a measured validation gap, never a widened band).
- P09-C04 (TVF Taylor-Green): the order fit 2 +/- 0.15 is replaced by (a) strict monotone decrease of the error
  over n = 32, 48, 64 and (b) an error bound at n = 64 of 1e-2, the disorder floor named in the S-TVF diagnosis
  (BLOCKERS.md P09-C04), fixed here before the rerun. The measured order is still reported as a property. The
  contract is otherwise unchanged.

### P05-C08 spike criterion (ii) (human ruling, 2026-11-30)
The Phase 05 verifier found that option b also fails S1 criterion (ii): observed order 2.75 against [0.8, 2.2] over
D/h 10, 20, 40 (c_D 5.63776, 5.57408, 5.58357, non-monotone), which amendment 26 and BLOCKERS.md had not reported.
Human ruling: the 2026-11-26 ruling waives (ii) as well as (i). The D/h = 80 confirmation (c_D 5.57757471, |delta
c_D| 0.0060 < 0.01 from D/h = 40, amendment 28) is the convergence evidence; the order fit on non-monotone levels
is not used. Amendment 26 and BLOCKERS.md are corrected to state both failures.

### Human rulings of 2026-12-01
- `scripts/gate.py --withdraw NN CID --reason ...` is human-authorized: a withdrawn criterion stays in
  phase_gates.json with `block_kind: withdrawn`, its reason and a BLOCKERS.md entry, and is excused at --check and
  --mark like a reference block. Applied to P09-C05 (amendment 18).
- 7F ring added-mass (step 14 R1) and C03 (step 16): re-run the ring check at the Stokes numbers C03 uses (beta 250
  and 1000), fixed before running, bound formula unchanged; if it still fails, C03 is blocked kind other.
- Phase 12 autoencoder training setup (amendment 11): accepted as disclosed.
- Public CI: tests that read an UNVERIFIED reference key carry `@pytest.mark.reference_blocked`; the fast job
  deselects them and a separate allowed-to-fail job runs them.
- Workers for routine steps run on the Sonnet model to save usage; debugging and verifier reviews stay on Opus.

### Phase 13 conductor notes (2026-12-01)
- P13-C04 runs a stated subset of the unit tier in the clean wheel venv (tests/unit/core, testing, registry,
  benchmarks) and deselects the 10 s wall-clock smoke-budget tests there (cold venv timings); those budgets still run
  in the main environment and at the idle re-time. Accepted.
- P13-C02: no default data URL (pass `base_url` or `CFDLAB_DATA_URL`); no real-download `network` test until a host
  is chosen.

### Phase 15 conductor notes (2026-12-01)
- Deployed set: the fv, dg and lbm families (32 rows). Out of scope, recorded not blocked: the fd2d projection rows
  (export works; IREE and TFLite fail in the Poisson solve) and the sph, vortex and fsi rows (host callbacks fail in
  jax.export). "Every exported model" in P15-C04 means every row in the deployed set. See docs/decisions/deploy.md.
- The float32 policy round-off bound with n_ops = n_steps x ops_per_step is loose on long rows (tolerance 0.39 at
  scale 2.1 against measured 1e-6); the measured errors are logged in the precision report.

### Phase 15 conductor note (2026-12-08), supersedes the 2026-12-01 scope above
- Deployed set: 35 rows, namely 18 fv, 5 dg, 9 lbm and 3 rans0d rows (the rans0d rows were added after the
  2026-12-01 note). "Every exported model" in P15-C04 means every row of this 35-row set. The excluded families
  (fd, spectral, les, rans1d, rom, dem, cfd_dem, and the sph, vortex and fsi rows) and the measured failure of each are
  in the exclusion table of docs/decisions/deploy.md, which is the record of scope.
- Bound looseness: the 0.39-at-scale-2.1 figure above is superseded by the measured table in deploy.md ("Bound
  looseness"): 27 of 35 rows have tolerance at least 10% of the reference scale, median ratio 0.219; the worst measured
  float32 error is 1.53e-6 of the reference scale.

### Human ruling of 2026-12-11
- scripts/gate.py `--check` does not run criteria withdrawn by human ruling (`block_kind: "withdrawn"`); it reports them
  as "withdrawn by ruling" with returncode None and excuses them, as `--mark` already did (commit 6c6c64f). Approved
  after the fact: re-running withdrawn criteria (multi-day Turek-Hron jobs for P7F-C07/C08) produces results that
  cannot count. Covered by tests/harness/test_gate_script.py (test_withdrawn_criterion_is_not_run_and_marks_passed_with_blocks).

### Human ruling of 2026-12-08
- P15 precision acceptance check: `ACCEPTANCE_REL_ERROR = 1e-3` in tests/perf/test_precision_report.py is accepted as a
  disclosed, test-local acceptance check (precedent: the TVF band). It is not a round-off tolerance and not a policy
  value; it is stricter than the policy bound, has a negative control (a zeroed artifact fails), and passes with a
  margin of about 650 (worst measured 1.53e-6 of the reference scale). cfdlab.testing.tolerances is unchanged.

### Human rulings of 2026-12-02
- P7F-C03 is accepted at beta = 250 only. The ring added-mass check at beta = 1000 (0.4846 against bound 0.4459 at
  D/h = 16, Phase 7F amendment 14) is a recorded shortfall: its test case stays in the suite under the
  `known_shortfall` marker, with the bound unchanged. P7F-C03 is unblocked; step 16 (S-AM, C03) is built at beta = 250.
- The DeepONet training criterion (Phase 12 amendment 6, ratio 9.01 against 10) is withdrawn as a recorded shortfall:
  the test stays, marked `known_shortfall`, threshold unchanged. It is not a P12 gate criterion.
- `known_shortfall` tests are deselected from the fast tier and nightly; the fast workflow's allowed-to-fail job
  runs the non-slow ones together with `reference_blocked` tests.

### Phase 10 human rulings (recorded 2026-12-02; given 2026-11-30 to 2026-12-02)
- SA channel row declares `jvp` only (asked and answered 2026-11-30; Phase 10 amendment 13).
- SST channel row declares `jvp` only and claims positivity only, its limits claim dropped (asked and answered
  2026-11-30; amendment 16).
- Dynamic LES row: choose a smoke case with a positive dynamic coefficient, fixed before running (human instruction
  2026-12-02 "take care of dynamic LES" after the option was put to the human; amendment 18). The amendment 18
  pre-registration commit (627a6c4) precedes its results commit (43444ae) by 46 s, so the seed order is attested by
  the amendment text and by the outcome following it (seed 4 fails, seed 0 passes), not by elapsed time.

### Phase 09 conductor notes (2026-12-02, from the Phase 09 verifier)
- `TVF_ERROR_BOUND = 1.0e-2` in tests/verification/sph/test_tvf_taylor_green.py is the human-ruled error bound of
  2026-11-28 (amendment 19), fixed before the run and passed to `assert_within_band`; like the DFG and Martin-Moyce
  bands it is a ruled band value, not a round-off tolerance, so it stays a named test constant citing the ruling.
- P09-C04's other two contract files (test_taylor_green_sph.py, test_isph_divergence.py) were never written; they are
  added before the gate is marked.
- P7F-C03 is withdrawn from the 7F gate as a measured limitation (human ruling 2026-12-02, after spike S-AM failed
  criterion 3; amendment 15): the immersed-boundary effective added mass is 1.25 m_a at D/h = 24. The test draft and
  run data are recorded in amendment 15; the bound is unchanged.

### Human ruling of 2026-12-05 (Turek-Hron)
- P7F-C07 and P7F-C08 are withdrawn from the 7F gate as measured limitations at CPU resolution; the Turek-Hron bands
  need GPU-scale grids, which join the GPU queue with C09. C07's measured values stay in BLOCKERS.md; C08's FSI1 run
  did not complete on CPU in 4 days and was stopped.

### Conductor notes on 7F records (2026-12-07, from the 7F verifier)
- The P7F-C03 withdrawal ruling (recorded above under the Phase 09 notes by mistake) belongs to Phase 7F: human
  ruling 2026-12-02 after spike S-AM failed (Phase 7F amendment 15).
- `gate.py --check` no longer re-runs withdrawn criteria (6c6c64f). This was a conductor change made under the
  2026-12-01 --withdraw authorization, to avoid re-running multi-day runs that cannot count; it is reported to the
  human for confirmation. Withdrawn criteria are recorded with passes False and their reason.
- The withdrawn C07 and C08 test files stay in the suite (C08 added from the worker's draft), marked
  `known_shortfall` so the slow and nightly tiers deselect them; bands unchanged. The duplicate Phase 7F amendment 15
  (S-TH) is renumbered 16.

Human ruling of 2026-12-24: the three tests in tests/perf/test_precision_report.py that use the module fixture
``report`` (which builds the full precision report, every exported model on every backend) are marked ``slow``. An
idle fast-tier run on 2026-12-23 spent 56246 s in that fixture setup (the P15-C04 gate run recorded 47724.60 s), far
over the 60 s fast-tier limit. Coverage is unchanged: P15-C04 runs the file directly with no marker filter (72
tests collected), and the nightly job does not deselect ``slow``. test_acceptance_check_rejects_a_zeroed_artifact
does not use the fixture and stays in the fast tier.
