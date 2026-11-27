# Phase 03 contract amendments

## 2026-11-19 Steps 0-5: conductor rulings

1. Section 3 Jacobian-eigenvalue test: scale is the Bauer-Fike bound cond(V) ||A||_2, not max|lam|. The error is
   LAPACK `eig` on high-Mach Jacobians (contract scale failed on 13% of 20000 strategy draws, up to 2.7e3 x
   tolerance); measured worst 1.7e-3 of tolerance after the change.
2. Section 3 Roe identity: assert A~ du = df with A~ du formed as R (lam * alpha); the companion assertion
   sum alpha r = du already proves alpha = R^-1 du. Forming R^-1 numerically exceeded tolerance 2.9x. Measured
   0.12 of tolerance.
3. Section 5.2 f(p*) residual: scale is the summed magnitudes of the terms inside f_L and f_R plus |u_L| + |u_R|
   (section 2.2 summed-term rule). The contract scale |f_L| + |f_R| + |u_R - u_L| vanishes for nearly equal states
   (up to 9e7 x tolerance on 3% of draws). Measured worst 2.9e-3.
4. Step 23's gate test is tests/validation/euler1d/test_toro_riemann_table.py (unique basename; the unit file
   tests/unit/fv/test_exact_riemann.py keeps its name).
5. `exact_sample`, `wave_speeds` and `exact_cell_averages` use module constants N_ITER = 20, RTOL = 1e-15;
   `exact_star_state` raises ValueError for n_iter < 1 or rtol <= 0. `periodic_step_fields` returns shape (n, 1);
   "1 to 4 jumps" counts interior faces, and the periodic wrap face may add one.
6. Limiters test the same-sign condition with signs, not with the product a b > 0, which underflows near 1e-158
   and wrongly zeroed van Leer slopes; test inputs below 1e-300 are excluded because XLA on CPU flushes subnormals.

## 2026-11-20 Steps 6-7: conductor rulings

7. `AbstractReconstruction` and the stencil helpers `cells` and `check_padded` live in fv/reconstruction/constant.py;
   linear.py exports `face_coefficients`, used by eno.py. Section 11 import rows: muscl, eno, linear and weno import
   constant; eno also imports linear; muscl imports limiters. Every reconstruction raises ValueError for fewer than
   2 halo + 1 padded cells. Reconstructions are component-wise and variable-agnostic; the primitive-variable
   conversion for Euler (fv.md item i) is done by `FiniteVolume1D` (step 8).
8. Literal-typed static options (Roe `entropy_fix`, Phase 06 `Dealiasing` rule) reject unknown values with the
   beartype hook's TypeCheckError before `__check_init__` runs, so no ValueError test exists for them; the
   `__check_init__` ValueError remains for runs without the hook.

## 2026-11-20 Step P outcome, step R record, amendment 4 superseded

9. Supersedes amendment 4: step 23's gate test keeps the contract path tests/validation/euler1d/test_exact_riemann.py,
   because phase_gates.json (human-owned; gate.py runs that path) names it for P03-C01. The unit file
   tests/unit/fv/test_exact_riemann.py keeps its name too; both collect under --import-mode=importlib (same ruling as
   Phase 06 amendment 7).
10. Step P (provenance audit, merge 23fcea2): `toro2009_table4_1` and `toro2009_table4_2` stay UNVERIFIED under
    rule 2. Sources tried in the section 13 order (recorded in each key's registry notes): Springer Extra Materials
    (chapter 2 sample, preface, TOC only; TOC places section 4.3.3 at p. 129), Toro's unitn and Malaga course
    pages (no Table 4.1/4.2), arXiv:2005.04898 and arXiv:2412.03522 (seven-test sets with star values, not stated
    to reprint the book's tables, so not usable), Springer chapter-4 previews (pp. 115-116 only), Google Books
    (requests refused), archive.org (borrow-only), Einfeldt et al. 1991 (closed access). `band_kind` of
    `toro2009_table4_2` stays at its seed value until the key is VERIFIED. P03-C01 and P03-C07 are blocked with
    kind reference (BLOCKERS.md).
11. Step R (Q7 record): no substitute key was added, so step 18 (P03-C07) reads `KEY = "toro2009_table4_1"`.

## 2026-11-20 Step 9: conductor rulings

12. Section 6.3 advection smoke data becomes `1 + sin(2 pi x + 0.3) + 0.25 cos(6 pi x + 1.1)`. The contract's
    zero-mean field makes the conservation check vacuous: its scale max|totals(state0)| is itself round-off
    (5.55e-17, atol 1.92e-26 at n_ops 312000), so the MC, ENO3 and WENO-Z rows failed on 5.55e-17 to 1.11e-16 drift.
    A nonzero mean gives an O(1) conserved total, the same remedy the Phase 05 contract review required for its MAC
    smoke case. The CATALOG conservation check (used since Phase 01) is unchanged.
13. `riemann_case` records gcd(n_steps, 4) snapshots of n_steps / gcd steps (4 for the smoke case); `ALL` keeps a
    comment line inside the tuple so ruff format leaves it multi-line while it holds one splat.
14. Step 9 fast-tier budget ruling: tests/invariants/test_generated_invariants.py took 46.96 s before amendment 12 and
    66.94 s / 78.48 s after it, while 12 to 14 other worker python processes ran. Amendment 12 changed only the
    advection rows, which got cheaper (0.44 to 0.83 s each); the unchanged Euler translation cases doubled (to 5.5 to
    8.0 s) and the worker's unit tests went from 40 s to 116 s, so the overrun is machine load. Ruling: commit; the
    conductor re-times the file on an idle machine before the Phase 03 gate (with the full fast tier), and if it stays
    over 60 s or any case over 10 s, the conductor amends the heaviest Euler smoke cases (fewer cells or steps) with
    verifier review.
15. Step 15 found an HLL underflow defect in src/cfdlab/fv/riemann/fluxes.py: the flux numerator
    `(s_R f_L - s_L f_R + ...) / den` forms `u * u^2/2` for Burgers, which is subnormal for |u| below about 2.8e-103
    and is flushed to zero by XLA on CPU, so F(u, u) = 0 instead of u^2/2 (Hypothesis draw u = 4.7e-105). Ruling: fix
    the source, divide before multiplying (`(s_R/den) f_L - (s_L/den) f_R + ...`), in its own commit with the flux and
    semidiscrete unit tests rerun; check HLLC and Rusanov for the same pattern. No input range is excluded. The
    periodic wrap face is not required to be bitwise equal at both ends (XLA may round the same inputs differently at
    different array positions; Roe/Euler differs in the last bit); the contract's bitwise requirement covers interior
    faces, which `rhs` shares, and the telescoping round-off assertion covers the wrap face.
16. Gate-test row selections are scoped to this phase's family: P03-C09 selects `registry.select(family="fv",
    equations="burgers1d")` because Phase 06 added `spectral.burgers1d` with the same equations tag (interfaces.md
    ownership rule). P03-C07's Roe negative control runs on Toro test 2, so it reads `toro2009_table4_1` and is
    reference-blocked with the other C07 tests (all marked slow); the claim-set check needs no reference and stays in
    the fast tier. With a placeholder table (not Toro's values) all 8 C07 tests passed, and the Roe control went
    non-positive within 2 steps.
17. P03-C11 (tests/ad/test_taylor.py) restricts every row selection to the `FV1D_MODELS` keys, with a row-count test
    (12): `registry.select(family="fv")` also returns Phase 05's `fv2d.ins.collocated.rhiechow` (extends item 16).
    After amendment 12 the advection row's C11 numbers are J0 = 2.025 (contract 0.840) and floor 2.25e-13 (contract
    9.3e-14); the Taylor slopes are unchanged in meaning. Runtime risk: the fast part of test_taylor.py took 82 s on
    the loaded machine (no fast case over 7 s; the 11 Euler cases are slow); re-timed with the generated-invariants
    file before the gate (item 14).
18. Idle re-time (2026-11-20, no other agent running, main at b242080): tests/invariants/test_generated_invariants.py
    47 passed in 50.79 s (slowest case 7.13 s, MAC galilean; slowest Phase 03 case 2.15 s); the fast part of
    tests/ad/test_taylor.py 38 passed in 30.11 s (slowest 6.24 s). Both meet the 60 s file and 10 s case budgets,
    which closes the runtime risks of items 14 and 17.

## 2026-11-23 Phase 04 step S: key-scoped fv selections

19. Phase 04 adds `family="fv"` rows with keys `fv2d.compressible.*` and `fv3d.compressible.*` (Phase 04 contract
    sections 9.2 and 18), so the two unscoped Phase 03 selections are restricted to keys starting `fv1d.` (extends
    items 16 and 17): tests/invariants/test_conservation.py `ENTRIES = tuple(e for e in registry.select(family="fv",
    invariant="conservation") if e.metadata.key.startswith("fv1d."))` and tests/unit/registry/test_admodes.py
    `FV = tuple(e for e in registry.select(family="fv") if e.metadata.key.startswith("fv1d."))`. No assertion is
    changed. Without the filter a synthetic `fv2d.compressible` row (a `family="fv"` jvp-only entry injected by a
    scratch pytest plugin) fails `test_conservation_fv1d_discontinuous` with `KeyError: 'euler2d'` in `LAW_PARAMS`
    and `test_jvp_only_rows` with `assert 6 == 5`; with the filter both pass and the synthetic row is not collected.
    The Phase 03 sets are unchanged: 12 conservation rows (24 cases), 5 jvp-only rows, 12 `vjp_implicit` cases.
    The filter also drops Phase 05's `fv2d.ins.collocated.rhiechow` from `test_vjp_implicit_undeclared_everywhere`
    (13 collected cases before, 12 after, matching the docstring's "all 12"; that row's AD modes are Phase 05's
    to test). Audit of every `family="fv"` selection (`grep -rn 'family="fv"' tests src`): test_conservation.py
    line 38 and test_admodes.py line 18 (unscoped: fixed here); tests/ad/test_taylor.py lines 58-59 (scoped to
    `_FV1D_KEYS`, item 17: safe); tests/unit/registry/test_entries.py line 40 (`fv1d.` prefix: safe);
    tests/verification/fv/test_burgers_shock.py line 43 (`equations="burgers1d"`: safe); the `family="fv"` in
    `SolverMetadata(...)` of test-local models (test_tvd.py 106, test_contact_entropy.py 92, test_invariants.py
    273, test_sod_convergence.py 71, test_burgers_shock.py 200, test_von_neumann.py 61) and in
    src/cfdlab/fv/models.py 324 and src/cfdlab/incompressible/collocated.py 205 are metadata, not selections.
