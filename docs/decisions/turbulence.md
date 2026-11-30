# Turbulence decisions (Phase 10)

Recorded by the conductor at Phase 10 build step 0 (2026-11-28), from docs/design/phase-10.md revision 2 (single
verifier pass on e0f8844, human ruling of 2026-11-26: one pass, no further review): section 1 decisions 1 to 7,
section 2.2 (family tags) and section 8 P10-C04 with section 16 Q6 and section 17 gap 1 (band rule). Later
amendments go to docs/decisions/phase10-contract-amendments.md.

## Decisions of contract section 1

1. Closures are not models. `turbulence.rans.base.AbstractRANSClosure` holds coefficients and pointwise source
   terms; final `AbstractModel` subclasses (one per registry row, the ClassVar-metadata identity rule) compose a
   closure with a geometry: `HomogeneousDecay*` (0D, homogeneous isotropic decay) and `Channel1D*` (fully developed
   channel, `u_tau = h = 1` units, `nu = 1 / Re_tau`, unit pressure gradient). LES models
   (`turbulence.les.models`) wrap `RotationalNS3D` and add `P_L div(2 nu_t S)`; eddy viscosities are pointwise
   functions of the velocity-gradient tensor (`smagorinsky.py`, `wale.py`, `dynamic.py`).
2. Steady channel solutions are `steady_state(model, guess, params, NewtonSolver(...))` (Phase 11) from a guess
   produced by pseudo-time `BackwardEuler` continuation (pseudo-transient continuation, Kelley and Keyes 1998). The
   inventory's "1D channel with Newton solve" is exactly this; no new solver.
3. The channel gates use SA and SST, which integrate to the wall (`y+_1 < 1`). The standard k-epsilon model needs
   wall functions or damping in a channel; no criterion asks for a k-epsilon channel, so k-epsilon is implemented as
   a closure and gated in decay (P10-C01) and positivity (P10-C02) only (Q2).
4. Every reference value is either derived in the test (rule 1: decay exponents, Poiseuille, Parseval, Germano,
   filter moments, near-wall power law) or tabulated with a sha256 data file (rule 2: MKM profiles, HiOCFD series).
   No test contains a literal tolerance: round-off assertions use `assert_roundoff` / `assert_array_roundoff` with
   a stated scale and `n_ops`; orders use `assert_convergence_order`; DNS comparisons use `assert_within_band` with
   the V&V 20 band of numerical and reference uncertainty (contract section 8); LES versus no-model compares two
   measured numbers.
5. Modeling gaps are measured, not hidden. P10-C04 asserts separately (a) the numerical error decreases under
   refinement and is small against the gap (both measured), and (b) the modeling gap against the DNS sits inside
   the frozen D2 reproduction band (contract section 9; the prototype figures there are unverified design evidence
   from TLS-unverified files).
6. `limits` is implemented in `cfdlab.testing.invariants` through a runtime-checkable Protocol `LimitModel` (the
   Phase 03 `PositivityModel` precedent; no core interface change): the model returns the limit state and the
   reduced case, and the check compares the two runs at round-off.
7. Rows (contract section 4): 9 rows in two new families, `rans` and `les`, so no Phase 05 or 06 family-scoped
   selection (`family="spectral"`, `equations="ins3d"`) picks them up. Each final model and its row land in the
   same commit.

## Family tags (contract section 2.2)

`family = "rans"` with `equations` `"rans0d"` (decay) and `"rans1d_channel"`; `family = "les"` with `equations =
"les3d"`. Tests select by family and key, never by `equations` alone: every row selection is
`registry.select(family="rans")` or `registry.select(family="les")` filtered by a key prefix (contract section 8).

## Band rule (contract section 8 P10-C04, section 16 Q6, section 17 gap 1)

- Notation (per model and `Re_tau`, DNS points `i` with `0 < y_i/h <= 1`, RANS nodes interpolated linearly):
  `e_i^n = U+_n(y_i) - U+_DNS,i`, the modeling gap `g^n = max_i |e_i^n|`, `u_num,i = |U+_257(y_i) - U+_129(y_i)|`
  (the 129/257 levels), `d_129 = max_i u_num,i`, `u_ref,i` = half a unit in the last printed digit of `Umean_i` in
  the leaf (the Ghia half-digit term of P05-C07 / P08-C08).
- Band: `b_i = sqrt(u_num,i^2 + u_ref,i^2)` per point (ASME V&V 20 without input uncertainty, the P08-C08 form),
  `band_kind = "proposed"`. The band holds only numerical and reference uncertainty; nothing measured from the
  model-versus-DNS difference enters it (conductor ruling, standing measured-gap rule).
- The modeling gap `g` is a separate asserted quantity: grid-converged (`|g_257 - g_129| <= d_129`) and dominating
  the numerical error (`g_257 > d_129`).
- D2 freeze (Phase 05 D2 precedent): the first run of tests/validation/turbulence/test_channel_rans.py on VERIFIED
  leaves (step 19) records `g^257` and every `e_i^257` per model and `Re_tau`; the conductor freezes them into
  docs/decisions/references.md, entry "P10-C04 D2 freeze", before step 19 commits, and the test holds them as a
  module constant citing that entry. Later runs must reproduce them within `b_i`. The gap values are reported at
  the gate as modeling gaps, never as a pass margin.
