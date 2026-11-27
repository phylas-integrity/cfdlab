# Compressible flow decisions (Phase 04)

Decision records for the Phase 04 multi-D compressible Euler and Navier-Stokes finite-volume schemes. Contract:
docs/design/phase-04.md (revision 4, CONTRACT-OK; sections 1, 7, 9, 10, 12 P04-C02 and 17, and the build order row
0). Written by build step 0. Later amendments go to docs/decisions/phase04-contract-amendments.md.

## 2026-11-23 (i) Dimension by dimension with the `P_d` sweep

The multi-D scheme reuses the Phase 03 1D reconstructions and numerical fluxes unchanged. For a sweep along axis
`d` the engine moves axis `d` first, permutes the components with the involution `P_d` that swaps slot 1 (the
normal momentum of the sweep law) and slot `1 + d`, reshapes the padded array to `(m, L ncomp)`, calls the
injected Phase 03 reconstruction (component-wise and variable-agnostic, Phase 03 amendment 7), reshapes back,
evaluates the injected Phase 03 numerical flux with the sweep law (`EulerSweep2D`, `EulerSweep3D`: the Euler
equations in a face-normal frame with passive transverse momenta), applies `P_d` again and differences along `d`.
`P_d` is its own inverse and component permutation is exact in floating point.

"Unsplit": the contributions of all axes are summed into one right-hand side evaluated at the same stage state (no
Strang or Lie splitting), and the Phase 02 `SSPRK3` advances it. No reconstruction or flux is rewritten; the only
Phase 03 edits are the additive `AbstractGasDynamicsLaw` mixin in fv/laws.py and the transverse star state of
`HLLC` (build step 2, bitwise unchanged for `Euler1D`). A separate `HLLCND` flux was rejected (it duplicates the
Phase 03 flux and its tests), and `cfdlab.fv` never imports `cfdlab.compressible`.

## 2026-11-23 (ii) `space_order = 2` and the midpoint-rule order limit

Every row declares `space_order = 2` and uses MUSCL with the van Leer limiter. A dimension-by-dimension finite
volume scheme that evaluates one numerical flux at each face midpoint is second-order accurate on smooth multi-D
nonlinear problems whatever the order of the 1D reconstruction, because the midpoint rule approximates the
face-averaged flux to `O(h^2)` (Zhang, Zhang and Shu 2011, doi:10.4208/cicp.291109.080410s).

Evidence (contract section 15 finding 2, isentropic vortex, max-norm density, T = 2): WENO-Z gives order 1.937
(local 1.850, 1.965, 1.988), MUSCL van Leer 1.997. Higher order needs the Buchmuller-Helzel average-to-point
corrections (doi:10.1007/s10915-014-9825-1) or a finite-difference WENO formulation; out of Phase 04 scope (open
question Q4), and no row claims more than order 2.

## 2026-11-23 (iii) Primitive versus conservative variables

The Euler and Navier-Stokes rows reconstruct the primitive variables `(rho, v, p)` (Phase 03 decision (i)). The
positivity row reconstructs the conservative variables, because the Zhang-Shu limiter needs the exact convex
decomposition of the cell average into its face values (decision (iv)), which holds to round-off only for a linear
reconstruction of the conservative variables.

Evidence (contract section 15 finding 8, near-vacuum double rarefaction, `|v| = 5`): conservative MUSCL without
the limiter is non-finite after step 1; with the limiter the minimum of `rho` and `p` over the run is 1.825e-3.

## 2026-11-23 (iv) Zhang-Shu positivity with the two-point decomposition

The positivity row applies the Zhang-Shu scaling limiter (Zhang and Shu 2010, doi:10.1016/j.jcp.2010.08.016) to
the conservative MUSCL face values per axis, with the two-point decomposition
`u_bar = (u_{i-1/2}^+ + u_{i+1/2}^-) / 2` of the cell average: the faces are scaled toward the average by one
`theta` in `[0, 1]` so that density and then pressure at both faces stay at or above `eps`, and the average is
unchanged. Positivity of the full scheme is measured, not proven (risk R5); the limiter's need and activity are
asserted on the near-vacuum cases only (P04-C08, Q10), while the Sedov cases check positivity (the limiter is
never active there, section 15 finding 8). An inactive limiter is not bitwise identical to the unlimited program
(section 15 finding 11, 8.9e-15 after 87 steps at N = 32), so P04-C08 asserts zero activity plus round-off
equality, not bitwise equality.

## 2026-11-23 (v) `SymmetricModel` Protocol instead of `Case.symmetries`

`rotation_reflection` finds the symmetry actions through a runtime-checkable Protocol `SymmetricModel`
(`symmetry_actions()`) in `cfdlab.testing.invariants`, not through the defaulted trailing field `Case.symmetries`
suggested in docs/decisions/invariants.md (2026-11-18). The action (which axes may be rotated, which momentum
components flip, whether the boundary rules are mirror invariant) is a property of the model's grid, boundary
condition and state layout; a field on `Case` would make every case of a model repeat it and would let a case
builder declare an action the model does not commute with. The Protocol needs no core change and follows the
Phase 03 `PositivityModel` precedent. Details: docs/decisions/invariants.md, entry "Phase 04 rotation_reflection".

## 2026-11-23 (vi) IC-2 not adopted

Phase 03 Q5, IC-2 "metadata as an instance field", is not adopted. Phase 04 has five rows; the one-class-per-row
pattern costs five one-line final classes, while IC-2 would migrate every existing model and hierarchy rule (c).
Revisit when a phase needs more than about 20 combinations.

## 2026-11-23 (vii) Family and key scheme

Rows are `family = "fv"` with keys `fv2d.compressible.*` and `fv3d.compressible.*` and equations tags `euler2d`,
`euler3d`, `cns2d`, `cns3d`. Every Phase 04 gate file selects `-k compressible`, so every Phase 04 test id contains
`compressible`, and row selections are `registry.select(family = "fv", ...)` filtered to keys containing
`.compressible.`. The two Phase 03 selections that were not key-scoped (tests/invariants/test_conservation.py and
tests/unit/registry/test_admodes.py) are restricted to keys starting `fv1d.` by build step S (Phase 03 amendment
19); a family other than `fv` was rejected because it misstates the method family.

## 2026-11-23 (viii) Golden policy (proposal T1)

The first regression golden (P04-C09, double Mach reflection) compares each column with the tolerance of
`golden_tolerances(scales, n_ops = ..., dtype = ...)` (proposal T1, conductor build step T, with its
APPROVED-BY-VERIFIER line in docs/decisions/tolerances.md): per column `{"atol": C_ROUNDOFF gamma(n_ops)
scale_column, "rtol": 0}`, with each column's scale the measured maximum absolute value of that field in the run,
so a small field is not compared with the tolerance of a large one. A golden records a deterministic computation;
rerunning it with the same code and pinned stack reproduces each field up to the forward error bound of `n_ops`
operations, and any algorithmic change goes through scripts/regen_golden.py with a reason (docs/decisions/goldens.md).

## 2026-11-23 (ix) Mixed P04-C02 norms

P04-C02 (isentropic vortex, levels N = 32 to 256) gates each row in the norm in which its levels are asymptotic:

- the primitive-variable rows in the max norm of the density error (the order of the face values in the smooth
  core, where the limiter is inactive); prototype 6.740e-2, 1.746e-2, 4.251e-3, 1.070e-3, fit 1.997;
- the conservative-variable positivity row in the L1 norm `h^2 sum |rho - rho_exact| / 100`; prototype 3.578e-3,
  9.721e-4, 2.565e-4, 6.137e-5, fit 1.952. Component-wise limiting of the momenta clips their extrema near the
  vortex core, an `O(h)` error on `O(h)` of the area, which the L1 norm sees as `O(h^2)` and the max norm does not
  (max norm local orders 1.514, 0.575, 1.454; risk R3). The positivity row's docstring states the limitation:
  max-norm density order on smooth vortex data is not claimed.

A single L1 norm for every row was measured and rejected: over N = 64 to 512 the primitive row gives fit 2.207
(local 2.328, 2.211, 2.081), still above order 2 and outside the 0.15 band at N = 512, and the N = 512 level cost
2002 s on the loaded machine. The other norm is logged for both rows.
