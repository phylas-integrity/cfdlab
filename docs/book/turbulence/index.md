# Turbulence Modeling

This part turns the Phase 10 turbulence code of cfdlab into a sequence of worked chapters. It starts from the
Reynolds-averaged closures as pointwise objects, verifies them on the one problem with a closed-form answer
(homogeneous decay), validates the Spalart-Allmaras closure against direct numerical simulation of channel flow
with the modelling gap treated as a measured quantity, moves to large-eddy simulation on the periodic
pseudo-spectral solver, and ends with the spectral diagnostics that tie the pieces together.

Every number on these pages is printed by an executed cell. Where a reference value is not verified against an
open primary source, the chapter says so: the homogeneous-decay exponents of chapter 2 are derived, and their
published counterparts are UNVERIFIED (BLOCKERS.md); the Smagorinsky constant of chapter 4 is a conventional
value with no numerical claim, while the WALE constant is verified.

**Prerequisites.** The incompressible Navier-Stokes equations and the Fourier pseudo-spectral solver of the
spectral part (`cfdlab.spectral.ns3d`), explicit and implicit time stepping (`cfdlab.time`), and the steady-state
solver with implicit gradients (`cfdlab.adjoint.steady_ift`). Familiarity with the registry
(`cfdlab.registry.get(key).smoke_case()`) and the shared invariant checks (`cfdlab.testing.invariants.CATALOG`)
helps.

**Sources.** `src/cfdlab/turbulence`, the Phase 10 contract `docs/design/phase-10.md` and its amendments
`docs/decisions/phase10-contract-amendments.md`.

```{toctree}
:numbered:
:maxdepth: 1

01_rans_closures
02_homogeneous_decay
03_channel_flow
04_les
05_diagnostics
```
