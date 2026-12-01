# Verification and Validation Method

Every other part of this book ends its chapters with an "In cfdlab" box that names the tests verifying a claim.
This part explains what those tests actually assert and why a pass means something. It covers the machinery that
all of cfdlab's verification and validation rests on: how a round-off tolerance is derived instead of typed, how an
observed order of accuracy is measured and accepted, where reference values come from and what happens when a
source cannot be read, how invariant tests are generated from the registry, how gradients are checked without
knowing them, and how the phase gates and the decisions record turn individual tests into a decision.

The vocabulary follows Roache (*Verification and Validation in Computational Science and Engineering*, Hermosa
1998) and ASME V&V 20 (2009): **code verification** asks whether the code solves its discrete equations and whether
they converge at the designed rate (chapters 1, 2, 4 and 5); **validation** asks whether the model agrees with
reference data within a stated uncertainty (chapters 3 and 6).

**Prerequisites.** Floating-point arithmetic at the level of Higham, *Accuracy and Stability of Numerical
Algorithms* (2nd ed., SIAM 2002), chapters 1 to 3; Taylor's theorem; basic finite differences and Runge-Kutta
methods. Chapters 4 and 5 use registry rows from the finite-volume and spectral parts, but only through their smoke
cases, so those parts need not be read first.

**Code.** {py:mod}`cfdlab.testing.tolerances`, {py:mod}`cfdlab.testing.provenance`,
{py:mod}`cfdlab.testing.invariants`, {py:mod}`cfdlab.verification.mms`, {py:mod}`cfdlab.adjoint.taylor`, and the
gate script `scripts/gate.py`. Decisions: `docs/decisions/tolerances.md`, `references.md`, `invariants.md`,
`gates.md` and `adjoint.md`.

```{toctree}
:numbered:
:maxdepth: 1

01_roundoff_tolerances
02_convergence_order
03_reference_provenance
04_generated_invariants
05_adjoint_consistency
06_gates_amendments
```
