# Adjoints and Uncertainty Quantification

Every solver in cfdlab is written in JAX, so every rollout can be differentiated in forward and reverse mode. This
part turns that capability into tools: verified discrete adjoints, memory-bounded reverse mode, gradients of steady
states without unrolling, Jacobian spectra, and the forward and inverse uncertainty quantification that later parts
(reduced-order models, machine learning, benchmarks) build on. Each chapter states the mathematics, then runs the
library code of `cfdlab.adjoint` and `cfdlab.uq` on small registry cases and checks the result against a closed form,
a theorem or a statistical law.

The chapters follow the contract of Phase 11 (docs/design/phase-11.md) and the decisions recorded in
docs/decisions/adjoint.md. Every number printed in the notebooks comes from the executed cells; the tests that gate
the same claims are listed at the end of each chapter.

**Prerequisites.** The time-integration loop `cfdlab.time.integrate` and its two-level checkpointing, the solver
registry and its smoke cases (`cfdlab.registry`), and the Phase 02 nonlinear solvers (`NewtonSolver`,
`OneStepNewton`). Familiarity with automatic differentiation in JAX (`jax.jvp`, `jax.vjp`, `jax.grad`) and with basic
probability (Gaussian densities, the central limit theorem) is assumed.

**Chapters.**

1. *Discrete adjoints and reverse mode*: the adjoint recursion, real views of PyTrees, Taylor remainders with the
   pre-registered step ladder, and the dot-product test on registry rows.
2. *Checkpointing*: unrolled, two-level and recursive schedules, their memory models, and the memory XLA actually
   allocates.
3. *Steady-state and continuous adjoints*: implicit-function-theorem gradients against unrolled pseudo time, and the
   characteristic adjoint of inviscid Burgers as a reference for a discrete adjoint.
4. *Jacobian spectra*: dense and randomized singular values, checked on the closed-form spectrum of the heat
   propagator.
5. *Forward uncertainty quantification*: Gauss-Hermite and Smolyak quadrature, Hermite polynomial chaos, and Monte
   Carlo with standard errors.
6. *Inverse uncertainty quantification*: the Laplace approximation, the linear-Gaussian posterior, simulation-based
   calibration, and ensembles.

```{toctree}
:maxdepth: 1
:numbered:

01_discrete_adjoints
02_checkpointing
03_steady_and_continuous_adjoints
04_jacobian_spectra
05_forward_uq
06_inverse_uq
```
