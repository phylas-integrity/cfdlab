# Reduced-Order Models and Machine Learning

This part covers the Phase 12 methods of cfdlab: projection-based reduced-order models, data-driven operator
models and small neural models, each checked against a statement whose answer is derived independently (a full-basis
identity, a discrete error bound, a circulant spectrum, intrusive operators, the Cole-Hopf series, a symmetry).

- Chapter 1 derives proper orthogonal decomposition in a weighted inner product (SVD and snapshot methods), the
  energy identity, and a discrete POD-Galerkin error bound in terms of the discarded energy.
- Chapter 2 treats exact and optimized dynamic mode decomposition and operator inference, with exact recovery of a
  known spectrum and of intrusive quadratic operators.
- Chapter 3 proves discretization invariance and shift equivariance of the Fourier neural operator, and trains a
  DeepONet, reporting its recorded training shortfall.
- Chapter 4 trains a physics-informed network for viscous Burgers' equation against the Cole-Hopf solution.
- Chapter 5 trains a conservative learned flux closure through a differentiable coarse solver and tests its long
  rollouts; it closes with the graph network and the convolutional autoencoder.

**Prerequisites.** Finite-volume schemes for scalar conservation laws (upwind and Rusanov fluxes, SSPRK3 time
stepping), the Arakawa vorticity model, basic linear algebra (SVD, least squares) and reverse-mode automatic
differentiation through time steppers. Training runs in these notebooks are shortened versions of the gated
configurations; each chapter says where.

```{toctree}
:numbered:
:maxdepth: 1

01_pod
02_dmd_opinf
03_neural_operators
04_pinn_burgers
05_solver_in_loop
```
