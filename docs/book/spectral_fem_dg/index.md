# Spectral, Finite Element and DG Methods

Finite differences and finite volumes approximate derivatives locally. The methods of this part instead
approximate the solution by a global or piecewise expansion in a function basis and ask that the residual vanish
against a family of test functions. When the basis is a Fourier or Chebyshev series on the whole domain the result
is a spectral method, whose error decays faster than any power of the resolution for smooth solutions. When the
basis is piecewise polynomial on a mesh it is a finite element method, whose theory (Lax-Milgram, Cea's lemma,
Brezzi's inf-sup condition) predicts convergence rates before a single line of code is run. When the piecewise
polynomials are allowed to jump between elements it is a discontinuous Galerkin method, which combines the
high-order accuracy of finite elements with the upwinding and conservation of finite volumes.

The chapters move from the periodic box to walls and then to general meshes:

1. Fourier pseudo-spectral methods: aliasing and the 2/3 rule, ETD and IMEX time stepping, Burgers and
   Kuramoto-Sivashinsky.
2. Navier-Stokes in spectral form: 2D vorticity, the 3D rotational form with the Leray projection, the
   Taylor-Green vortex and its energy spectrum.
3. Chebyshev collocation for the Orr-Sommerfeld stability problem, and the spectral element method.
4. Continuous Galerkin in the abstract: Lax-Milgram, Cea's lemma, the a priori estimate and the observed P1/P2
   orders.
5. Mixed problems: Brezzi's theorem, the discrete inf-sup condition, Taylor-Hood, PSPG, SUPG and Nitsche's method.
6. Discontinuous Galerkin: numerical fluxes, energy stability, TVB and Zhang-Shu limiters.

**Prerequisites.** Linear algebra and the basic theory of ODE integrators (stability regions, order); Fourier
series; for chapters 4 and 5, the Sobolev space $H^1$ and weak derivatives at the level of an introductory PDE
course. The time integrators of `cfdlab.time` are summarized where they are first used (chapter 1), and the
Riemann solvers that serve as DG fluxes come from the finite volume part. Every chapter is an executed notebook: the numbers in the
text come from the cells above them and run in about a minute or two on a laptop CPU.

```{toctree}
:numbered:
:maxdepth: 1

01_fourier_pseudospectral
02_spectral_navier_stokes
03_orr_sommerfeld_sem
04_continuous_galerkin
05_mixed_inf_sup
06_discontinuous_galerkin
```
