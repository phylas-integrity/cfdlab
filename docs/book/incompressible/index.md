# Incompressible Flow and Immersed Boundaries

Incompressible flow is a constrained problem: the pressure has no evolution equation of its own and exists to
keep the velocity divergence free. This part follows how cfdlab enforces that constraint, from the exact
discrete projection on the staggered MAC grid to the segregated pressure-velocity algorithms of
finite-volume codes, the pressure-free vorticity-streamfunction form in two dimensions, buoyancy-driven
convection, and finally bodies that do not conform to the grid at all.

Every chapter states the method, derives the property that matters (projection identities, the
checkerboard kernel, the Arakawa invariants, the Rayleigh-Benard dispersion relation, the Brinkman slip),
and then measures it with the cfdlab code in {py:mod}`cfdlab.incompressible` and {py:mod}`cfdlab.ibm`.
The notebooks run on a CPU in a few minutes each on small grids; the gated, finer versions of the same
experiments live in the test suite and are named in each chapter's "In cfdlab" box.

**Prerequisites.** The finite-difference and finite-volume operators and the time steppers of the earlier
parts (method of lines, RK4 and SSPRK3, CFL limits), the Poisson solvers of `cfdlab.linalg`
(FFT/DCT, conjugate gradients), and basic linear algebra (projectors, symmetric eigenproblems). Chapter 4
uses SymPy for the stability calculus.

**Chapters.**

1. Projection methods: the MAC grid, the discrete Helmholtz-Hodge projection, Chorin's method, incremental
   and rotational pressure correction, and the measured time-splitting error.
2. Collocated grids: the pressure checkerboard, Rhie-Chow momentum interpolation, SIMPLE, SIMPLEC and PISO.
3. Vorticity-streamfunction: the Arakawa Jacobian and discrete conservation of energy and enstrophy.
4. Boussinesq convection: the exact free-free Rayleigh-Benard onset $Ra_c = 27\pi^4/4$ and the discrete
   growth rate by automatic differentiation.
5. Immersed boundaries: Peskin and Roma kernels, direct forcing with the exact $JPS$ solve, Brinkman
   penalization, the DFG 2D-1 cylinder, and the human ruling that selected the gated forcing scheme.

```{toctree}
:numbered:
:maxdepth: 1

01_projection_methods
02_collocated_rhie_chow
03_vorticity_arakawa
04_boussinesq_rayleigh_benard
05_immersed_boundaries
```
