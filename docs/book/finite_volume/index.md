# Finite Volume and Compressible Flow

This part builds a modern shock-capturing finite volume method piece by piece and runs every piece with
cfdlab. Each chapter states the mathematics (the conservation law, the discretization as implemented, and a
stability or accuracy result with its source), then executes small cfdlab experiments that check the claim and
print the observed errors and orders.

1. **Conservation laws and the finite volume method.** Weak solutions and the Rankine-Hugoniot condition, the
   flux-difference form of {py:mod}`cfdlab.fv.semidiscrete`, discrete conservation, the Lax-Wendroff theorem
   (a shock at the right speed, and a non-conservative scheme that freezes it) and the CFL condition.
2. **Reconstruction and limiters.** Total variation, Harten's lemma and Godunov's barrier; MUSCL with the
   minmod, van Leer, MC and superbee limiters; WENO5-JS and WENO-Z; a convergence-order plot of the face values
   and a comparison on smooth and discontinuous data.
3. **Riemann solvers.** The exact Euler Riemann solver, then Rusanov, HLL, HLLC and Roe with the Harten entropy
   fix, compared on Sod's shock tube against the exact solution; the entropy glitch of a transonic rarefaction
   and the loss of positivity of the Roe flux.
4. **Strong-stability-preserving time integration.** The Shu-Osher form, the SSP coefficient and its proof;
   SSPRK2 and SSPRK3 against non-SSP methods of the same order on a TVD spatial operator; temporal orders.
5. **Multi-dimensional Euler and Navier-Stokes equations.** The unsplit dimension-by-dimension engine, HLLC
   with transverse momenta, viscous fluxes, the Zhang-Shu positivity limiter, and four problems: isentropic
   vortex, heated Couette flow, a near-vacuum double rarefaction and the double Mach reflection.

**Prerequisites.** Calculus and linear algebra, the notion of a hyperbolic partial differential equation, and
Runge-Kutta methods for ODEs at the level of the time-integration part of this book. The code cells use JAX
(`jax.numpy`) and matplotlib; every chapter runs on a CPU in a few minutes with small grids.

**Notation.** Cell averages are $\bar u_i$, cells have width $h$ (or $\Delta x_d$ along axis $d$), face states
are $u^-_{i+1/2}$ (from the left cell) and $u^+_{i+1/2}$ (from the right cell), and $F$ is a numerical flux.

```{toctree}
:numbered:
:maxdepth: 1

01_conservation_laws
02_reconstruction_limiters
03_riemann_solvers
04_ssp_time_integration
05_multid_euler_navier_stokes
```
