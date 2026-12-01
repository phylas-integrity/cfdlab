# Lattice Boltzmann

The lattice Boltzmann method replaces the Navier-Stokes equations by a discrete kinetic equation: a few populations
per node, each moving with one lattice velocity, relaxed toward a local equilibrium and streamed one node per step.
The macroscopic equations are not written into the code; they emerge in the limit of small Knudsen and Mach numbers.
This part follows that idea through `cfdlab.lbm`, from the velocity sets to a validated cavity flow.

**What the part covers.**

1. *From kinetic theory to lattice Boltzmann.* The BGK-Boltzmann equation, Hermite quadrature and the velocity sets
   D2Q9, D3Q19 and D3Q27, isotropy in exact arithmetic, the Chapman-Enskog recovery of Navier-Stokes with
   $\nu = c_s^2(\tau - 1/2)$, and the lattice Mach error measured as an $O(u^3)$ Galilean defect.
2. *Collision operators.* BGK, TRT with the magic parameter, MRT and the entropic KBC collision; their identities,
   their accuracy on shear-wave decay and their stability near $\tau = 1/2$.
3. *Boundary conditions and forcing.* Halfway bounce-back, moving walls, Zou-He velocity and pressure faces and Guo
   forcing, verified on force-driven Poiseuille flow, where TRT with $\Lambda = 3/16$ is exact.
4. *Lid-driven cavity.* Steady-state detection, the compressibility (Mach) gap of Phase 08 amendment 10, and the
   status of the Ghia comparison, which is reference-blocked.

**Prerequisites.** The weakly compressible Navier-Stokes equations, Fourier modes of a periodic grid, and the
convergence-order language of the verification part. Some familiarity with JAX (`jax.jit`, `jax.lax.fori_loop`) helps
in reading the code cells. Everything runs in lattice units ($\Delta x = \Delta t = 1$, $c_s^2 = 1/3$) and in float64.

The chapters run on smaller grids and shorter runs than the tests they cite, so that each notebook executes in a few
minutes on a CPU. Every number printed comes from the executed cells; the tests in `tests/` remain the authority for
the pinned tolerances.

```{toctree}
:numbered:
:maxdepth: 1

01_kinetic_theory
02_collision_operators
03_boundaries_forcing
04_lid_driven_cavity
```
