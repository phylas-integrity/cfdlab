# Particle Methods: SPH, Vortex, DEM

Particle methods discretize a continuum, or a granular material, by moving points that carry mass, momentum or
circulation. They need no mesh for advection, follow free surfaces and grains naturally, and, when the pair
interactions are written antisymmetrically, conserve linear and angular momentum to round-off by construction. That
last property is the thread through this part: every family in `cfdlab` is tested for it, and every chapter shows it
holding in floating point.

The part covers four families that share one particle substrate (`cfdlab.particles`: fixed-capacity cell lists,
neighbour lists with sticky overflow flags, and a kick-drift-kick stepper):

- **Smoothed particle hydrodynamics** (chapters 1 to 3): kernels, weakly compressible SPH with delta-SPH, dummy-particle
  walls, the transport-velocity formulation, incompressible SPH by exact discrete projection, and the dam break.
- **Vortex methods** (chapter 4): Gaussian blobs with core spreading, particle strength exchange and vortex-in-cell
  with remeshing.
- **The discrete element method** (chapter 5): linear and Hertz-Mindlin contacts, Coulomb friction, rolling
  resistance and the Hertz impact.
- **CFD-DEM coupling** (chapter 6): drag closures, the void fraction, and the unresolved and resolved exchanges.

Two chapters report results that did not meet the original contract. Chapter 2 explains why the order-2 gate of the
transport-velocity Taylor-Green test was replaced by an error bound (Phase 09 amendment 19), and chapter 3 presents
the measured gap between the simulated dam-break front and the Martin and Moyce experiment, for which criterion
P09-C05 was withdrawn as a known limitation (Phase 09 amendments 17 and 18). Both are shown with their measurements;
no band was widened.

**Prerequisites.** The incompressible Navier-Stokes and vorticity equations, explicit Runge-Kutta and
velocity-Verlet time stepping, and the conjugate gradient method. Chapter 6 uses the immersed-boundary transfer
operators and the MAC grid of the incompressible-flow part. Every notebook runs on a CPU in a few minutes; the gate
tests in `tests/` run the finer levels.

```{toctree}
:numbered:
:maxdepth: 1

01_sph_foundations
02_tvf_isph
03_dam_break
04_vortex_methods
05_dem
06_cfd_dem
```
