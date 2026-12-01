# Fluid-Structure Interaction

This part couples a fluid and a structure through a shared interface, the way `cfdlab.fsi` does it: two separate
solvers (partitions) that exchange interface displacement and interface load, iterated to agreement within
every time step. Every partition is advanced with the implicit midpoint rule, which gives second order in time,
an exact discrete energy identity for linear structures, and the discrete geometric conservation law on moving
meshes.

The chapters follow the order in which the pieces depend on each other:

1. **Partitioned coupling.** The interface fixed point $x = F(x)$, Gauss-Seidel, Aitken and IQN-ILS
   acceleration, and implicit differentiation through the converged coupling.
2. **The added-mass instability.** Why Gauss-Seidel coupling diverges for light structures in dense
   incompressible fluids: the closed-form piston argument, the elastic channel wall of Causin, Gerbeau and
   Nobile (2005) and its critical density ratio $r^\star$, with divergence shown below it.
3. **Structures.** Spring-mounted rigid body, Euler-Bernoulli beam and Saint Venant-Kirchhoff solid; the midpoint
   energy identity and the $O(\Delta t^3)$ per-step energy defect of the nonlinear solid.
4. **ALE fluids.** The discrete geometric conservation law, harmonic mesh motion and free-stream preservation.
5. **Energy identities, the piston and immersed boundaries.** Interface energy balance, verification against the
   closed-form elastic piston, and an introduction to immersed-boundary FSI that reports an open added-mass
   result as it stands.

**Prerequisites.** Finite volumes on structured meshes and Q1/Q2 finite elements (earlier parts of the book),
the implicit midpoint rule, and basic fixed-point iteration theory. Chapter 5 refers to the immersed boundary
method of the incompressible part. Every number on these pages was printed by the executed cells; the cells use
small grids and run in a few minutes on a laptop CPU.

**Sources.** The design contract `docs/design/phase-7F.md`, the decision log
`docs/decisions/phase7F-contract-amendments.md`, and the modules under `src/cfdlab/fsi/`.

```{toctree}
:numbered:
:maxdepth: 1

01_partitioned_coupling
02_added_mass_instability
03_structures
04_ale_fluids
05_energy_piston_ibm
```
