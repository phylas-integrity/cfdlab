# API reference

## Core interfaces

```{eval-rst}
.. automodule:: cfdlab.core.interfaces
   :exclude-members: PyTree, Params

.. automodule:: cfdlab.core.field
```

## Time integration

```{eval-rst}
.. automodule:: cfdlab.time.integrate

.. automodule:: cfdlab.time.tableaus

.. automodule:: cfdlab.time.explicit

.. automodule:: cfdlab.time.ssp

.. automodule:: cfdlab.time.exponential

.. automodule:: cfdlab.time.symplectic

.. automodule:: cfdlab.time.implicit

.. automodule:: cfdlab.time.imex

.. automodule:: cfdlab.time.cfl
```

## Linear algebra

```{eval-rst}
.. automodule:: cfdlab.linalg.dense

.. automodule:: cfdlab.linalg.poisson

.. automodule:: cfdlab.linalg.sparse

.. automodule:: cfdlab.linalg.krylov

.. automodule:: cfdlab.linalg.precond

.. automodule:: cfdlab.linalg.multigrid

.. automodule:: cfdlab.linalg.fft_poisson

.. automodule:: cfdlab.linalg.sparse_direct
```

## Nonlinear solvers

```{eval-rst}
.. automodule:: cfdlab.nonlinear.jfnk

.. automodule:: cfdlab.nonlinear.linearized

.. automodule:: cfdlab.nonlinear.continuation
```

## Grids

```{eval-rst}
.. automodule:: cfdlab.grids.uniform

.. automodule:: cfdlab.grids.stretched

.. automodule:: cfdlab.grids.staggered

.. automodule:: cfdlab.grids.chebyshev
```

## Meshes and particles

```{eval-rst}
.. automodule:: cfdlab.meshes.simplex

.. automodule:: cfdlab.meshes.quad

.. automodule:: cfdlab.meshes.io

.. automodule:: cfdlab.meshes.refine

.. automodule:: cfdlab.particles.container
```

## Boundary conditions

```{eval-rst}
.. automodule:: cfdlab.bc.ghost

.. automodule:: cfdlab.bc.weak

.. automodule:: cfdlab.bc.staggered
```

## Finite differences

```{eval-rst}
.. automodule:: cfdlab.fd.weights

.. automodule:: cfdlab.fd.central

.. automodule:: cfdlab.fd.upwind

.. automodule:: cfdlab.fd.compact

.. automodule:: cfdlab.fd.derivative

.. automodule:: cfdlab.fd.mac

.. automodule:: cfdlab.fd.symbols
```

## Finite volume (1D)

```{eval-rst}
.. automodule:: cfdlab.fv.laws

.. automodule:: cfdlab.fv.semidiscrete

.. automodule:: cfdlab.fv.models

.. automodule:: cfdlab.fv.cases

.. automodule:: cfdlab.fv.reconstruction.constant

.. automodule:: cfdlab.fv.reconstruction.limiters

.. automodule:: cfdlab.fv.reconstruction.linear

.. automodule:: cfdlab.fv.reconstruction.muscl

.. automodule:: cfdlab.fv.reconstruction.eno

.. automodule:: cfdlab.fv.reconstruction.weno

.. automodule:: cfdlab.fv.riemann.fluxes

.. automodule:: cfdlab.fv.riemann.exact

.. automodule:: cfdlab.registry.admodes
```

## Compressible flow

```{eval-rst}
.. automodule:: cfdlab.compressible.eos

.. automodule:: cfdlab.compressible.laws

.. automodule:: cfdlab.compressible.bc

.. automodule:: cfdlab.compressible.viscous

.. automodule:: cfdlab.compressible.positivity

.. automodule:: cfdlab.compressible.semidiscrete

.. automodule:: cfdlab.compressible.models

.. automodule:: cfdlab.compressible.problems

.. automodule:: cfdlab.compressible.cases
```

## Spectral methods

```{eval-rst}
.. automodule:: cfdlab.spectral.fourier

.. automodule:: cfdlab.spectral.chebyshev

.. automodule:: cfdlab.spectral.shen

.. automodule:: cfdlab.spectral.dealias

.. automodule:: cfdlab.spectral.channel

.. automodule:: cfdlab.spectral.orr_sommerfeld

.. automodule:: cfdlab.spectral.ad

.. automodule:: cfdlab.spectral.models1d

.. automodule:: cfdlab.spectral.ns2d

.. automodule:: cfdlab.spectral.ns3d

.. automodule:: cfdlab.spectral.cases
```

## Spectral elements

```{eval-rst}
.. automodule:: cfdlab.sem.gll

.. automodule:: cfdlab.sem.mesh

.. automodule:: cfdlab.sem.poisson
```

## Finite elements

```{eval-rst}
.. automodule:: cfdlab.fem.quadrature

.. automodule:: cfdlab.fem.elements

.. automodule:: cfdlab.fem.dofmap

.. automodule:: cfdlab.fem.space

.. automodule:: cfdlab.fem.forms

.. automodule:: cfdlab.fem.constraints

.. automodule:: cfdlab.fem.nitsche

.. automodule:: cfdlab.fem.poisson

.. automodule:: cfdlab.fem.supg

.. automodule:: cfdlab.fem.stokes

.. automodule:: cfdlab.fem.navier_stokes
```

## Discontinuous Galerkin

```{eval-rst}
.. automodule:: cfdlab.dg.reference1d

.. automodule:: cfdlab.dg.mesh1d

.. automodule:: cfdlab.dg.reference2d

.. automodule:: cfdlab.dg.mesh2d

.. automodule:: cfdlab.dg.fluxes

.. automodule:: cfdlab.dg.operators

.. automodule:: cfdlab.dg.limiters

.. automodule:: cfdlab.dg.stepping

.. automodule:: cfdlab.dg.models

.. automodule:: cfdlab.dg.cases
```

## Incompressible flow

```{eval-rst}
.. automodule:: cfdlab.incompressible.base

.. automodule:: cfdlab.incompressible.projection

.. automodule:: cfdlab.incompressible.convection

.. automodule:: cfdlab.incompressible.mac_model

.. automodule:: cfdlab.incompressible.fractional_step

.. automodule:: cfdlab.incompressible.vorticity

.. automodule:: cfdlab.incompressible.collocated

.. automodule:: cfdlab.incompressible.simple

.. automodule:: cfdlab.incompressible.piso

.. automodule:: cfdlab.incompressible.boussinesq

.. automodule:: cfdlab.incompressible.observables
```

## Immersed boundaries

```{eval-rst}
.. automodule:: cfdlab.ibm.kernels

.. automodule:: cfdlab.ibm.transfer

.. automodule:: cfdlab.ibm.direct_forcing

.. automodule:: cfdlab.ibm.brinkman
```

## Adjoint and UQ

```{eval-rst}
.. automodule:: cfdlab.adjoint.realview

.. automodule:: cfdlab.adjoint.taylor

.. automodule:: cfdlab.adjoint.checkpoint

.. automodule:: cfdlab.adjoint.continuous_burgers

.. automodule:: cfdlab.adjoint.steady_ift

.. automodule:: cfdlab.adjoint.jacobian_spectrum

.. automodule:: cfdlab.uq.sparse_grids

.. automodule:: cfdlab.uq.pce

.. automodule:: cfdlab.uq.montecarlo

.. automodule:: cfdlab.uq.laplace

.. automodule:: cfdlab.uq.sbc

.. automodule:: cfdlab.uq.hmc_bridge

.. automodule:: cfdlab.uq.ensembles
```

## Verification

```{eval-rst}
.. automodule:: cfdlab.verification.mms

.. automodule:: cfdlab.verification.exact.stokes

.. automodule:: cfdlab.verification.exact.incompressible
```

## Registry

```{eval-rst}
.. automodule:: cfdlab.registry
```

## Testing support

```{eval-rst}
.. automodule:: cfdlab.testing.tolerances

.. automodule:: cfdlab.testing.provenance

.. automodule:: cfdlab.testing.invariants

.. automodule:: cfdlab.testing.strategies

.. automodule:: cfdlab.testing.jaxprs

.. automodule:: cfdlab.testing.problems
```
