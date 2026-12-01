# cfdlab: differentiable CFD

**An interactive book on computational fluid dynamics, written around cfdlab: reference implementations in JAX,
Equinox, Lineax and Optimistix, with a verification and validation suite that pins every numerical claim to a stated
tolerance, scale and source.**

```{image} _static/img/pipeline.svg
:alt: cfdlab architecture: foundation layers, solver families, registry, generated invariants, AD sweeps and phase gates
:width: 100%
:align: center
```

Each chapter of this book states the mathematics of one method (the model problem, its discretization, and a
stability or accuracy estimate with a short derivation or a cited theorem) and then runs cfdlab code that
demonstrates it: the case is built from the cfdlab API or the solver registry, the solver is run on a small grid, and
the result is plotted and compared with the exact solution or a published reference. Every number shown on a page was
printed by the code cell above it.

::::{grid} 1 1 2 2
:gutter: 2

:::{grid-item}
```{image} _static/img/anim_vortex.gif
:alt: Decaying 2D turbulence from the cfdlab pseudo-spectral Navier-Stokes solver
:width: 100%
```
Decaying 2D turbulence, pseudo-spectral vorticity solver (256 x 256, ETDRK4).
:::

:::{grid-item}
```{image} _static/img/anim_tgv_orbit.gif
:alt: Camera orbit around the Q-criterion isosurface of a 3D Taylor-Green vortex LES
:width: 100%
```
Q-criterion isosurface of a 3D Taylor-Green vortex large-eddy simulation.
:::
::::

## How to read this book

- **Parts and chapters.** The book has eleven numbered parts, listed in the left sidebar. Part 1 sets up cfdlab and
  its conventions and Part 2 explains how a numerical claim is verified; read those first. Parts 3 to 11 are largely
  independent and can be read in any order.
- **Chapters are notebooks.** Every chapter is a Jupyter notebook shown with its saved outputs. Use the download
  button at the top of a page to get the `.ipynb` (or the rendered page), the launch button to open it in Binder or
  Colab, or the GitHub button to see its source. The right-hand sidebar lists the sections of the current page.
- **Running locally.** Clone the repository, run `uv sync --extra plot`, then `uv run --with jupyterlab jupyter lab` and open any notebook
  under `docs/book/` in Jupyter. Each chapter runs on a CPU in a few minutes.
- **In cfdlab boxes.** Each chapter ends with the cfdlab modules, registry keys and tests (under `tests/`) that
  verify its claims, followed by exercises.
- **Reference.** After the book come the image gallery, the theory notes, the API reference, the developer
  standards, the design documents and the decision records.

```{toctree}
:caption: 1. Getting Started
:hidden:

Overview <book/getting_started/index>
```

```{toctree}
:caption: 2. Verification and Validation Method
:hidden:

Overview <book/verification/index>
```

```{toctree}
:caption: 3. Finite Volume and Compressible Flow
:hidden:

Overview <book/finite_volume/index>
```

```{toctree}
:caption: 4. Incompressible Flow and Immersed Boundaries
:hidden:

Overview <book/incompressible/index>
```

```{toctree}
:caption: 5. Spectral, Finite Element and DG Methods
:hidden:

Overview <book/spectral_fem_dg/index>
```

```{toctree}
:caption: 6. Lattice Boltzmann
:hidden:

Overview <book/lattice_boltzmann/index>
```

```{toctree}
:caption: 7. Particle Methods: SPH, Vortex, DEM
:hidden:

Overview <book/particles/index>
```

```{toctree}
:caption: 8. Fluid-Structure Interaction
:hidden:

Overview <book/fsi/index>
```

```{toctree}
:caption: 9. Turbulence Modeling
:hidden:

Overview <book/turbulence/index>
```

```{toctree}
:caption: 10. Adjoints and Uncertainty Quantification
:hidden:

Overview <book/adjoint_uq/index>
```

```{toctree}
:caption: 11. Reduced-Order Models and Machine Learning
:hidden:

Overview <book/rom_ml/index>
```

```{toctree}
:caption: Reference
:hidden:

gallery
theory/index
api/index
dev/CODING_STANDARDS
dev/TESTING_STANDARDS
dev/TREE
design/index
decisions/index
```
