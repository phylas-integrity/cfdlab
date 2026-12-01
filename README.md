# cfdlab

**Differentiable computational fluid dynamics reference implementations in JAX, Equinox, Lineax and Optimistix, with a verification and validation suite that pins every numerical claim to a stated tolerance, scale and source.**

[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![fast](https://github.com/phylas-integrity/cfdlab/actions/workflows/fast.yml/badge.svg?branch=main)](https://github.com/phylas-integrity/cfdlab/actions/workflows/fast.yml)
[![Docs](https://github.com/phylas-integrity/cfdlab/actions/workflows/docs.yml/badge.svg?branch=main)](https://phylas-integrity.github.io/cfdlab/)
[![JAX](https://img.shields.io/badge/JAX-Equinox%20%7C%20Lineax%20%7C%20Optimistix-5e97f6)](https://github.com/patrick-kidger/equinox)
[![Status: research code](https://img.shields.io/badge/status-research%20code-orange)](#status)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230?logo=ruff&logoColor=white)](https://github.com/astral-sh/ruff)

Documentation: <https://phylas-integrity.github.io/cfdlab/>

<p align="center">
  <img src="docs/_static/img/pipeline.svg" alt="cfdlab architecture: foundation layers, solver families, registry, generated invariants, AD sweeps and phase gates" width="900">
</p>

<p align="center">
  <img src="docs/_static/img/anim_vortex.gif" alt="Decaying 2D turbulence from the cfdlab pseudo-spectral Navier-Stokes solver" width="420">
  <img src="docs/_static/img/anim_tgv_orbit.gif" alt="Camera orbit around the Q-criterion isosurface of a 3D Taylor-Green vortex LES" width="420">
</p>

cfdlab is teaching-quality reference code, a research testbed for differentiable solvers, and a verification and
validation suite built against canonical analytic, manufactured and published benchmark cases. Every solver is
written to be differentiated end to end (forward and reverse mode, with checkpointing and implicit adjoints where a
solver declares them), and every numerical claim is pinned by a test that states its tolerance, its scale and its
source.

## Gallery

Every image below is output of the cfdlab solvers from a small CPU run. Regenerate them with
`uv run --extra plot python scripts/figures/make_readme_2d.py` and `scripts/figures/make_readme_3d.py` (the 3D script
also needs `scikit-image` and `pyvista`).

### Two-dimensional

![Lid-driven cavity](docs/_static/img/fig_lid_cavity.png)
*Lid-driven cavity at Re 100, D2Q9 TRT lattice Boltzmann: streamlines over vorticity and centerline velocity profiles.*

![Sod shock tube](docs/_static/img/fig_shock_tube.png)
*Sod shock tube at t = 0.2: Rusanov piecewise-constant and HLLC WENO5-Z finite volume against the exact Riemann solution.*

![Kelvin-Helmholtz roll-up](docs/_static/img/fig_kelvin_helmholtz.png)
*Kelvin-Helmholtz roll-up of a double shear layer, pseudo-spectral 2D Navier-Stokes.*

![SPH dam break](docs/_static/img/fig_dam_break.png)
*Dam break with delta-WCSPH (1800 fluid particles, free-slip dummy walls), particles coloured by speed.*

![Observed convergence orders](docs/_static/img/fig_convergence.png)
*Observed order of accuracy from cfdlab verification cases: four FV advection rows reach orders 1, 2, 3 and 5;
Lagrange P1 and P2 reach 2 and 3.*

### Three-dimensional

![Taylor-Green vortex Q-criterion isosurface](docs/_static/img/3d_taylor_green.png)
*Taylor-Green vortex at Re 1600, t = 8: Q-criterion isosurface of a 64^3 Smagorinsky LES, coloured by u_z.*

![D3Q19 lid-driven cavity](docs/_static/img/3d_lbm_d3q19.png)
*D3Q19 TRT lattice Boltzmann lid-driven cavity at Re 400: speed on slice planes with streamlines.*

![DEM spheres settling into a bed](docs/_static/img/3d_dem_bed.png)
*Linear spring-dashpot DEM: 343 polydisperse spheres settling into a walled box under gravity, coloured by speed.*

![Turbulent channel mean profiles across Re_tau](docs/_static/img/3d_fsi_or_channel.png)
*Spalart-Allmaras RANS channel mean velocity U+(y) for Re_tau 100 to 590, stacked into a surface.*

## Installation

cfdlab uses [uv](https://docs.astral.sh/uv/) with a locked environment (`uv.lock`) and Python 3.13.

```bash
uv sync --frozen                    # library and development tools
uv run pytest -m "not slow and not gpu"   # fast tier
uv run python scripts/gate.py --status    # phase and criterion status
```

Optional extras (`ode`, `uq`, `ml`, `mesh`, `plot`, `oracle`, `deploy`) are declared in `pyproject.toml`; the default
environment does not install them and no gate test imports them.

## Precision

cfdlab does not enable 64-bit JAX on import, so arrays are float32 by default. Stiff solves
(for example RANS) can return NaN at float32. Enable x64 before importing cfdlab:

```python
import jax

jax.config.update("jax_enable_x64", True)  # before importing cfdlab and before any array is created

import cfdlab
```

`cfdlab.config.enable_x64()` does the same. The test suite does it in `tests/conftest.py` (line 5), and
`init.sh` and the book notebooks (`docs/book/getting_started/01_installation_first_solve.ipynb`) call it first.

## Package layout

| Package | Content |
| --- | --- |
| `core`, `config` | interfaces (`AbstractModel`, `Case`, steppers), configuration |
| `grids`, `meshes`, `bc`, `fd` | uniform and stretched grids, unstructured meshes, ghost-cell and staggered boundary conditions, finite differences |
| `time`, `linalg`, `nonlinear` | explicit, IMEX and SSP integrators with checkpointed `integrate`; Krylov and direct solvers; Newton and JFNK with implicit differentiation |
| `fv` | 1D and multi-D finite volume: reconstructions, limiters, Riemann solvers |
| `compressible` | multi-D Euler and Navier-Stokes (HLLC, MUSCL, Zhang-Shu positivity) |
| `incompressible`, `ibm` | projection, collocated (Rhie-Chow), SIMPLE, PISO, vorticity, Boussinesq; immersed-boundary kernels, direct forcing, Brinkman |
| `spectral`, `sem` | Fourier pseudo-spectral and spectral-element methods |
| `fem`, `dg` | continuous Galerkin (Taylor-Hood, PSPG, SUPG, Nitsche) and discontinuous Galerkin |
| `lbm` | lattice Boltzmann (D2Q9, D3Q19, D3Q27; BGK, TRT, MRT, KBC; Guo forcing; Zou-He) |
| `particles`, `sph`, `vortex`, `dem` | particle containers and cell lists, SPH (WCSPH, delta-SPH, TVF, ISPH), vortex methods, DEM and CFD-DEM |
| `adjoint`, `uq` | Taylor and dot-product tests, checkpoint policies, steady-state IFT, Jacobian spectra; PCE, Monte Carlo, Laplace, SBC, ensembles |
| `registry` | one registry row per final model, with metadata, AD modes and claimed invariants |
| `references`, `verification` | provenance-checked reference values (`reference(key)`), exact and manufactured solutions |
| `testing` | tolerance helpers, invariant catalog, strategies and fixtures used by every test |
| `fsi`, `turbulence`, `rom`, `ml`, `benchmarks`, `deploy` | later phases (in progress) |

`packages/cfdlab-foam` holds the OpenFOAM interoperability package (Phase 14).

## Verification method

- **Tolerances** come only from `cfdlab.testing.tolerances`: round-off bounds `C gamma(n_ops) scale`, convergence
  orders with a fixed slack, Taylor slopes with a start condition, statistical checks in standard errors, and
  bands. Tests never write a literal `rtol` or `atol`.
- **References** are read only through `reference(key)` from `src/cfdlab/references/registry.toml`, and only when
  VERIFIED: either derived inside the test (SymPy derivation as the quote) or tabulated from an open primary source
  with locator, quote and file hash. Unverifiable keys block their criterion rather than being guessed.
- **Modeling gaps** (for example compressibility against an incompressible benchmark, or a turbulence model against
  DNS) are measured as separate quantities and never absorbed into a band.
- **Generated invariants**: every registry row's claimed invariants (conservation, translation, symmetry,
  positivity, energy budgets and others) run automatically in `tests/invariants/test_generated_invariants.py`.
- **Negative controls**: order, symmetry and conservation tests include a deliberately broken scheme that must fail.
- **Gates**: each phase closes with `scripts/gate.py --check`, an independent verifier review, then `--mark` and a
  `gate-NN` tag. Decisions and amendments are recorded in `docs/decisions/`; open blocks are listed in
  `BLOCKERS.md`; the build log is `PROGRESS.md`.

## Status

`uv run python scripts/gate.py --status` is authoritative. At the time of this snapshot (2026-11-30):

| Phase | Scope | State |
| --- | --- | --- |
| 00-02 | scaffolding, grids and BCs, time integrators and solvers | passed |
| 03 | 1D hyperbolic finite volume | passed with reference blocks (Toro tables) |
| 04 | multi-D compressible Euler and Navier-Stokes | passed (C10 GPU pending) |
| 05 | incompressible, Boussinesq, immersed boundaries | passed with reference blocks (Ghia 1982, Chandrasekhar 1961); C09 GPU pending |
| 06, 07 | spectral and SEM; FEM, DG, Stokes | passed |
| 08 | lattice Boltzmann | built; Ghia 1982 comparison reference-blocked; awaiting gate |
| 09 | SPH, vortex methods, DEM, CFD-DEM | SPH, ISPH, vortex rows built; DEM and CFD-DEM rows in progress |
| 7F | fluid-structure interaction | built through step 18; Turek-Hron validation in progress |
| 10 | turbulence (RANS, LES) | RANS and LES closures built; LES rows and SST channel in progress |
| 11 | adjoint and UQ | passed |
| 12 | ROM and ML | built; awaiting gate (DeepONet training criterion open) |
| 13-15 | benchmark harness, OpenFOAM interop, edge deployment | not started |

Criteria marked `gpu` or `openfoam` run on dedicated hardware (`scripts/vast/`).

## Repository map

| Path | Purpose |
| --- | --- |
| `src/cfdlab/` | library |
| `tests/` | `unit/`, `verification/`, `validation/`, `invariants/`, `ad/`, `regression/`, `harness/` tiers |
| `docs/design/` | per-phase contracts; `docs/decisions/` rulings and amendments; `docs/api/` API reference |
| `phase_gates.json` | criteria and their state (written only by `scripts/gate.py`) |
| `artifacts/gates/` | gate evidence and verifier verdicts |
| `scripts/` | `gate.py`, `guard_tests.py` (test-weakening guard), `regen_golden.py`, GPU queue |
| `KICKOFF.md`, `KICKOFF_FULL.md`, `CONTRIBUTING.md` | development rules |

## License

Apache-2.0; see `LICENSE`. Third-party methods and sources are acknowledged in `NOTICE`.
