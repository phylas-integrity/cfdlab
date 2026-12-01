# Gallery

Every image is output of the cfdlab solvers from a small CPU run. Regenerate with
`uv run --extra plot python scripts/figures/make_readme_2d.py` and `scripts/figures/make_readme_3d.py`.

```{image} _static/img/pipeline.svg
:alt: cfdlab architecture
:width: 100%
```

## Two-dimensional

```{figure} _static/img/anim_vortex.gif
:alt: Decaying 2D turbulence
:width: 60%

Decaying 2D turbulence from the pseudo-spectral vorticity solver (256 x 256, ETDRK4).
```

```{figure} _static/img/fig_lid_cavity.png
:alt: Lid-driven cavity

Lid-driven cavity at Re 100, D2Q9 TRT lattice Boltzmann: streamlines over vorticity and centerline profiles.
```

```{figure} _static/img/fig_shock_tube.png
:alt: Sod shock tube

Sod shock tube at t = 0.2: Rusanov and HLLC WENO5-Z finite volume against the exact Riemann solution.
```

```{figure} _static/img/fig_kelvin_helmholtz.png
:alt: Kelvin-Helmholtz roll-up

Kelvin-Helmholtz roll-up of a double shear layer, pseudo-spectral 2D Navier-Stokes.
```

```{figure} _static/img/fig_dam_break.png
:alt: SPH dam break

Dam break with delta-WCSPH, particles coloured by speed.
```

```{figure} _static/img/fig_convergence.png
:alt: Observed convergence orders

Observed order of accuracy: FV advection rows reach orders 1, 2, 3 and 5; Lagrange P1 and P2 reach 2 and 3.
```

## Three-dimensional

```{figure} _static/img/anim_tgv_orbit.gif
:alt: Orbit around a Taylor-Green Q isosurface
:width: 60%

Camera orbit around the Q-criterion isosurface of a 3D Taylor-Green vortex LES.
```

```{figure} _static/img/3d_taylor_green.png
:alt: Taylor-Green vortex Q-criterion isosurface

Taylor-Green vortex at Re 1600, t = 8: Q-criterion isosurface of a 64^3 Smagorinsky LES, coloured by u_z.
```

```{figure} _static/img/3d_lbm_d3q19.png
:alt: D3Q19 lid-driven cavity

D3Q19 TRT lattice Boltzmann lid-driven cavity at Re 400: speed on slice planes with streamlines.
```

```{figure} _static/img/3d_dem_bed.png
:alt: DEM spheres settling

Linear spring-dashpot DEM: 343 polydisperse spheres settling into a walled box, coloured by speed.
```

```{figure} _static/img/3d_fsi_or_channel.png
:alt: Channel mean profiles

Spalart-Allmaras RANS channel mean velocity U+(y) for Re_tau 100 to 590.
```
