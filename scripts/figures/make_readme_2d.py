"""Regenerate the 2D README figures from the cfdlab solvers themselves.

Every image is real solver output on a small, fast case (each figure takes about two minutes or less on a CPU).
The pipeline schematic ``pipeline.svg`` is hand-written and is not produced here.

Usage::

    uv run --extra plot python scripts/figures/make_readme_2d.py            # every figure
    uv run --extra plot python scripts/figures/make_readme_2d.py cavity gif # a subset

Figures (written to ``docs/_static/img/``):

- ``fig_lid_cavity.png``: D2Q9 TRT lattice Boltzmann lid-driven cavity at Re 100 (``cfdlab.lbm``).
- ``fig_shock_tube.png``: Sod shock tube, two registered FV rows against the exact Riemann solution (``cfdlab.fv``).
- ``fig_kelvin_helmholtz.png``: double shear layer roll-up, pseudo-spectral vorticity NS (``cfdlab.spectral``).
- ``fig_dam_break.png``: delta-WCSPH dam break particle snapshots (``cfdlab.sph``).
- ``fig_convergence.png``: observed orders of FV advection rows and Lagrange FEM Poisson (``cfdlab.fv``,
  ``cfdlab.fem``).
- ``anim_vortex.gif``: decaying 2D turbulence, pseudo-spectral vorticity NS (``cfdlab.spectral``).
"""

import argparse
import io
import math
import pathlib
import time
from collections.abc import Callable
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import NullFormatter
from PIL import Image

from cfdlab.config import enable_x64
from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.fem.poisson import PoissonProblem
from cfdlab.fem.space import FunctionSpace
from cfdlab.fv.cases import make_model as make_fv_model
from cfdlab.fv.cases import riemann_case
from cfdlab.fv.models import (
    AbstractFV1DModel,
    AdvectionRusanovENO3,
    AdvectionRusanovMUSCLMC,
    AdvectionRusanovPC,
    AdvectionRusanovWENO5Z,
    EulerHLLCWENO5Z,
    EulerRusanovPC,
)
from cfdlab.fv.riemann.exact import exact_sample
from cfdlab.lbm.cases import cavity_setup
from cfdlab.lbm.models import LBMD2Q9TRT
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.particles.kdk import PredictorKDK
from cfdlab.spectral.cases import make_vorticity2d, random_vorticity2d
from cfdlab.spectral.fourier import to_physical, to_spectral
from cfdlab.sph.cases import dam_break_state
from cfdlab.sph.delta_sph import DeltaWCSPH
from cfdlab.sph.kernels import WendlandC2
from cfdlab.testing.tolerances import observed_order
from cfdlab.time.exponential import ETDRK4
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3
from cfdlab.verification.mms import lambdify_jax, manufactured_source

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs" / "_static" / "img"
DPI = 150
WIDTH_IN = 1600 / DPI  # about 1600 px wide
# Categorical slots of the dataviz reference palette (light mode), assigned in fixed order.
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
VORT_CMAP = "RdBu_r"


def _style() -> None:
    """Apply one clean style to every figure."""
    plt.rcParams.update(
        {
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.edgecolor": "#b0b0b0",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.grid": False,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
            "figure.titlesize": 14,
            "figure.titleweight": "bold",
        }
    )


def _save(fig: Any, name: str) -> None:
    """Write ``fig`` to ``OUT / name`` and report its size."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"  wrote {path.name} ({path.stat().st_size / 1024:.0f} KiB)")


def _run_steps(model: Any, stepper: Any, state: Any, *, dt: float, n_steps: int, params: Any) -> Any:
    """Advance ``state`` by ``n_steps`` fixed steps with ``cfdlab.time.integrate`` and return the final state."""
    if n_steps == 0:
        return state
    rec = SnapshotRecorder((), n_steps)
    run = eqx.filter_jit(
        lambda s: integrate(model, stepper, s, t0=0.0, dt=dt, n_snapshots=1, recorder=rec, params=params)
    )
    final, _ = run(state)
    return final


# ---------------------------------------------------------------------------------------------------------------
# Lid-driven cavity (LBM)
# ---------------------------------------------------------------------------------------------------------------


def fig_lid_cavity() -> None:
    """D2Q9 TRT lid-driven cavity at Re 100: streamlines over vorticity, plus centerline profiles."""
    n, re, u_lid, lid_times = 64, 100, 0.2, 40
    model, f0 = cavity_setup(LBMD2Q9TRT, n=n, reynolds=re, u_lid=u_lid, magic=3.0 / 16.0)
    steps = round(lid_times * n / u_lid)
    chunk = 640

    @jax.jit
    def advance(f: Any) -> Any:
        return jax.lax.fori_loop(0, chunk, lambda _, g: model.lattice_step(g, 0.0, {}), f)

    f = jnp.asarray(f0)
    for _ in range(math.ceil(steps / chunk)):
        f = advance(f)
    u = np.asarray(model.velocity(f, {})) / u_lid  # (n, n, 2), axis 0 = x, axis 1 = y
    ux, uy = u[..., 0].T, u[..., 1].T  # rows = y
    xc = (np.arange(n) + 0.5) / n
    dudy = np.gradient(ux, xc, axis=0)
    dvdx = np.gradient(uy, xc, axis=1)
    omega = dvdx - dudy

    fig = plt.figure(figsize=(WIDTH_IN, WIDTH_IN * 0.4), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 0.75, 0.75])
    ax = fig.add_subplot(gs[0])
    lim = 6.0
    im = ax.pcolormesh(
        xc, xc, np.clip(omega, -lim, lim), cmap=VORT_CMAP, norm=TwoSlopeNorm(0.0, -lim, lim), shading="gouraud"
    )
    # Streamfunction psi(x, y) = integral of u dy from the bottom wall (psi = 0 on the walls), trapezoidal rule.
    yy = np.concatenate([[0.0], xc])
    uu = np.vstack([np.zeros((1, n)), ux])
    psi = np.concatenate([np.zeros((1, n)), np.cumsum(0.5 * (uu[1:] + uu[:-1]) * np.diff(yy)[:, None], axis=0)])[1:]
    main = np.linspace(float(psi.min()), 0.0, 11)[1:-1]
    ax.contour(xc, xc, psi, levels=main, colors="#1f1f1f", linewidths=0.9, linestyles="solid")
    ax.set_aspect("equal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("x / L")
    ax.set_ylabel("y / L")
    ax.set_title("Streamlines over vorticity (lid moves right)")
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label("vorticity  omega L / U  (clipped at +-6)")

    m = n // 2
    u_line = 0.5 * (u[m - 1, :, 0] + u[m, :, 0])
    v_line = 0.5 * (u[:, m - 1, 1] + u[:, m, 1])
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(u_line, xc, color=C_BLUE)
    ax2.axvline(0, color="#c8c8c8", lw=0.8, zorder=0)
    ax2.grid(True)
    ax2.set_xlabel("u / U")
    ax2.set_ylabel("y / L")
    ax2.set_title("u on the line x = L/2")
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(xc, v_line, color=C_BLUE)
    ax3.axhline(0, color="#c8c8c8", lw=0.8, zorder=0)
    ax3.grid(True)
    ax3.set_xlabel("x / L")
    ax3.set_ylabel("v / U")
    ax3.set_title("v on the line y = L/2")
    fig.suptitle(f"Lid-driven cavity, Re {re}, lattice Boltzmann D2Q9 TRT, {n}x{n} (cfdlab.lbm)")
    _save(fig, "fig_lid_cavity.png")


# ---------------------------------------------------------------------------------------------------------------
# Sod shock tube (FV)
# ---------------------------------------------------------------------------------------------------------------


def _sod_run(cls: Any, n: int, t_end: float) -> tuple[np.ndarray, np.ndarray]:
    """Run the registered FV row ``cls`` on Sod's problem; return cell centres and primitive ``(rho, u, p)``."""
    left, right = jnp.array([1.0, 0.0, 1.0]), jnp.array([0.125, 0.0, 0.1])
    case = riemann_case(cls, left, right, n=n, x0=0.5, t_end=t_end, cfl=0.5, gamma=1.4)
    u = _run_steps(case.model, case.stepper, case.state0, dt=case.dt, n_steps=case.n_steps, params=case.params)
    model = cast(AbstractFV1DModel, case.model)
    w = np.asarray(model.scheme.law.to_primitive(u))
    x = (np.arange(n) + 0.5) / n
    return x, w


def fig_shock_tube() -> None:
    """Sod shock tube at t = 0.2: density, velocity and pressure of two FV rows against the exact solution."""
    n, t_end, gamma = 200, 0.2, 1.4
    left, right = jnp.array([1.0, 0.0, 1.0]), jnp.array([0.125, 0.0, 0.1])
    xe = np.linspace(0.0, 1.0, 2001)
    we = np.asarray(exact_sample(left, right, gamma, jnp.asarray((xe - 0.5) / t_end)))
    x1, w1 = _sod_run(EulerRusanovPC, n, t_end)
    x2, w2 = _sod_run(EulerHLLCWENO5Z, n, t_end)

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, WIDTH_IN * 0.36), layout="constrained")
    names = ("density", "velocity", "pressure")
    for k, ax in enumerate(axes):
        ax.plot(xe, we[:, k], color=INK, lw=1.6, label="exact Riemann solution", zorder=3)
        ax.plot(x1, w1[:, k], "o", ms=3.2, mfc="none", mec=C_ORANGE, mew=1.0, label="Rusanov, piecewise constant")
        ax.plot(x2, w2[:, k], "o", ms=3.2, color=C_BLUE, label="HLLC, WENO5-Z")
        ax.set_title(names[k])
        ax.set_xlabel("x")
        ax.grid(True)
        ax.set_xlim(0, 1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, markerscale=1.6)
    fig.suptitle(f"Sod shock tube at t = {t_end}, {n} cells, SSPRK3 (cfdlab.fv)")
    _save(fig, "fig_shock_tube.png")


# ---------------------------------------------------------------------------------------------------------------
# Kelvin-Helmholtz double shear layer (spectral)
# ---------------------------------------------------------------------------------------------------------------


def _shear_layer_vorticity(n: int) -> np.ndarray:
    """Vorticity of a perturbed periodic double shear layer on ``[0, 2 pi)^2`` (axis 0 = x, axis 1 = y)."""
    x = np.arange(n) * 2.0 * np.pi / n
    xx, yy = np.meshgrid(x, x, indexing="ij")
    delta, eps = np.pi / 20.0, 0.05
    # u = tanh((y - pi/2)/delta) - tanh((y - 3 pi/2)/delta) - 1, v = eps sin(x) (both periodic up to 1e-14).
    dudy = (1.0 / np.cosh((yy - 0.5 * np.pi) / delta) ** 2 - 1.0 / np.cosh((yy - 1.5 * np.pi) / delta) ** 2) / delta
    dvdx = eps * np.cos(xx)
    return dvdx - dudy


def _spectral_snapshots(model: Any, w0: np.ndarray, dt: float, times: list[float]) -> list[np.ndarray]:
    """Physical vorticity of ``model`` at each of ``times`` (increasing), from physical ``w0``, ETDRK4."""
    stepper = ETDRK4(linear=model.linear_part(), n_points=16, radius=1.0)
    s = to_spectral(jnp.asarray(w0), model.grid)
    out, t = [], 0.0
    for tk in times:
        k = round((tk - t) / dt)
        s = _run_steps(model, stepper, s, dt=dt, n_steps=k, params={})
        t += k * dt
        out.append(np.asarray(to_physical(s, model.grid)))
    return out


def fig_kelvin_helmholtz() -> None:
    """Kelvin-Helmholtz roll-up of a double shear layer: vorticity at three times (pseudo-spectral, 256^2)."""
    n, nu, dt = 256, 2.0e-4, 5.0e-3
    model = make_vorticity2d(n=n, nu=nu)
    times = [2.0, 5.0, 8.0]
    snaps = _spectral_snapshots(model, _shear_layer_vorticity(n), dt, times)
    lim = float(np.max(np.abs(snaps[0]))) * 0.8
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, WIDTH_IN * 0.37), layout="constrained")
    ext = (0.0, 2.0 * np.pi, 0.0, 2.0 * np.pi)
    im = None
    for ax, w, t in zip(axes, snaps, times, strict=True):
        im = ax.imshow(w.T, origin="lower", extent=ext, cmap=VORT_CMAP, vmin=-lim, vmax=lim, interpolation="bilinear")
        ax.set_title(f"t = {t:g}")
        ax.set_xticks([0, np.pi, 2 * np.pi], ["0", "pi", "2 pi"])
        ax.set_yticks([0, np.pi, 2 * np.pi], ["0", "pi", "2 pi"])
        ax.set_xlabel("x")
    axes[0].set_ylabel("y")
    assert im is not None
    cb = fig.colorbar(im, ax=list(axes), shrink=0.85, pad=0.01)
    cb.set_label("vorticity")
    fig.suptitle(f"Kelvin-Helmholtz roll-up, 2D vorticity NS, Fourier {n}x{n}, nu = {nu:g}, ETDRK4 (cfdlab.spectral)")
    _save(fig, "fig_kelvin_helmholtz.png")


# ---------------------------------------------------------------------------------------------------------------
# Dam break (SPH)
# ---------------------------------------------------------------------------------------------------------------


def fig_dam_break() -> None:
    """Delta-WCSPH dam break (Martin and Moyce column, free-slip dummy walls): particles at three times."""
    na = 30
    s, cfg = dam_break_state(na, free_slip=True)
    model = DeltaWCSPH(
        kernel=WendlandC2(ndim=2),
        eos=cfg["eos"],
        spec=cfg["spec"],
        h=cfg["h"],
        cap=s.rho.shape[0],
        alpha=0.1,
        delta=0.1,
        wall=cfg["wall"],
        ops_pair=120,
    )
    dt, params = float(cfg["dt"]), {"g": cfg["g"]}
    times = [0.0, 1.4, 2.8]  # units sqrt(a / g)
    snaps, t = [], 0.0
    for tk in times:
        k = round((tk - t) / dt)
        s = _run_steps(model, PredictorKDK(), s, dt=dt, n_steps=k, params=params)
        t += k * dt
        if bool(s.nl_overflow) or bool(s.particles.overflow):
            raise RuntimeError("SPH neighbour list or container overflow")
        snaps.append((t, np.asarray(s.particles.positions), np.asarray(s.particles.velocities)))
    wall = np.asarray(s.is_wall)

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, WIDTH_IN * 0.27), layout="constrained", sharey=True)
    vmax = math.sqrt(2.0 * 2.0)  # free-fall speed from the column height 2a
    sc = None
    for ax, (tk, x, v) in zip(axes, snaps, strict=True):
        fl = ~wall
        ax.scatter(x[wall, 0], x[wall, 1], s=1.2, c="#9a9a9a", linewidths=0)
        sc = ax.scatter(
            x[fl, 0], x[fl, 1], s=3.2, c=np.hypot(v[fl, 0], v[fl, 1]), cmap="viridis", vmin=0, vmax=vmax, linewidths=0
        )
        ax.set_aspect("equal")
        ax.set_xlim(-0.15, 4.15)
        ax.set_ylim(-0.15, 2.3)
        ax.set_title(f"t (g/a)^1/2 = {tk:.1f}")
        ax.set_xlabel("x / a")
    axes[0].set_ylabel("y / a")
    assert sc is not None
    cb = fig.colorbar(sc, ax=list(axes), shrink=0.85, pad=0.01)
    cb.set_label("|v| / (g a)^1/2")
    n_fluid = int((~wall).sum())
    fig.suptitle(f"Dam break, delta-WCSPH, Wendland C2, {n_fluid} fluid particles (cfdlab.sph)")
    _save(fig, "fig_dam_break.png")


# ---------------------------------------------------------------------------------------------------------------
# Convergence (FV advection rows and Lagrange FEM)
# ---------------------------------------------------------------------------------------------------------------


def _advection_error(cls: Any, n: int) -> float:
    """L1 error of a registered advection row after ``T = 0.5`` on exact averages of ``sin(2 pi x)``."""
    model = make_fv_model(cls, n=n, boundary="periodic", a=1.0)
    h, t_end = 1.0 / n, 0.5
    xc = (np.arange(n) + 0.5) * h
    fac = np.sin(np.pi * h) / (np.pi * h)
    u0 = jnp.asarray((np.sin(2 * np.pi * xc) * fac)[:, None])
    dt0 = 0.4 * h * (16.0 * h) ** (2.0 / 3.0)  # dt ~ h^(5/3): SSPRK3 error stays below the fifth-order space error
    n_steps = math.ceil(t_end / dt0)
    u = _run_steps(model, SSPRK3(), u0, dt=t_end / n_steps, n_steps=n_steps, params={})
    exact = np.sin(2 * np.pi * (xc - t_end)) * fac
    return float(np.mean(np.abs(np.asarray(u)[:, 0] - exact)))


def _poisson_errors(p: int, levels: list[int]) -> tuple[list[float], list[float]]:
    """L2 errors of Lagrange P``p`` on structured triangles for a manufactured Poisson solution (strong Dirichlet)."""
    x, y = sp.symbols("x y")
    u_ex = sp.sin(1.3 * sp.pi * x + 0.4) * sp.cos(0.9 * sp.pi * y - 0.3) + x**2 * y
    exact = lambdify_jax(u_ex, (x, y))
    grads = [lambdify_jax(sp.diff(u_ex, v), (x, y)) for v in (x, y)]
    params = {"f": manufactured_source(u_ex, lambda u: -(sp.diff(u, x, 2) + sp.diff(u, y, 2)), (x, y)), "g": exact}

    def grad_exact(z: Any) -> Any:
        return jnp.stack([g(z) for g in grads], axis=-1)

    @eqx.filter_jit
    def solve_and_measure(prob: PoissonProblem) -> Any:
        uh = prob.solve(params, prob.sparse_direct(params))
        return prob.space.error_norms(uh, exact, grad_exact)

    hs, errs = [], []
    for n in levels:
        mesh = structured_simplex_mesh((n, n), (0.0, 0.0), (1.0, 1.0))
        e0, _ = solve_and_measure(PoissonProblem(FunctionSpace(mesh, p), boundary="dirichlet"))
        hs.append(1.0 / n)
        errs.append(float(e0))
    return hs, errs


def _order_panel(ax: Any, series: list[tuple[str, str, list[float], list[float], int]], title: str, ylab: str) -> None:
    """Log-log error against h with the observed least-squares order of each series in its label."""
    for label, color, hs, errs, design in series:
        slope, _ = observed_order(hs, errs)
        ax.loglog(hs, errs, "-o", color=color, ms=6, label=f"{label}: {slope:.2f} ({design})")
    ticks = sorted({h for s in series for h in s[2]})
    ax.set_xticks(ticks, [f"1/{round(1.0 / h)}" for h in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(max(ticks) * 1.3, min(ticks) / 1.3)  # inverted: h decreases to the right
    ax.grid(True, which="major")
    ax.set_xlabel("mesh size h")
    ax.set_ylabel(ylab)
    ax.set_title(title)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=10, title="observed order (design order)"
    )


def fig_convergence() -> None:
    """Observed order of accuracy: four registered FV advection rows and Lagrange P1 / P2 FEM Poisson."""
    levels = [16, 32, 64, 128, 256]
    fv_rows = [
        ("Rusanov PC", C_BLUE, AdvectionRusanovPC, 1),
        ("Rusanov MUSCL-MC", C_ORANGE, AdvectionRusanovMUSCLMC, 2),
        ("Rusanov ENO3", C_AQUA, AdvectionRusanovENO3, 3),
        ("Rusanov WENO5-Z", C_YELLOW, AdvectionRusanovWENO5Z, 5),
    ]
    fv = [
        (lab, c, [1.0 / n for n in levels], [_advection_error(cls, n) for n in levels], p) for lab, c, cls, p in fv_rows
    ]
    fem = []
    for p, c, lv in ((1, C_BLUE, [8, 16, 32, 64, 128]), (2, C_ORANGE, [4, 8, 16, 32, 64])):
        hs, errs = _poisson_errors(p, lv)
        fem.append((f"Lagrange P{p}", c, hs, errs, p + 1))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH_IN, WIDTH_IN * 0.46), layout="constrained")
    _order_panel(a1, fv, "1D linear advection, FV rows + SSPRK3, T = 0.5", "L1 error of cell averages")
    _order_panel(a2, fem, "2D Poisson, manufactured solution, triangles", "L2 error")
    fig.suptitle("Observed order of accuracy from cfdlab verification cases")
    _save(fig, "fig_convergence.png")


# ---------------------------------------------------------------------------------------------------------------
# Hero GIF: decaying 2D turbulence (spectral)
# ---------------------------------------------------------------------------------------------------------------


def anim_vortex() -> None:
    """Decaying 2D turbulence: vortices merge into larger ones (pseudo-spectral NS, 256^2, 36 frames)."""
    n, nu, dt, n_frames, stride = 256, 5.0e-4, 1.0e-2, 36, 53
    model = make_vorticity2d(n=n, nu=nu)
    w0 = np.asarray(to_physical(random_vorticity2d(model.grid, seed=7, k0=8, amp=12.0), model.grid))
    times = [k * stride * dt for k in range(n_frames)]
    snaps = _spectral_snapshots(model, w0, dt, times)
    lim = 0.45 * float(np.max(np.abs(snaps[0])))
    cmap = plt.get_cmap(VORT_CMAP)
    frames: list[Image.Image] = []
    for t, w in zip(times, snaps, strict=True):
        fig = plt.figure(figsize=(4.2, 4.45), dpi=100)
        ax = fig.add_axes((0.0, 0.0, 1.0, 4.2 / 4.45))
        ax.imshow(w.T, origin="lower", cmap=cmap, vmin=-lim, vmax=lim, interpolation="bilinear")
        ax.set_axis_off()
        fig.text(0.03, 0.965, "cfdlab.spectral  2D Navier-Stokes", fontsize=10, va="center", color=INK)
        fig.text(0.97, 0.965, f"t = {t:4.1f}", fontsize=10, va="center", ha="right", color=INK2, family="monospace")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB"))
    sample = [frames[k] for k in (0, len(frames) // 3, 2 * len(frames) // 3, len(frames) - 1)]
    montage = Image.new("RGB", (sample[0].width * len(sample), sample[0].height))
    for k, im in enumerate(sample):
        montage.paste(im, (k * im.width, 0))
    palette = montage.quantize(colors=56, method=Image.Quantize.MEDIANCUT)
    quant = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "anim_vortex.gif"
    quant[0].save(path, save_all=True, append_images=quant[1:], duration=90, loop=0, optimize=True)
    print(f"  wrote {path.name} ({path.stat().st_size / 1024:.0f} KiB, {len(quant)} frames)")


FIGURES: dict[str, Callable[[], None]] = {
    "cavity": fig_lid_cavity,
    "sod": fig_shock_tube,
    "kh": fig_kelvin_helmholtz,
    "dam": fig_dam_break,
    "convergence": fig_convergence,
    "gif": anim_vortex,
}


def main() -> None:
    """Regenerate the requested figures (all by default)."""
    parser = argparse.ArgumentParser(description="Regenerate the 2D README figures from the cfdlab solvers.")
    parser.add_argument("which", nargs="*", help=f"figures to build, any of {sorted(FIGURES)} (default: all)")
    args = parser.parse_args()
    unknown = set(args.which) - set(FIGURES)
    if unknown:
        parser.error(f"unknown figures {sorted(unknown)}")
    enable_x64()  # before any array is created
    _style()
    for key in args.which or list(FIGURES):
        t0 = time.perf_counter()
        print(f"{key}:")
        FIGURES[key]()
        print(f"  {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
