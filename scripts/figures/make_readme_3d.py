"""Regenerate the 3D README images in docs/_static/img from small cfdlab solver runs.

Every image is solver output, not a schematic:

- ``3d_taylor_green.png`` and ``anim_tgv_orbit.gif``: Smagorinsky LES of the Re = 1600 Taylor-Green vortex
  (``cfdlab.turbulence.les.cases.make_les``, ETDRK4) on 64^3 nodes; Q-criterion isosurface at t = 8.
- ``3d_lbm_d3q19.png``: D3Q19 TRT lid-driven cavity (``cfdlab.lbm.cases.cavity_setup``) at Re = 400.
- ``3d_dem_bed.png``: linear spring-dashpot DEM (``cfdlab.dem``) of spheres raining into a walled box under gravity.
- ``3d_fsi_or_channel.png``: Spalart-Allmaras RANS channel (``cfdlab.turbulence.rans.channel1d``) mean profiles
  over a sweep of Re_tau, drawn as a surface.

Rendering uses PyVista off-screen (VTK) for the scenes and matplotlib for titles, colour bars and notes. These are
optional figure dependencies, not project dependencies::

    uv pip install matplotlib scikit-image pyvista
    uv run --no-sync python scripts/figures/make_readme_3d.py            # all images
    uv run --no-sync python scripts/figures/make_readme_3d.py --only dem  # one image

Each case runs in roughly a minute or less on a laptop CPU.
"""

import argparse
import io
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
import pyvista as pv
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_rgb
from matplotlib.lines import Line2D
from PIL import Image

from cfdlab.config import enable_x64
from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.dem.cases import sphere_state
from cfdlab.dem.contact import ContactModel, LinearSpringDashpot, PlaneWall
from cfdlab.dem.integrators import DEMKDK
from cfdlab.dem.models import LinearDEM, linear_contact_time
from cfdlab.lbm.cases import cavity_setup
from cfdlab.lbm.lattices import macroscopic
from cfdlab.lbm.models import LBMD3Q19TRT
from cfdlab.spectral.ns3d import RotationalNS3D, taylor_green_state
from cfdlab.time.exponential import ETDRK4
from cfdlab.time.integrate import integrate
from cfdlab.turbulence.les.cases import TGV_NU, make_les
from cfdlab.turbulence.les.smagorinsky import SmagorinskyCoefficients
from cfdlab.turbulence.rans.channel1d import channel_params, make_channel, solve_channel

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "_static" / "img"

BG = "#eef0f4"
INK = "#222222"
MUTED = "#5a5f69"
CMAP_SIGNED = "RdBu_r"
CMAP_MAG = "viridis"
FIG_W, FIG_H, DPI = 16.0, 10.5, 100  # 1600 x 1050 px


# ----------------------------------------------------------------------------------------------------------------
# Composition helpers


def _render(plotter: pv.Plotter) -> np.ndarray:
    """Return the off-screen render of ``plotter`` as an RGB array and close it."""
    img = plotter.screenshot(return_img=True)
    plotter.close()
    return np.asarray(img)[..., :3]


def _plotter(size: tuple[int, int]) -> pv.Plotter:
    theme = pv.themes.DocumentTheme()
    theme.background = BG
    p = pv.Plotter(off_screen=True, window_size=list(size), theme=theme)
    p.enable_anti_aliasing("ssaa")
    return p


def _crop(img: np.ndarray, pad: int = 12) -> np.ndarray:
    """Crop uniform background margins of a render (keeps ``pad`` pixels)."""
    bg = np.array(to_rgb(BG)) * 255.0
    mask = np.any(np.abs(img.astype(float) - bg) > 6.0, axis=-1)
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return img
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad, img.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad, img.shape[1])
    return img[r0:r1, c0:c1]


def _compose(
    path: Path,
    scene: np.ndarray,
    *,
    title: str,
    subtitle: str,
    notes: list[str],
    cbar: tuple[str, str, float, float],
    source: str,
) -> None:
    """Lay out a README panel: title, subtitle, render, side note box, colour bar and source footer."""
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG)
    fig.text(0.025, 0.955, title, fontsize=24, fontweight="bold", color=INK, va="top")
    fig.text(0.025, 0.905, subtitle, fontsize=13, color=MUTED, va="top")
    ax = fig.add_axes((0.01, 0.09, 0.70, 0.79))
    ax.imshow(_crop(scene), interpolation="lanczos")
    ax.set_axis_off()
    fig.text(
        0.735,
        0.84,
        "\n".join(notes),
        fontsize=12,
        color=INK,
        va="top",
        linespacing=1.55,
        bbox={"boxstyle": "round,pad=0.9,rounding_size=0.6", "fc": "white", "ec": "#cfd3da"},
        wrap=True,
    )
    label, cmap, vmin, vmax = cbar
    cax = fig.add_axes((0.745, 0.17, 0.2, 0.022))
    cb = fig.colorbar(ScalarMappable(Normalize(vmin, vmax), cmap), cax=cax, orientation="horizontal")
    cb.set_label(label, fontsize=12, color=INK)
    cb.ax.tick_params(labelsize=10, colors=INK)
    cb.outline.set_edgecolor("#9aa0aa")
    fig.add_artist(Line2D([0.025, 0.975], [0.065, 0.065], color="#cfd3da", lw=1.0))
    fig.text(0.025, 0.045, source, fontsize=10, color=MUTED, va="top")
    fig.savefig(path, dpi=DPI, facecolor=BG)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------
# Taylor-Green vortex (LES)


TGV_N, TGV_DT, TGV_T = 64, 0.02, 8.0
TGV_CS = 0.17
TGV_QFRAC = 0.5  # isosurface level as a fraction of the rms of the positive Q values


def run_tgv() -> dict[str, Any]:
    """Smagorinsky LES of the Re = 1600 Taylor-Green vortex; return u and Q on the nodes at ``TGV_T``."""
    model = make_les("smagorinsky", TGV_N, TGV_NU, "two_thirds")
    base = model.base
    assert isinstance(base, RotationalNS3D)
    grid = base.grid
    stepper = ETDRK4(linear=base.linear_part(), n_points=16, radius=1.0)
    steps = round(TGV_T / TGV_DT)
    s, _ = integrate(
        model,
        stepper,
        taylor_green_state(grid),
        t0=0.0,
        dt=TGV_DT,
        n_snapshots=1,
        recorder=SnapshotRecorder((), steps),
        params={"coeffs": SmagorinskyCoefficients(c_s=jnp.asarray(TGV_CS))},
        checkpoint_inner=False,
    )
    s = np.asarray(s)
    n = TGV_N
    shape = (n, n, n)
    k = np.fft.fftfreq(n, 1.0 / n)
    kz = np.fft.rfftfreq(n, 1.0 / n)
    kk = np.meshgrid(k, k, kz, indexing="ij")
    u = np.stack([np.fft.irfftn(s[i], s=shape, axes=(0, 1, 2)) for i in range(3)])
    grad = np.empty((3, 3, *shape))
    for i in range(3):
        for j in range(3):
            grad[i, j] = np.fft.irfftn(1j * kk[j] * s[i], s=shape, axes=(0, 1, 2))
    sym = 0.5 * (grad + grad.transpose(1, 0, 2, 3, 4))
    rot = 0.5 * (grad - grad.transpose(1, 0, 2, 3, 4))
    q = 0.5 * (np.sum(rot**2, axis=(0, 1)) - np.sum(sym**2, axis=(0, 1)))
    return {"u": u, "q": q, "length": 2.0 * math.pi}


def _tgv_mesh(data: dict[str, Any]) -> tuple[pv.PolyData, float, pv.PolyData]:
    """Return the Q isosurface (periodically closed box), the colour range of u_z and the box outline."""
    u, q = data["u"], data["q"]
    n = q.shape[0]
    # Close the periodic box by repeating the first plane on each axis.
    idx = np.r_[0:n, 0]
    q = q[np.ix_(idx, idx, idx)]
    uz = u[2][np.ix_(idx, idx, idx)]
    h = data["length"] / n
    img = pv.ImageData(dimensions=q.shape, spacing=(h, h, h))
    img.point_data["Q"] = q.ravel(order="F")
    img.point_data["uz"] = uz.ravel(order="F")
    level = TGV_QFRAC * float(np.sqrt(np.mean(q[q > 0] ** 2)))
    iso = img.contour([level], scalars="Q")
    iso = iso.smooth_taubin(n_iter=20, pass_band=0.1).compute_normals(auto_orient_normals=False)
    lim = float(np.percentile(np.abs(iso.point_data["uz"]), 98))
    return iso, lim, img.outline()


def _tgv_plotter(iso: pv.PolyData, lim: float, outline: pv.PolyData, size: tuple[int, int]) -> pv.Plotter:
    p = _plotter(size)
    p.add_mesh(
        iso,
        scalars="uz",
        cmap=CMAP_SIGNED,
        clim=(-lim, lim),
        smooth_shading=True,
        specular=0.35,
        specular_power=20,
        show_scalar_bar=False,
    )
    p.add_mesh(outline, color="#6b7280", line_width=1.5)
    p.camera_position = "iso"
    p.camera.zoom(1.0)
    return p


def make_tgv(data: dict[str, Any]) -> None:
    iso, lim, outline = _tgv_mesh(data)
    scene = _render(_tgv_plotter(iso, lim, outline, (1500, 1300)))
    _compose(
        OUT / "3d_taylor_green.png",
        scene,
        title="Taylor-Green vortex at Re = 1600, t = 8",
        subtitle="Q-criterion isosurface of a 64^3 Smagorinsky LES, coloured by the vertical velocity u_z.",
        notes=[
            "Solver: cfdlab.turbulence.les",
            "",
            "- SmagorinskyLES3D on RotationalNS3D",
            "- Fourier pseudo-spectral, 2/3 dealiasing",
            "- ETDRK4, dt = 0.02, 400 steps",
            "- nu = 1/1600, C_s = 0.17",
            "- box [0, 2 pi)^3, 64^3 nodes",
            "",
            f"Isosurface Q = {TGV_QFRAC} Q_rms (Q > 0),",
            "Q = (|Omega|^2 - |S|^2) / 2 from",
            "spectral velocity gradients.",
            "",
            "The initial large vortices have",
            "broken down into a tangle of vortex",
            "tubes near the dissipation peak (t ~ 9).",
        ],
        cbar=("u_z", CMAP_SIGNED, -lim, lim),
        source="source: scripts/figures/make_readme_3d.py (run_tgv); taylor_green_state of Brachet et al. (1983), "
        "make_les('smagorinsky', 64, 1/1600).",
    )


def make_tgv_gif(data: dict[str, Any], frames: int = 40, max_bytes: int = 3_900_000) -> None:
    iso, lim, outline = _tgv_mesh(data)
    p = _tgv_plotter(iso, lim, outline, (600, 540))
    p.add_text("Taylor-Green vortex, Re = 1600, t = 8 (Q isosurface)", font_size=9, color=INK, position="upper_left")
    images: list[Image.Image] = []
    for _ in range(frames):
        p.render()
        frame = np.asarray(p.screenshot(return_img=True))[..., :3]
        images.append(Image.fromarray(frame))
        p.camera.azimuth = p.camera.azimuth + 360.0 / frames
    p.close()
    # One shared palette; fewer colours until the GIF fits the README budget.
    data_out = b""
    for colors in (96, 64, 48, 32):
        pal = images[len(images) // 2].quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
        q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in images]
        buf = io.BytesIO()
        q[0].save(buf, format="GIF", save_all=True, append_images=q[1:], duration=90, loop=0, optimize=True)
        data_out = buf.getvalue()
        if len(data_out) <= max_bytes:
            break
    (OUT / "anim_tgv_orbit.gif").write_bytes(data_out)


# ----------------------------------------------------------------------------------------------------------------
# D3Q19 lid-driven cavity


LBM_N, LBM_RE, LBM_ULID, LBM_STEPS = 32, 400.0, 0.1, 3000


def run_lbm() -> dict[str, Any]:
    """D3Q19 TRT lid-driven cavity; return the velocity field ``(n, n, n, 3)`` after ``LBM_STEPS`` steps."""
    model, f0 = cavity_setup(LBMD3Q19TRT, n=LBM_N, reynolds=LBM_RE, u_lid=LBM_ULID)

    @jax.jit
    def advance(f: Any) -> Any:
        def body(g: Any, t: Any) -> tuple[Any, None]:
            return model.lattice_step(g, t, {}), None

        return jax.lax.scan(body, f, jnp.arange(500.0))[0]

    f = jnp.asarray(f0, dtype=jnp.float32)  # single precision is ample for a picture and twice as fast
    for _ in range(LBM_STEPS // 500):
        f = advance(f)
    _, u = macroscopic(model.lattice, f)
    u = np.asarray(u, dtype=np.float64)
    if not np.all(np.isfinite(u)):
        raise RuntimeError("LBM cavity diverged")
    return {"u": u}


def make_lbm(data: dict[str, Any]) -> None:
    u = data["u"]
    n = u.shape[0]
    # Lattice axes: 0 = lid direction (x), 1 = wall-normal to the lid (lid at the top), 2 = spanwise.
    # Display axes: x = axis 0, y = axis 2 (span), z = axis 1 (up).
    vel = np.stack([u[..., 0], u[..., 2], u[..., 1]], axis=-1).transpose(0, 2, 1, 3) / LBM_ULID
    img = pv.ImageData(dimensions=(n, n, n), spacing=(1.0 / n,) * 3, origin=(0.5 / n,) * 3)
    img.point_data["vel"] = vel.reshape(-1, 3, order="F")
    mag = np.linalg.norm(vel, axis=-1)
    img.point_data["speed"] = mag.ravel(order="F")
    vmax = 0.5
    p = _plotter((1500, 1300))
    planes = (((0, 1, 0), (0.5, 0.5, 0.5)), ((1, 0, 0), (1.0 / n, 0.5, 0.5)), ((0, 0, 1), (0.5, 0.5, 1.0 / n)))
    for normal, origin in planes:
        sl = img.slice(normal=normal, origin=origin)
        p.add_mesh(sl, scalars="speed", cmap=CMAP_MAG, clim=(0, vmax), show_scalar_bar=False, opacity=1.0)
    seeds = pv.Line((0.62, 0.08, 0.2), (0.62, 0.42, 0.85), resolution=10)
    lines = img.streamlines_from_source(
        seeds, vectors="vel", integration_direction="both", max_steps=4000, initial_step_length=0.2
    )
    if lines.n_points:
        p.add_mesh(lines.tube(radius=0.0035), color="#fafafa", smooth_shading=True)
    p.add_mesh(pv.Box(bounds=(0, 1, 0, 1, 0, 1)).outline(), color="#6b7280", line_width=1.5)
    lid = pv.Plane(center=(0.5, 0.5, 1.0), direction=(0, 0, 1), i_size=1, j_size=1)
    p.add_mesh(lid, color="#c0392b", opacity=0.35)
    p.add_mesh(pv.Arrow(start=(0.2, 0.5, 1.04), direction=(1, 0, 0), scale=0.6), color="#c0392b")
    p.camera_position = [(2.3, -2.2, 1.6), (0.5, 0.5, 0.45), (0, 0, 1)]
    p.camera.zoom(1.05)
    scene = _render(p)
    _compose(
        OUT / "3d_lbm_d3q19.png",
        scene,
        title="Lid-driven cavity, D3Q19 lattice Boltzmann",
        subtitle="Speed on the mid-span plane, a side-wall slice and the floor, with streamlines in the near half; "
        "the lid moves along +x.",
        notes=[
            "Solver: cfdlab.lbm",
            "",
            "- LBMD3Q19TRT (two-relaxation-time,",
            "  magic parameter 3/16)",
            f"- {n}^3 nodes, halfway bounce-back walls",
            f"- u_lid = {LBM_ULID} (lattice units), Re = {LBM_RE:.0f}",
            f"- {LBM_STEPS} steps ({LBM_STEPS * LBM_ULID / n:.1f} lid passes)",
            "",
            "The primary vortex fills the mid-span",
            "plane; streamlines seeded in the near",
            "half spiral in the spanwise direction,",
            "a 3D effect absent in the 2D cavity.",
        ],
        cbar=("|u| / u_lid", CMAP_MAG, 0.0, vmax),
        source="source: scripts/figures/make_readme_3d.py (run_lbm); cavity_setup(LBMD3Q19TRT, n=32, reynolds=400), "
        "float32 populations.",
    )


# ----------------------------------------------------------------------------------------------------------------
# DEM settling bed


DEM_N, DEM_BOX, DEM_R = 343, 1.0, 0.06
DEM_KN, DEM_E, DEM_T = 2.0e4, 0.3, 0.9


def run_dem() -> dict[str, Any]:
    """Spheres rain into a walled box under gravity (linear spring-dashpot DEM); return a mid-fill snapshot."""
    rng = np.random.default_rng(3)
    k = round(DEM_N ** (1.0 / 3.0))
    c = (np.arange(k) + 0.5) / k
    lat = np.stack(np.meshgrid(c, c, np.arange(k) + 0.5, indexing="ij"), axis=-1).reshape(-1, 3)
    radius = DEM_R * rng.uniform(0.85, 1.15, DEM_N)
    x = np.empty_like(lat)
    x[:, :2] = DEM_R * 1.2 + lat[:, :2] * (DEM_BOX - 2.4 * DEM_R) + 0.01 * rng.standard_normal((DEM_N, 2))
    x[:, 2] = 0.25 + lat[:, 2] * 0.26 + 0.02 * rng.standard_normal(DEM_N)
    mass = (radius / DEM_R) ** 3
    v = 0.3 * rng.standard_normal((DEM_N, 3))
    walls = (
        PlaneWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0)),
        PlaneWall(point=(0.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0)),
        PlaneWall(point=(DEM_BOX, 0.0, 0.0), normal=(-1.0, 0.0, 0.0)),
        PlaneWall(point=(0.0, 0.0, 0.0), normal=(0.0, 1.0, 0.0)),
        PlaneWall(point=(0.0, DEM_BOX, 0.0), normal=(0.0, -1.0, 0.0)),
    )
    s0 = sphere_state(x, radius=radius, mass=mass, v=v, n_walls=len(walls))
    contact = ContactModel(
        normal=LinearSpringDashpot(k_n=DEM_KN, e=DEM_E),
        mu=0.4,
        gamma_t=2.0,
        mu_r=0.05,
        k_t_linear=0.4 * DEM_KN,
        walls=walls,
    )
    model = LinearDEM(contact=contact, cap=DEM_N)
    dt = linear_contact_time(DEM_KN, DEM_E, 0.5 * float(mass.min())) / 30.0
    steps = round(DEM_T / dt)
    every = 100
    s, _ = integrate(
        model,
        DEMKDK(),
        s0,
        t0=0.0,
        dt=dt,
        n_snapshots=steps // every,
        recorder=SnapshotRecorder((), every),
        params={"g": jnp.asarray([0.0, 0.0, -9.81])},
        checkpoint_inner=False,
    )
    return {
        "x": np.asarray(s.particles.positions),
        "v": np.asarray(s.particles.velocities),
        "r": np.asarray(s.radius),
        "t": dt * every * (steps // every),
        "dt": dt,
    }


def make_dem(data: dict[str, Any]) -> None:
    x, v, r = data["x"], data["v"], data["r"]
    speed = np.linalg.norm(v, axis=1)
    vmax = float(max(np.percentile(speed, 99), 1e-3))
    pts = pv.PolyData(x)
    pts.point_data["speed"] = speed
    pts.point_data["diam"] = 2.0 * r
    ball = pv.Sphere(radius=0.5, theta_resolution=24, phi_resolution=24)
    glyphs = cast(pv.PolyData, pts.glyph(geom=ball, scale="diam", orient=False))
    p = _plotter((1500, 1300))
    p.add_mesh(
        glyphs, scalars="speed", cmap=CMAP_MAG, clim=(0, vmax), smooth_shading=True, specular=0.3, show_scalar_bar=False
    )
    top = float(max(x[:, 2].max() + 0.1, 0.8))
    p.add_mesh(pv.Box(bounds=(0, DEM_BOX, 0, DEM_BOX, 0, top)).outline(), color="#6b7280", line_width=1.5)
    floor = pv.Plane(center=(0.5 * DEM_BOX, 0.5 * DEM_BOX, 0.0), i_size=DEM_BOX, j_size=DEM_BOX)
    p.add_mesh(floor, color="#c9cdd4")
    for xw, yw in ((0, 0), (DEM_BOX, 0), (0, DEM_BOX), (DEM_BOX, DEM_BOX)):
        p.add_mesh(pv.Line((xw, yw, 0), (xw, yw, top)), color="#6b7280", line_width=1.5)
    p.camera_position = [(2.6, -1.9, 1.9), (0.5, 0.5, 0.33), (0, 0, 1)]
    scene = _render(p)
    settled = float(np.mean(speed < 0.05))
    _compose(
        OUT / "3d_dem_bed.png",
        scene,
        title="Spheres settling into a bed (DEM)",
        subtitle=f"{DEM_N} polydisperse spheres raining into a walled box under gravity, coloured by speed at "
        f"t = {data['t']:.2f}.",
        notes=[
            "Solver: cfdlab.dem",
            "",
            "- LinearDEM, linear spring-dashpot",
            f"  k_n = {DEM_KN:.0e}, e = {DEM_E}, mu = 0.4,",
            "  rolling resistance mu_r = 0.05",
            "- DEMKDK (kick-drift-kick)",
            f"- dt = t_c / 30 = {data['dt']:.1e}",
            f"- radii {DEM_R:.2f} +- 15 %, mass ~ R^3",
            "- floor and four side walls (PlaneWall)",
            "",
            f"{100 * settled:.0f} % of the spheres are at rest",
            "(|v| < 0.05); the rest are still",
            "falling onto the forming bed.",
        ],
        cbar=("|v|", CMAP_MAG, 0.0, vmax),
        source="source: scripts/figures/make_readme_3d.py (run_dem); sphere_state, LinearDEM and DEMKDK with "
        "params {'g': (0, 0, -9.81)}.",
    )


# ----------------------------------------------------------------------------------------------------------------
# RANS channel mean profiles


CH_RE = (100.0, 180.0, 300.0, 395.0, 590.0)


def run_channel() -> dict[str, Any]:
    """Spalart-Allmaras channel mean profiles ``U+(y)`` over a sweep of ``Re_tau``."""
    model = make_channel("sa", 65, 3.0)
    y = np.asarray(model.grid.y)
    prof = []
    for re in CH_RE:
        st = solve_channel(model, channel_params(model, re))
        prof.append(np.r_[0.0, np.asarray(st.U), 0.0])
    return {"y": y, "re": np.asarray(CH_RE), "U": np.asarray(prof)}


def make_channel_fig(data: dict[str, Any]) -> None:
    y_all, re, u_all = data["y"], data["re"], data["U"]
    # The profiles are symmetric about the centreline; draw the lower half, closed at y = 1 by the midpoint value.
    lower = y_all < 1.0
    y = np.r_[y_all[lower], 1.0]
    uu = np.c_[u_all[:, lower], 0.5 * (u_all[:, lower][:, -1] + u_all[:, ~lower][:, 0])]
    # Interpolate onto a fine Re_tau axis in log Re (smooth surface between the solved profiles).
    lre = np.log10(re)
    lre_f = np.linspace(lre[0], lre[-1], 60)
    uf = np.stack([np.interp(lre_f, lre, uu[:, j]) for j in range(y.size)], axis=1)
    sx, sy, sz = 1.6, 2.0 / (lre[-1] - lre[0]), 1.0 / float(uu.max())
    yy, ll = np.meshgrid(y, lre_f)
    grid = pv.StructuredGrid(yy * sx, (ll - lre[0]) * sy, uf * sz)
    grid.point_data["U"] = uf.ravel(order="F")
    vmax = float(uu.max())
    p = _plotter((1500, 1250))
    p.add_mesh(grid, scalars="U", cmap=CMAP_MAG, clim=(0, vmax), smooth_shading=True, show_scalar_bar=False)
    for i in range(re.size):
        yi = (lre[i] - lre[0]) * sy
        profile = pv.lines_from_points(np.c_[y * sx, np.full_like(y, yi), uu[i] * sz])
        p.add_mesh(cast(pv.PolyData, profile.tube(radius=0.007)), color="#2b2f36")
        p.add_point_labels(
            np.array([[sx + 0.06, yi, uu[i, -1] * sz]]),
            [f"Re_tau = {re[i]:.0f}"],
            font_size=20,
            text_color=INK,
            shape=None,
            show_points=False,
            always_visible=True,
        )
    p.add_mesh(pv.Box(bounds=(0, sx, 0, 2.0, 0, 1.0)).outline(), color="#9aa0aa", line_width=1.0)
    p.add_point_labels(
        np.array([[0.0, -0.1, 0.0], [sx, -0.1, 0.0]]),
        ["wall, y = 0", "centreline, y = h"],
        font_size=20,
        text_color=INK,
        shape=None,
        show_points=False,
        always_visible=True,
    )
    p.camera_position = [(sx + 2.2, -2.6, 2.0), (0.5 * sx, 1.0, 0.45), (0, 0, 1)]
    p.reset_camera_clipping_range()
    scene = _render(p)
    _compose(
        OUT / "3d_fsi_or_channel.png",
        scene,
        title="Turbulent channel mean velocity across Re_tau",
        subtitle="Spalart-Allmaras RANS profiles U+(y), wall to centreline, for Re_tau = 100 to 590, "
        "stacked into a surface.",
        notes=[
            "Solver: cfdlab.turbulence.rans",
            "",
            "- SAChannel1D on a tanh-stretched grid,",
            "  65 cells, beta = 3",
            "- pseudo-time backward Euler ladder,",
            "  then a Newton root (solve_channel)",
            "- U in wall units, half height h",
            "",
            f"Dark lines: the {re.size} solved profiles.",
            "The surface between them is linear",
            "interpolation in log Re_tau.",
            "",
            f"Centreline U+ grows from {uu[0].max():.1f}",
            f"to {uu[-1].max():.1f} as the log layer lengthens.",
        ],
        cbar=("U+", CMAP_MAG, 0.0, vmax),
        source="source: scripts/figures/make_readme_3d.py (run_channel); make_channel('sa', 65, 3.0), "
        "channel_params(model, Re_tau), solve_channel.",
    )


# ----------------------------------------------------------------------------------------------------------------


def _timed(name: str, fn: Callable[[], Any]) -> Any:
    t0 = time.perf_counter()
    out = fn()
    print(f"{name}: {time.perf_counter() - t0:.1f} s", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate the 3D README images from cfdlab solver runs.")
    parser.add_argument("--only", choices=["tgv", "lbm", "dem", "channel"], action="append")
    args = parser.parse_args()
    which = set(args.only or ["tgv", "lbm", "dem", "channel"])
    enable_x64()
    pv.OFF_SCREEN = True
    OUT.mkdir(parents=True, exist_ok=True)
    if "tgv" in which:
        data = _timed("tgv solve", run_tgv)
        _timed("tgv png", lambda: make_tgv(data))
        _timed("tgv gif", lambda: make_tgv_gif(data))
    if "lbm" in which:
        data = _timed("lbm solve", run_lbm)
        _timed("lbm png", lambda: make_lbm(data))
    if "dem" in which:
        data = _timed("dem solve", run_dem)
        _timed("dem png", lambda: make_dem(data))
    if "channel" in which:
        data = _timed("channel solve", run_channel)
        _timed("channel png", lambda: make_channel_fig(data))


if __name__ == "__main__":
    main()
