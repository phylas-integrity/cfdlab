"""Lattice Boltzmann lid-driven cavity: steady state, Mach gap and Ghia 1982 centerlines (criterion P08-C08).

Benchmark checked: the steady lid-driven square cavity of Ghia, Ghia and Shin 1982, Table I (``u`` along the
vertical centerline) and Table II (``v`` along the horizontal centerline) at Re 100 and 1000. Contract
docs/design/phase-08.md section 8 P08-C08; step counts pinned by step S (docs/decisions/phase08-contract-amendments.md
item 10); band formula and D2 freeze in docs/decisions/references.md.

Configuration: ``cavity_setup`` with the D2Q9 TRT row taken from the registry by key (``lbm.d2q9.trt``, ``magic =
3/16``), ``u_lid = 0.1`` (Ma 0.17), ``tau = 3 u_lid n / Re + 1/2``, halfway bounce-back walls, the lid on (axis 1,
side 1), from the rest equilibrium. Steady rule (P05-C07 definition in lid units): ``res = max |u^{N+1} - u^N| /
u_lid x n / u_lid`` after the pinned ``N`` steps (one extra step), ``STEADY_TOL = 1e-8``, asserted as
``assert_roundoff(max(res - STEADY_TOL, 0), scale = 1, n_ops = ops_per_step)``.

Tests:

- ``test_cavity_steady[re, n]`` (no ``reference()`` call, runs now): the five C08 levels reach the steady rule at
  their pinned counts.
- ``test_cavity_mach_gap[re]`` (no ``reference()`` call, runs now): at ``n = 64`` and ``u_lid = 0.1, 0.05, 0.025``
  (same Re), with ``f(u_lid)`` the two centerlines in lid units, ``d_1 = max |f(0.1) - f(0.05)|``, ``d_2 = max
  |f(0.05) - f(0.025)|`` and ``assert_positive([d_1/d_2 - 3, 5 - d_1/d_2], scale = 4)`` (pure ``Ma^2`` gives 4).
  ``g = (4/3) d_1`` and the pointwise ratios are recorded, not asserted; nothing here enters the Ghia band.
- ``test_cavity_ghia[re]``: the four ``reference("ghia1982.*")`` calls come first, so while the leaves are
  UNVERIFIED the test fails in milliseconds with ``UnverifiedReference`` (P08-C08 reference-blocked). Then
  ``u(0.5, y)`` (mean of node columns ``n/2 - 1`` and ``n/2``) and ``v(x, 0.5)`` (likewise), in lid units at node
  positions ``(j + 1/2)/n`` with the wall values as end points, are linearly interpolated to Ghia's coordinates and
  compared per point with ``assert_within_band(value, ref, band = b_i, band_kind = "proposed")``, ``b_i =
  sqrt(u_num,i^2 + u_ref,i^2)``: ``u_num,i`` the Roache 1994 GCI of the finest level (Re 100: three levels, ``F_s
  = 1.25``, observed ``p`` clipped to ``[1, 2]``; Re 1000: two levels, ``F_s = 3``, ``p = 2``), ``u_ref,i = 0.5
  10^-q_i`` (Ghia's printed decimals, third column of the leaf; ``botella_peyret1998`` stays UNVERIFIED).

Every run writes its progress to artifacts/lbm_cavity/<tag>.log and its centerlines to artifacts/lbm_cavity/<tag>.npz;
the Mach-gap records (not asserted) go to artifacts/lbm_cavity/mach_gap_re<Re>.json.

References
----------
- Ghia, U., Ghia, K. N. and Shin, C. T. (1982). High-Re solutions for incompressible flow using the Navier-Stokes
  equations and a multigrid method. J. Comput. Phys. 48, 387-411. doi:10.1016/0021-9991(82)90058-4
- Ginzburg, I., Verhaeghe, F. and d'Humieres, D. (2008). Study of simple hydrodynamic solutions with the
  two-relaxation-times lattice Boltzmann scheme. Commun. Comput. Phys. 3, 519-581. doi:10.4208/cicp.2008.v3.p519
- Roache, P. J. (1994). Perspective: a method for uniform reporting of grid refinement studies. J. Fluids Eng.
  116, 405-413. doi:10.1115/1.2910291
- ASME V&V 20-2009, Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer
  (no DOI).
"""

import functools
import json
import pathlib
import time
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.lbm.cases import ROW_CLASSES, cavity_setup
from cfdlab.lbm.models import AbstractLatticeBoltzmannModel
from cfdlab.registry import get
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import (
    PLATEAU_FACTOR,
    assert_positive,
    assert_roundoff,
    assert_within_band,
    roundoff_atol,
)

pytestmark = pytest.mark.validation

ROW_KEY = "lbm.d2q9.trt"
MAGIC = 3.0 / 16.0
U_LID = 0.1
STEADY_TOL = 1.0e-8
CHUNK = 640  # divides every pinned count
MACH_N = 64
MACH_LIDS = (0.1, 0.05, 0.025)
LEVELS = {100: (32, 64, 128), 1000: (64, 128)}
F_S3, P_CLIP = 1.25, (1.0, 2.0)  # Roache 1994, three levels (Re 100)
F_S2, P_TWO = 3.0, 2.0  # Roache 1994, two levels (Re 1000)
# Amendment 10 (step S): (Re, n, u_lid) -> (pinned T, pinned N = T n / u_lid).
PINNED = {
    (100, 32, 0.1): (70, 22400),
    (100, 64, 0.1): (70, 44800),
    (100, 128, 0.1): (60, 76800),
    (1000, 64, 0.1): (180, 115200),
    (1000, 128, 0.1): (190, 243200),
    (100, 64, 0.05): (70, 89600),
    (100, 64, 0.025): (70, 179200),
    (1000, 64, 0.05): (180, 230400),
    (1000, 64, 0.025): (180, 460800),
}
OUT = pathlib.Path("artifacts/lbm_cavity")


class CavityRun(NamedTuple):
    """Steady residual, its round-off count and the centerlines of one run (lid units, node positions)."""

    res: float
    n_ops: int
    mass_drift: float
    coord: np.ndarray  # node positions (j + 1/2) / n
    u_line: np.ndarray  # u(0.5, y_j) / u_lid
    v_line: np.ndarray  # v(x_j, 0.5) / u_lid


def _row_class() -> type[AbstractLatticeBoltzmannModel]:
    """Return the registered D2Q9 TRT row, looked up by its registry key."""
    entry = get(ROW_KEY)
    (cls,) = [C for C in ROW_CLASSES if C.metadata.key == entry.metadata.key]
    return cls


def _centerlines(u: np.ndarray, n: int, u_lid: float) -> tuple[np.ndarray, np.ndarray]:
    """``u(0.5, y)`` and ``v(x, 0.5)`` in lid units: means of node lines ``n/2 - 1`` and ``n/2``."""
    m = n // 2
    u_line = 0.5 * (u[m - 1, :, 0] + u[m, :, 0]) / u_lid
    v_line = 0.5 * (u[:, m - 1, 1] + u[:, m, 1]) / u_lid
    return u_line, v_line


@functools.cache
def _run(re: int, n: int, u_lid: float) -> CavityRun:
    """March the cavity from rest for the pinned step count, then take one extra step for the residual."""
    t_pin, steps = PINNED[(re, n, u_lid)]
    assert steps == round(t_pin * n / u_lid), (steps, t_pin, n, u_lid)
    assert steps % CHUNK == 0, steps
    model, f0 = cavity_setup(_row_class(), n=n, reynolds=re, u_lid=u_lid, magic=MAGIC)
    tag = f"re{re}_n{n}_u{u_lid}"
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / f"{tag}.log"

    @jax.jit
    def chunk(f: Any) -> Any:
        return jax.lax.fori_loop(0, CHUNK, lambda _, g: model.lattice_step(g, 0.0, {}), f)

    f = jnp.asarray(f0)
    n_chunks = steps // CHUNK
    every = max(1, n_chunks // 20)
    t0 = time.perf_counter()
    with log.open("w") as fh:
        fh.write(f"{tag} tau={model.collision.tau:.6g} steps={steps} T={t_pin}\n")
        for c in range(n_chunks):
            f = chunk(f)
            if (c + 1) % every == 0 or c + 1 == n_chunks:
                f.block_until_ready()
                fh.write(f"m={(c + 1) * CHUNK} wall={time.perf_counter() - t0:.1f}\n")
                fh.flush()
        f1 = model.lattice_step(f, 0.0, {})
        u0 = np.asarray(model.velocity(f, {}))
        u1 = np.asarray(model.velocity(f1, {}))
        res = float(np.max(np.abs(u1 - u0))) / u_lid * n / u_lid
        finite = bool(jnp.all(jnp.isfinite(f1)))
        drift = abs(float(jnp.sum(f)) - float(jnp.sum(jnp.asarray(f0))))
        fh.write(f"done res={res:.4e} finite={finite} mass_drift={drift:.3e} wall={time.perf_counter() - t0:.1f}\n")
    u_line, v_line = _centerlines(u0, n, u_lid)
    coord = (np.arange(n) + 0.5) / n
    np.savez(OUT / f"{tag}.npz", coord=coord, u_line=u_line, v_line=v_line, res=res, steps=steps)
    assert finite, f"{tag}: non-finite populations after {steps} steps"
    return CavityRun(res, model.ops_per_step(), drift, coord, u_line, v_line)


def _assert_steady(run: CavityRun, label: str) -> None:
    """Assert the P08-C08 steady rule: zero when ``res <= STEADY_TOL``."""
    assert_roundoff(max(run.res - STEADY_TOL, 0.0), scale=1.0, n_ops=run.n_ops, dtype="float64", label=label)


@pytest.mark.slow
@pytest.mark.parametrize(("re", "n"), [(re, n) for re, ns in LEVELS.items() for n in ns], ids=str)
def test_cavity_steady(re, n):
    """Steady state of the TRT cavity at the amendment-10 pinned counts (P08-C08 steady rule, Ghia levels).

    ``res = max |u^{N+1} - u^N| / u_lid x n / u_lid <= STEADY_TOL = 1e-8`` after the pinned ``N`` steps.
    """
    run = _run(re, n, U_LID)
    _assert_steady(run, f"lbm_cavity_re{re}_n{n}_steady")


@pytest.mark.slow
@pytest.mark.parametrize("re", [100, 1000])
def test_cavity_mach_gap(re):
    """Compressibility (Mach) gap of the TRT cavity: ``Ma^2`` scaling at fixed ``Lambda`` (reference-free).

    TRT steady solutions depend on the rates only through ``Lambda`` (Ginzburg et al. 2008), so at fixed ``Re``,
    ``n = 64`` and ``Lambda = 3/16`` the change with ``u_lid`` is the compressibility error, ``O(Ma^2)``: halving
    ``u_lid`` twice gives ``d_1/d_2 = 4``; asserted in ``[3, 5]``.
    """
    lines = []
    for u_lid in MACH_LIDS:
        run = _run(re, MACH_N, u_lid)
        _assert_steady(run, f"lbm_cavity_mach_re{re}_u{u_lid}_steady")
        lines.append(np.concatenate([run.u_line, run.v_line]))
    diff1, diff2 = np.abs(lines[0] - lines[1]), np.abs(lines[1] - lines[2])
    d_1, d_2 = float(np.max(diff1)), float(np.max(diff2))
    ratio = d_1 / d_2
    floor = PLATEAU_FACTOR * roundoff_atol(_run(re, MACH_N, MACH_LIDS[-1]).n_ops, 1.0, np.float64)
    keep = diff2 > floor
    pointwise = diff1[keep] / diff2[keep]
    q05, q50, q95 = (float(v) for v in np.quantile(pointwise, [0.05, 0.5, 0.95]))
    record = {
        "d_1": d_1,
        "d_2": d_2,
        "ratio": ratio,
        "g": 4.0 / 3.0 * d_1,
        "pointwise": {"n": int(keep.sum()), "q05": q05, "median": q50, "q95": q95},
        "pointwise_extremes": [float(pointwise.min()), float(pointwise.max())],
    }
    (OUT / f"mach_gap_re{re}.json").write_text(json.dumps(record, indent=1))
    assert_positive([ratio - 3.0, 5.0 - ratio], scale=4.0, label=f"lbm_cavity_mach_gap_re{re}")


def _ghia() -> dict[tuple[int, str], np.ndarray]:
    """Read the four ghia1982 leaves first (``UnverifiedReference`` while any leaf is UNVERIFIED)."""
    tables = {}
    for re in (100, 1000):
        for name in ("u", "v"):
            tables[(re, name)] = np.asarray(reference(f"ghia1982.re{re}_{name}").value)
    for key, t in tables.items():
        assert t.ndim == 2, (key, t.shape)
        assert t.shape[1] == 3, f"ghia1982 {key}: expected columns (coord, value, q), got {t.shape}"
    return tables


def _u_num(f: np.ndarray) -> np.ndarray:
    """Roache 1994 GCI per point of the finest level (rows coarse to fine, ratio 2)."""
    if f.shape[0] == 2:
        return F_S2 * np.abs(f[1] - f[0]) / (2.0**P_TWO - 1.0)
    d_fine, d_coarse = np.abs(f[2] - f[1]), np.abs(f[1] - f[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.clip(np.log2(d_coarse / d_fine), *P_CLIP)
    p = np.where(np.isfinite(p), p, P_CLIP[0])
    return np.where(d_fine > 0.0, F_S3 * d_fine / (2.0**p - 1.0), 0.0)


@pytest.mark.reference_blocked  # reads an UNVERIFIED reference key (BLOCKERS.md)
@pytest.mark.slow
@pytest.mark.parametrize("re", [100, 1000])
def test_cavity_ghia(re):
    """Ghia, Ghia and Shin 1982 Tables I and II: centerlines per point within the V&V 20 band (benchmark P08-C08)."""
    tables = _ghia()
    ends = {"u": (0.0, 1.0), "v": (0.0, 0.0)}
    for name in ("u", "v"):
        ghia = tables[(re, name)]
        levels = []
        for n in LEVELS[re]:
            run = _run(re, n, U_LID)
            _assert_steady(run, f"lbm_cavity_re{re}_n{n}_steady")
            vals = run.u_line if name == "u" else run.v_line
            coord = np.concatenate([[0.0], run.coord, [1.0]])
            levels.append(np.interp(ghia[:, 0], coord, np.concatenate([[ends[name][0]], vals, [ends[name][1]]])))
        f = np.stack(levels)
        band = np.hypot(_u_num(f), 0.5 * 10.0 ** (-ghia[:, 2]))
        for i in range(ghia.shape[0]):
            assert_within_band(
                float(f[-1, i]),
                ref=float(ghia[i, 1]),
                band=float(band[i]),
                label=f"lbm_cavity_re{re}_{name}_{ghia[i, 0]:.4f}_u_ref=half_digit",
                band_kind="proposed",
            )
