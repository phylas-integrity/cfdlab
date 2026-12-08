"""Lid-driven cavity centerline profiles against Ghia, Ghia and Shin 1982 (criterion P05-C07).

Benchmark checked: the steady lid-driven square cavity of Ghia, Ghia and Shin 1982, Table I (``u`` along the
vertical centerline) and Table II (``v`` along the horizontal centerline) at Re 100 and 1000. Contract
docs/design/phase-05.md section 10 P05-C07; band formula and D2 freeze in docs/decisions/references.md; step
counts from spike S2 (docs/decisions/phase05-contract-amendments.md item 21).

Configuration: ``MACNavierStokes`` on the unit square, lid ``NoSlip((1, 0))`` at ``y = 1``, other walls at rest,
order 2, skew convection, FFT projection, SSPRK3 with ``dt = min(0.35 h, 0.2 h^2 Re)`` from rest, at n = 32, 64,
128. Steady residual ``res = max over unknown faces |explicit_rhs(s)|`` with ``STEADY_TOL = 1e-8``.

Comparison: ``u(0.5, y)`` on the face line ``i = n/2`` (cell-centre ``y``) and ``v(x, 0.5)`` on ``j = n/2``,
extended by the wall values and linearly interpolated to the reference points; per point
``assert_within_band(value, ref_i, b_i)`` with the V&V 20 style band ``b_i = sqrt(u_num,i^2 + u_ref,i^2)``:
``u_num,i`` the grid convergence index of the n = 128 value (``F_s = 1.25``, observed order clipped to
``[1, 2]``), ``u_ref,i = sqrt((0.5 10^-q_i)^2 + d_ind,i^2)`` with ``q_i`` Ghia's printed decimals (third table
column) and ``d_ind,i = |Ghia_i - BP_i|`` against Botella and Peyret 1998 at Re 1000 when that key is VERIFIED
(else the half-digit term only; the branch is in every label). While ``ghia1982`` is UNVERIFIED every comparison
fails with ``UnverifiedReference`` before any run (P05-C07 blocked, kind reference).

References
----------
- Ghia, U., Ghia, K. N. and Shin, C. T. (1982). High-Re solutions for incompressible flow using the Navier-Stokes
  equations and a multigrid method. J. Comput. Phys. 48, 387-411. doi:10.1016/0021-9991(82)90058-4
- Botella, O. and Peyret, R. (1998). Benchmark spectral results on the lid-driven cavity flow. Comput. Fluids 27,
  421-433. doi:10.1016/S0045-7930(98)00002-4
- Roache, P. J. (1994). Perspective: a method for uniform reporting of grid refinement studies. J. Fluids Eng.
  116, 405-413. doi:10.1115/1.2910291
- ASME V&V 20-2009, Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer
  (no DOI).
"""

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.bc.ghost import NoSlip
from cfdlab.bc.staggered import StaggeredVelocityBC
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.incompressible.mac_model import MACNavierStokes
from cfdlab.incompressible.observables import CenterlineProfile
from cfdlab.incompressible.projection import MACProjection, MACState, poisson_problem_for
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.testing.provenance import UnverifiedReference, reference
from cfdlab.testing.tolerances import assert_roundoff, assert_within_band
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.validation

LEVELS = (32, 64, 128)
STEADY_TOL = 1.0e-8
CHUNK = 100
F_S = 1.25  # Roache 1994 safety factor for a three-grid study
P_CLIP = (1.0, 2.0)
COORD_DECIMALS = 4  # coordinates of two tables are matched at Ghia's printed 4 decimals
# Spike S2 step counts (amendment 21): res <= 0.5 STEADY_TOL at each level.
STEPS = {
    (100, 32): 3000,
    (100, 64): 6600,
    (100, 128): 26100,
    (1000, 32): 18100,
    (1000, 64): 34900,
    (1000, 128): 69400,
}
# (component, line axis, wall values at the two ends of the line): u on x = 0.5, v on y = 0.5.
PROFILES = {"u": (0, 0, (0.0, 1.0)), "v": (1, 1, (0.0, 0.0))}


def _dt(re: int, n: int) -> float:
    h = 1.0 / n
    return min(0.35 * h, 0.2 * h * h * re)


def _n_ops_rhs(n: int) -> int:
    """``40 + 4 ceil(log2 N_cells) + 8``: one right-hand side with a transform-based solve (contract 2.2)."""
    return 40 + 4 * math.ceil(math.log2(n * n)) + 8


def _model(n: int) -> MACNavierStokes:
    g = StaggeredGrid(shape=(n, n), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(False, False), halo=1)
    wall = NoSlip((0.0, 0.0))
    bc = StaggeredVelocityBC(rules=((wall, wall), (wall, NoSlip((1.0, 0.0)))), order=2)
    pb = poisson_problem_for(g)
    projection = MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb))
    return MACNavierStokes(grid=g, bc=bc, projection=projection, forcing=(), form="skew")


def _residual_and_scale(model: MACNavierStokes, s: MACState, params: dict[str, float]) -> tuple[float, float]:
    """``max |explicit_rhs|`` over the faces and the summed term magnitudes ``|C(u)| + nu |L u| + |G phi|``.

    The viscous magnitude is taken as ``|nu L_0 u| + |lift|`` and ``G phi = r - P r``, per face.
    """
    r = model.explicit_rhs(s, 0.0, params)
    e = model.explicit_part(s, 0.0, params)
    lin = model.implicit_linear(s, params)
    aff = model.implicit_affine(0.0, params)
    res = jnp.maximum(jnp.max(jnp.abs(r[0])), jnp.max(jnp.abs(r[1])))
    terms = []
    for d in range(2):
        unproj = e[d] + lin[d] + aff[d]
        terms.append(jnp.max(jnp.abs(e[d]) + jnp.abs(lin[d]) + jnp.abs(aff[d]) + jnp.abs(unproj - r[d])))
    return float(res), float(jnp.maximum(terms[0], terms[1]))


class CavityRun(NamedTuple):
    """Steady residual, its scale and the centerline lines ``name -> (coordinates, values)`` of one run."""

    res: float
    scale: float
    lines: dict[str, tuple[np.ndarray, np.ndarray]]


@functools.cache
def _run(re: int, n: int) -> CavityRun:
    """March the cavity from rest at ``(Re, n)`` for the S2 step count (jitted chunks of ``CHUNK``)."""
    model = _model(n)
    params = {"nu": 1.0 / re}
    dt = _dt(re, n)
    stepper = SSPRK3()

    @jax.jit
    def chunk(s, t0):
        def body(k, s):
            return stepper.step(model, s, None, t0 + k * dt, dt, params)[0]

        return jax.lax.fori_loop(0, CHUNK, body, s)

    s = model.bc.apply_normal((jnp.zeros((n + 1, n)), jnp.zeros((n, n + 1))), model.grid, 0.0, params)
    steps = STEPS[(re, n)]
    assert steps % CHUNK == 0, steps
    for c in range(steps // CHUNK):
        s = chunk(s, c * CHUNK * dt)
    res, scale = _residual_and_scale(model, s, params)
    lines = {}
    for name, (comp, axis, ends) in PROFILES.items():
        prof = CenterlineProfile(model=model, component=comp, axis=axis, index=n // 2)
        coord = np.asarray(prof.points())[:, 1 - axis]
        vals = np.asarray(prof(s, 0.0, params))
        lines[name] = (np.concatenate([[0.0], coord, [1.0]]), np.concatenate([[ends[0]], vals, [ends[1]]]))
    return CavityRun(res=res, scale=scale, lines=lines)


def _gci(f: np.ndarray) -> np.ndarray:
    """Roache 1994 GCI per point of the finest of three levels (rows ``f[0..2]``, ratio 2), order clipped.

    A point where the two finest levels agree exactly has ``u_num = 0``; where only the coarse pair agrees the
    order is clipped to 1.
    """
    d1, d2 = np.abs(f[0] - f[1]), np.abs(f[1] - f[2])
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.clip(np.log2(d1 / d2), *P_CLIP)
    p = np.where(np.isfinite(p), p, P_CLIP[0])
    return np.where(d2 > 0.0, F_S * d2 / (2.0**p - 1.0), 0.0)


def _d_ind(re: int, name: str, ghia: np.ndarray) -> tuple[np.ndarray, str]:
    """Independent-solution term ``|Ghia_i - BP_i|`` (Botella and Peyret 1998, Re 1000) and the branch name."""
    if re != 1000:
        return np.zeros(ghia.shape[0]), "u_ref=half_digit"
    try:
        bp = np.asarray(reference(f"botella_peyret1998.re1000_{name}").value)
    except UnverifiedReference:
        return np.zeros(ghia.shape[0]), "u_ref=half_digit"
    g_x, b_x = np.round(ghia[:, 0], COORD_DECIMALS), np.round(bp[:, 0], COORD_DECIMALS)
    common, gi, bi = np.intersect1d(g_x, b_x, return_indices=True)
    assert common.size > 0, "no common points between ghia1982 and botella_peyret1998"
    diff = np.abs(ghia[gi, 1] - bp[bi, 1])
    d = np.full(ghia.shape[0], float(np.max(diff)))
    d[gi] = diff
    return d, "u_ref=half_digit+botella"


def _check_profile(re: int, name: str) -> None:
    ghia = np.asarray(reference(f"ghia1982.re{re}_{name}").value)
    assert ghia.ndim == 2, ghia.shape
    assert ghia.shape[1] == 3, f"ghia1982.re{re}_{name}: expected columns (coord, value, q), got {ghia.shape}"
    d_ind, branch = _d_ind(re, name, ghia)
    u_ref = np.hypot(0.5 * 10.0 ** (-ghia[:, 2]), d_ind)
    levels = []
    for n in LEVELS:
        run = _run(re, n)
        assert_roundoff(
            max(run.res - STEADY_TOL, 0.0),
            scale=run.scale,
            n_ops=_n_ops_rhs(n),
            dtype=np.float64,
            label=f"cavity_re{re}_n{n}_steady",
        )
        coord, vals = run.lines[name]
        levels.append(np.interp(ghia[:, 0], coord, vals))
    f = np.stack(levels)
    band = np.hypot(_gci(f), u_ref)
    for i in range(ghia.shape[0]):
        assert_within_band(
            float(f[2, i]),
            ref=float(ghia[i, 1]),
            band=float(band[i]),
            label=f"cavity_re{re}_{name}_{ghia[i, 0]:.4f}_{branch}",
            band_kind="proposed",
        )


@pytest.mark.reference_blocked  # reads an UNVERIFIED reference key (BLOCKERS.md)
@pytest.mark.slow
@pytest.mark.parametrize("re", [100, 1000])
def test_centerline_u(re):
    """Ghia, Ghia and Shin 1982 Table I: ``u(0.5, y)`` per point within the V&V20 band (benchmark P05-C07)."""
    _check_profile(re, "u")


@pytest.mark.reference_blocked  # reads an UNVERIFIED reference key (BLOCKERS.md)
@pytest.mark.slow
@pytest.mark.parametrize("re", [100, 1000])
def test_centerline_v(re):
    """Ghia, Ghia and Shin 1982 Table II: ``v(x, 0.5)`` per point within the V&V20 band (benchmark P05-C07)."""
    _check_profile(re, "v")
