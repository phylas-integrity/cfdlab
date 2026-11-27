"""Mean Nusselt number of a square Rayleigh-Benard enclosure (criterion P05-C12).

Benchmark checked: Ouertatani, Ben Cheikh, Ben Beya and Lili 2008, a square enclosure heated from below (bottom
wall hot, top wall cold, adiabatic side walls, no-slip everywhere, ``Pr = 0.71``), Table 5 (``Nu_H`` at Ra 1e4
and 1e5) and Table 2 (``Nu_H`` at Ra 1e5 on four grids). Laws checked beside it: discrete heat conservation
``Nu_hot - Nu_cold = d/dt sum T h^2`` (finite-volume telescoping) and the one-roll pattern the ``cos(pi x)``
perturbation selects. Contract docs/design/phase-05.md section 10 P05-C12; bands in docs/decisions/references.md
(V&V20 formula, roll thresholds, D2 recorded 2026-11-23); step counts from spike S2
(docs/decisions/phase05-contract-amendments.md item 21).

Configuration: ``make_boussinesq`` (``BoussinesqMAC``, ``gravity_axis = 1``, ``T = 1`` at ``y = 0``, ``T = 0`` at
``y = 1``, no-slip order 2), SSPRK3 with ``dt = min(0.2 h^2 / Pr, h / sqrt(Ra Pr))`` from
``T0 = 1 - y + 0.01 cos(pi x) sin(pi y)``, ``u = 0``, at n = 32, 64, 128. The steady residual is
``res = max(max |T_t|, max |u_t| / (1 + max |u|))`` with ``STEADY_TOL_NU = 1e-7``.

Band (V&V 20 style, validation uncertainty without input uncertainty): ``b = sqrt(u_num^2 + u_ref^2)``, ``u_num``
the grid convergence index of the n = 128 value (``F_s = 1.25``, observed order clipped to ``[1, 2]``), ``u_ref``
from the paper's Table 2 grid study (non-monotone fallback ``|Nu_128 - Nu_256|``); at Ra 1e4 it is applied as a
relative uncertainty in quadrature with half a unit of the 4th printed decimal of Table 5. The computed band is
asserted equal to the frozen decision D2 at its printed digits before Nu is compared.

References
----------
- Ouertatani, N., Ben Cheikh, N., Ben Beya, B. and Lili, T. (2008). Numerical simulation of two-dimensional
  Rayleigh-Benard convection in an enclosure. C. R. Mecanique 336, 464-470. doi:10.1016/j.crme.2008.02.004
- Roache, P. J. (1994). Perspective: a method for uniform reporting of grid refinement studies. J. Fluids Eng.
  116, 405-413. doi:10.1115/1.2910291
- ASME V&V 20-2009, Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer
  (no DOI).
"""

import functools
import math
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array, Float, ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, Params
from cfdlab.incompressible.boussinesq import BoussinesqMAC, BoussinesqState, make_boussinesq
from cfdlab.incompressible.observables import WallNusselt
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import ToleranceError, assert_roundoff, assert_within_band
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.validation

PR = 0.71
LEVELS = (32, 64, 128)
STEADY_TOL_NU = 1.0e-7
CHUNK = 100
F_S = 1.25  # Roache 1994 safety factor for a three-grid study
P_CLIP = (1.0, 2.0)
TABLE5_DECIMALS = 4  # Table 5 prints Nu_H as 2.1581, 3.9103 (registry quote)
# Spike S2 step counts (amendment 21): res <= 0.5 STEADY_TOL_NU at each level.
STEPS = {
    (1e4, 32): 3200,
    (1e4, 64): 12600,
    (1e4, 128): 50200,
    (1e5, 32): 8000,
    (1e5, 64): 15000,
    (1e5, 128): 50900,
}
# Decision D2 (docs/decisions/references.md, recorded 2026-11-23): (value, half a unit of its last printed digit).
D2_NU = {1e4: (2.16973, 2.16100, 2.15881), 1e5: (3.93348, 3.91640, 3.91199)}  # cfdlab Nu_H, 5 decimals
D2_NU_HALF = 0.5e-5
D2_FROZEN = {
    1e4: {"u_num": (9.167e-4, 0.5e-7), "u_ref": (1.212e-4, 0.5e-7), "band": (9.247e-4, 0.5e-7)},
    1e5: {"u_num": (1.919e-3, 0.5e-6), "u_ref": (2.000e-4, 0.5e-7), "band": (1.929e-3, 0.5e-6)},
}
# Roll thresholds (docs/decisions/references.md, P05-C12): the n = 64 prototype values.
PSI_C = {1e4: -6.94, 1e5: -25.98}
U75 = {1e4: 20.2, 1e5: 67.7}
# Symmetric control (contract section 10 P05-C12): Ra 1e4, n = 32, sin(pi x) start.
SYM_RA, SYM_N, SYM_STEPS = 1e4, 32, 12000
RA_IDS = {1e4: "1e4", 1e5: "1e5"}

MirrorStats = tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""], Float[Array, ""]]
"""Worst velocity (defect, scale) and temperature (defect, scale) pairs, by defect / scale ratio."""


def _dt(ra: float, n: int) -> float:
    h = 1.0 / n
    return min(0.2 * h * h / PR, h / math.sqrt(ra * PR))


def _n_ops_rhs(n: int) -> int:
    """``40 + 4 ceil(log2 N_cells) + 8``: one right-hand side with a transform-based solve (contract 2.2)."""
    return 40 + 4 * math.ceil(math.log2(n * n)) + 8


def _initial_state(model: BoussinesqMAC, params: Params, mode: str) -> BoussinesqState:
    n = model.grid.shape[0]
    c = model.grid.coordinates("cell")
    x, y = c[..., 0], c[..., 1]
    shape = jnp.cos(jnp.pi * x) if mode == "cos" else jnp.sin(jnp.pi * x)
    temp = 1.0 - y + 0.01 * shape * jnp.sin(jnp.pi * y)
    u0 = model.bc.apply_normal((jnp.zeros((n + 1, n)), jnp.zeros((n, n + 1))), model.grid, 0.0, params)
    return (u0[0], u0[1], temp)


def _residual_and_scale(model: BoussinesqMAC, s: BoussinesqState, params: Params) -> tuple[float, float]:
    """Steady residual ``max(max |T_t|, max |u_t| / (1 + max |u|))`` and its summed-term scale.

    The scale is the same normalization applied to the summed magnitudes of the right-hand side terms
    (explicit part, linear part, boundary lift, pressure gradient ``G phi = r - P r``), per unknown.
    """
    r = model.explicit_rhs(s, 0.0, params)
    e = model.explicit_part(s, 0.0, params)
    lin = model.implicit_linear(s, params)
    aff = model.implicit_affine(0.0, params)
    umax = jnp.maximum(jnp.max(jnp.abs(s[0])), jnp.max(jnp.abs(s[1])))
    ut = jnp.maximum(jnp.max(jnp.abs(r[0])), jnp.max(jnp.abs(r[1])))
    res = jnp.maximum(jnp.max(jnp.abs(r[2])), ut / (1.0 + umax))
    terms_u = []
    for d in range(2):
        unproj = e[d] + lin[d] + aff[d]
        terms_u.append(jnp.max(jnp.abs(e[d]) + jnp.abs(lin[d]) + jnp.abs(aff[d]) + jnp.abs(unproj - r[d])))
    scale_t = jnp.max(jnp.abs(e[2]) + jnp.abs(lin[2]) + jnp.abs(aff[2]))
    scale = jnp.maximum(scale_t, jnp.maximum(terms_u[0], terms_u[1]) / (1.0 + umax))
    return float(res), float(scale)


def _march(model: BoussinesqMAC, stepper, s, ss, steps: int, dt: float, params: Params):
    """Advance ``steps`` steps of ``stepper`` in jitted chunks of ``CHUNK`` (the S2 loop structure)."""

    @jax.jit
    def chunk(s, ss, t0):
        def body(k, carry):
            return stepper.step(model, carry[0], carry[1], t0 + k * dt, dt, params)

        return jax.lax.fori_loop(0, CHUNK, body, (s, ss))

    assert steps % CHUNK == 0, steps
    for c in range(steps // CHUNK):
        s, ss = chunk(s, ss, c * CHUNK * dt)
    return s, ss


@functools.cache
def _run(ra: float, n: int) -> dict[str, float]:
    """March the enclosure at ``(Ra, n)`` from the ``cos(pi x)`` start for the S2 step count; return diagnostics."""
    model = make_boussinesq(shape=(n, n))
    params = {"Ra": ra, "Pr": PR}
    h = 1.0 / n
    s, _ = _march(model, SSPRK3(), _initial_state(model, params, "cos"), None, STEPS[(ra, n)], _dt(ra, n), params)
    res, scale = _residual_and_scale(model, s, params)
    tt = np.asarray(model.explicit_rhs(s, 0.0, params)[2])
    temp = np.asarray(s[2])
    u = np.asarray(s[0])
    j = round(0.75 * n)  # cell centres y_{j-1}, y_j straddle y = 0.75
    return {
        "res": res,
        "scale": scale,
        "nu_hot": float(WallNusselt(model=model, wall="low", axis=1)(s, 0.0, params)),
        "nu_cold": -float(WallNusselt(model=model, wall="high", axis=1)(s, 0.0, params)),  # heat leaving the fluid
        "heat_rate": float(np.sum(tt) * h * h),
        "abs_heat_rate": float(np.sum(np.abs(tt)) * h * h),
        # Order-2 wall closure: flux_j = (T_wall - T_first) / (h / 2), summed with |.| over both walls times h.
        "abs_wall_flux": float(
            (np.sum(np.abs(2.0 * (1.0 - temp[:, 0]) / h)) + np.sum(np.abs(2.0 * temp[:, -1] / h))) * h
        ),
        "psi_c": float(np.sum(u[n // 2, : n // 2]) * h),
        "u75": float(0.5 * (u[n // 2, j - 1] + u[n // 2, j])),
    }


def _mirror(s: BoussinesqState) -> BoussinesqState:
    """Project onto mirror symmetry about ``x = 0.5``: ``u`` odd on the ``face0`` index, ``v`` and ``T`` even."""
    u, v, temp = s
    return ((u - jnp.flip(u, 0)) / 2, (v + jnp.flip(v, 0)) / 2, (temp + jnp.flip(temp, 0)) / 2)


class MirrorSymmetric(AbstractTimeStepper[BoussinesqState, MirrorStats]):
    """Test-local stepper wrapper: one step of ``inner`` followed by the mirror projection ``_mirror``.

    The stepper state records, over all steps, the worst mirror defect of the inner step's output (before the
    projection) relative to its scale: velocity ``max(max |u_i + u_{n-i}|, max |v_i - v_{n-1-i}|)`` with scale
    ``max |u^{n+1}| + dt max |Ra Pr T^n|``, temperature ``max |T_i - T_{n-1-i}|`` with scale ``max |T^{n+1}|``.
    """

    order: ClassVar[int] = 3
    inner: SSPRK3

    def init(
        self, model: AbstractModel[BoussinesqState], s: BoussinesqState, t0: ScalarLike, dt: ScalarLike, params: Params
    ) -> MirrorStats:
        """Return zero defects with unit scales."""
        zero, one = jnp.zeros((), s[2].dtype), jnp.ones((), s[2].dtype)
        return (zero, one, zero, one)

    def step(
        self,
        model: AbstractModel[BoussinesqState],
        s: BoussinesqState,
        ss: MirrorStats,
        t: ScalarLike,
        dt: ScalarLike,
        params: Params,
    ) -> tuple[BoussinesqState, MirrorStats]:
        """Advance with ``inner``, update the worst defects, then impose the mirror symmetry."""
        out, _ = self.inner.step(model, s, None, t, dt, params)
        u, v, temp = out
        dv = jnp.maximum(jnp.max(jnp.abs(u + jnp.flip(u, 0))), jnp.max(jnp.abs(v - jnp.flip(v, 0))))
        sv = jnp.maximum(jnp.max(jnp.abs(u)), jnp.max(jnp.abs(v))) + dt * jnp.max(
            jnp.abs(params["Ra"] * params["Pr"] * s[2])
        )
        dtm = jnp.max(jnp.abs(temp - jnp.flip(temp, 0)))
        st = jnp.max(jnp.abs(temp))
        worse_v = dv / sv > ss[0] / ss[1]
        worse_t = dtm / st > ss[2] / ss[3]
        new = (
            jnp.where(worse_v, dv, ss[0]),
            jnp.where(worse_v, sv, ss[1]),
            jnp.where(worse_t, dtm, ss[2]),
            jnp.where(worse_t, st, ss[3]),
        )
        return _mirror(out), new


@functools.cache
def _run_symmetric() -> dict[str, float]:
    """Ra 1e4, n = 32, ``sin(pi x)`` start, 12000 steps under ``MirrorSymmetric(SSPRK3())``."""
    model = make_boussinesq(shape=(SYM_N, SYM_N))
    params = {"Ra": SYM_RA, "Pr": PR}
    dt = _dt(SYM_RA, SYM_N)
    stepper = MirrorSymmetric(inner=SSPRK3())
    s0 = _mirror(_initial_state(model, params, "sin"))
    s, ss = _march(model, stepper, s0, stepper.init(model, s0, 0.0, dt, params), SYM_STEPS, dt, params)
    res, scale = _residual_and_scale(model, s, params)
    return {
        "dt": dt,
        "res": res,
        "scale": scale,
        "nu_hot": float(WallNusselt(model=model, wall="low", axis=1)(s, 0.0, params)),
        "defect_v": float(ss[0]),
        "scale_v": float(ss[1]),
        "defect_t": float(ss[2]),
        "scale_t": float(ss[3]),
    }


def _gci(f: tuple[float, float, float]) -> tuple[float, float]:
    """Roache 1994 GCI of the finest of three levels (ratio 2): ``F_s |f_2 - f_3| / (2^p - 1)``, ``p`` clipped."""
    d1, d2 = abs(f[0] - f[1]), abs(f[1] - f[2])
    p = min(max(math.log2(d1 / d2), P_CLIP[0]), P_CLIP[1])
    return F_S * d2 / (2.0**p - 1.0), p


def _u_ref_table2() -> tuple[float, str]:
    """Ouertatani Table 2 grid uncertainty of the 256^2 value at Ra 1e5, with the non-monotone fallback."""
    nu = {m: float(reference(f"ouertatani2008_nu.table2_ra1e5_n{m}").value) for m in (32, 64, 128, 256)}
    d1, d2 = nu[64] - nu[128], nu[128] - nu[256]
    if d1 * d2 > 0 and abs(d2) < abs(d1):
        p = min(max(math.log2(abs(d1) / abs(d2)), P_CLIP[0]), P_CLIP[1])
        return abs(d2) / (2.0**p - 1.0), f"u_ref=table2_scaled_p{p:.3f}"
    return abs(nu[128] - nu[256]), "u_ref=table2_unscaled"


def _references(ra: float) -> tuple[float, float, str]:
    """``(Nu_ref, u_ref, branch)`` read only through ``reference()`` (all six VERIFIED leaves, D2 rule)."""
    nu_ref = float(reference(f"ouertatani2008_nu.ra{RA_IDS[ra]}").value)
    u_tab, branch = _u_ref_table2()
    if ra == 1e5:
        return nu_ref, u_tab, branch
    rel = u_tab / float(reference("ouertatani2008_nu.ra1e5").value)
    half_digit = 0.5 * 10.0 ** (-TABLE5_DECIMALS)
    return nu_ref, math.hypot(rel * nu_ref, half_digit), f"{branch}_relative+half_digit"


def _band(ra: float) -> tuple[float, float, float, float, str]:
    """``(Nu_ref, u_num, u_ref, b, branch)`` of the V&V20 band from the D2 inputs.

    The inputs are the D2 cfdlab values at n = 32, 64, 128 as recorded (5 decimals; the test asserts its own runs
    reproduce them) and the reference sub-keys read through ``reference()``. Full-precision run values would give
    a slightly different ``u_num`` at Ra 1e4 (the frozen D2 was computed from the recorded digits).
    """
    nu_ref, u_ref, branch = _references(ra)
    nus = D2_NU[ra]
    u_num, p = _gci((nus[0], nus[1], nus[2]))
    return nu_ref, u_num, u_ref, math.hypot(u_num, u_ref), f"{branch}_gci_p{p:.3f}"


def _assert_steady(run: dict[str, float], n: int, margin: float, label: str) -> None:
    """Steady residual against ``margin * STEADY_TOL_NU`` (contract P05-C07 scale and ``n_ops``)."""
    assert_roundoff(
        max(run["res"] - margin * STEADY_TOL_NU, 0.0),
        scale=run["scale"],
        n_ops=_n_ops_rhs(n),
        dtype=np.float64,
        label=label,
    )


@pytest.mark.slow
@pytest.mark.parametrize("ra", [1e4, 1e5], ids=["1e4", "1e5"])
def test_nusselt_matches_reference(ra):
    """Ouertatani et al. 2008 Table 5 ``Nu_H`` within the V&V20 band of decision D2 (benchmark P05-C12).

    The band is computed from the D2 inputs (cfdlab Nu at n = 32, 64, 128 and the audited Table 2 sub-keys) and
    asserted equal to the frozen D2 values at their printed digits; each run at the S2 step count is asserted
    steady and to reproduce its D2 input; then ``Nu_hot(n = 128)`` is compared.
    """
    tag = f"cavity_nu_ra{RA_IDS[ra]}"
    nu_ref, u_num, u_ref, band, branch = _band(ra)
    for name, value in (("u_num", u_num), ("u_ref", u_ref), ("band", band)):
        frozen, half = D2_FROZEN[ra][name]
        assert_within_band(value, ref=frozen, band=half, label=f"{tag}_d2_{name}_{branch}", band_kind="proposed")
    for n, frozen in zip(LEVELS, D2_NU[ra], strict=True):
        run = _run(ra, n)
        _assert_steady(run, n, 1.0, f"{tag}_n{n}_steady")
        assert_within_band(
            run["nu_hot"], ref=frozen, band=D2_NU_HALF, label=f"{tag}_n{n}_d2_input", band_kind="proposed"
        )
    assert_within_band(
        _run(ra, 128)["nu_hot"], ref=nu_ref, band=band, label=f"{tag}_nu_hot_{branch}", band_kind="proposed"
    )


@pytest.mark.slow
@pytest.mark.parametrize("ra", [1e4, 1e5], ids=["1e4", "1e5"])
def test_hot_cold_balance(ra):
    """Discrete heat conservation ``Nu_hot - Nu_cold = d/dt sum T h^2`` (finite-volume telescoping), then steady.

    Reads no reference.
    """
    run = _run(ra, 128)
    scale = run["abs_wall_flux"] + run["abs_heat_rate"]
    n_ops = 4 * 128 * 128
    tag = f"cavity_nu_ra{RA_IDS[ra]}_balance"
    assert_roundoff(
        abs(run["nu_hot"] - run["nu_cold"] - run["heat_rate"]),
        scale=scale,
        n_ops=n_ops,
        dtype=np.float64,
        label=f"{tag}_identity",
    )
    assert_roundoff(
        max(abs(run["heat_rate"]) - STEADY_TOL_NU, 0.0),
        scale=scale,
        n_ops=n_ops,
        dtype=np.float64,
        label=f"{tag}_steady",
    )


@pytest.mark.slow
@pytest.mark.parametrize("ra", [1e4, 1e5], ids=["1e4", "1e5"])
def test_roll_pattern(ra):
    """One clockwise roll at n = 128: ``psi(0.5, 0.5)`` and ``u(0.5, 0.75)`` sign and at least half the magnitude.

    Ouertatani et al. 2008 (core recirculation); thresholds of docs/decisions/references.md. Reads no reference.
    """
    run = _run(ra, 128)
    tag = f"cavity_nu_ra{RA_IDS[ra]}_roll"
    for name, ref in (("psi_c", PSI_C[ra]), ("u75", U75[ra])):
        assert_within_band(run[name], ref=ref, band=0.5 * abs(ref), label=f"{tag}_{name}", band_kind="proposed")


@pytest.mark.slow
def test_roll_pattern_symmetric_control():
    """Mirror-equivariance of the scheme: the two-roll state is a steady fixed point under imposed symmetry.

    Ra 1e4, n = 32, ``sin(pi x)`` start, 12000 SSPRK3 steps under ``MirrorSymmetric``: (a) steady residual below
    ``0.5 STEADY_TOL_NU``; (b) the inner step's velocity mirror defect and (c) temperature mirror defect from a
    symmetric input are round-off at every step (worst defect / scale ratio asserted). Reads no reference.
    """
    run = _run_symmetric()
    n_ops = 3 * _n_ops_rhs(SYM_N)
    _assert_steady(run, SYM_N, 0.5, "cavity_nu_symmetric_steady")
    assert_roundoff(
        run["defect_v"], scale=run["scale_v"], n_ops=n_ops, dtype=np.float64, label="cavity_nu_symmetric_defect_v"
    )
    assert_roundoff(
        run["defect_t"], scale=run["scale_t"], n_ops=n_ops, dtype=np.float64, label="cavity_nu_symmetric_defect_t"
    )


@pytest.mark.slow
def test_symmetric_control_rejected_by_band():
    """The two-roll Nusselt number of the symmetric control lies outside the one-roll band (Ouertatani Table 5).

    Same reference and the same D2 band as ``test_nusselt_matches_reference[1e4]``.
    """
    nu_ref, _, _, band, branch = _band(1e4)
    nu_two_roll = _run_symmetric()["nu_hot"]
    with pytest.raises(ToleranceError):
        assert_within_band(
            nu_two_roll, ref=nu_ref, band=band, label=f"cavity_nu_ra1e4_two_roll_{branch}", band_kind="proposed"
        )
