"""Unit tests of the numerical fluxes of contract docs/design/phase-03.md section 5.1.

Rusanov 1961; Einfeldt 1988; Harten, Lax and van Leer 1983; Toro, Spruce and Speares 1994; Roe 1981; Harten 1983.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.fv.laws import Burgers, Euler1D, LinearAdvection
from cfdlab.fv.riemann.fluxes import HLL, HLLC, AbstractNumericalFlux, Roe, Rusanov, einfeldt_speeds
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff, roundoff_atol

pytestmark = pytest.mark.unit

NEGATIVE_CONTROL_FACTOR = 1000
GAMMA = 1.4
EULER = Euler1D(GAMMA)
FLUXES = {
    "rusanov": Rusanov(),
    "hll": HLL(),
    "hllc": HLLC(),
    "roe": Roe("none"),
    "roe_harten": Roe("harten", delta=0.5),
}
IDS = list(FLUXES)
SCALAR_IDS = [k for k in IDS if k != "hllc"]


# NumPy reference formulas (Toro 2009 chapters 3, 10 and 11), written independently of the module.
def _np_cons(w):
    rho, v, p = w
    return np.array([rho, rho * v, p / (GAMMA - 1.0) + 0.5 * rho * v * v])


def _np_prim(u):
    rho, m, e = u
    v = m / rho
    return rho, v, (GAMMA - 1.0) * (e - 0.5 * rho * v * v)


def _np_flux(u):
    rho, v, p = _np_prim(u)
    return np.array([rho * v, rho * v * v + p, (u[2] + p) * v])


def _np_lam(u):
    rho, v, p = _np_prim(u)
    c = np.sqrt(GAMMA * p / rho)
    return np.array([v - c, v, v + c])


def _np_roe(ul, ur):
    """Roe averages, eigenvalues and right eigenvectors (columns); alpha from a linear solve, not a formula."""
    (rl, vl, pl), (rr, vr, pr) = _np_prim(ul), _np_prim(ur)
    hl, hr = (ul[2] + pl) / rl, (ur[2] + pr) / rr
    sl, sr = np.sqrt(rl), np.sqrt(rr)
    v = (sl * vl + sr * vr) / (sl + sr)
    h = (sl * hl + sr * hr) / (sl + sr)
    c = np.sqrt((GAMMA - 1.0) * (h - 0.5 * v * v))
    rmat = np.array([[1.0, 1.0, 1.0], [v - c, v, v + c], [h - v * c, 0.5 * v * v, h + v * c]])
    return np.array([v - c, v, v + c]), np.linalg.solve(rmat, ur - ul), rmat


def _np_einfeldt(ul, ur):
    lam, _, _ = _np_roe(ul, ur)
    return min(_np_lam(ul)[0], lam[0]), max(_np_lam(ur)[2], lam[2])


def _np_rusanov(ul, ur):
    s = max(np.max(np.abs(_np_lam(ul))), np.max(np.abs(_np_lam(ur))))
    return 0.5 * (_np_flux(ul) + _np_flux(ur)) - 0.5 * s * (ur - ul)


def _np_hll(ul, ur):
    sl, sr = _np_einfeldt(ul, ur)
    fl, fr = _np_flux(ul), _np_flux(ur)
    if sl >= 0.0:
        return fl
    if sr <= 0.0:
        return fr
    return (sr * fl - sl * fr + sl * sr * (ur - ul)) / (sr - sl)


def _np_hllc(ul, ur):
    sl, sr = _np_einfeldt(ul, ur)
    (rl, vl, pl), (rr, vr, pr) = _np_prim(ul), _np_prim(ur)
    ss = (pr - pl + rl * vl * (sl - vl) - rr * vr * (sr - vr)) / (rl * (sl - vl) - rr * (sr - vr))

    def star(u, rho, v, p, s):
        fac = rho * (s - v) / (s - ss)
        return fac * np.array([1.0, ss, u[2] / rho + (ss - v) * (ss + p / (rho * (s - v)))])

    if sl >= 0.0:
        return _np_flux(ul)
    if ss >= 0.0:
        return _np_flux(ul) + sl * (star(ul, rl, vl, pl, sl) - ul)
    if sr >= 0.0:
        return _np_flux(ur) + sr * (star(ur, rr, vr, pr, sr) - ur)
    return _np_flux(ur)


def _np_roe_flux(ul, ur, delta=None):
    lam, alpha, rmat = _np_roe(ul, ur)
    q = np.abs(lam)
    if delta is not None:
        for k in (0, 2):  # genuinely nonlinear fields only
            if q[k] < delta:
                q[k] = (lam[k] ** 2 + delta**2) / (2.0 * delta)
    return 0.5 * (_np_flux(ul) + _np_flux(ur)) - 0.5 * rmat @ (q * alpha)


NP_FLUX = {
    "rusanov": _np_rusanov,
    "hll": _np_hll,
    "hllc": _np_hllc,
    "roe": _np_roe_flux,
    "roe_harten": lambda ul, ur: _np_roe_flux(ul, ur, 0.5),
}
SOD_L, SOD_R = _np_cons((1.0, 0.0, 1.0)), _np_cons((0.125, 0.0, 0.1))


def flux_scale(ul, ur):
    """S_F = max over components of |f(u_L)| + |f(u_R)| + S (|u_L| + |u_R|), S the spectral radius."""
    s = max(np.max(np.abs(_np_lam(ul))), np.max(np.abs(_np_lam(ur))))
    return float(np.max(np.abs(_np_flux(ul)) + np.abs(_np_flux(ur)) + s * (np.abs(ul) + np.abs(ur))))


@pytest.mark.parametrize("name", IDS)
def test_hand_values_sod_pair(name):
    """Each flux on the Sod pair (1, 0, 1) | (0.125, 0, 0.1), against the NumPy formulas of section 5.1 (n_ops 100)."""
    flux = FLUXES[name]
    assert isinstance(flux, AbstractNumericalFlux)
    out = np.asarray(flux(EULER, jnp.asarray(SOD_L), jnp.asarray(SOD_R)))
    hand = NP_FLUX[name](SOD_L, SOD_R)
    err = float(np.max(np.abs(out - hand)))
    assert_roundoff(err, scale=flux_scale(SOD_L, SOD_R), n_ops=100, dtype="float64", label=f"{name} sod hand")


def test_einfeldt_speeds_sod_pair():
    """Einfeldt (1988) speeds by hand: s_L = min(lam_min(u_L), lam~_min), s_R = max(lam_max(u_R), lam~_max)."""
    sl, sr = einfeldt_speeds(EULER, jnp.asarray(SOD_L), jnp.asarray(SOD_R))
    hl, hr = _np_einfeldt(SOD_L, SOD_R)
    assert_roundoff(float(sl) - hl, scale=abs(hl), n_ops=40, dtype="float64", label="einfeldt s_L")
    assert_roundoff(float(sr) - hr, scale=abs(hr), n_ops=40, dtype="float64", label="einfeldt s_R")
    assert float(sl) <= _np_lam(SOD_L)[0]
    assert float(sr) >= _np_lam(SOD_R)[2]


SCALAR_HAND = {
    # (law, u_L, u_R): {flux: value}, by hand from section 5.1.
    "burgers_shock": (Burgers(), 2.0, -1.0, {"rusanov": 4.25, "hll": 2.0, "roe": 2.0, "roe_harten": 2.0}),
    # Transonic rarefaction: Roe keeps the entropy-violating 0.5; Harten Q(0) = delta/2 = 0.25 gives 0.25.
    "burgers_sonic": (Burgers(), -1.0, 1.0, {"rusanov": -0.5, "hll": -0.5, "roe": 0.5, "roe_harten": 0.25}),
    # Upwind for a = -1.5 < 0: every flux returns f(u_R) = -1.5 u_R = -4.5.
    "advection": (LinearAdvection(-1.5), 1.0, 3.0, {"rusanov": -4.5, "hll": -4.5, "roe": -4.5, "roe_harten": -4.5}),
}


@pytest.mark.parametrize("case", list(SCALAR_HAND))
def test_hand_values_scalar(case):
    """Scalar fluxes by hand: Burgers shock 2 | -1, Burgers transonic rarefaction -1 | 1, advection a = -1.5."""
    law, ul, ur, values = SCALAR_HAND[case]
    for name, hand in values.items():
        out = float(FLUXES[name](law, jnp.array([ul]), jnp.array([ur]))[0])
        assert_roundoff(out - hand, scale=10.0, n_ops=100, dtype="float64", label=f"{case} {name} hand")


SUPERSONIC = (_np_cons((1.0, 3.0, 1.0)), _np_cons((0.8, 2.8, 0.7)))  # every lam (and lam~) above 1.6 > delta


@pytest.mark.parametrize("name", IDS)
def test_supersonic_upwinding(name):
    """All waves to the right: HLL, HLLC and Roe return f(u_L) at round-off; Rusanov does not (negative control)."""
    ul, ur = SUPERSONIC
    assert min(_np_lam(ul)[0], _np_lam(ur)[0], _np_roe(ul, ur)[0][0]) > 1.6
    out = np.asarray(FLUXES[name](EULER, jnp.asarray(ul), jnp.asarray(ur)))
    defect = float(np.max(np.abs(out - _np_flux(ul))))
    scale = flux_scale(ul, ur)
    if name == "rusanov":
        assert defect >= NEGATIVE_CONTROL_FACTOR * roundoff_atol(100, scale, "float64")
    else:
        assert_roundoff(defect, scale=scale, n_ops=100, dtype="float64", label=f"{name} supersonic f_L")


@pytest.mark.parametrize("name", SCALAR_IDS)
def test_supersonic_upwinding_burgers(name):
    """Burgers with 2 | 1.5 (all speeds > delta): HLL and Roe return f(u_L) = 2 exactly; Rusanov does not."""
    out = float(FLUXES[name](Burgers(), jnp.array([2.0]), jnp.array([1.5]))[0])
    if name == "rusanov":
        assert abs(out - 2.0) >= NEGATIVE_CONTROL_FACTOR * roundoff_atol(100, 4.0, "float64")
    else:
        assert_roundoff(out - 2.0, scale=4.0, n_ops=100, dtype="float64", label=f"{name} burgers supersonic")


def test_roe_fix_acts_only_on_small_nonlinear_waves():
    """Harten (1983) fix on genuinely nonlinear fields only: Roe("none") and Roe("harten") differ only there."""
    none, fix = FLUXES["roe"], FLUXES["roe_harten"]
    # (a) every |lam~| >= delta: identical; (b) only the contact lam~_2 = v~ ~ 0 is small: identical, the
    # linearly degenerate field is not fixed; (c) the 1-wave is sonic: the difference is the fix term.
    cases = {
        "large": (_np_cons((1.0, 3.0, 1.0)), _np_cons((0.8, 2.8, 0.7))),
        "contact": (_np_cons((1.0, 0.01, 1.0)), _np_cons((0.1, 0.01, 1.0))),
    }
    for label, (ul, ur) in cases.items():
        lam = _np_roe(ul, ur)[0]
        assert abs(lam[0]) >= 0.5, label
        assert abs(lam[2]) >= 0.5, label
        a = np.asarray(none(EULER, jnp.asarray(ul), jnp.asarray(ur)))
        b = np.asarray(fix(EULER, jnp.asarray(ul), jnp.asarray(ur)))
        np.testing.assert_array_equal(a, b)
    ul, ur = _np_cons((1.0, 1.0, 1.0 / GAMMA)), _np_cons((0.9, 1.05, 0.85 / GAMMA))  # v - c near 0
    lam, alpha, rmat = _np_roe(ul, ur)
    assert abs(lam[0]) < 0.5 <= abs(lam[2])
    a = np.asarray(none(EULER, jnp.asarray(ul), jnp.asarray(ur)))
    b = np.asarray(fix(EULER, jnp.asarray(ul), jnp.asarray(ur)))
    q = (lam[0] ** 2 + 0.25) / 1.0 - abs(lam[0])
    expected = -0.5 * q * alpha[0] * rmat[:, 0]
    assert float(np.max(np.abs(b - a))) > 0.0
    err = float(np.max(np.abs((b - a) - expected)))
    assert_roundoff(err, scale=flux_scale(ul, ur), n_ops=100, dtype="float64", label="roe fix term")


def test_hll_all_speeds_zero():
    """HLL clamped form: s_L^- = s_R^+ = 0 (Burgers 0 | 0) gives (f_L + f_R)/2 = 0 with finite reverse cotangents."""
    f = FLUXES["hll"]
    assert float(f(Burgers(), jnp.array([0.0]), jnp.array([0.0]))[0]) == 0.0
    g = jax.grad(lambda a, b: f(Burgers(), a, b)[0], argnums=(0, 1))(jnp.array([0.0]), jnp.array([0.0]))
    assert bool(jnp.all(jnp.isfinite(g[0])) & jnp.all(jnp.isfinite(g[1])))


# Generic states: every |lam| (and s_*) at least 0.1 from zero, no tied switch.
GENERIC = {
    "euler": (EULER, _np_cons((1.0, 0.3, 1.0)), _np_cons((0.6, -0.2, 0.5))),
    "burgers": (Burgers(), np.array([1.3]), np.array([0.4])),
    "advection": (LinearAdvection(0.7), np.array([1.3]), np.array([-0.4])),
}


def _pairs(law_name):
    names = IDS if law_name == "euler" else SCALAR_IDS
    return [(f, law_name) for f in names]


ALL_PAIRS = _pairs("euler") + _pairs("burgers") + _pairs("advection")


@pytest.mark.parametrize(("name", "law_name"), ALL_PAIRS)
def test_check_grads_generic(name, law_name):
    """Piecewise smooth: check_grads (fwd and rev, order 1) at generic states away from every switch."""
    law, ul, ur = GENERIC[law_name]
    flux = FLUXES[name]
    check_grads(lambda a, b: flux(law, jnp.asarray(a), jnp.asarray(b)), (ul, ur), order=1, modes=["fwd", "rev"])


@pytest.mark.parametrize(("name", "law_name"), ALL_PAIRS)
def test_consistency_hand_states(name, law_name):
    """Consistency F(u, u) = f(u) at the generic states (scale S_F, n_ops 100)."""
    law, ul, _ = GENERIC[law_name]
    u = jnp.asarray(ul)
    out = FLUXES[name](law, u, u)
    f = law.flux(u)
    lam = float(jnp.max(jnp.abs(law.eigenvalues(u))))
    scale = float(jnp.max(2.0 * jnp.abs(f) + 2.0 * lam * jnp.abs(u)))
    err = float(jnp.max(jnp.abs(out - f)))
    assert_roundoff(err, scale=scale, n_ops=100, dtype="float64", label=f"{name} {law_name} consistency")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", IDS)
def test_shape_dtype_jit_vmap(name, dtype):
    """Contract: (*pts, ncomp) broadcast, dtype kept, jit equals eager, vmap over a batch axis equals the loop."""
    flux = FLUXES[name]
    dname = str(np.dtype(dtype))
    wl = np.array([[1.0, 0.3, 1.0], [0.5, -0.4, 0.3], [2.0, 1.0, 2.5], [1.0, 0.0, 1.0]])
    wr = np.array([[0.6, -0.2, 0.5], [0.4, 0.2, 0.25], [1.5, 0.5, 1.0], [0.125, 0.0, 0.1]])
    ul = jnp.asarray(np.stack([_np_cons(w) for w in wl]), dtype=dtype)
    ur = jnp.asarray(np.stack([_np_cons(w) for w in wr]), dtype=dtype)
    eager = flux(EULER, ul, ur)
    assert eager.shape == (4, 3)
    assert eager.dtype == dtype
    jitted = eqx.filter_jit(flux)(EULER, ul, ur)
    assert jitted.dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=100, dtype=dname, label=f"{name} jit")
    vm = jax.vmap(lambda a, b: flux(EULER, a, b))(ul, ur)
    loop = jnp.stack([flux(EULER, a, b) for a, b in zip(ul, ur, strict=True)])
    assert_array_roundoff(vm, loop, n_ops=100, dtype=dname, label=f"{name} vmap")
    sl, sr = einfeldt_speeds(EULER, ul, ur)
    assert sl.shape == sr.shape == (4,)
    assert sl.dtype == dtype


@pytest.mark.parametrize("name", IDS)
def test_no_retracing(name):
    """No static configuration varies between calls: equal shapes trace once."""
    flux = FLUXES[name]

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(a, b):
        return flux(EULER, a, b)

    fj = jax.jit(f)
    for k in range(3):
        fj(jnp.asarray(_np_cons((1.0 + 0.1 * k, 0.2, 1.0))), jnp.asarray(SOD_R))


INVALID = {
    "roe_harten_delta_none": (lambda: Roe("harten"), "delta"),
    "roe_harten_delta_nonpositive": (lambda: Roe("harten", delta=0.0), "delta"),
    "roe_none_with_delta": (lambda: Roe("none", delta=0.5), "delta"),
    "hllc_scalar_law": (lambda: HLLC()(Burgers(), jnp.array([1.0]), jnp.array([0.5])), "Euler1D"),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Section 2.3 rules: Roe delta > 0 with "harten" and None with "none"; HLLC with a scalar law."""
    build, msg = INVALID[rule]
    with pytest.raises(ValueError, match=msg):
        build()


@pytest.mark.parametrize("law", [Burgers(), LinearAdvection(1.0)], ids=["burgers", "advection"])
def test_hllc_rejects_scalar_law(law):
    """HLLC is defined for Euler1D only (Toro, Spruce and Speares 1994): scalar laws raise at trace time."""
    with pytest.raises(ValueError, match="Euler1D"):
        HLLC()(law, jnp.array([1.0]), jnp.array([0.5]))


def test_int_delta_coerced():
    """Static float configuration: int delta is coerced with float()."""
    assert isinstance(Roe("harten", delta=1).delta, float)
    assert Roe("none").delta is None


# Phase 04 build step 2 (docs/design/phase-04.md section 4.2): HLLC extended to AbstractGasDynamicsLaw.
def _hllc_main_reference(law, u_l, u_r):
    """Test-local copy of the main-branch ``HLLC.__call__`` body (commit 90efe21), the Phase 03 Euler1D formula.

    Toro, Spruce and Speares (1994) doi:10.1007/BF01414629; Einfeldt speeds as in Batten et al. (1997).
    """

    def safe(den):
        return jnp.where(den == 0.0, jnp.ones_like(den), den)

    s_l, s_r = einfeldt_speeds(law, u_l, u_r)
    rl, rr = u_l[..., 0], u_r[..., 0]
    vl, vr = u_l[..., 1] / rl, u_r[..., 1] / rr
    pl, pr = law.pressure(u_l), law.pressure(u_r)
    ml, mr = rl * (s_l - vl), rr * (s_r - vr)
    s_star = (pr - pl + ml * vl - mr * vr) / safe(ml - mr)

    def star(u, m, v, p, s):
        fac = m / safe(s - s_star)
        e = u[..., 2] / u[..., 0] + (s_star - v) * (s_star + p / safe(m))
        return fac[..., None] * jnp.stack([jnp.ones_like(fac), s_star, e], axis=-1)

    f_l, f_r = law.flux(u_l), law.flux(u_r)
    f_sl = f_l + s_l[..., None] * (star(u_l, ml, vl, pl, s_l) - u_l)
    f_sr = f_r + s_r[..., None] * (star(u_r, mr, vr, pr, s_r) - u_r)
    return jnp.where(
        (s_l >= 0.0)[..., None],
        f_l,
        jnp.where((s_star >= 0.0)[..., None], f_sl, jnp.where((s_r >= 0.0)[..., None], f_sr, f_r)),
    )


def _fixed_euler_draws(n=20000):
    """Contract section 4.2 draw set: numpy default_rng(0), rho and p log-uniform in [1e-2, 1e2], v in [-10, 10]."""
    rng = np.random.default_rng(0)

    def one():
        rho = 10.0 ** rng.uniform(-2.0, 2.0, n)
        v = rng.uniform(-10.0, 10.0, n)
        p = 10.0 ** rng.uniform(-2.0, 2.0, n)
        return np.stack([rho, v, p], axis=-1)

    wl, wr = one(), one()
    return EULER.from_primitive(jnp.asarray(wl)), EULER.from_primitive(jnp.asarray(wr))


def _flux_scale_batch(ul, ur):
    """Per-draw S_F (P03-C04 scale): max_c |f_L| + |f_R| + S (|u_L| + |u_R|), S the spectral radius."""
    ul, ur = np.asarray(ul).T, np.asarray(ur).T
    s = np.maximum(np.max(np.abs(_np_lam(ul)), axis=0), np.max(np.abs(_np_lam(ur)), axis=0))
    terms = np.abs(_np_flux(ul)) + np.abs(_np_flux(ur)) + s * (np.abs(ul) + np.abs(ur))
    return np.max(terms, axis=0)


def test_hllc_extension_matches_reference_formula():
    """HLLC on Euler1D after the Phase 04 transverse extension equals the main-branch formula (Toro 1994, ch. 10).

    20000 fixed draws, eager and under jax.jit; the worst draw (largest defect over its own S_F) is asserted at
    round-off with n_ops = 100. Euler1D is an AbstractGasDynamicsLaw, and HLLC rejects other laws naming it.
    """
    from cfdlab.fv.laws import AbstractGasDynamicsLaw

    assert isinstance(EULER, AbstractGasDynamicsLaw)
    ul, ur = _fixed_euler_draws()
    ref = np.asarray(_hllc_main_reference(EULER, ul, ur))
    scale = _flux_scale_batch(ul, ur)
    flux = HLLC()
    for mode, out in (
        ("eager", flux(EULER, ul, ur)),
        ("jit", jax.jit(lambda a, b: flux(EULER, a, b))(ul, ur)),
    ):
        defect = np.max(np.abs(np.asarray(out) - ref), axis=-1)
        i = int(np.argmax(defect / scale))
        assert_roundoff(float(defect[i]), scale=float(scale[i]), n_ops=100, dtype="float64", label=f"hllc ext {mode}")
    with pytest.raises(ValueError, match="AbstractGasDynamicsLaw"):
        flux(Burgers(), jnp.array([1.0]), jnp.array([0.5]))


# Phase 04 build step 3 (docs/design/phase-04.md section 4.2): HLLC and the Phase 03 fluxes on the sweep laws.
def _sweep_laws():
    from cfdlab.compressible.eos import IdealGas
    from cfdlab.compressible.laws import EulerSweep2D, EulerSweep3D

    eos = IdealGas(GAMMA, 1.0)
    return {2: EulerSweep2D(eos=eos), 3: EulerSweep3D(eos=eos)}


def _sweep_draws(d, n=20000, seed=0, zero_transverse=False):
    """Return fixed draws (numpy default_rng(seed)): rho, p log-uniform in [1e-2, 1e2], every v_d in [-10, 10].

    Returns conserved sweep states (rho, m_n, m_t..., E) as NumPy arrays of shape (n, D + 2), written in NumPy.
    """
    rng = np.random.default_rng(seed)

    def one():
        rho = 10.0 ** rng.uniform(-2.0, 2.0, n)
        v = rng.uniform(-10.0, 10.0, (n, d))
        p = 10.0 ** rng.uniform(-2.0, 2.0, n)
        if zero_transverse:
            v[:, 1:] = 0.0
        e = p / (GAMMA - 1.0) + 0.5 * rho * np.sum(v * v, axis=-1)
        return np.concatenate([rho[:, None], rho[:, None] * v, e[:, None]], axis=-1)

    return one(), one()


def _sweep_scale(law, ul, ur):
    """Per-draw S_F (P03-C04 scale): max_c |f_L| + |f_R| + S (|u_L| + |u_R|), S the spectral radius."""
    a, b = jnp.asarray(ul), jnp.asarray(ur)
    s = np.maximum(
        np.max(np.abs(np.asarray(law.eigenvalues(a))), -1), np.max(np.abs(np.asarray(law.eigenvalues(b))), -1)
    )
    fl, fr = np.abs(np.asarray(law.flux(a))), np.abs(np.asarray(law.flux(b)))
    return np.max(fl + fr + s[:, None] * (np.abs(ul) + np.abs(ur)), axis=-1)


@pytest.mark.parametrize("d", [2, 3])
def test_hllc_sweep_zero_transverse_equals_euler1d(d):
    """HLLC on EulerSweep2D/3D with zero transverse velocity equals HLLC on the Euler1D reduction bitwise (eager).

    Toro (2009) chapter 10, HLLC in multiple dimensions: the transverse velocity passes the contact unchanged,
    so zero transverse momentum gives zero transverse flux. 20000 fixed draws. Bitwise in eager mode (one XLA
    program per primitive, so equal operations on equal inputs round equally). Under jax.jit the sweep and the
    Euler1D programs are two different compiled programs, whose fusion rounds differently (contract risk R7,
    section 15 finding 11; measured 3.4 percent of entries differ in the last bits), so jit is asserted at
    round-off with the P03-C04 scale S_F, n_ops = 100; the transverse flux stays exactly zero under jit.
    """
    law = _sweep_laws()[d]
    ul, ur = _sweep_draws(d, zero_transverse=True)
    red = [0, 1, d + 1]
    a, b = jnp.asarray(ul), jnp.asarray(ur)
    ul1, ur1 = jnp.asarray(ul[:, red]), jnp.asarray(ur[:, red])
    flux = HLLC()
    out = np.asarray(flux(law, a, b))
    ref = np.asarray(flux(EULER, ul1, ur1))
    np.testing.assert_array_equal(out[:, red], ref, err_msg=f"D={d} eager")
    np.testing.assert_array_equal(out[:, 2:-1], 0.0, err_msg=f"D={d} eager transverse")
    jf = jax.jit(flux.__call__, static_argnums=0)
    out_j = np.asarray(jf(law, a, b))
    np.testing.assert_array_equal(out_j[:, 2:-1], 0.0, err_msg=f"D={d} jit transverse")
    defect = np.max(np.abs(out_j[:, red] - np.asarray(jf(EULER, ul1, ur1))), axis=-1)
    scale = _flux_scale_batch(ul1, ur1)
    i = int(np.argmax(defect / scale))
    assert_roundoff(float(defect[i]), scale=float(scale[i]), n_ops=100, dtype="float64", label=f"D={d} jit reduction")


@pytest.mark.parametrize("d", [2, 3])
def test_hllc_sweep_transverse_upwind(d):
    """HLLC transverse momentum flux = mass flux x upwind transverse velocity (v_t,L if F_rho > 0, else v_t,R).

    Toro (2009) chapter 10: U_*K carries v_t,K across the contact. n_ops = 100, worst of 20000 fixed draws per
    transverse component. Scale: the P03-C04 scale S_F of the transverse component, ``|f_L,t| + |f_R,t| + S (|u_L,t|
    + |u_R,t|)``, the summed magnitudes of the terms of ``f_K,t + s_K (U_*K,t - u_K,t)``. The contract scale
    ``|F_rho| (|v_t,L| + |v_t,R|)`` omits the cancellation inside that sum: measured on these draws it is exceeded by
    20 to 27 draws per component (worst 21.9 times its tolerance in 2D, 63.9 in 3D), while S_F leaves a worst ratio
    of 2.1e-3 (reported to the conductor as a contract defect of section 4.2).
    """
    law = _sweep_laws()[d]
    ul, ur = _sweep_draws(d, seed=1)
    out = np.asarray(HLLC()(law, jnp.asarray(ul), jnp.asarray(ur)))
    f_rho = out[:, 0]
    a, b = jnp.asarray(ul), jnp.asarray(ur)
    fl_t, fr_t = np.abs(np.asarray(law.flux(a))[:, 2:-1]), np.abs(np.asarray(law.flux(b))[:, 2:-1])
    s = np.maximum(
        np.max(np.abs(np.asarray(law.eigenvalues(a))), -1), np.max(np.abs(np.asarray(law.eigenvalues(b))), -1)
    )
    for k in range(1, d):
        vtl, vtr = ul[:, 1 + k] / ul[:, 0], ur[:, 1 + k] / ur[:, 0]
        expected = f_rho * np.where(f_rho > 0.0, vtl, vtr)
        defect = np.abs(out[:, 1 + k] - expected)
        scale = fl_t[:, k - 1] + fr_t[:, k - 1] + s * (np.abs(ul[:, 1 + k]) + np.abs(ur[:, 1 + k]))
        i = int(np.argmax(defect / scale))
        assert_roundoff(float(defect[i]), scale=float(scale[i]), n_ops=100, dtype="float64", label=f"D={d} t{k}")


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("name", IDS)
def test_sweep_consistency_and_mirror(name, d):
    """Every Phase 03 flux on the sweep laws: consistency F(u, u) = f(u) and mirror symmetry.

    Mirror: with M = diag(1, -1, 1..., 1) (normal momentum negated), F(M u_R, M u_L) = -M F(u_L, u_R) (Toro 2009,
    chapter 10). Scale S_F of P03-C04, n_ops = 100, worst of 20000 fixed draws.
    """
    law = _sweep_laws()[d]
    flux = FLUXES[name]
    ul, ur = _sweep_draws(d, seed=2)
    a, b = jnp.asarray(ul), jnp.asarray(ur)
    scale = _sweep_scale(law, ul, ul)
    cons = np.max(np.abs(np.asarray(flux(law, a, a)) - np.asarray(law.flux(a))), axis=-1)
    i = int(np.argmax(cons / scale))
    assert_roundoff(float(cons[i]), scale=float(scale[i]), n_ops=100, dtype="float64", label=f"{name} D={d} F(u,u)")
    mvec = np.ones(d + 2)
    mvec[1] = -1.0
    fwd = np.asarray(flux(law, a, b))
    mir = np.asarray(flux(law, jnp.asarray(ur * mvec), jnp.asarray(ul * mvec)))
    defect = np.max(np.abs(mir + mvec * fwd), axis=-1)
    scale = _sweep_scale(law, ul, ur)
    i = int(np.argmax(defect / scale))
    assert_roundoff(float(defect[i]), scale=float(scale[i]), n_ops=100, dtype="float64", label=f"{name} D={d} mirror")
