"""Unit tests of cfdlab.turbulence.rans.spalart_allmaras (contract docs/design/phase-10.md section 3.2).

Spalart-Allmaras one-equation closure, standard form without ``f_t2`` as written on the NASA TMR SA page
(Spalart and Allmaras 1992, doi:10.2514/6.1992-439), with the TMR ``S_tilde`` guard (``c_2 = 0.7``,
``c_3 = 0.9``). Hand values against an independent NumPy transcription of the TMR formulas, the log-layer
calibration ``r = 1``, the wall and ``nu~ = 0`` limits, the ``d^-2`` scaling behind ``homogeneous_rates = 0``,
the near-wall ``nu_t ~ nu~^4`` law, shapes and dtypes, jit, vmap, invalid input, gradients and retracing.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff
from cfdlab.turbulence.rans.base import AbstractRANSClosure
from cfdlab.turbulence.rans.spalart_allmaras import SACoefficients, SpalartAllmaras

pytestmark = pytest.mark.unit

# TMR SA page alt text (contract section 10): the auditor confirms these at step P.
TMR = {"c_b1": 0.1355, "sigma": 2.0 / 3.0, "c_b2": 0.622, "kappa": 0.41, "c_w2": 0.3, "c_w3": 2.0, "c_v1": 7.1}
C2, C3 = 0.7, 0.9
N_OPS = 80  # flops of one pointwise SA source evaluation (f_v1, f_v2, S~, r, g, f_w), generous upper count


def _ref_terms(nut, s, d, nu, k=TMR):
    """Independent NumPy transcription of the TMR standard SA terms (no f_t2), product form: (P, D, S~, r)."""
    nut, s, d = (np.asarray(a, float) for a in (nut, s, d))
    chi = nut / nu
    fv1 = chi**3 / (chi**3 + k["c_v1"] ** 3)
    fv2 = 1.0 - chi / (1.0 + chi * fv1)
    sbar = nut * fv2 / (k["kappa"] ** 2 * d**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        mod = s + s * (C2**2 * s + C3 * sbar) / ((C3 - 2.0 * C2) * s - sbar)
    st = np.where(sbar >= -C2 * s, s + sbar, mod)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(st > 0, np.minimum(nut / (st * k["kappa"] ** 2 * d**2), 10.0), 10.0)
    g = r + k["c_w2"] * (r**6 - r)
    fw = g * ((1.0 + k["c_w3"] ** 6) / (g**6 + k["c_w3"] ** 6)) ** (1.0 / 6.0)
    cw1 = k["c_b1"] / k["kappa"] ** 2 + (1.0 + k["c_b2"]) / k["sigma"]
    return k["c_b1"] * st * nut, cw1 * fw * (nut / d) ** 2, st, r


def _state(dtype=jnp.float64):
    """Return a channel-like sample, nu~ 0.3 nu to 40 nu, S_bar >= -c_2 S (normal branch) and r < 10 everywhere."""
    nu = 1.0 / 180.0
    d = np.array([1e-3, 5e-3, 2e-2, 0.1, 0.4, 0.9])
    nut = nu * np.array([0.3, 1.0, 3.0, 10.0, 25.0, 40.0])
    s = np.array([170.0, 400.0, 600.0, 20.0, 1.2, 0.3])
    return (jnp.asarray(nut[None], dtype), jnp.asarray(s**2, dtype), jnp.asarray(d, dtype), jnp.asarray(nu, dtype))


def _coeffs(dtype=jnp.float64):
    c = SpalartAllmaras().default_coefficients()
    return jax.tree.map(lambda a: a.astype(dtype), c)


class _Other(eqx.Module):
    c_b1: object = None


def test_final_closure_and_names():
    """Section 3.2: SpalartAllmaras implements AbstractRANSClosure with the single variable nu_tilde."""
    m = SpalartAllmaras()
    assert isinstance(m, AbstractRANSClosure)
    assert SpalartAllmaras.names == ("nu_tilde",)
    assert not SpalartAllmaras.__abstractmethods__


def test_default_coefficients_tmr_values():
    """TMR SA constants (section 10) and the derived c_w1 = c_b1 / kappa^2 + (1 + c_b2) / sigma."""
    c = SpalartAllmaras().default_coefficients()
    assert isinstance(c, SACoefficients)
    for name, val in TMR.items():
        got = getattr(c, name)
        assert got.shape == ()
        assert_roundoff(float(got) - val, scale=val, n_ops=1, dtype="float64", label=f"sa_coeff_{name}")
    cw1 = TMR["c_b1"] / TMR["kappa"] ** 2 + (1.0 + TMR["c_b2"]) / TMR["sigma"]
    assert_roundoff(float(c.c_w1) - cw1, scale=cw1, n_ops=6, dtype="float64", label="sa_cw1")


def _check_source(q, gsq, d, nu, label, n_ops=N_OPS):
    """Compare sources with the NumPy transcription; scale is the summed magnitude |P| + |D| of the cancelling terms."""
    got = SpalartAllmaras().sources(q, gsq, d, nu, _coeffs())
    p, dd, _, _ = _ref_terms(q[0], np.sqrt(np.asarray(gsq)), d, float(nu))
    assert got.shape == q.shape
    defect = float(np.max(np.abs(np.asarray(got[0]) - (p - dd))))
    assert_roundoff(defect, scale=float(np.max(np.abs(p) + np.abs(dd))), n_ops=n_ops, dtype="float64", label=label)


def test_sources_hand_values_normal_branch():
    """TMR SA source c_b1 S~ nu~ - c_w1 f_w (nu~ / d)^2 with S~ = S + nu~ f_v2 / (kappa^2 d^2) at six points."""
    q, gsq, d, nu = _state()
    _, _, _, r = _ref_terms(q[0], np.sqrt(np.asarray(gsq)), d, float(nu))
    assert bool(np.all(r < 10.0))
    _check_source(q, gsq, d, nu, "sa_source_normal")


def test_sources_modification_branch():
    """TMR S~ guard: for S_bar < -c_2 S, S~ = S + S (c_2^2 S + c_3 S_bar) / ((c_3 - 2 c_2) S - S_bar)."""
    nu = 1.0 / 180.0
    d = np.array([2e-2, 0.1])
    nut = nu * np.array([2.0, 10.0])
    s = np.array([30.0, 6.0])
    chi = nut / nu
    fv1 = chi**3 / (chi**3 + TMR["c_v1"] ** 3)
    sbar = nut * (1.0 - chi / (1.0 + chi * fv1)) / (TMR["kappa"] ** 2 * d**2)
    assert bool(np.all(sbar < -C2 * s))
    q, gsq = jnp.asarray(nut[None]), jnp.asarray(s**2)
    _check_source(q, gsq, jnp.asarray(d), jnp.asarray(nu), "sa_source_modified")


def test_sources_r_limiter_branch():
    """Limiter r = min(nu~ / (S~ kappa^2 d^2), 10): large nu~ at small shear takes r = 10, g = 10 + c_w2 (10^6 - 10)."""
    nu = 1.0 / 180.0
    d = np.array([0.5, 0.8])
    nut = nu * np.array([40.0, 60.0])
    s = np.array([0.05, 0.02])
    q, gsq = jnp.asarray(nut[None]), jnp.asarray(s**2)
    _, _, st, r = _ref_terms(nut, s, d, nu)
    raw = nut / (st * TMR["kappa"] ** 2 * d**2)
    assert bool(np.all(raw > 10.0))
    assert bool(np.all(r == 10.0))
    _check_source(q, gsq, jnp.asarray(d), jnp.asarray(nu), "sa_source_rlimit")


def test_log_layer_calibration():
    """Spalart and Allmaras 1992 calibration: at r = 1, f_w = 1 and P - D = -(1 + c_b2) nu~^2 / (sigma d^2)."""
    nu = 1.0 / 180.0
    d = np.array([0.05, 0.2, 0.6])
    nut = nu * np.array([5.0, 20.0, 50.0])
    chi = nut / nu
    fv1 = chi**3 / (chi**3 + TMR["c_v1"] ** 3)
    one_minus_fv2 = chi / (1.0 + chi * fv1)
    s = nut * one_minus_fv2 / (TMR["kappa"] ** 2 * d**2)  # so that S~ = nu~ / (kappa^2 d^2), r = 1
    got = SpalartAllmaras().sources(
        jnp.asarray(nut[None]), jnp.asarray(s**2), jnp.asarray(d), jnp.asarray(nu), _coeffs()
    )
    ref = -(1.0 + TMR["c_b2"]) / TMR["sigma"] * (nut / d) ** 2
    scale = float(np.max(TMR["c_b1"] * nut**2 / (TMR["kappa"] * d) ** 2 + np.abs(ref)))
    assert_roundoff(
        float(np.max(np.abs(np.asarray(got[0]) - ref))), scale=scale, n_ops=N_OPS, dtype="float64", label="sa_loglayer"
    )


def test_eddy_viscosity_hand_values():
    """nu_t = nu~ f_v1, f_v1 = chi^3 / (chi^3 + c_v1^3): chi = c_v1 gives nu~ / 2, chi = 2 c_v1 gives 8 nu~ / 9."""
    nu = jnp.asarray(1e-3)
    nut = jnp.asarray([[TMR["c_v1"] * 1e-3, 2.0 * TMR["c_v1"] * 1e-3]])
    zero = jnp.zeros((2,))
    got = SpalartAllmaras().eddy_viscosity(nut, zero, jnp.ones((2,)), nu, _coeffs())
    assert got.shape == (2,)
    ref = np.asarray(nut[0]) * np.array([0.5, 8.0 / 9.0])
    assert_array_roundoff(got, ref, n_ops=8, dtype="float64", label="sa_nut_hand")


def test_wall_and_laminar_limit_exact_zeros():
    """nu~ = 0 (wall value, laminar limit of section 7.1): nu_t, P - D and the cross term vanish exactly."""
    m, c = SpalartAllmaras(), _coeffs()
    q = jnp.zeros((1, 4))
    gsq = jnp.asarray([0.0, 1.0, 4e4, 9.0])
    d = jnp.asarray([1e-3, 1e-2, 0.5, 1.0])
    nu = jnp.asarray(1.0 / 180.0)
    assert bool(jnp.all(m.eddy_viscosity(q, gsq, d, nu, c) == 0.0))
    assert bool(jnp.all(m.sources(q, gsq, d, nu, c) == 0.0))
    assert bool(jnp.all(m.cross_terms(q, jnp.zeros_like(q), d, nu, c) == 0.0))
    ref = np.full((1, 4), float(nu) / float(c.sigma))
    assert_array_roundoff(m.diffusivities(q, d, nu, c), ref, n_ops=2, dtype="float64", label="sa_diff_wall")


def test_near_wall_nu_t_fourth_power():
    """Near the wall nu~ -> 0 and f_v1 ~ chi^3 / c_v1^3, so nu_t ~ nu~^4 (the law behind P10-C03, order 4)."""
    nu = 1.0 / 180.0
    nut = nu * np.array([1e-2, 5e-3, 2.5e-3, 1.25e-3])
    got = SpalartAllmaras().eddy_viscosity(
        jnp.asarray(nut[None]), jnp.zeros(4), jnp.ones(4), jnp.asarray(nu), _coeffs()
    )
    assert_convergence_order(
        nut.tolist(),
        np.asarray(got).tolist(),
        expected=4.0,
        reference_abs=float(np.max(got)),
        label="sa_nut_y4",
        n_ops_hint=8,
    )


def test_diffusivities_and_cross_terms_hand_values():
    """Diffusion (1 / sigma) div((nu + nu~) grad nu~) and cross term c_b2 |grad nu~|^2 / sigma at two points."""
    m, c = SpalartAllmaras(), _coeffs()
    nu = jnp.asarray(0.01)
    q = jnp.asarray([[0.02, 0.5]])
    dq = jnp.asarray([[3.0, -0.25]])
    d = jnp.asarray([0.1, 0.7])
    assert_array_roundoff(
        m.diffusivities(q, d, nu, c), np.array([0.03, 0.51]) * 1.5, n_ops=3, dtype="float64", label="sa_diff"
    )
    ref = TMR["c_b2"] * 1.5 * np.array([9.0, 0.0625])
    assert_array_roundoff(m.cross_terms(q, dq, d, nu, c), ref[None], n_ops=4, dtype="float64", label="sa_cross")


def test_homogeneous_rates_zero_and_inverse_square_wall_distance():
    """Without shear every SA source term scales as d^-2 (r = 1 / f_v2 is d-free), so d -> inf gives rates 0."""
    m, c = SpalartAllmaras(), _coeffs()
    nu = jnp.asarray(1.0 / 180.0)
    q = nu * jnp.asarray([[0.5, 40.0]])
    d = jnp.asarray([0.3, 0.8])
    s1 = m.sources(q, jnp.zeros(2), d, nu, c)
    s2 = m.sources(q, jnp.zeros(2), 2.0 * d, nu, c)
    assert_array_roundoff(4.0 * s2, s1, n_ops=N_OPS, dtype="float64", label="sa_d_inv_sq")
    rates = m.homogeneous_rates(jnp.asarray([0.3]), c)
    assert rates.shape == (1,)
    assert bool(jnp.all(rates == 0.0))


def test_shapes_dtypes_jit_vmap():
    """float32 stays float32 and float64 stays float64 for every method; jit equals eager; vmap equals the loop."""
    m = SpalartAllmaras()
    for dt in (jnp.float32, jnp.float64):
        q, gsq, d, nu = _state(dt)
        c = _coeffs(dt)
        outs = (
            m.eddy_viscosity(q, gsq, d, nu, c),
            m.sources(q, gsq, d, nu, c),
            m.diffusivities(q, d, nu, c),
            m.cross_terms(q, q, d, nu, c),
            m.homogeneous_rates(q[:, 0], c),
        )
        assert all(o.dtype == dt for o in outs)
        assert [o.shape for o in outs] == [(6,), (1, 6), (1, 6), (1, 6), (1,)]
    q, gsq, d, nu = _state()
    c = _coeffs()
    eager = m.sources(q, gsq, d, nu, c)
    jitted = eqx.filter_jit(m.sources)(q, gsq, d, nu, c)
    assert_array_roundoff(jitted, eager, n_ops=N_OPS, dtype="float64", label="sa_jit")
    qb = jnp.stack([q, 2.0 * q])
    vm = jax.vmap(lambda a: m.sources(a, gsq, d, nu, c))(qb)
    assert vm.shape == (2, 1, 6)
    for i in range(2):
        one = m.sources(qb[i], gsq, d, nu, c)
        assert_array_roundoff(vm[i], one, n_ops=N_OPS, dtype="float64", label="sa_vmap")
    pts = jax.vmap(m.eddy_viscosity, in_axes=(1, 0, 0, None, None))(q, gsq, d, nu, c)
    assert_array_roundoff(pts, m.eddy_viscosity(q, gsq, d, nu, c), n_ops=8, dtype="float64", label="sa_vmap_pts")


@pytest.mark.parametrize(
    ("method", "match"),
    [
        (lambda m, c: m.sources(jnp.ones((2, 3)), jnp.ones(3), jnp.ones(3), jnp.asarray(1e-3), c), "q"),
        (lambda m, c: m.eddy_viscosity(jnp.ones((2, 3)), jnp.ones(3), jnp.ones(3), jnp.asarray(1e-3), c), "q"),
        (lambda m, c: m.diffusivities(jnp.ones((2, 3)), jnp.ones(3), jnp.asarray(1e-3), c), "q"),
        (lambda m, c: m.cross_terms(jnp.ones((2, 3)), jnp.ones((2, 3)), jnp.ones(3), jnp.asarray(1e-3), c), "q"),
        (lambda m, c: m.sources(jnp.ones((1, 3)), jnp.ones(3), jnp.ones(3), jnp.asarray(1e-3), _Other()), "c"),
        (lambda m, c: m.homogeneous_rates(jnp.ones((2,)), c), "q"),
    ],
    ids=[
        "sources_nvar",
        "eddy_viscosity_nvar",
        "diffusivities_nvar",
        "cross_terms_nvar",
        "homogeneous_nvar",
        "coefficients_type",
    ],
)
def test_invalid_config_raises(method, match):
    """ValueError rules: the leading axis of q must have length len(names) = 1; c must be SACoefficients."""
    with pytest.raises(ValueError, match=match):
        method(SpalartAllmaras(), _coeffs())


def test_check_grads():
    """Every method is differentiable away from the r = 10 tie and the guard switch: check_grads order 1, float64.

    ``nu~`` and ``d`` enter through their logarithms so the finite-difference step of check_grads is relative
    (``nu~`` is 1e-3 and ``d`` 1e-3 at the first point; an absolute step there leaves the linear range).
    """
    m = SpalartAllmaras()
    q, gsq, d, nu = _state()
    lq, ld = jnp.log(q), jnp.log(d)
    c = _coeffs()
    ex = jnp.exp
    modes = ["fwd", "rev"]
    check_grads(jax.jit(lambda a, b, e, k: m.sources(ex(a), b, ex(e), nu, k)), (lq, gsq, ld, c), order=1, modes=modes)
    check_grads(jax.jit(lambda a, k: m.eddy_viscosity(ex(a), gsq, d, nu, k)), (lq, c), order=1, modes=modes)
    check_grads(jax.jit(lambda a, k: m.diffusivities(ex(a), d, nu, k)), (lq, c), order=1, modes=modes)
    check_grads(jax.jit(lambda a, b, k: m.cross_terms(ex(a), b, d, nu, k)), (lq, q, c), order=1, modes=modes)
    nu0 = 1.0 / 180.0
    qm = jnp.log(jnp.asarray([[2.0 * nu0, 10.0 * nu0]]))
    gm, dm = jnp.asarray([900.0, 36.0]), jnp.asarray([2e-2, 0.1])
    check_grads(jax.jit(lambda a, b: m.sources(ex(a), b, dm, jnp.asarray(nu0), c)), (qm, gm), order=1, modes=modes)


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    m = SpalartAllmaras()
    q, gsq, d, nu = _state()
    c = _coeffs()

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(a):
        return m.sources(a, gsq, d, nu, c)

    for k in range(3):
        run(q * (1.0 + 0.1 * k))
