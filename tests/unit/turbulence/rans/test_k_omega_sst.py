"""Unit tests of cfdlab.turbulence.rans.k_omega_sst (contract docs/design/phase-10.md section 3.2, amendments 2, 3).

Laws checked: the Menter 1994 SST closure (doi:10.2514/3.12149) as printed on the NASA TMR SST page, against an
independent NumPy transcription of the same formulas: eddy viscosity with the stress limiter, blending functions
``F1`` (with the full ``CD_kw`` term) and ``F2``, production minus destruction, the multiplicative diffusivity
``nu + sigma nu_t``, the cross diffusion term, homogeneous decay rates, and the margins of the model-defining
``min`` / ``max`` operations at a sample state (contract section 6).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff
from cfdlab.turbulence.rans.base import AbstractRANSClosure
from cfdlab.turbulence.rans.k_omega_sst import KOmegaSST, SSTCoefficients

pytestmark = pytest.mark.unit

BLENDS = ("wall", "inner", "outer")
TMR = {
    "sigma_k1": 0.85,
    "sigma_w1": 0.5,
    "beta_1": 0.075,
    "sigma_k2": 1.0,
    "sigma_w2": 0.856,
    "beta_2": 0.0828,
    "beta_star": 0.09,
    "kappa": 0.41,
    "a_1": 0.31,
}
NU = 1.0 / 180.0
D = np.array([0.002, 0.02, 0.2, 0.8])


def _k(y):
    return 0.5 * (1.0 - jnp.exp(-y / 0.05)) ** 2 + 0.01


def _w(y):
    return jnp.sqrt(_k(y)) / (jnp.sqrt(TMR["beta_star"]) * TMR["kappa"] * y) + 6.0 * NU / (TMR["beta_1"] * y**2)


def sample_state():
    """Log-law-like channel state at ``Re_tau = 180``: ``k``, ``omega`` with exact wall-normal derivatives."""
    y = jnp.asarray(D)
    q = jnp.stack([_k(y), _w(y)])
    dq = jnp.stack([jax.vmap(jax.grad(_k))(y), jax.vmap(jax.grad(_w))(y)])
    g = ((1.0 - y) / (NU + TMR["kappa"] * y)) ** 2
    return q, dq, g, y, jnp.asarray(NU)


def ref_terms(q, dq, g, d, nu, blend):
    """Independent NumPy transcription of Menter 1994 / TMR SST; returns every intermediate of interest."""
    c = TMR
    k, w = np.asarray(q, float)
    dk, dw = np.asarray(dq, float)
    g, d, nu = np.asarray(g, float), np.asarray(d, float), float(nu)
    s = np.sqrt(g)
    cd_raw = 2.0 * c["sigma_w2"] * dk * dw / w
    cd = np.maximum(cd_raw, 1e-20)
    a_sqrt, a_visc = np.sqrt(k) / (c["beta_star"] * w * d), 500.0 * nu / (d**2 * w)
    a_max = np.maximum(a_sqrt, a_visc)
    a_cd = 4.0 * c["sigma_w2"] * k / (cd * d**2)
    f1w = np.tanh(np.minimum(a_max, a_cd) ** 4)
    b_sqrt = 2.0 * np.sqrt(k) / (c["beta_star"] * w * d)
    f2 = np.tanh(np.maximum(b_sqrt, a_visc) ** 2)
    f1 = {"wall": f1w, "inner": np.ones_like(k), "outer": np.zeros_like(k)}[blend]
    lim = np.maximum(c["a_1"] * w, s * f2)
    nu_t = c["a_1"] * k / lim
    g1 = c["beta_1"] / c["beta_star"] - c["sigma_w1"] * c["kappa"] ** 2 / np.sqrt(c["beta_star"])
    g2 = c["beta_2"] / c["beta_star"] - c["sigma_w2"] * c["kappa"] ** 2 / np.sqrt(c["beta_star"])

    def mix(a, b):
        return f1 * a + (1.0 - f1) * b

    src = np.stack([nu_t * g - c["beta_star"] * k * w, mix(g1, g2) * g - mix(c["beta_1"], c["beta_2"]) * w**2])
    dif = np.stack([nu + mix(c["sigma_k1"], c["sigma_k2"]) * nu_t, nu + mix(c["sigma_w1"], c["sigma_w2"]) * nu_t])
    cross = np.stack([np.zeros_like(k), 2.0 * (1.0 - f1) * c["sigma_w2"] * dk * dw / w])
    pairs = {
        "cd_floor": (cd_raw, np.full_like(k, 1e-20)),
        "arg1_max": (a_sqrt, a_visc),
        "arg1_min": (a_max, a_cd),
        "arg2_max": (b_sqrt, a_visc),
        "limiter": (c["a_1"] * w, s * f2),
    }
    return {"f1": f1, "f2": f2, "nu_t": nu_t, "src": src, "dif": dif, "cross": cross, "pairs": pairs}


def _all(m, q, dq, g, d, nu, c):
    return (
        m.eddy_viscosity(q, g, d, nu, c),
        m.sources(q, g, d, nu, c, dq=dq),
        m.diffusivities(q, d, nu, c, dq=dq, grad_u_sq=g),
        m.cross_terms(q, dq, d, nu, c),
        *m.blending(q, dq, d, nu, c),
    )


N_OPS = 64  # longest chain: blending, limiter, nu_t, blended coefficient, product and sum


def test_final_closure_and_names():
    """Abstract/final rule: KOmegaSST implements AbstractRANSClosure; variables (k, omega) as in Menter 1994."""
    assert issubclass(KOmegaSST, AbstractRANSClosure)
    assert KOmegaSST.names == ("k", "omega")
    assert KOmegaSST().blend == "wall"
    assert KOmegaSST("outer").blend == "outer"


def test_default_coefficients_are_tmr_values():
    """TMR SST constants (Menter 1994) and gamma_i = beta_i / beta_star - sigma_wi kappa^2 / sqrt(beta_star)."""
    c = KOmegaSST().default_coefficients()
    assert isinstance(c, SSTCoefficients)
    for name, value in TMR.items():
        assert np.array_equal(np.asarray(getattr(c, name)), np.asarray(value)), name
    g1 = 0.075 / 0.09 - 0.5 * 0.41**2 / np.sqrt(0.09)
    g2 = 0.0828 / 0.09 - 0.856 * 0.41**2 / np.sqrt(0.09)
    assert_roundoff(float(c.gamma_1()) - g1, scale=g1, n_ops=6, dtype="float64", label="sst_gamma_1")
    assert_roundoff(float(c.gamma_2()) - g2, scale=g2, n_ops=6, dtype="float64", label="sst_gamma_2")


@pytest.mark.parametrize("blend", BLENDS)
def test_terms_match_reference(blend):
    """Menter 1994 SST terms at the sample state equal the independent NumPy transcription to round-off."""
    m = KOmegaSST(blend)
    c = m.default_coefficients()
    q, dq, g, d, nu = sample_state()
    ref = ref_terms(q, dq, g, d, nu, blend)
    nu_t, src, dif, cross, f1, f2 = _all(m, q, dq, g, d, nu, c)
    for name, got in (("nu_t", nu_t), ("src", src), ("dif", dif), ("f1", f1), ("f2", f2)):
        assert got.dtype == jnp.float64
        assert_array_roundoff(got, ref[name], n_ops=N_OPS, dtype="float64", label=f"sst_{blend}_{name}")
    # Cross term: 1 - F1 cancels near the wall (F1 -> 1), so the scale is the unblended 2 sigma_w2 dk dw / omega.
    unblended = np.abs(2.0 * TMR["sigma_w2"] * np.asarray(dq[0] * dq[1] / q[1]))
    defect = float(np.max(np.abs(np.asarray(cross) - ref["cross"])))
    assert_roundoff(defect, scale=float(np.max(unblended)), n_ops=N_OPS, dtype="float64", label=f"sst_{blend}_cross")


def test_inner_outer_fix_f1():
    """Section 3.2: "inner" fixes F1 = 1 and "outer" F1 = 0 exactly; F2 is computed from the wall distance in both."""
    q, dq, _, d, nu = sample_state()
    c = KOmegaSST().default_coefficients()
    f1_in, f2_in = KOmegaSST("inner").blending(q, dq, d, nu, c)
    f1_out, f2_out = KOmegaSST("outer").blending(q, dq, d, nu, c)
    _, f2_wall = KOmegaSST("wall").blending(q, dq, d, nu, c)
    assert np.array_equal(np.asarray(f1_in), np.ones(4))
    assert np.array_equal(np.asarray(f1_out), np.zeros(4))
    assert np.array_equal(np.asarray(f2_in), np.asarray(f2_wall))
    assert np.array_equal(np.asarray(f2_out), np.asarray(f2_wall))
    assert np.array_equal(np.asarray(KOmegaSST("inner").cross_terms(q, dq, d, nu, c)), np.zeros((2, 4)))


def test_wall_blend_hand_value_cd_branch():
    """F1 = tanh(arg1^4) where the CD_kw term binds: k = 0.04, omega = 10, dk = 1, domega = 50, d = 0.5, nu = 0.01.

    CD_kw = 2 * 0.856 * 1 * 50 / 10 = 8.56; terms: sqrt(k)/(0.09 omega d) = 0.4444, 500 nu/(d^2 omega) = 2,
    4 * 0.856 * k / (CD_kw d^2) = 0.064, so arg1 = 0.064 and F1 = tanh(0.064^4).
    """
    m = KOmegaSST()
    c = m.default_coefficients()
    q, dq = jnp.asarray([[0.04], [10.0]]), jnp.asarray([[1.0], [50.0]])
    f1, f2 = m.blending(q, dq, jnp.asarray([0.5]), jnp.asarray(0.01), c)
    arg1 = 4.0 * 0.856 * 0.04 / (8.56 * 0.25)
    assert_roundoff(float(f1[0]) - np.tanh(arg1**4), scale=np.tanh(arg1**4), n_ops=16, dtype="float64", label="sst_f1")
    assert_roundoff(float(f2[0]) - np.tanh(4.0), scale=np.tanh(4.0), n_ops=16, dtype="float64", label="sst_f2")


def test_eddy_viscosity_without_shear_is_k_over_omega():
    """With S = 0 the limiter picks a_1 omega, so nu_t = a_1 k / (a_1 omega) = k / omega (Menter 1994)."""
    m = KOmegaSST()
    q, _, _, d, nu = sample_state()
    nu_t = m.eddy_viscosity(q, jnp.zeros(4), d, nu, m.default_coefficients())
    assert_array_roundoff(nu_t, np.asarray(q[0] / q[1]), n_ops=4, dtype="float64", label="sst_nut_noshear")


def test_homogeneous_rates_hand_values():
    """Decay rates (-beta_star k omega, -beta omega^2) at (k, omega) = (2, 3): beta_1 inner, beta_2 outer and wall."""
    q = jnp.asarray([2.0, 3.0])
    c = KOmegaSST().default_coefficients()
    for blend, beta in (("inner", 0.075), ("outer", 0.0828), ("wall", 0.0828)):
        r = KOmegaSST(blend).homogeneous_rates(q, c)
        want = np.array([-0.09 * 6.0, -beta * 9.0])
        assert_array_roundoff(r, want, n_ops=4, dtype="float64", label=f"sst_hom_{blend}")


def test_wall_blend_at_infinite_distance_is_outer_decay():
    """Decay limit: d = inf gives F1 = F2 = 0 exactly, so the wall sources reduce to the homogeneous rates."""
    m = KOmegaSST()
    c = m.default_coefficients()
    q, dq, d = jnp.asarray([[2.0], [3.0]]), jnp.zeros((2, 1)), jnp.asarray([jnp.inf])
    f1, f2 = m.blending(q, dq, d, jnp.asarray(NU), c)
    assert np.array_equal(np.asarray(f1), np.zeros(1))
    assert np.array_equal(np.asarray(f2), np.zeros(1))
    src = m.sources(q, jnp.zeros(1), d, jnp.asarray(NU), c, dq=dq)
    assert np.array_equal(np.asarray(src[:, 0]), np.asarray(m.homogeneous_rates(q[:, 0], c)))


@pytest.mark.parametrize("pair", ["cd_floor", "arg1_max", "arg1_min", "arg2_max", "limiter"])
def test_min_max_margins_at_sample_state(pair):
    """Contract section 6: no claimed derivative sits on a tie of the SST min / max operations at the sample state.

    Margin = |a - b| / (|a| + |b|) of the two operands of each min / max (CD_kw floor, the arg1 max and min, the arg2
    max and the stress limiter max(a_1 omega, S F2)), computed by the NumPy transcription and printed for the record.
    """
    q, dq, g, d, nu = sample_state()
    a, b = ref_terms(q, dq, g, d, nu, "wall")["pairs"][pair]
    margin = np.abs(a - b) / (np.abs(a) + np.abs(b))
    print(f"sst margin {pair}: {np.array2string(margin, precision=3)}")
    assert_positive(margin, scale=1.0, label=f"sst_margin_{pair}")


@pytest.mark.parametrize("rule", ["blend"])
def test_invalid_config_raises(rule):
    """Section 2.1 ValueError policy: the blend mode must be one of "wall", "inner", "outer"."""
    with pytest.raises(ValueError, match=rule):
        KOmegaSST("bogus")


def test_wall_requires_dq_and_diffusivities_require_grad_u_sq():
    """Amendments 2 and 3: "wall" sources / diffusivities need dq; diffusivities need grad_u_sq in every blend."""
    q, dq, g, d, nu = sample_state()
    c = KOmegaSST().default_coefficients()
    with pytest.raises(ValueError, match="dq"):
        KOmegaSST("wall").sources(q, g, d, nu, c)
    with pytest.raises(ValueError, match="dq"):
        KOmegaSST("wall").diffusivities(q, d, nu, c, grad_u_sq=g)
    for blend in BLENDS:
        with pytest.raises(ValueError, match="grad_u_sq"):
            KOmegaSST(blend).diffusivities(q, d, nu, c, dq=dq)
    src_outer = KOmegaSST("outer").sources(q, g, d, nu, c)
    assert np.array_equal(np.asarray(src_outer), np.asarray(KOmegaSST("outer").sources(q, g, d, nu, c, dq=dq)))


def test_int_config_accepted():
    """Section 2.1 int rule: integer-valued constants (sigma_k2 = 1) are coerced to float scalars."""
    base = KOmegaSST().default_coefficients()
    ci = eqx.tree_at(lambda c: c.sigma_k2, base, replace=jnp.asarray(1.0))
    cint = SSTCoefficients(**{**{n: getattr(base, n) for n in TMR}, "sigma_k2": 1})
    assert jnp.issubdtype(cint.sigma_k2.dtype, jnp.floating)
    q, _, g, d, nu = sample_state()
    m = KOmegaSST("outer")
    a = m.diffusivities(q, d, nu, cint, grad_u_sq=g)
    b = m.diffusivities(q, d, nu, ci, grad_u_sq=g)
    assert np.array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("blend", BLENDS)
def test_vmap_and_jit_agree_with_eager(blend):
    """Pointwise closure: vmap over a batch of states and jit both reproduce the eager terms bitwise or at round-off."""
    m = KOmegaSST(blend)
    c = m.default_coefficients()
    q, dq, g, d, nu = sample_state()
    eager = _all(m, q, dq, g, d, nu, c)
    jitted = eqx.filter_jit(_all)(m, q, dq, g, d, nu, c)
    qb, dqb, gb, db = (jnp.stack([x, 2.0 * x]) for x in (q, dq, g, d))
    batched = jax.vmap(lambda a, b, e, f: _all(m, a, b, e, f, nu, c))(qb, dqb, gb, db)
    for e, j, b in zip(eager, jitted, batched, strict=True):
        assert j.shape == e.shape
        assert b.shape == (2, *e.shape)
        assert_array_roundoff(j, e, n_ops=N_OPS, dtype="float64", label=f"sst_jit_{blend}")
        assert_array_roundoff(b[0], e, n_ops=N_OPS, dtype="float64", label=f"sst_vmap_{blend}")


@pytest.mark.parametrize("blend", BLENDS)
def test_float32_stays_float32(blend):
    """Dtype-generic code: float32 state and coefficients give float32 terms and homogeneous rates."""
    m = KOmegaSST(blend)
    c32 = jax.tree.map(lambda x: x.astype(jnp.float32), m.default_coefficients())
    args = [x.astype(jnp.float32) for x in sample_state()]
    q, dq, g, d, nu = args
    for out in (*_all(m, q, dq, g, d, nu, c32), m.homogeneous_rates(q[:, 0], c32)):
        assert out.dtype == jnp.float32


# why: test_check_grads[wall] measured 14.7 s on the loaded laptop (over the 10 s rule), so it is marked slow
@pytest.mark.parametrize("blend", [pytest.param("wall", marks=pytest.mark.slow), "inner", "outer"])
def test_check_grads(blend):
    """Differentiability away from the min / max ties (margins above): check_grads order 1 in q, dq and coefficients."""
    m = KOmegaSST(blend)
    q, dq, g, d, nu = sample_state()
    c = m.default_coefficients()

    def f(q_, dq_, c_):  # check_grads feeds NumPy arrays; the jaxtyping hook needs jax arrays
        return _all(m, jnp.asarray(q_), jnp.asarray(dq_), g, d, nu, jax.tree.map(jnp.asarray, c_))

    def h(q_, c_):
        return m.homogeneous_rates(jnp.asarray(q_), jax.tree.map(jnp.asarray, c_))

    check_grads(f, (q, dq, c), order=1, modes=("fwd", "rev"))
    check_grads(h, (q[:, 1], c), order=1, modes=("fwd", "rev"))


def test_no_retracing():
    """Repeated jit calls with the same shapes compile once (eqx.debug.assert_max_traces)."""
    m = KOmegaSST()
    c = m.default_coefficients()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(q, dq, g, d, nu, c):
        return _all(m, q, dq, g, d, nu, c)

    q, dq, g, d, nu = sample_state()
    for scale in (1.0, 2.0, 3.0):
        f(scale * q, dq, g, d, nu, c)
