"""Unit tests of cfdlab.turbulence.rans.decay (contract docs/design/phase-10.md section 3.3).

Homogeneous isotropic decay ``ds/dt = closure.homogeneous_rates(s, c)`` (``d = inf``, ``grad u = 0``):
k-epsilon ``(-eps, -C_e2 eps^2 / k)`` (Launder and Spalding 1974), k-omega ``(-beta* k omega, -beta omega^2)``
(Menter 1994 SST with ``beta = beta_1`` inner or ``beta_2`` outer; Wilcox 2008 with ``beta = beta_0``). The decay
exponent of ``k = k0 (1 + t / t0)^(-n)`` is ``n = 1 / (C_e2 - 1)`` or ``n = beta* / beta``. Hand values use the
published constants (k-epsilon ``C_e2 = 1.92``; SST ``beta_1 = 0.075``, ``beta_2 = 0.0828``, ``beta* = 0.09``;
Wilcox 2006 ``beta_0 = 0.0708``). The models carry no static float configuration (the only field is the
closure), so the int-config checklist item reduces to the field-set check.
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractModel
from cfdlab.testing.invariants import PositivityModel
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.turbulence.rans.decay import (
    AbstractHomogeneousDecay,
    KEpsilonDecay,
    KOmega2006Decay,
    SSTDecay,
    make_decay,
)
from cfdlab.turbulence.rans.k_epsilon import KEpsilon
from cfdlab.turbulence.rans.k_omega import KOmega2006
from cfdlab.turbulence.rans.k_omega_sst import KOmegaSST

pytestmark = pytest.mark.unit

RK4_REAL_BOUND = 2.78  # RK4 real-axis stability interval [-2.785, 0] (Hairer and Wanner), as in the module
MODELS = {
    "keps": KEpsilonDecay(),
    "sst": SSTDecay(),
    "sst_inner": SSTDecay(KOmegaSST("inner")),
    "komega2006": KOmega2006Decay(),
}
IDS = list(MODELS)
S23 = (2.0, 3.0)
# rates at (k, q2) = (2, 3): k-eps (-3, -1.92 * 9 / 2); k-omega (-0.09 * 6, -beta * 9)
RATES_23 = {
    "keps": (-3.0, -1.92 * 9.0 / 2.0),
    "sst": (-0.54, -0.0828 * 9.0),
    "sst_inner": (-0.54, -0.075 * 9.0),
    "komega2006": (-0.54, -0.0708 * 9.0),
}
EXPONENTS = {"keps": 1.0 / 0.92, "sst": 0.09 / 0.0828, "sst_inner": 0.09 / 0.075, "komega2006": 0.09 / 0.0708}


def _params(model, dtype=jnp.float64):
    c = jax.tree.map(lambda a: jnp.asarray(a, dtype), model.closure.default_coefficients())
    return {"coeffs": c}


def _s(a, b, dtype=jnp.float64):
    return jnp.asarray([a, b], dtype=dtype)


def test_classes_are_final_models():
    """Section 3.3: the three final classes implement AbstractHomogeneousDecay (an AbstractModel)."""
    assert issubclass(AbstractHomogeneousDecay, AbstractModel)
    assert AbstractHomogeneousDecay.__abstractmethods__
    for cls in (KEpsilonDecay, SSTDecay, KOmega2006Decay):
        assert issubclass(cls, AbstractHomogeneousDecay)
        assert not cls.__abstractmethods__
    assert isinstance(KEpsilonDecay().closure, KEpsilon)
    assert isinstance(KOmega2006Decay().closure, KOmega2006)


def test_sst_default_blend_is_outer():
    """Section 3.3: the SST decay row uses KOmegaSST("outer") (d = inf gives F1 = 0)."""
    assert SSTDecay().closure.blend == "outer"
    assert SSTDecay(KOmegaSST("inner")).closure.blend == "inner"


def test_field_set_is_closure_only():
    """Checklist item 4 / int config: no static float configuration exists, the only field is the closure."""
    for cls in (KEpsilonDecay, SSTDecay, KOmega2006Decay):
        assert [f.name for f in dataclasses.fields(cls)] == ["closure"]


@pytest.mark.parametrize("name", IDS)
def test_explicit_rhs_hand_values(name):
    """Homogeneous decay equations (section 3.2) at (2, 3) with the published constants."""
    m = MODELS[name]
    got = m.explicit_rhs(_s(*S23), 0.0, _params(m))
    assert_array_roundoff(got, np.asarray(RATES_23[name]), n_ops=4, dtype="float64", label=f"{name}:rhs")


@pytest.mark.parametrize("name", IDS)
def test_explicit_rhs_is_closure_rate(name):
    """Section 3.3: explicit_rhs is closure.homogeneous_rates(s, params["coeffs"]) exactly (same expression)."""
    m = MODELS[name]
    p = _params(m)
    s = _s(0.7, 1.3)
    assert np.array_equal(
        np.asarray(m.explicit_rhs(s, 0.0, p)), np.asarray(m.closure.homogeneous_rates(s, p["coeffs"]))
    )


@pytest.mark.parametrize("name", IDS)
def test_implicit_rhs_zero_and_conserved_totals_empty(name):
    """Fully explicit model: implicit_rhs is zeros of the state's shape; no conservation claim (empty totals)."""
    m = MODELS[name]
    s = _s(*S23)
    imp = m.implicit_rhs(s, 0.0, _params(m))
    assert imp.shape == (2,)
    assert imp.dtype == s.dtype
    assert np.array_equal(np.asarray(imp), np.zeros(2))
    tot = m.conserved_totals(s)
    assert tot.shape == (0,)
    assert tot.dtype == s.dtype


@pytest.mark.parametrize("name", IDS)
def test_positive_parts_are_the_state(name):
    """PositivityModel (section 3.3): the positive parts are (k, eps) or (k, omega), trailing axis npos = 2."""
    m = MODELS[name]
    assert isinstance(m, PositivityModel)
    s = _s(0.25, 4.0)
    assert np.array_equal(np.asarray(m.positive_parts(s)), np.asarray(s))


@pytest.mark.parametrize("name", IDS)
def test_exact_exponent_hand_values(name):
    """Decay exponents n = 1 / (C_e2 - 1) and n = beta* / beta (section 3.3) at the published constants."""
    m = MODELS[name]
    n = EXPONENTS[name]
    got = float(m.exact_exponent(_params(m)["coeffs"]))
    assert_roundoff(got - n, scale=n, n_ops=4, dtype="float64", label=f"{name}:exponent")


@pytest.mark.parametrize("name", IDS)
def test_exact_exponent_check_grads(name):
    """Exponent is smooth in the coefficients: check_grads order 1 (forward and reverse) in float64."""
    m = MODELS[name]
    c = _params(m)["coeffs"]
    flat, unravel = ravel_pytree(c)  # flat jax vector: check_grads tangents are NumPy, rejected by the field types
    check_grads(lambda v: m.exact_exponent(unravel(jnp.asarray(v))), (flat,), order=1, modes=("fwd", "rev"))


def test_exact_exponent_derivative_keps():
    """Derived: d/dC_e2 [1 / (C_e2 - 1)] = -1 / (C_e2 - 1)^2 = -1 / 0.92^2."""
    m = MODELS["keps"]
    g = jax.grad(m.exact_exponent)(_params(m)["coeffs"])
    want = -1.0 / 0.92**2
    assert_roundoff(float(g.C_e2) - want, scale=abs(want), n_ops=4, dtype="float64", label="keps:dn_dCe2")


def _jac_inf_norm_hand(name, k, q2):
    """Row-sum norm of the rate Jacobian by hand.

    k-eps ``[[0, -1], [C r^2, -2 C r]]``, k-omega ``[[-b* w, -b* k], [0, -2 b w]]``.
    """
    if name == "keps":
        r = q2 / k
        return max(1.0, 1.92 * r**2 + 2.0 * 1.92 * r)
    beta = {"sst": 0.0828, "sst_inner": 0.075, "komega2006": 0.0708}[name]
    return max(0.09 * q2 + 0.09 * k, 2.0 * beta * q2)


@pytest.mark.parametrize("name", IDS)
def test_max_stable_dt_hand_values(name):
    """RK4 real-axis bound 2.78 / ||J||_inf (spectral radius <= any induced norm) at the smoke states."""
    m = MODELS[name]
    k, q2 = (1.0, 1.0) if name == "keps" else (1.0, 1.0 / 0.09)
    got = float(m.max_stable_dt(_s(k, q2), _params(m)))
    want = RK4_REAL_BOUND / _jac_inf_norm_hand(name, k, q2)
    assert_roundoff(got - want, scale=want, n_ops=16, dtype="float64", label=f"{name}:max_dt")
    assert got > 0.1  # the smoke dt (amendment 12) is inside the bound at state0


@pytest.mark.parametrize("name", IDS)
def test_ops_per_step(name):
    """Section 3.3: ops_per_step = 4 * 8 (RK4 stages times flops per rate evaluation)."""
    assert MODELS[name].ops_per_step() == 32


# measured on the loaded laptop: vmap[keps] 10.15 s (over the 10 s rule), the other ids under 1 s
@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.slow) if n == "keps" else n for n in IDS])
def test_vmap_batches_states(name):
    """Shape contract under vmap: a batch of 3 states gives 3 rates, each equal to the unbatched rate."""
    m = MODELS[name]
    p = _params(m)
    sb = jnp.asarray([[1.0, 2.0], [2.0, 3.0], [0.5, 0.25]])
    got = jax.vmap(lambda s: m.explicit_rhs(s, 0.0, p))(sb)
    assert got.shape == (3, 2)
    want = np.stack([np.asarray(m.explicit_rhs(s, 0.0, p)) for s in sb])
    assert_array_roundoff(got, want, n_ops=4, dtype="float64", label=f"{name}:vmap")
    dts = jax.vmap(lambda s: m.max_stable_dt(s, p))(sb)
    assert dts.shape == (3,)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", IDS)
def test_jit_equals_eager_and_dtype_kept(name, dtype):
    """JIT and eager agree; float32 stays float32 and float64 stays float64 (coefficients cast to the state)."""
    m = MODELS[name]
    p = _params(m, jnp.float64)  # float64 coefficients must not promote a float32 state
    s = _s(*S23, dtype=dtype)
    eager = m.explicit_rhs(s, 0.0, p)
    jitted = eqx.filter_jit(m.explicit_rhs)(s, 0.0, p)
    assert eager.dtype == jitted.dtype == dtype
    assert_array_roundoff(jitted, np.asarray(eager), n_ops=4, dtype=jnp.dtype(dtype).name, label=f"{name}:jit")
    assert m.max_stable_dt(s, p).dtype == dtype
    assert m.implicit_rhs(s, 0.0, p).dtype == dtype


@pytest.mark.slow  # measured on the loaded laptop: 43.2 s (keps), 6.8 s (komega2006)
@pytest.mark.parametrize("name", IDS)
def test_explicit_rhs_check_grads(name):
    """Rates are smooth for k, q2 > 0: check_grads order 2 in the state and order 1 in the coefficients."""
    m = MODELS[name]
    p = _params(m)
    check_grads(lambda s: m.explicit_rhs(jnp.asarray(s), 0.0, p), (_s(0.8, 1.7),), order=2, modes=("fwd", "rev"))
    flat, unravel = ravel_pytree(p["coeffs"])
    check_grads(
        lambda v: m.explicit_rhs(_s(0.8, 1.7), 0.0, {"coeffs": unravel(jnp.asarray(v))}),
        (flat,),
        order=1,
        modes=("fwd", "rev"),
    )


@pytest.mark.parametrize("name", IDS)
def test_no_retracing(name):
    """Repeated jitted calls with the same shapes compile once (eqx.debug.assert_max_traces)."""
    m = MODELS[name]
    p = _params(m)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(s, p):
        return m.explicit_rhs(s, 0.0, p), m.max_stable_dt(s, p)

    for v in (1.0, 2.0, 3.0):
        f(_s(v, 2.0 * v), p)


@pytest.mark.parametrize(("kind", "cls"), [("keps", KEpsilonDecay), ("sst", SSTDecay), ("komega2006", KOmega2006Decay)])
def test_make_decay_builds_row_class(kind, cls):
    """Section 4 factory make_decay(kind): builds the row's final class (SST with the outer blend)."""
    m = make_decay(kind)
    assert type(m) is cls
    if isinstance(m, SSTDecay):
        assert m.closure.blend == "outer"


@pytest.mark.parametrize("kind", ["kepsilon", "sa", ""])
def test_invalid_config_raises(kind):
    """ValueError rule: kind must be one of keps, sst, komega2006 (SA has no homogeneous decay, section 3.2)."""
    with pytest.raises(ValueError, match="kind"):
        make_decay(kind)


@pytest.mark.parametrize("name", IDS)
def test_exact_exponent_rejects_foreign_coefficients(name):
    """A coefficient set of another closure is a TypeError (the exponent reads the closure's own constants)."""
    m = MODELS[name]
    other = MODELS["komega2006" if name == "keps" else "keps"]
    with pytest.raises(TypeError, match="needs"):
        m.exact_exponent(other.closure.default_coefficients())
