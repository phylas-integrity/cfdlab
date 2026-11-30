"""Unit tests of cfdlab.turbulence.rans.k_epsilon (contract docs/design/phase-10.md sections 3.1 and 3.2).

The standard k-epsilon closure of Launder and Spalding 1974 (doi:10.1016/0045-7825(74)90029-2), in the form of
Pope 2000 section 10.4 (doi:10.1017/CBO9780511840531): ``nu_t = C_mu k^2 / eps``, ``P = nu_t S^2``,
``Dk/Dt = P - eps + div((nu + nu_t / sigma_k) grad k)``, ``Deps/Dt = C_e1 P eps / k - C_e2 eps^2 / k +
div((nu + nu_t / sigma_e) grad eps)``. Hand values use test-local round coefficients (the identities hold for any
positive constants); the published defaults are checked once against the values printed in the source. The
homogeneous decay law ``k = k0 (1 + t / t0)^(-n)``, ``n = 1 / (C_e2 - 1)``, ``t0 = n k0 / eps0`` is derived here
and must satisfy the homogeneous rates at round-off.
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.testing.invariants import LimitModel
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive
from cfdlab.turbulence.rans.base import AbstractRANSClosure
from cfdlab.turbulence.rans.k_epsilon import KEpsilon, KEpsilonCoefficients

pytestmark = pytest.mark.unit

F64 = "float64"
FIELDS = ("C_mu", "C_e1", "C_e2", "sigma_k", "sigma_e")
# test-local round constants: C_mu = 1/4, C_e1 = 3/2, C_e2 = 2, sigma_k = 1, sigma_e = 2
ROUND = {"C_mu": 0.25, "C_e1": 1.5, "C_e2": 2.0, "sigma_k": 1.0, "sigma_e": 2.0}
METHODS = ("eddy_viscosity", "sources", "diffusivities", "cross_terms", "homogeneous_rates")


def _round() -> KEpsilonCoefficients:
    return KEpsilonCoefficients(**{k: jnp.asarray(v) for k, v in ROUND.items()})


def _call(name: str, q, g, d, nu, c, dq=None):
    """Call one closure method with the argument list of its signature (section 3.1)."""
    m = KEpsilon()
    if name == "eddy_viscosity":
        return m.eddy_viscosity(q, g, d, nu, c)
    if name == "sources":
        return m.sources(q, g, d, nu, c)
    if name == "diffusivities":
        return m.diffusivities(q, d, nu, c)
    if name == "cross_terms":
        return m.cross_terms(q, q if dq is None else dq, d, nu, c)
    return m.homogeneous_rates(q, c)


def _sample(dtype, pts=(3, 4), seed=0):
    rng = np.random.default_rng(seed)
    q = jnp.asarray(rng.uniform(0.2, 2.0, (2, *pts)), dtype)
    g = jnp.asarray(rng.uniform(0.0, 3.0, pts), dtype)
    d = jnp.asarray(rng.uniform(0.1, 1.0, pts), dtype)
    return q, g, d, jnp.asarray(0.01, dtype)


def test_is_final_closure():
    """Abstract/final rule: KEpsilon implements every member of AbstractRANSClosure and is instantiable."""
    m = KEpsilon()
    assert isinstance(m, AbstractRANSClosure)
    assert m.names == ("k", "epsilon")
    assert KEpsilon.__abstractmethods__ == frozenset()


def test_default_coefficients_are_launder_spalding():
    """Launder and Spalding 1974 (Pope 2000 eq. 10.53): C_mu 0.09, C_e1 1.44, C_e2 1.92, sigma_k 1.0, sigma_e 1.3."""
    c = KEpsilon().default_coefficients()
    assert isinstance(c, KEpsilonCoefficients)
    assert tuple(f.name for f in dataclasses.fields(c)) == FIELDS
    printed = {"C_mu": 0.09, "C_e1": 1.44, "C_e2": 1.92, "sigma_k": 1.0, "sigma_e": 1.3}
    for name, value in printed.items():
        leaf = getattr(c, name)
        assert leaf.shape == ()
        assert jnp.issubdtype(leaf.dtype, jnp.floating)
        assert float(leaf) == value, name


def test_eddy_viscosity_hand_value():
    """nu_t = C_mu k^2 / eps (Pope 2000 eq. 10.47): 0.25 * 2^2 / 0.5 = 2 and 0.25 * 1^2 / 4 = 1/16."""
    q = jnp.asarray([[2.0, 1.0], [0.5, 4.0]])
    nu_t = KEpsilon().eddy_viscosity(q, jnp.zeros(2), jnp.ones(2), jnp.asarray(0.1), _round())
    assert_array_roundoff(nu_t, [2.0, 1.0 / 16.0], n_ops=3, dtype=F64, label="keps_nu_t_hand")


def test_sources_hand_value():
    """Production minus destruction (Launder and Spalding 1974), hand value.

    P = nu_t S^2 with nu_t = 2, S^2 = 4, so S_k = P - eps = 8 - 0.5 = 7.5 and
    S_eps = C_e1 P eps / k - C_e2 eps^2 / k = 3 - 0.25 = 2.75.
    """
    q = jnp.asarray([[2.0], [0.5]])
    s = KEpsilon().sources(q, jnp.asarray([4.0]), jnp.ones(1), jnp.asarray(0.1), _round())
    assert s.shape == (2, 1)
    assert_array_roundoff(s, [[7.5], [2.75]], n_ops=8, dtype=F64, label="keps_sources_hand")


def test_sources_textbook_form():
    """Random points: the sources equal the textbook form C_e1 (eps / k) P - C_e2 eps^2 / k written independently."""
    q, g, d, nu = _sample(jnp.float64)
    c = KEpsilon().default_coefficients()
    k, e = np.asarray(q[0]), np.asarray(q[1])
    cm, c1, c2 = float(c.C_mu), float(c.C_e1), float(c.C_e2)
    prod = cm * k**2 / e * np.asarray(g)
    expect = np.stack([prod - e, c1 * (e / k) * prod - c2 * e**2 / k])
    assert_array_roundoff(KEpsilon().sources(q, g, d, nu, c), expect, n_ops=12, dtype=F64, label="keps_src_text")


def test_diffusivities_hand_value():
    """Effective diffusivities nu + nu_t / sigma_k and nu + nu_t / sigma_e: 0.1 + 2 / 1 = 2.1 and 0.1 + 2 / 2 = 1.1."""
    q = jnp.asarray([[2.0], [0.5]])
    gam = KEpsilon().diffusivities(q, jnp.ones(1), jnp.asarray(0.1), _round())
    assert_array_roundoff(gam, [[2.1], [1.1]], n_ops=6, dtype=F64, label="keps_diff_hand")


def test_cross_terms_vanish():
    """The standard k-epsilon model has no gradient cross term (Launder and Spalding 1974): exact zeros, any dq."""
    q, _, d, nu = _sample(jnp.float64)
    dq = jnp.asarray(np.random.default_rng(5).normal(size=q.shape))
    out = KEpsilon().cross_terms(q, dq, d, nu, _round())
    assert out.shape == q.shape
    assert np.array_equal(np.asarray(out), np.zeros(q.shape))


def test_homogeneous_rates_hand_value():
    """Homogeneous decay rates (section 3.2): (-eps, -C_e2 eps^2 / k) = (-0.5, -2 * 0.25 / 2) = (-0.5, -0.25)."""
    r = KEpsilon().homogeneous_rates(jnp.asarray([2.0, 0.5]), _round())
    assert_array_roundoff(r, [-0.5, -0.25], n_ops=4, dtype=F64, label="keps_hom_hand")


def test_sources_without_shear_equal_homogeneous_rates():
    """With S^2 = 0 and no gradients the transport equations reduce to the homogeneous rates at every point."""
    q, _, d, nu = _sample(jnp.float64, pts=(7,))
    c = KEpsilon().default_coefficients()
    s = KEpsilon().sources(q, jnp.zeros(7), d, nu, c)
    h = jax.vmap(lambda qi: KEpsilon().homogeneous_rates(qi, c), in_axes=1, out_axes=1)(q)
    assert_array_roundoff(s, h, n_ops=6, dtype=F64, label="keps_src_vs_hom")


@pytest.mark.parametrize("coeffs", ["round", "default"])
def test_homogeneous_rates_satisfy_decay_law(coeffs):
    """Pope 2000 section 10.4 decay law satisfies the homogeneous rates at round-off.

    k = k0 (1 + t / t0)^(-n), eps = -dk/dt with n = 1 / (C_e2 - 1), t0 = n k0 / eps0 solves dk/dt = -eps,
    deps/dt = -C_e2 eps^2 / k.
    """
    c = _round() if coeffs == "round" else KEpsilon().default_coefficients()
    c2 = float(c.C_e2)
    n = 1.0 / (c2 - 1.0)
    k0, e0 = 1.5, 0.7
    t0 = n * k0 / e0
    for t in (0.0, 0.3, 2.0, 11.0):
        a = 1.0 + t / t0
        k = k0 * a ** (-n)
        e = n / t0 * k0 * a ** (-n - 1.0)
        de = -(n + 1.0) * n / t0**2 * k0 * a ** (-n - 2.0)
        r = KEpsilon().homogeneous_rates(jnp.asarray([k, e]), c)
        assert_array_roundoff(r, [-e, de], n_ops=16, dtype=F64, label=f"keps_decay_law_{coeffs}_t{t}")


def test_positive_eddy_viscosity_and_diffusivities():
    """Realizability of the closure inputs: k, eps > 0 give nu_t > 0 and diffusivities above the molecular nu."""
    q, _, d, nu = _sample(jnp.float64, pts=(64,), seed=3)
    m, c = KEpsilon(), KEpsilon().default_coefficients()
    nu_t = m.eddy_viscosity(q, jnp.zeros(64), d, nu, c)
    assert_positive(nu_t, scale=float(jnp.max(nu_t)), label="keps_nu_t_positive")
    excess = m.diffusivities(q, d, nu, c) - nu
    assert_positive(excess, scale=float(jnp.max(excess)), label="keps_diff_excess_positive")


def test_claims_no_limits():
    """Section 7.1: k-epsilon has no laminar fixed point (k = 0 with eps > 0 drives k negative), so no LimitModel."""
    assert not isinstance(KEpsilon(), LimitModel)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", METHODS)
def test_shape_dtype_jit_vmap(name, dtype):
    """Shape contract (nvar, *pts) / (*pts), float32 stays float32, and eager, jit and vmap over a batch agree."""
    tag = str(np.dtype(dtype))
    c = KEpsilon().default_coefficients()
    batch = [_sample(dtype, seed=s) for s in range(3)]
    if name == "homogeneous_rates":
        batch = [(q[:, 0, 0], g, d, nu) for q, g, d, nu in batch]

    def f(q, g, d, nu):
        return _call(name, q, g, d, nu, c)

    eager = f(*batch[0])
    jitted = eqx.filter_jit(f)(*batch[0])
    stacked = [jnp.stack(a) for a in zip(*batch, strict=True)]
    vm = jax.vmap(f)(*stacked)
    shapes = {"eddy_viscosity": (3, 4), "homogeneous_rates": (2,)}
    assert eager.shape == shapes.get(name, (2, 3, 4))
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert vm.shape == (3, *eager.shape)
    assert vm.dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=12, dtype=tag, label=f"keps_{name}_jit_{tag}")
    for k in range(3):
        assert_array_roundoff(vm[k], f(*batch[k]), n_ops=12, dtype=tag, label=f"keps_{name}_vmap{k}_{tag}")


@pytest.mark.parametrize("name", METHODS)
def test_check_grads_state(name):
    """The closure is smooth for k, eps > 0: fwd and rev derivatives in q pass check_grads (float64, order 2)."""
    q, g, d, nu = _sample(jnp.float64, pts=(5,), seed=7)
    q0 = q[:, 0] if name == "homogeneous_rates" else q
    c = KEpsilon().default_coefficients()
    check_grads(lambda x: _call(name, jnp.asarray(x), g, d, nu, c), (q0,), order=2, modes=["fwd", "rev"])


@pytest.mark.parametrize("name", METHODS)
def test_check_grads_coefficients(name):
    """Coefficients are differentiable data (section 2.2, P10-C05): check_grads in c, fwd and rev, order 2."""
    q, g, d, nu = _sample(jnp.float64, pts=(5,), seed=8)
    q0 = q[:, 0] if name == "homogeneous_rates" else q
    c = KEpsilon().default_coefficients()
    check_grads(lambda cc: _call(name, q0, g, d, nu, cc), (c,), order=2, modes=["fwd", "rev"])


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    m = KEpsilon()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(q, g, d, nu, c):
        return m.sources(q, g, d, nu, c) + m.diffusivities(q, d, nu, c)

    c = m.default_coefficients()
    for s in range(3):
        out = run(*_sample(jnp.float64, seed=s), c)
        assert bool(jnp.all(jnp.isfinite(out)))


def test_int_config_accepted():
    """Integer coefficients are coerced to float 0-d arrays (beartype rejects int for float)."""
    c = KEpsilonCoefficients(C_mu=1, C_e1=1, C_e2=2, sigma_k=1, sigma_e=2)
    for name in FIELDS:
        leaf = getattr(c, name)
        assert leaf.shape == ()
        assert jnp.issubdtype(leaf.dtype, jnp.floating), name
    r = KEpsilon().homogeneous_rates(jnp.asarray([2.0, 0.5]), c)
    assert_array_roundoff(r, [-0.5, -0.25], n_ops=4, dtype=F64, label="keps_int_config")


INVALID = {
    "C_mu": {"C_mu": 0.0},
    "C_e1": {"C_e1": -1.0},
    "C_e2": {"C_e2": 1.0},
    "sigma_k": {"sigma_k": 0.0},
    "sigma_e": {"sigma_e": -0.5},
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """ValueError rules: C_mu, C_e1, sigma_k, sigma_e > 0 and C_e2 > 1 (finite positive decay exponent 1/(C_e2-1))."""
    with pytest.raises(ValueError, match=rule):
        KEpsilonCoefficients(**{**ROUND, **INVALID[rule]})
