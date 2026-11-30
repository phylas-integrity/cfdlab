"""cfdlab.vortex.pse and ``pse_lattice`` of cfdlab.vortex.cases: particle strength exchange (contract section 3.9).

Sections: the PSE kernel moments derived with SymPy (Degond and Mas-Gallic 1989) and tied to the implementation, the
right-hand side against a dense NumPy evaluation, exact circulation conservation of the antisymmetric exchange, the
totals, ``max_stable_dt``, the lattice builder, then the unit checklist.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from jax.test_util import check_grads

from cfdlab.particles.container import ParticleContainer
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.vortex.blobs import BlobState, blob_velocity
from cfdlab.vortex.cases import pse_lattice
from cfdlab.vortex.pse import PSE

pytestmark = pytest.mark.unit

C_PAIR = 45  # flops of one PSE pair interaction (velocity plus exchange; PSE docstring)


def _state(x, gamma, sigma2, vol, active=None, dtype=jnp.float64):
    x = jnp.asarray(x, dtype)
    cap = x.shape[0]
    p = ParticleContainer(
        positions=x,
        velocities=jnp.zeros_like(x),
        volumes=jnp.asarray(vol, dtype),
        active=jnp.ones(cap, bool) if active is None else jnp.asarray(active, bool),
        overflow=jnp.zeros((), bool),
        ndim=2,
    )
    return BlobState(particles=p, gamma=jnp.asarray(gamma, dtype), sigma2=jnp.asarray(sigma2, dtype))


def _hand_state(dtype=jnp.float64):
    """Five slots, the last inactive (its circulation and volume must not exchange)."""
    x = [[0.0, 0.0], [0.12, 0.05], [-0.08, 0.1], [0.05, -0.15], [0.02, 0.02]]
    g = [0.7, -0.4, 0.25, 0.5, 100.0]
    vol = [0.01, 0.012, 0.009, 0.011, 1.0]
    return _state(x, g, [0.01] * 5, vol, active=[1, 1, 1, 1, 0], dtype=dtype)


def _np_exchange(x, g, vol, live, eps, nu):
    """Dense PSE exchange (nu / eps^2) sum_j (V_i G_j - V_j G_i) eta_eps(x_ij), eta_eps(x) = eta(x / eps) / eps^2."""
    n = len(g)
    out = np.zeros(n)
    terms = np.zeros(n)
    for i in range(n):
        for j in range(n):
            if not (live[i] and live[j]):
                continue
            d = x[i] - x[j]
            eta = 4.0 / math.pi * math.exp(-(d @ d) / eps**2) / eps**2
            t = nu / eps**2 * (vol[i] * g[j] - vol[j] * g[i]) * eta
            out[i] += t
            terms[i] += abs(t)
    return out, terms


@pytest.mark.slow  # measured 16.8 s on the loaded laptop (amendment 1 ruling applies)
def test_pse_kernel_moments():
    """eta(x) = (4/pi) exp(-|x|^2): int eta = 4, int x_1 eta = 0, int x_1 x_2 eta = 0, int x_1^2 eta = 2 (SymPy).

    The second moment 2 makes (nu / eps^2) sum_j V_j (omega_j - omega_i) eta_eps a consistent nu Lap omega
    (Degond and Mas-Gallic 1989). The implementation's eta is the one exchanged by a two-particle PSE system.
    """
    x1, x2 = sp.symbols("x1 x2", real=True)
    eta = sp.Rational(4) / sp.pi * sp.exp(-(x1**2) - x2**2)
    inf = (-sp.oo, sp.oo)

    def mom(f):
        return sp.simplify(sp.integrate(sp.integrate(f * eta, (x1, *inf)), (x2, *inf)))

    assert mom(1) == 4
    assert mom(x1) == 0
    assert mom(x1 * x2) == 0
    assert mom(x1**2) == 2
    assert mom(x2**2) == 2
    # tie: two blobs at distance r, V = (1, 0) and G = (0, 1): dG_0 = (nu / eps^2) eta(r / eps) / eps^2
    eps, nu, dist = 0.3, 0.7, 0.2
    s = _state([[0.0, 0.0], [dist, 0.0]], [0.0, 1.0], [0.01, 0.01], [1.0, 0.0])
    rate = float(PSE(epsilon=eps, nu=nu, cap=2).explicit_rhs(s, 0.0, {}).gamma[0])
    expect = float(nu / eps**2 * eta.subs({x1: dist / eps, x2: 0}) / eps**2)
    assert_roundoff(rate - expect, scale=expect, n_ops=C_PAIR, dtype="float64", label="pse_eta_tie")


def test_pse_rhs_matches_dense_formula():
    """dGamma_i/dt of the section 3.9 exchange, positions move with blob_velocity, cores fixed, inactive slot zero."""
    s = _hand_state()
    eps, nu = 0.15, 1e-3
    tend = PSE(epsilon=eps, nu=nu, cap=5).explicit_rhs(s, 0.0, {})
    live = np.asarray(s.particles.active)
    x, g, vol = (np.asarray(t) for t in (s.particles.positions, s.gamma, s.particles.volumes))
    dg, _ = _np_exchange(x, g, vol, live, eps, nu)
    assert_array_roundoff(tend.gamma, dg, n_ops=C_PAIR * 5, dtype="float64", label="pse_dgamma")
    u = np.array(blob_velocity(s.particles.positions, s))
    u[~live] = 0.0
    assert_array_roundoff(tend.particles.positions, u, n_ops=C_PAIR * 5, dtype="float64", label="pse_u")
    assert jnp.array_equal(tend.sigma2, jnp.zeros(5))
    assert jnp.array_equal(tend.particles.volumes, jnp.zeros(5))
    assert float(tend.gamma[4]) == 0.0
    zero = PSE(epsilon=eps, nu=nu, cap=5).implicit_rhs(s, 0.0, {})
    assert all(not jnp.any(leaf) for leaf in jax.tree.leaves(zero) if leaf.dtype != jnp.bool_)


def test_pse_exchange_conserves_circulation():
    """The exchange is antisymmetric in (i, j), so sum_i dGamma_i/dt = 0 to round-off (scale: summed |terms|)."""
    rng = np.random.default_rng(2)
    n = 40
    x = rng.uniform(-0.3, 0.3, (n, 2))
    g = rng.standard_normal(n)
    vol = rng.uniform(0.005, 0.01, n)
    s = _state(x, g, np.full(n, 0.01), vol)
    eps, nu = 0.15, 1e-3
    dg = np.asarray(PSE(epsilon=eps, nu=nu, cap=n).explicit_rhs(s, 0.0, {}).gamma)
    _, terms = _np_exchange(x, g, vol, np.ones(n, bool), eps, nu)
    assert terms.sum() > 0.1
    assert_roundoff(float(dg.sum()), scale=float(terms.sum()), n_ops=C_PAIR * n, dtype="float64", label="pse_circ")


def test_totals_max_stable_dt_ops():
    """conserved_totals = (sum Gamma,); max_stable_dt = min(0.1 sigma_min / max|u|, 0.25 eps^2 / nu); 4 c_pair cap^2."""
    s = _hand_state()
    model = PSE(epsilon=0.15, nu=1e-3, cap=5)
    live = np.asarray(s.particles.active)
    g = np.asarray(s.gamma)[live]
    assert_array_roundoff(model.conserved_totals(s), [g.sum()], n_ops=5, dtype="float64", label="pse_totals")
    u = np.asarray(blob_velocity(s.particles.positions, s))[live]
    blob_dt = 0.1 * 0.1 / np.max(np.linalg.norm(u, axis=1))
    for nu in (1e-3, 10.0):
        m = PSE(epsilon=0.15, nu=nu, cap=5)
        expect = min(blob_dt, 0.25 * 0.15**2 / nu)
        got = float(m.max_stable_dt(s, {}))
        assert_roundoff(got - expect, scale=expect, n_ops=C_PAIR * 25, dtype="float64", label=f"pse_dt_{nu}")
    assert model.ops_per_step() == 4 * C_PAIR * 25


def test_pse_lattice():
    """Lattice k h inside the disk r < 3 + 6 eps (eps = eps_ratio h), Gamma = h^2 exp(-r^2/c) / (pi c), V = h^2."""
    h, ratio, c = 0.25, 2.0, 1.0
    s = pse_lattice(h, ratio, c)
    eps = ratio * h
    k = np.arange(-40, 41) * h
    xx, yy = np.meshgrid(k, k, indexing="ij")
    inside = xx**2 + yy**2 < (3.0 + 6.0 * eps) ** 2
    x = np.asarray(s.particles.positions)
    assert x.shape == (int(inside.sum()), 2)
    assert bool(jnp.all(s.particles.active))
    r2 = np.sum(x * x, 1)
    assert_array_roundoff(s.gamma, h * h * np.exp(-r2 / c) / (math.pi * c), n_ops=16, dtype="float64", label="gamma")
    assert_array_roundoff(s.particles.volumes, np.full(x.shape[0], h * h), n_ops=1, dtype="float64", label="vol")
    assert_array_roundoff(s.sigma2, np.full(x.shape[0], eps * eps), n_ops=1, dtype="float64", label="cores")


_INVALID = {
    "epsilon": (lambda: PSE(epsilon=0.0, nu=1e-3, cap=2), "epsilon"),
    "nu": (lambda: PSE(epsilon=0.1, nu=-1.0, cap=2), "nu"),
    "cap": (lambda: PSE(epsilon=0.1, nu=1e-3, cap=0), "cap"),
    "lattice_h": (lambda: pse_lattice(0.0, 2.0, 1.0), "h"),
    "lattice_eps_ratio": (lambda: pse_lattice(0.1, 0.0, 1.0), "eps_ratio"),
    "lattice_c": (lambda: pse_lattice(0.1, 2.0, -1.0), "c"),
}


@pytest.mark.parametrize("rule", list(_INVALID))
def test_invalid_config_raises(rule):
    """Section 2.2 ValueError rules of PSE (epsilon <= 0, nu < 0) plus stricter checks (cap, the lattice builder)."""
    make, field = _INVALID[rule]
    with pytest.raises(ValueError, match=field):
        make()


def test_int_config_accepted():
    """Integer configuration equals its float values (static floats coerced by converter=float)."""
    a = PSE(epsilon=1, nu=0, cap=2)
    assert a == PSE(epsilon=1.0, nu=0.0, cap=2)
    assert isinstance(a.epsilon, float)
    assert isinstance(a.nu, float)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_shape_dtype_jit_vmap(dtype):
    """explicit_rhs keeps the state structure and dtype (float32 stays float32); jit, vmap and eager agree."""
    tag = str(np.dtype(dtype))
    s = _hand_state(dtype)
    model = PSE(epsilon=0.15, nu=1e-3, cap=5)
    out = model.explicit_rhs(s, 0.0, {})
    jit_out = eqx.filter_jit(model.explicit_rhs)(s, 0.0, {})
    gs = jnp.stack([s.gamma, 0.5 * s.gamma])
    vm = jax.vmap(lambda g_: model.explicit_rhs(eqx.tree_at(lambda t: t.gamma, s, g_), 0.0, {}))(gs)
    for a, b, c in zip(jax.tree.leaves(out), jax.tree.leaves(jit_out), jax.tree.leaves(vm), strict=True):
        assert a.dtype == b.dtype == c.dtype
        assert c.shape == (2, *a.shape)
        if jnp.issubdtype(a.dtype, jnp.floating):
            assert a.dtype == dtype
            assert_array_roundoff(b, a, n_ops=C_PAIR * 5, dtype=tag, label=f"pse_jit_{tag}")
            assert_array_roundoff(c[0], a, n_ops=C_PAIR * 5, dtype=tag, label=f"pse_vmap_{tag}")
    assert model.conserved_totals(s).dtype == dtype
    assert model.max_stable_dt(s, {}).dtype == dtype


@pytest.mark.slow  # measured 30.8 s on the loaded laptop (amendment 1 ruling applies)
def test_check_grads():
    """The PSE right-hand side is smooth in positions, circulations and volumes (section 6): fwd and rev."""
    s = _hand_state()
    model = PSE(epsilon=0.15, nu=1e-3, cap=5)

    def f(x, g, v):
        x, g, v = (jnp.asarray(a) for a in (x, g, v))
        st = eqx.tree_at(lambda t: (t.particles.positions, t.gamma, t.particles.volumes), s, (x, g, v))
        tend = model.explicit_rhs(st, 0.0, {})
        return tend.particles.positions, tend.gamma

    check_grads(f, (s.particles.positions, s.gamma, s.particles.volumes), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted tendencies with equal shapes trace once (eqx.debug.assert_max_traces)."""
    s = _hand_state()
    model = PSE(epsilon=0.15, nu=1e-3, cap=5)

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(g):
        return model.explicit_rhs(eqx.tree_at(lambda t: t.gamma, s, g), 0.0, {}).gamma

    jr = jax.jit(run)
    jr(s.gamma)
    jr(2.0 * s.gamma)
